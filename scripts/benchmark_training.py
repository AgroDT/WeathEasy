"""Benchmark CPU fits and station cross-validation on reproducible synthetic station-days (Linux).

Run with the project's correction dependencies. Each trial starts a fresh process.
Fit timings exclude prediction. CV timings include all five folds and predictions,
first temperature, then precipitation. Both modes exclude dataset generation.
Peak RSS covers the whole trial process. Digests check reproducibility, not quality.
"""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor

from weatheasy.correction import agro, training


def datasets(rows: int) -> dict[str, pd.DataFrame]:
    """Synthetic daily observations with 600 fixed sites and seasonal variation."""
    rng = np.random.default_rng(42)
    sites = 600
    index = np.arange(rows)
    station = index % sites
    dates = np.datetime64('2019-01-01') + index // sites
    phase = agro.features(np.zeros(rows), dates)
    lat = rng.uniform(42, 75, sites)[station]
    elevation = rng.uniform(0, 1700, sites)[station]
    frame = pd.DataFrame(
        {
            'station_id': station,
            'date': dates,
            'lat': lat.astype('f'),
            'lon': rng.uniform(25, 175, sites)[station].astype('f'),
            'elevation': elevation.astype('f'),
            'slope_we': rng.normal(size=sites)[station].astype('f'),
            'slope_sn': rng.normal(size=sites)[station].astype('f'),
            'month': pd.DatetimeIndex(dates).month.astype('int8'),
            'doy_sin': phase[:, 1].astype('f'),
            'doy_cos': phase[:, 2].astype('f'),
        }
    )
    groups = ['station_id', 'month']
    anomaly = rng.normal(0, 5, rows)
    raw = 37 - lat * 0.5 - 16 * phase[:, 2] - elevation * 0.006 + anomaly
    bias = elevation * 0.001 + 0.1 * anomaly + rng.normal(size=rows)
    temp = frame.assign(
        era5_value=raw.astype('f'),
        era5_anomaly=anomaly.astype('f'),
        reanalysis=raw.astype('f'),
        temperature=(raw - bias).astype('f'),
        bias=bias.astype('f'),
    )
    temp['era5_seasonal_bias'] = temp.groupby(groups)['bias'].transform('mean')
    precip = _precipitation(frame, rng, sites)
    return {'temp': temp, 'precip': precip, 'agro': temp}


def _precipitation(frame: pd.DataFrame, rng: np.random.Generator, sites: int) -> pd.DataFrame:
    rows = len(frame)
    station = frame['station_id'].to_numpy()
    frequency = rng.uniform(0.15, 0.65, sites)[station]
    raw = rng.exponential(5, rows) * (rng.random(rows) < frequency)
    observed = np.maximum(0, raw + rng.normal(0, 1.2, rows))
    wet = observed >= training.WET_THRESHOLD
    data = frame.assign(
        log_dist_coast=rng.uniform(0, 7, sites)[station].astype('f'),
        era5_precip=raw.astype('f'),
        era5_precip_log=np.log1p(raw).astype('f'),
        era5_precip_anom=(raw - 5 * frequency).astype('f'),
        era5_wet_fraction=frequency.astype('f'),
        obs_precip=observed.astype('f'),
        obs_precip_log=np.log1p(observed).astype('f'),
        obs_wet=wet.astype('int8'),
    )
    rainy = raw >= training.WET_THRESHOLD
    data['precip_wet_bias'] = rainy.astype('f') - data['obs_wet']
    data['era5_seasonal_log_ratio'] = np.where(
        rainy & wet, data['obs_precip_log'] - data['era5_precip_log'], np.nan
    )
    cols = ['precip_wet_bias', 'era5_seasonal_log_ratio']
    data[cols] = data.groupby(['station_id', 'month'])[cols].transform('mean').fillna(0)
    return data


def trial(rows: int, threads: int) -> None:
    data = datasets(rows)
    temp, precip = data['temp'], data['precip']
    params = {**training._XGB_PARAMS, 'n_jobs': threads}  # noqa: SLF001
    results = {}

    def measure(name: str, model: Any, x: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        start = time.perf_counter()
        model.fit(x, y, **kwargs)
        elapsed = time.perf_counter() - start
        prediction = model.predict_proba(x) if name == 'wet' else model.predict(x)
        results[name] = {
            'n': len(y),
            'seconds': round(elapsed, 4),
            'digest': hashlib.sha256(prediction.tobytes()).hexdigest()[:16],
        }

    measure(
        'temp',
        xgb.XGBRegressor(**params),
        temp[training.FEATURE_COLS].to_numpy(np.float32),
        temp['bias'].to_numpy(),
    )
    matrix = precip[training.WET_FEAT].to_numpy(np.float32)
    wet = precip['obs_wet'].to_numpy()
    measure('wet', xgb.XGBClassifier(**params, eval_metric='logloss'), matrix, wet)
    rainy = wet == 1
    measure(
        'amount',
        xgb.XGBRegressor(**params),
        matrix[rainy],
        precip['obs_precip_log'].to_numpy()[rainy],
    )
    weight = 1 / temp.groupby('station_id')['station_id'].transform('size').to_numpy()
    measure(
        'agro',
        HistGradientBoostingRegressor(**agro.MODEL_PARAMS),
        agro.features(temp['reanalysis'].to_numpy(), temp['date'].to_numpy()),
        -temp['bias'].to_numpy(),
        sample_weight=weight / weight.mean(),
    )
    print(
        json.dumps(
            {
                'threads': threads,
                'fits': results,
                'peak_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            }
        )
    )


def cv_trial(rows: int, jobs: int, threads: int) -> None:
    data = datasets(rows)
    results = {}
    for name, validate in (
        ('temp', training.cross_validate_temp),
        ('precip', training.cross_validate_precip),
    ):
        start = time.perf_counter()
        validation = validate(data[name], folds=5, threads=threads, jobs=jobs)
        elapsed = time.perf_counter() - start
        if validation is None or validation[1] != 5:
            msg = 'expected five station folds'
            raise ValueError(msg)
        prediction = validation[0]['corrected'].to_numpy()
        if len(prediction) != rows or not np.isfinite(prediction).all():
            msg = f'{name} returned incomplete predictions'
            raise ValueError(msg)
        results[name] = {
            'n': rows,
            'seconds': round(elapsed, 4),
            'digest': hashlib.sha256(prediction.tobytes()).hexdigest()[:16],
        }
    print(
        json.dumps(
            {
                'jobs': jobs,
                'threads': threads,
                'cv': results,
                'peak_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            }
        )
    )


def positive(value: str) -> int:
    result = int(value)
    if result < 1:
        msg = 'expected a positive integer'
        raise argparse.ArgumentTypeError(msg)
    return result


def configuration(value: str) -> tuple[int, int]:
    jobs, _, threads = value.partition('x')
    return positive(jobs), positive(threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=positive, default=150_000)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--threads', type=positive, nargs='+', default=[1, 2, 4, 8, 16])
    modes.add_argument(
        '--cv',
        type=configuration,
        nargs='+',
        metavar='JOBSxTHREADS',
        help='benchmark five-fold CV, e.g. --cv 1x8 2x4 4x2',
    )
    parser.add_argument('--jobs', type=positive, help=argparse.SUPPRESS)
    parser.add_argument('--repeats', type=positive, default=2)
    parser.add_argument('--trial', type=positive, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trial:
        if args.jobs:
            cv_trial(args.rows, args.jobs, args.trial)
        else:
            trial(args.rows, args.trial)
        return
    configs = args.cv or [(None, threads) for threads in args.threads]
    reference = None
    for repeat in range(args.repeats):
        for jobs, threads in configs[:: -1 if repeat % 2 else 1]:
            env = dict(
                os.environ,
                OMP_NUM_THREADS=str(threads),
                OPENBLAS_NUM_THREADS='1',
                MKL_NUM_THREADS='1',
                OMP_DYNAMIC='FALSE',
            )
            cmd = [sys.executable, __file__, '--rows', str(args.rows), '--trial', str(threads)]
            if jobs:
                cmd.extend(['--jobs', str(jobs)])
            result = subprocess.run(cmd, env=env, check=True, stdout=subprocess.PIPE, text=True)  # noqa: S603
            print(result.stdout.strip(), flush=True)
            metrics = json.loads(result.stdout)['cv' if jobs else 'fits']
            digests = {name: item['digest'] for name, item in metrics.items()}
            if reference is not None and digests != reference:
                msg = f'predictions differ for jobs={jobs}, threads={threads}'
                raise RuntimeError(msg)
            reference = digests


if __name__ == '__main__':
    main()
