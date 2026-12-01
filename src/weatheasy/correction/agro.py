"""Train and publish the five additional daily weather corrections."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import date
from typing import TYPE_CHECKING, cast

import joblib
import numpy as np
import pandas as pd
import sklearn
import xarray as xr
from sklearn.ensemble import HistGradientBoostingRegressor
from xarray.coding.times import decode_cf_datetime

from weatheasy.storage import (
    StorageError,
    delete_group,
    group_attrs,
    group_exists,
    last_date,
    open_dataset,
    prepare_dataset,
    recover_group,
    select_point,
    set_group_attrs,
    truncate_group,
    write_batches,
)


if TYPE_CHECKING:
    from zarr import Group

    from weatheasy.file_storage import FileStore

TARGETS = {
    'TMIN': ('Tmin_C', 'degC'),
    'TMAX': ('Tmax_C', 'degC'),
    'WIND': ('wind_spd_ms', 'm/s'),
    'RH': ('rh_pct', '%'),
    'DPT': ('dewpoint_C', 'degC'),
}
TRAIN = (date(2000, 1, 1), date(2019, 12, 31))
TEST = (date(2020, 1, 1), date(2025, 12, 31))
FEATURES = ('era_raw', 'season_sin', 'season_cos')
MODEL_PARAMS = {
    'learning_rate': 0.05,
    'max_iter': 150,
    'max_leaf_nodes': 8,
    'min_samples_leaf': 40,
    'l2_regularization': 1.0,
    'early_stopping': False,
    'random_state': 42,
}


def raw_group(source: str, field: str) -> str:
    if source == 'era5':
        return 'daily'
    return 'reanalysis/pgb' if field == 'RH' else 'reanalysis/flx'


def corrected_group(source: str, field: str) -> str:
    base = 'agro_correction' if source == 'era5' else 'reanalysis/agro_correction'
    return f'{base}/{field}'


def features(raw: np.ndarray, days: np.ndarray) -> np.ndarray:
    ordinal = (days.astype('datetime64[D]') - days.astype('datetime64[Y]')).astype(int)
    phase = 2 * np.pi * ordinal / 365.25
    return np.column_stack((raw, np.sin(phase), np.cos(phase)))


def bound(field: str, values: np.ndarray) -> np.ndarray:
    if field == 'RH':
        return np.clip(values, 0, 100)
    if field == 'WIND':
        return np.maximum(values, 0)
    return values


def model_predict(
    model: HistGradientBoostingRegressor, field: str, raw: np.ndarray, days: np.ndarray
) -> np.ndarray:
    result = np.full(raw.shape, np.nan, dtype=np.float32)
    finite = np.isfinite(raw)
    if finite.any():
        matrix = features(raw[finite], days[finite])
        result[finite] = bound(field, raw[finite] + model.predict(matrix))
    return result


def _sample(ds: xr.Dataset, field: str, obs: pd.DataFrame) -> pd.DataFrame:
    axes = ds.coords.to_dataset()
    positions = {}
    for point in obs[['lat', 'lon']].drop_duplicates().to_numpy(dtype=float):
        try:
            cell = select_point(axes, latitude=point[0], longitude=point[1])
        except StorageError:
            continue
        positions[tuple(point)] = (float(cell.latitude.item()), float(cell.longitude.item()))

    stamps = pd.Index(ds.time.to_numpy().astype('datetime64[D]'))
    available = obs['date'].isin(stamps)
    obs = obs.loc[available].copy()
    obs['cell'] = pd.Series(
        [positions.get(p) for p in obs[['lat', 'lon']].itertuples(index=False, name=None)],
        index=obs.index,
        dtype=object,
    )
    obs = obs.loc[obs['cell'].notna()].sort_values('date').copy()
    samples = []
    for _, block in obs.groupby(obs['date'].dt.to_period('M')):
        lat, lon = zip(*block['cell'], strict=True)
        sampled = (
            ds[field]
            .sel(
                time=xr.DataArray(block['date'].to_numpy(), dims='sample'),
                latitude=xr.DataArray(list(lat), dims='sample'),
                longitude=xr.DataArray(list(lon), dims='sample'),
            )
            .to_numpy()
        )
        samples.append(block.assign(raw=sampled))
    if not samples:
        msg = f'{field}: no station observations overlap the source grid and dates'
        raise ValueError(msg)
    paired = pd.concat(samples, ignore_index=True)
    return paired.loc[np.isfinite(paired['raw'])].copy()


def _metrics(frame: pd.DataFrame, column: str) -> dict:
    error = frame[column] - frame['observed']
    station = (
        pd.DataFrame(
            {
                'station': frame['station_id'],
                'abs': error.abs(),
                'squared': error.pow(2),
                'bias': error,
            }
        )
        .groupby('station')
        .mean()
        .mean()
    )
    return {
        'stations': int(frame['station_id'].nunique()),
        'station_days': len(frame),
        'mae': float(station['abs']),
        'rmse': float(np.sqrt(station['squared'])),
        'bias': float(station['bias']),
    }


def train_field(
    source: str,
    root: Group,
    artifacts: FileStore,
    station_rows: pd.DataFrame,
    field: str,
    *,
    train: tuple[date, date] = TRAIN,
    test: tuple[date, date] = TEST,
) -> dict:
    if not train[0] <= train[1] < test[0] <= test[1]:
        msg = 'Training and test must be ordered and disjoint'
        raise ValueError(msg)
    target, unit = TARGETS[field]
    required = ['station_id', 'date', 'lat', 'lon', target]
    obs = station_rows[required].rename(columns={target: 'observed'}).dropna().copy()
    obs['date'] = pd.to_datetime(obs['date'], utc=True).dt.tz_localize(None).dt.normalize()
    obs = obs.loc[obs['date'].between(pd.Timestamp(train[0]), pd.Timestamp(test[1]))]
    obs = obs.loc[np.isfinite(obs['observed'])]
    if obs.duplicated(['station_id', 'date']).any():
        msg = f'{target}: duplicate station/date observations'
        raise ValueError(msg)
    with open_dataset(root.store, raw_group(source, field)) as ds:
        if field not in ds:
            msg = f'{source}: daily source field {field} is absent'
            raise ValueError(msg)
        paired = _sample(ds, field, obs)
    fit = paired.loc[paired['date'].between(pd.Timestamp(train[0]), pd.Timestamp(train[1]))].copy()
    check = paired.loc[paired['date'].between(pd.Timestamp(test[0]), pd.Timestamp(test[1]))].copy()
    if fit.empty or check.empty:
        msg = f'{field}: missing training or test pairs in requested periods'
        raise ValueError(msg)
    fit['month'] = fit['date'].dt.month
    check['month'] = check['date'].dt.month
    fit['residual'] = fit['observed'] - fit['raw']
    weight = 1 / fit.groupby('station_id')['station_id'].transform('size')
    model = HistGradientBoostingRegressor(**MODEL_PARAMS)
    model.fit(
        features(fit['raw'].to_numpy(), fit['date'].to_numpy()),
        fit['residual'],
        sample_weight=weight / weight.mean(),
    )
    station_month = fit.groupby(['month', 'station_id'])['residual'].mean()
    offsets = station_month.groupby('month').mean()
    global_offset = fit.groupby('station_id')['residual'].mean().mean()
    check['monthly'] = bound(
        field, (check['raw'] + check['month'].map(offsets).fillna(global_offset)).to_numpy()
    )
    check['ml'] = model_predict(model, field, check['raw'].to_numpy(), check['date'].to_numpy())
    report = {method: _metrics(check, method) for method in ('raw', 'monthly', 'ml')}
    accepted = (
        abs(report['ml']['bias']) < abs(report['raw']['bias'])
        and report['ml']['mae'] <= report['raw']['mae']
    )
    report['monthly_metrics'] = {
        str(month): {method: _metrics(rows, method) for method in ('raw', 'monthly', 'ml')}
        for month, rows in check.groupby('month')
    }
    training_years = sorted(int(year) for year in fit['date'].dt.year.unique())
    validation_years = sorted(int(year) for year in check['date'].dt.year.unique())
    complete_years = training_years == list(
        range(train[0].year, train[1].year + 1)
    ) and validation_years == list(range(test[0].year, test[1].year + 1))
    artifact = {
        'model': model,
        'source': source,
        'field': field,
        'features': FEATURES,
        'units': unit,
        'train': tuple(map(str, train)),
        'test': tuple(map(str, test)),
        'paired_train_dates': (str(fit['date'].min().date()), str(fit['date'].max().date())),
        'validation': report,
        'accepted': accepted and complete_years,
        'quality_gate_passed': accepted,
        'complete_year_coverage': complete_years,
        'training_years': training_years,
        'validation_years': validation_years,
        'sklearn_version': sklearn.__version__,
    }
    directory = artifacts.child(source, 'agro')
    filename = f'{field}.joblib' if artifact['accepted'] else f'{field}.candidate.joblib'
    with directory.write_atomic(filename) as stream:
        joblib.dump(artifact, stream)
    with directory.write_atomic(f'{field}.json') as stream:
        metadata = {k: v for k, v in artifact.items() if k != 'model'}
        stream.write(json.dumps(metadata, indent=2, allow_nan=False).encode())
    return metadata


def _blocks(ds: xr.Dataset, artifact: dict, indices: np.ndarray, digest: str):
    field = artifact['field']
    for index in indices:
        sample = (
            ds[field].isel(time=slice(index, index + 1)).transpose('time', 'latitude', 'longitude')
        )
        raw = sample.to_numpy()
        stamp = sample.time.to_numpy()[0].astype('datetime64[D]')
        corrected = model_predict(
            artifact['model'], field, raw.ravel(), np.full(raw.size, stamp)
        ).reshape(raw.shape)
        output = sample.copy(data=corrected).rename(field + '_corr').to_dataset()
        output[field + '_corr'].attrs = dict(sample.attrs)
        output = prepare_dataset(output, crs=ds.rio.crs)
        output.attrs['agro_model_id'] = digest
        yield output


def apply_pending(source: str, root: Group, artifacts: FileStore) -> dict[str, int]:  # noqa: C901
    """Publish accepted models after ingest. Committed dates are incrementally reused."""
    directory = artifacts.child(source, 'agro')
    counts = {}
    for field in TARGETS:
        name = f'{field}.joblib'
        if not directory.exists(name):
            continue
        with directory.open(name) as stream:
            payload = stream.read()
        artifact = joblib.load(io.BytesIO(payload))
        if (artifact['source'], artifact['field'], tuple(artifact['features'])) != (
            source,
            field,
            FEATURES,
        ):
            msg = f'Incompatible artifact {name}'
            raise ValueError(msg)
        path = corrected_group(source, field)
        if not artifact['accepted']:
            continue
        digest = hashlib.sha256(payload).hexdigest()
        frontier = None
        if group_exists(root.store, path):
            attrs = group_attrs(root.store, path)
            if attrs.get('agro_model_id') not in (None, digest):
                delete_group(root.store, path)
            else:
                if attrs.get('write_state') != 'complete':
                    recover_group(root.store, path)
                frontier = last_date(root.store, path)
                changed = attrs.get('source_changed_from')
                if changed is not None and frontier is not None and str(frontier) >= changed:
                    group = root.get_group(path)
                    count = cast('int', group.attrs['committed_length'])
                    axis = group.get_array('time')
                    days = decode_cf_datetime(
                        axis[:count],
                        cast('str', axis.attrs['units']),
                        cast('str', axis.attrs['calendar']),
                    )
                    keep = int(np.searchsorted(days, np.datetime64(changed)))
                    truncate_group(root.store, path, keep)
                    frontier = last_date(root.store, path)
                if changed is not None:
                    set_group_attrs(root.store, path, source_changed_from=None)
        with open_dataset(root.store, raw_group(source, field)) as ds:
            times = ds.time.to_numpy().astype('datetime64[D]')
            indices = (
                np.flatnonzero(times > np.datetime64(frontier))
                if frontier
                else np.arange(len(times))
            )
            # Match storage's 128-day commits without keeping grids in memory.
            for block in np.split(indices, np.flatnonzero(np.diff(indices // 128)) + 1):
                if block.size:
                    write_batches(root.store, path, _blocks(ds, artifact, block, digest))
            counts[field] = len(indices)
    return counts
