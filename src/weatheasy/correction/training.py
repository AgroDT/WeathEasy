"""Offline training of the bias-correction artifacts (``build_artifacts``).

Reads terrain-enriched station observations and historical reanalysis from Zarr,
and writes per-source model artifacts consumed by the inference correctors.
This is the heavy offline step, not part of the realtime path.
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from . import agro, features, quality
from .climatology import (
    PRECIP_FILES,
    TEMP_FILES,
    Climatology,
    ClimatologyAccumulator,
    write_manifest,
)
from .coastline import Coastline
from .precip import (
    _SEASONAL_FEAT as _PRECIP_SEASONAL,
    HYBRID_RADIUS_KM,
    WET_BIAS_THRESHOLD,
    WET_FEAT,
    WET_THRESHOLD,
    _predict_matrix,
)
from .sources import DailyGridReader
from .temperature import CORRECTION_THRESHOLD, FEATURE_COLS
from weatheasy import const
from weatheasy.storage import StorageError, open_dataset, point_indices


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from datetime import date
    from pathlib import Path

    import xarray as xr
    import zarr
    from numpy.typing import NDArray

    from .sources import Source
    from weatheasy.file_storage import FileStore


_LOG = logging.getLogger(__name__)

_TERRAIN_COLS = ('elevation', 'slope_we', 'slope_sn')
# Budget for pairwise temporaries, including the coordinate deltas, longitude
# scaling, hypotenuse and a spare array. Always fit at least one target row.
_IDW_WORK_BYTES = 128 * 1024**2
_IDW_BYTES_PER_PAIR = 5 * np.dtype(np.float64).itemsize
_IDW_MIN_STATIONS = 3
CV_FOLDS = 5
_XGB_PARAMS = {
    'n_estimators': 400,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'device': 'cpu',
    'tree_method': 'hist',
    'random_state': 42,
}


class _TrainingCPU(NamedTuple):
    threads: int
    jobs: int
    cv_threads: int


def _training_cpu(threads: int | None, jobs: int | None, folds: int) -> _TrainingCPU:
    """Keep automatic CV sequential to bound the number of live training matrices."""
    if (threads is not None and threads < 1) or (jobs is not None and jobs < 1):
        msg = 'Training threads and jobs must be positive'
        raise ValueError(msg)
    cores = joblib.cpu_count(only_physical_cores=True)
    workers = min(jobs or 1, max(1, folds))
    return _TrainingCPU(
        threads or min(8, cores), workers, threads or min(8, max(1, cores // workers))
    )


# ── Data preparation ────────────────────────────────────────────────────────


def prepare_stations(observations: pd.DataFrame, value_cols: Sequence[str]) -> pd.DataFrame:
    """Normalize station observations without changing the caller's table."""
    stations = observations.copy()
    if 'date' in stations.columns:
        stations['date'] = pd.to_datetime(stations['date'])
    else:
        stations['date'] = pd.to_datetime(stations[['year', 'month', 'day']])
    keep = ['station_id', 'lat', 'lon', 'date', *value_cols, *_TERRAIN_COLS]
    missing = set(keep) - set(stations.columns)
    if missing:
        msg = f'Station observations are missing required columns: {sorted(missing)}'
        raise ValueError(msg)
    stations = stations[keep]
    stations = stations.dropna(subset=keep)
    for col in ('lat', 'lon', *value_cols):
        stations[col] = stations[col].astype(np.float32)
    _LOG.info(
        'Loaded %d station-days, %d stations',
        len(stations),
        stations['station_id'].nunique(),
    )
    return stations


def sample_reanalysis(
    source: Source,
    root: zarr.Group,
    stations: pd.DataFrame,
    variable: str,
    scale: float,
) -> pd.DataFrame:
    """Sample the daily reanalysis value at each station-day from the Zarr store.

    Reads time blocks and nearest-neighbour samples stations inside
    the grid's half-cell bounds. Dates absent from the store are skipped.
    """
    with open_dataset(root.store, source.path(root)) as raw:
        return _sample_grids(source, source.subset(raw), stations, variable, scale)


def _training_inputs(
    source: Source,
    root: zarr.Group,
    stations: pd.DataFrame,
    variable: str,
    scale: float,
    *,
    wet_threshold: float | None = None,
) -> tuple[pd.DataFrame, Climatology]:
    """Sample stations and accumulate the full climatology in one pass."""
    with open_dataset(root.store, source.path(root)) as raw:
        ds = source.subset(raw)
        climate = ClimatologyAccumulator(ds, scale, wet_threshold)
        sampled = _sample_grids(source, ds, stations, variable, scale, climate=climate)
    return sampled, climate.finish(source, variable)


def _station_positions(
    source: Source, ds: xr.Dataset, stations: pd.DataFrame
) -> tuple[NDArray[np.intp], NDArray[np.intp], float]:
    """Map each observation to a station location and each location to a grid cell."""
    lats, lons = (
        ds.latitude.to_numpy().astype(np.float32),
        ds.longitude.to_numpy().astype(np.float32),
    )
    lat_axis, lon_axis = lats.astype(np.float64), lons.astype(np.float64)
    # A station may have moved during the observation period.
    locations = stations.groupby(['station_id', 'lat', 'lon'], sort=False, dropna=False)
    codes = np.asarray(locations.ngroup(), dtype=np.intp)
    counts = locations.size()
    del locations
    positions = np.full((len(counts), 2), -1, dtype=np.intp)
    skipped = 0
    south = float(lats[0] - (lats[1] - lats[0]) / 2)
    north = float(lats[-1] + (lats[-1] - lats[-2]) / 2)
    west = float(lons[0] - (lons[1] - lons[0]) / 2)
    east = float(lons[-1] + (lons[-1] - lons[-2]) / 2)
    for code, (key, count) in enumerate(counts.items()):
        station_id, latitude, longitude = cast('tuple', key)
        try:
            positions[code] = point_indices(
                lat_axis,
                lon_axis,
                latitude=float(latitude),
                longitude=float(longitude),
            )
        except StorageError:
            skipped += count
            _LOG.warning(
                '%s: station %s (lat=%s, lon=%s) outside prepared grid bounds '
                'lat=[%.5f, %.5f], lon=[%.5f, %.5f]; skipping %d station-days',
                source.name,
                station_id,
                latitude,
                longitude,
                south,
                north,
                west,
                east,
                count,
            )
    inside = np.count_nonzero(positions[:, 0] >= 0)
    _LOG.info(
        '%s: station coverage: %d inside, %d outside; skipped %d station-days',
        source.name,
        inside,
        len(counts) - inside,
        skipped,
    )
    if not inside:
        msg = f'No station-days inside the prepared {source.name} grid'
        raise RuntimeError(msg)
    return codes, positions, west


def _observation_rows(
    stations: pd.DataFrame, codes: NDArray[np.intp], positions: NDArray[np.intp]
) -> dict[np.datetime64, list[NDArray[np.intp]]]:
    """Group positional row indices by day, preserving distinct timestamps and row order."""
    inside = positions[:, 0] >= 0
    filter_rows = not inside.all()
    observations: dict[np.datetime64, list[NDArray[np.intp]]] = {}
    for key, indices in stations.groupby('date').indices.items():
        rows = np.asarray(indices, dtype=np.intp)
        if filter_rows:
            rows = rows[inside[codes[rows]]]
        if len(rows):
            stamp = cast('pd.Timestamp', key)
            observations.setdefault(np.datetime64(stamp.date()), []).append(rows)
    return observations


def _sample_grids(
    source: Source,
    ds: xr.Dataset,
    stations: pd.DataFrame,
    variable: str,
    scale: float,
    *,
    climate: ClimatologyAccumulator | None = None,
) -> pd.DataFrame:
    codes, positions, west = _station_positions(source, ds, stations)
    days = climate.days if climate is not None else ds.time.to_numpy().astype('datetime64[D]')
    observations = _observation_rows(stations, codes, positions)
    if observations.keys().isdisjoint(days):
        msg = 'No station-days overlapped the reanalysis store'
        raise RuntimeError(msg)
    reader = DailyGridReader(ds[variable])
    chunks = []
    for i, day in enumerate(days):
        if climate is None and day not in observations:
            continue
        raw = reader.read(i)
        if climate is not None:
            climate.add(day, raw)
        for rows in observations.get(day, []):
            li, lo = positions[codes[rows]].T
            out = stations.iloc[rows]
            if source.name == 'cfs2':
                out['lon'] = ((out['lon'].astype(np.float64) - west) % 360 + west).astype(
                    np.float32
                )
            values = raw[li, lo].astype(np.float32, copy=False)
            out['reanalysis'] = (values * scale).astype(np.float32)
            out['_lat_index'] = li
            out['_lon_index'] = lo
            out = out[np.isfinite(out['reanalysis'])]
            chunks.append(out)
        del raw  # Release the view before the reader switches blocks.
    if not chunks or not any(len(chunk) for chunk in chunks):
        msg = 'No station-days overlapped the reanalysis store'
        raise RuntimeError(msg)
    result = pd.concat(chunks, ignore_index=True)
    _LOG.info('Sampled reanalysis for %d station-days', len(result))
    return result


# ── Temperature training ────────────────────────────────────────────────────


def build_temp_artifacts(
    source: Source,
    root: zarr.Group,
    observations: pd.DataFrame,
    artifacts: FileStore,
    *,
    cv_folds: int = CV_FOLDS,
    cpu: _TrainingCPU | None = None,
) -> None:
    """Train the temperature corrector for ``source`` and write its artifacts."""
    cpu = cpu or _training_cpu(None, None, cv_folds)
    stations = prepare_stations(observations, ['temperature'])
    sampled, climate = _training_inputs(source, root, stations, source.temp_var, 1.0)
    dataset = _temp_features(sampled, climate)
    del stations, sampled
    matrix = dataset[FEATURE_COLS].to_numpy(dtype=np.float32)
    model = _train_bias_regressor(matrix, dataset['bias'].to_numpy(np.float32), cpu.threads)
    lats, lons = climate.lats, climate.lons
    seasonal = idw_seasonal(dataset, 'era5_seasonal_bias', lats, lons)

    out = artifacts.child(source.name, 'temp')
    out.fs.makedirs(out.root, exist_ok=True)
    climate.metadata['training_id'] = uuid.uuid4().hex
    climate.save(out)
    # The training host's thread budget must not follow the model to inference.
    model.set_params(n_jobs=-1)
    with out.open('model.joblib', 'wb') as stream:
        joblib.dump(model, stream)
    with out.open('seasonal_bias_grid.npz', 'wb') as stream:
        np.savez_compressed(
            stream, allow_pickle=False, **{f'month_{m}': seasonal[m] for m in range(1, 13)}
        )
    with out.open('lats.npy', 'wb') as stream:
        np.save(stream, lats)
    with out.open('lons.npy', 'wb') as stream:
        np.save(stream, lons)
    write_manifest(out, TEMP_FILES)
    _LOG.info('Wrote temperature artifacts for %s to %s', source.name, out.root)
    _report(
        source,
        artifacts,
        'temp',
        cross_validate_temp(
            dataset, cv_folds, matrix=matrix, threads=cpu.cv_threads, jobs=cpu.jobs
        ),
        observed='temperature',
    )


def _temp_features(sampled: pd.DataFrame, climate: Climatology) -> pd.DataFrame:
    dataset = sampled.copy()
    dataset['bias'] = (dataset['reanalysis'] - dataset['temperature']).astype(np.float32)
    dataset['month'] = dataset['date'].dt.month.astype(np.int8)
    doy = dataset['date'].dt.dayofyear.to_numpy()
    dataset['doy_sin'] = np.sin(2 * np.pi * doy / 365).astype(np.float32)
    dataset['doy_cos'] = np.cos(2 * np.pi * doy / 365).astype(np.float32)
    dataset['era5_value'] = dataset['reanalysis']
    clim = climate.sample(
        dataset['month'].to_numpy(),
        dataset['_lat_index'].to_numpy(),
        dataset['_lon_index'].to_numpy(),
    )
    dataset['era5_anomaly'] = (dataset['reanalysis'].to_numpy() - clim).astype(np.float32)
    seasonal_bias = dataset.groupby(['station_id', 'month'])['bias'].transform('mean')
    dataset['era5_seasonal_bias'] = seasonal_bias.astype(np.float32)
    return dataset


def _train_bias_regressor(
    matrix: NDArray[np.float32], bias: NDArray[np.float32], threads: int | None
) -> Any:
    model = xgb.XGBRegressor(**_XGB_PARAMS, n_jobs=threads)
    model.fit(matrix, bias, verbose=False)
    _LOG.info('Trained temperature regressor on %d rows', len(matrix))
    return model


def idw_seasonal(
    dataset: pd.DataFrame,
    column: str,
    lats: NDArray,
    lons: NDArray,
) -> dict[int, NDArray[np.float32]]:
    """Inverse-distance interpolate a per-station-month value onto the source grid."""
    return _idw_seasonal(dataset, [column], lats, lons)[column]


def _idw_seasonal(
    dataset: pd.DataFrame, columns: list[str], lats: NDArray, lons: NDArray
) -> dict[str, dict[int, NDArray[np.float32]]]:
    shape = (len(lats), len(lons))
    grid = np.empty((*shape, 2), dtype=np.result_type(lats, lons))
    grid[:, :, 0] = lats[:, None]
    grid[:, :, 1] = lons[None, :]
    fields: dict[int, NDArray[np.float32]] = {}
    for src, monthly in _idw_groups(dataset, columns):
        fields.update(_idw(src, monthly, grid.reshape(-1, 2)))
    return {
        column: {
            month: fields[month][i].reshape(shape)
            if month in fields
            else np.zeros(shape, np.float32)
            for month in range(1, 13)
        }
        for i, column in enumerate(columns)
    }


def idw_points(dataset: pd.DataFrame, column: str, points: pd.DataFrame) -> NDArray[np.float32]:
    """Interpolate from training stations only, as in :func:`idw_seasonal`."""
    return _idw_points(dataset, [column], points)[column]


def _idw_points(
    dataset: pd.DataFrame, columns: list[str], points: pd.DataFrame
) -> dict[str, NDArray[np.float32]]:
    keys = points[['lat', 'lon', 'month']].drop_duplicates()
    values = np.zeros((len(keys), len(columns)), np.float32)
    months = keys['month'].to_numpy()
    for src, monthly in _idw_groups(dataset, columns):
        rows = np.flatnonzero(np.isin(months, list(monthly)))
        if not len(rows):
            continue
        coords = keys[['lat', 'lon']].iloc[rows].to_numpy(np.float64)
        target, inverse = np.unique(coords, axis=0, return_inverse=True)
        for month, field in _idw(src, monthly, target).items():
            selected = months[rows] == month
            values[rows[selected]] = field[:, inverse.ravel()[selected]].T
    keys[columns] = values
    merged = points[['lat', 'lon', 'month']].merge(keys, on=['lat', 'lon', 'month'], how='left')
    return {column: merged[column].to_numpy(np.float32) for column in columns}


type _MonthlyValues = dict[int, NDArray[np.float32]]


def _idw_groups(
    dataset: pd.DataFrame, columns: list[str]
) -> Iterator[tuple[NDArray, _MonthlyValues]]:
    """Only reuse weights when station coordinates and their reduction order match."""
    station_month = (
        dataset.groupby(['station_id', 'month'])
        .agg({'lat': 'first', 'lon': 'first', **dict.fromkeys(columns, 'mean')})
        .reset_index()
    )
    groups: dict[bytes, tuple[NDArray, _MonthlyValues]] = {}
    for month, data in station_month.groupby('month'):
        if len(data) < _IDW_MIN_STATIONS:
            continue
        src = data[['lat', 'lon']].to_numpy()
        _, monthly = groups.setdefault(src.tobytes(), (src, {}))
        monthly[cast('int', month)] = data[columns].to_numpy(np.float32).T
    yield from groups.values()


def _idw(src: NDArray, monthly: _MonthlyValues, target: NDArray) -> _MonthlyValues:
    batch = max(1, _IDW_WORK_BYTES // (_IDW_BYTES_PER_PAIR * len(src)))
    fields = {
        month: np.empty((len(values), len(target)), np.float32) for month, values in monthly.items()
    }
    for start in range(0, len(target), batch):
        block = slice(start, start + batch)
        dist = np.maximum(features.point_distances_km(target[block], src), 0.1)
        weight = 1.0 / dist**2
        del dist
        weight /= weight.sum(axis=1, keepdims=True)
        for month, values in monthly.items():
            for i, vals in enumerate(values):
                fields[month][i, block] = (weight * vals).sum(axis=1)
        del weight
    return fields


# ── Precipitation training ──────────────────────────────────────────────────

_SEASONAL_INDICES = [WET_FEAT.index(column) for column in _PRECIP_SEASONAL]
type _PrecipModel = tuple[Any, Any, float]


def build_precip_artifacts(
    source: Source,
    root: zarr.Group,
    observations: pd.DataFrame,
    artifacts: FileStore,
    *,
    coastline: Coastline,
    cv_folds: int = CV_FOLDS,
    cpu: _TrainingCPU | None = None,
) -> None:
    """Train the two-stage precipitation corrector for ``source`` and write its artifacts."""
    cpu = cpu or _training_cpu(None, None, cv_folds)
    stations = prepare_stations(observations, ['precipitation'])
    sampled, climate = _training_inputs(
        source, root, stations, source.precip_var, source.precip_to_mm, wet_threshold=WET_THRESHOLD
    )
    dataset = _precip_features(sampled, climate, coastline)

    del stations, sampled
    matrix = dataset[WET_FEAT].to_numpy(dtype=np.float32, copy=True)
    (clf, reg, threshold), (fallback_clf, fallback_reg, fallback_threshold) = _train_precip_models(
        dataset, matrix, threads=cpu.threads
    )

    lats, lons = climate.lats, climate.lons
    fields = _idw_seasonal(dataset, _PRECIP_SEASONAL, lats, lons)
    log_ratio = fields['era5_seasonal_log_ratio']
    wet_bias = fields['precip_wet_bias']
    log_dist_coast = coastline.log_distances(lats[:, None], lons[None, :])
    train_coords = dataset[['lat', 'lon']].drop_duplicates().to_numpy().astype(np.float32)

    out = artifacts.child(source.name, 'precip')
    out.fs.makedirs(out.root, exist_ok=True)
    climate.metadata['training_id'] = uuid.uuid4().hex
    climate.metadata['coastline_sha256'] = coastline.sha256
    climate.save(out)
    models = (clf, reg, fallback_clf, fallback_reg)
    for model in models:
        model.set_params(n_jobs=-1)
    with out.write_atomic('model.joblib') as stream:
        joblib.dump(models, stream)
    with out.open('train_coords.npy', 'wb') as stream:
        np.save(stream, train_coords)
    with out.open('log_dist_coast.npy', 'wb') as stream:
        np.save(stream, log_dist_coast)
    with out.open('lats.npy', 'wb') as stream:
        np.save(stream, lats)
    with out.open('lons.npy', 'wb') as stream:
        np.save(stream, lons)
    seasonal: dict[str, Any] = {'threshold': threshold, 'fallback_threshold': fallback_threshold}
    for month in range(1, 13):
        seasonal[f'log_ratio_m{month}'] = log_ratio[month]
        seasonal[f'wet_bias_m{month}'] = wet_bias[month]
    with out.open('seasonal.npz', 'wb') as stream:
        np.savez_compressed(stream, **seasonal)
    write_manifest(out, PRECIP_FILES)
    _LOG.info('Wrote precip artifacts for %s to %s', source.name, out.root)
    _report(
        source,
        artifacts,
        'precip',
        cross_validate_precip(
            dataset, cv_folds, matrix=matrix, threads=cpu.cv_threads, jobs=cpu.jobs
        ),
        observed='obs_precip',
    )


def _precip_features(
    sampled: pd.DataFrame, climate: Climatology, coastline: Coastline
) -> pd.DataFrame:
    dataset = sampled.copy()
    dataset['era5_precip'] = np.maximum(dataset['reanalysis'].to_numpy(), 0.0).astype(np.float32)
    dataset['obs_precip'] = np.maximum(dataset['precipitation'].to_numpy(), 0.0).astype(np.float32)
    dataset['era5_precip_log'] = np.log1p(dataset['era5_precip']).astype(np.float32)
    dataset['obs_precip_log'] = np.log1p(dataset['obs_precip']).astype(np.float32)
    dataset['obs_wet'] = (dataset['obs_precip'] >= WET_THRESHOLD).astype(np.int8)
    dataset['era5_wet'] = (dataset['era5_precip'] >= WET_THRESHOLD).astype(np.int8)
    dataset['month'] = dataset['date'].dt.month.astype(np.int8)
    doy = dataset['date'].dt.dayofyear.to_numpy()
    dataset['doy_sin'] = np.sin(2 * np.pi * doy / 365).astype(np.float32)
    dataset['doy_cos'] = np.cos(2 * np.pi * doy / 365).astype(np.float32)
    grp = ['station_id', 'month']
    month = dataset['month'].to_numpy()
    lat_index = dataset['_lat_index'].to_numpy()
    lon_index = dataset['_lon_index'].to_numpy()
    clim = climate.sample(month, lat_index, lon_index)
    dataset['era5_precip_anom'] = (dataset['era5_precip'].to_numpy() - clim).astype(np.float32)
    wet_fraction = climate.require_wet_fraction()
    dataset['era5_wet_fraction'] = wet_fraction[month - 1, lat_index, lon_index]
    wet_wet = (dataset['era5_wet'] == 1) & (dataset['obs_wet'] == 1)
    dataset['_log_ratio'] = np.where(
        wet_wet,
        dataset['obs_precip_log'] - dataset['era5_precip_log'],
        np.nan,
    )
    log_ratio = dataset.groupby(grp)['_log_ratio'].transform('mean')
    dataset['era5_seasonal_log_ratio'] = log_ratio.fillna(0).astype(np.float32)
    dataset['_wet_diff'] = (dataset['era5_wet'] - dataset['obs_wet']).astype(np.float32)
    wet_bias = dataset.groupby(grp)['_wet_diff'].transform('mean')
    dataset['precip_wet_bias'] = wet_bias.fillna(0).astype(np.float32)
    sites, site_indices = np.unique(dataset[['lat', 'lon']].to_numpy(), axis=0, return_inverse=True)
    dataset['log_dist_coast'] = coastline.log_distances(sites[:, 0], sites[:, 1])[site_indices]
    return dataset.drop(columns=['_log_ratio', '_wet_diff'])


def _train_precip_models(
    dataset: pd.DataFrame,
    matrix: NDArray[np.float32],
    rows: NDArray | None = None,
    threads: int | None = None,
) -> tuple[_PrecipModel, _PrecipModel]:
    """Fit both variants using one writable matrix, restoring shared features for CV."""
    wet = dataset['obs_wet'].to_numpy()
    amount = dataset['obs_precip_log'].to_numpy()
    if rows is not None:
        matrix = matrix[rows]
        wet = wet[rows]
        amount = amount[rows]
    wet_rows = np.flatnonzero(wet == 1)
    wet_amount = amount[wet_rows]
    full = _train_two_stage(matrix, wet, wet_rows, wet_amount, threads)
    matrix[:, _SEASONAL_INDICES] = 0
    try:
        fallback = _train_two_stage(matrix, wet, wet_rows, wet_amount, threads)
    finally:
        if rows is None:
            for column, index in zip(_PRECIP_SEASONAL, _SEASONAL_INDICES, strict=True):
                matrix[:, index] = dataset[column].to_numpy()
    return full, fallback


def _train_two_stage(
    matrix: NDArray[np.float32],
    wet: NDArray,
    wet_rows: NDArray,
    wet_amount: NDArray,
    threads: int | None,
) -> _PrecipModel:
    clf = xgb.XGBClassifier(**_XGB_PARAMS, n_jobs=threads, eval_metric='logloss')
    clf.fit(matrix, wet, verbose=False)
    reg = xgb.XGBRegressor(**_XGB_PARAMS, n_jobs=threads)
    reg.fit(matrix[wet_rows], wet_amount, verbose=False)
    threshold = _tune_threshold(clf.predict_proba(matrix)[:, 1], float(wet.mean()))
    return clf, reg, threshold


def _tune_threshold(probs: NDArray, target: float) -> float:
    best_t, best_score = 0.5, np.inf
    for t in np.linspace(0.1, 0.9, 81):
        score = abs(float((probs >= t).mean()) - target)
        if score < best_score:
            best_score, best_t = score, float(t)
    return best_t


# ── Orchestration ───────────────────────────────────────────────────────────


def build_artifacts(
    source: Source,
    root: zarr.Group,
    observations: pd.DataFrame,
    artifacts: FileStore,
    *,
    only: str | None = None,
    coastline: Path | None = None,
    cv_folds: int = CV_FOLDS,
    threads: int | None = None,
    jobs: int | None = None,
    train: tuple[date, date] = agro.TRAIN,
    test: tuple[date, date] = agro.TEST,
) -> None:
    """Train selected daily models and publish their quality reports.

    Each trained corrector also updates ``<source>/quality_report.json`` and the
    combined ``quality_report.md`` at the artifact root. ``cv_folds=0`` skips the
    cross-validated scores, which retrain the models once per fold.
    """
    cpu = _training_cpu(threads, jobs, cv_folds if only in (None, 'temp', 'precip') else 0)
    _LOG.info(
        'CPU training: threads=%d, CV jobs=%d, threads per fold=%d',
        cpu.threads,
        cpu.jobs,
        cpu.cv_threads,
    )
    coast = None
    if only in (None, 'precip'):
        if coastline is None:
            msg = 'Precipitation training requires --coastline PATH'
            raise ValueError(msg)
        coast = Coastline.load(coastline)
    fields = [const.CORRECTION_FIELDS[only]] if only else list(const.CORRECTION_FIELDS.values())
    seasonal = [field for field in fields if field in agro.TARGETS]
    if seasonal and not train[0] <= train[1] < test[0] <= test[1]:
        msg = 'Training and test must be ordered and disjoint'
        raise ValueError(msg)
    for field in seasonal:
        path = source.for_field(field).path(root)
        if field not in root.get_group(source.for_field(field).group_path):
            msg = f'{path}: daily source field {field} is absent'
            raise ValueError(msg)
    if only in (None, 'temp'):
        build_temp_artifacts(
            source,
            root,
            observations,
            artifacts,
            cv_folds=cv_folds,
            cpu=cpu,
        )
    if coast is not None:
        build_precip_artifacts(
            source,
            root,
            observations,
            artifacts,
            coastline=coast,
            cv_folds=cv_folds,
            cpu=cpu,
        )

    for field, metadata in agro.train_fields(
        source,
        root,
        artifacts,
        observations,
        seasonal,
        train=train,
        test=test,
        threads=cpu.threads,
    ):
        scores = metadata.pop('validation')
        section = field.lower() if metadata['accepted'] else field.lower() + '_candidate'
        quality.update_report(
            artifacts,
            source.name,
            section,
            {
                **metadata,
                'raw': scores['raw'],
                'corrected': scores['ml'],
                'baseline': scores['monthly'],
                'station_days': scores['raw']['station_days'],
                'stations': scores['raw']['stations'],
                'monthly': {
                    month: {
                        'raw': values['raw'],
                        'corrected': values['ml'],
                        'baseline': values['monthly'],
                        'station_days': values['raw']['station_days'],
                    }
                    for month, values in scores['monthly_metrics'].items()
                },
            },
        )
        _LOG.info(
            '%s %s: %s', source.name, field, 'accepted' if metadata['accepted'] else 'candidate'
        )


# ── Quality report ──────────────────────────────────────────────────────────


def _cv_splits(dataset: pd.DataFrame, folds: int) -> Iterator[tuple[NDArray, NDArray]] | None:
    """Station-grouped folds: a station is never in its own training data."""
    folds = min(folds, int(dataset['station_id'].nunique()))
    if folds < 2:
        return None
    return GroupKFold(n_splits=folds).split(dataset, groups=dataset['station_id'])


def _run_folds(
    splits: Iterator[tuple[NDArray, NDArray]],
    run: Callable[[NDArray, NDArray], None],
    jobs: int,
) -> int:
    # Each fold writes disjoint held-out rows. Limit queued index arrays as well as workers.
    scheduled = joblib.Parallel(n_jobs=jobs, require='sharedmem', pre_dispatch=jobs, batch_size=1)
    return len(scheduled(joblib.delayed(run)(train, test) for train, test in splits))


def cross_validate_temp(
    dataset: pd.DataFrame,
    folds: int,
    *,
    matrix: NDArray[np.float32] | None = None,
    threads: int | None = None,
    jobs: int = 1,
) -> tuple[pd.DataFrame, int] | None:
    """Corrected temperature of each held-out station, as inference would produce it."""
    splits = _cv_splits(dataset, folds)
    if splits is None:
        return None
    if matrix is None:
        matrix = dataset[FEATURE_COLS].to_numpy(dtype=np.float32)
    target = dataset['bias'].to_numpy(np.float32)
    raw = dataset['reanalysis'].to_numpy()
    locations = dataset[['lat', 'lon', 'month', 'station_id', 'era5_seasonal_bias']]
    corrected = np.full(len(dataset), np.nan, np.float32)

    def run(train_idx: NDArray, test_idx: NDArray) -> None:
        seasonal = idw_points(
            locations.iloc[train_idx], 'era5_seasonal_bias', locations.iloc[test_idx]
        )
        model = _train_bias_regressor(matrix[train_idx], target[train_idx], threads)
        test = matrix[test_idx]
        test[:, FEATURE_COLS.index('era5_seasonal_bias')] = seasonal
        bias = model.predict(test).astype(np.float32)
        bias[np.abs(seasonal) < CORRECTION_THRESHOLD] = 0.0
        corrected[test_idx] = raw[test_idx] - bias
        del test

    count = _run_folds(splits, run, jobs)
    frame = dataset[['station_id', 'date', 'temperature']].assign(
        raw=dataset['reanalysis'].to_numpy(), corrected=corrected
    )
    return frame, count


def cross_validate_precip(
    dataset: pd.DataFrame,
    folds: int,
    *,
    matrix: NDArray[np.float32] | None = None,
    threads: int | None = None,
    jobs: int = 1,
) -> tuple[pd.DataFrame, int] | None:
    """Corrected precipitation of each held-out station, as inference would produce it.

    Inference recalibrates the wet threshold per day from the whole grid; held-out
    stations use the thresholds tuned on the fold's training stations instead.
    """
    splits = _cv_splits(dataset, folds)
    if splits is None:
        return None
    if matrix is None:
        matrix = dataset[WET_FEAT].to_numpy(dtype=np.float32)
    locations = dataset[['station_id', 'lat', 'lon', 'month', *_PRECIP_SEASONAL]]
    raw = dataset['era5_precip'].to_numpy()
    corrected = np.full(len(dataset), np.nan, np.float32)

    def run(train_idx: NDArray, test_idx: NDArray) -> None:
        train = locations.iloc[train_idx]
        test = locations.iloc[test_idx]
        seasonal = _idw_points(train, _PRECIP_SEASONAL, test)
        train_coords = train[['lat', 'lon']].drop_duplicates().to_numpy(np.float64)
        stations, inverse = np.unique(
            test[['lat', 'lon']].to_numpy(np.float64), axis=0, return_inverse=True
        )
        del train, test
        near_station = features.point_distances_km(stations, train_coords).min(axis=1)
        near = (near_station < HYBRID_RADIUS_KM)[inverse.ravel()]
        full, fallback = _train_precip_models(dataset, matrix, train_idx, threads)
        result = np.zeros(len(test_idx), np.float32)
        if near.any():
            local = matrix[test_idx[near]]
            for column, index in zip(_PRECIP_SEASONAL, _SEASONAL_INDICES, strict=True):
                local[:, index] = seasonal[column][near]
            result[near] = _predict_matrix(local, *full)
            del local
        if (~near).any():
            far = matrix[test_idx[~near]]
            far[:, _SEASONAL_INDICES] = 0
            result[~near] = _predict_matrix(far, *fallback)
            del far
        suppress = np.abs(seasonal['precip_wet_bias']) < WET_BIAS_THRESHOLD
        result[suppress] = raw[test_idx[suppress]]
        corrected[test_idx] = np.maximum(result, 0.0)

    count = _run_folds(splits, run, jobs)
    frame = dataset[['station_id', 'date', 'obs_precip']].assign(
        raw=dataset['era5_precip'].to_numpy(), corrected=corrected
    )
    return frame, count


def _report(
    source: Source,
    artifacts: FileStore,
    variable: str,
    validated: tuple[pd.DataFrame, int] | None,
    *,
    observed: str,
) -> None:
    """Write station cross-validation scores for the reanalysis."""
    if validated is None:
        section: dict[str, Any] = {
            'skipped': 'cross-validation disabled or fewer than two stations',
        }
    else:
        frame, folds = validated
        section = quality.skill(frame, observed=observed, precipitation=variable == 'precip')
        section['folds'] = folds
        _LOG.info(
            '%s %s held-out RMSE: %.3f raw -> %.3f corrected',
            source.name,
            variable,
            section['raw']['rmse'],
            section['corrected']['rmse'],
        )
    quality.update_report(artifacts, source.name, variable, section)
