"""Seasonal residual models for daily weather variables."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xarray as xr
from sklearn.ensemble import HistGradientBoostingRegressor

from .climatology import read_manifest, write_manifest
from weatheasy.storage import StorageError, open_dataset, select_point


if TYPE_CHECKING:
    from zarr import Group

    from .sources import Source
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
    source: Source,
    root: Group,
    artifacts: FileStore,
    station_rows: pd.DataFrame,
    field: str,
    *,
    train: tuple[date, date] = TRAIN,
    test: tuple[date, date] = TEST,
) -> dict:
    target, unit = TARGETS[field]
    required = ['station_id', 'date', 'lat', 'lon', target]
    obs = station_rows[required].rename(columns={target: 'observed'}).dropna().copy()
    obs['date'] = pd.to_datetime(obs['date'], utc=True).dt.tz_localize(None).dt.normalize()
    obs = obs.loc[obs['date'].between(pd.Timestamp(train[0]), pd.Timestamp(test[1]))]
    obs = obs.loc[np.isfinite(obs['observed'])]
    if obs.duplicated(['station_id', 'date']).any():
        msg = f'{target}: duplicate station/date observations'
        raise ValueError(msg)
    with open_dataset(root.store, source.path(root)) as raw:
        ds = source.subset(raw)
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
        'source': source.name,
        'bbox': source.bbox,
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
    directory = artifacts.child(source.name, field.lower())
    if not artifact['accepted']:
        directory = directory.child('candidate')
    with directory.write_atomic('model.joblib') as stream:
        joblib.dump(artifact, stream)
    write_manifest(directory, ('model.joblib',))
    return {key: value for key, value in artifact.items() if key != 'model'}


@dataclass
class SeasonalCorrector:
    model: Any
    field: str
    artifact_id: str
    source: Source

    @classmethod
    def load(cls, source: Source, artifacts: FileStore, field: str) -> SeasonalCorrector:
        directory = artifacts.child(source.name, field.lower())
        hashes = read_manifest(directory, ('model.joblib',))
        with directory.open('model.joblib') as stream:
            payload = stream.read()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != hashes['model.joblib']:
            msg = f'{directory.root}: modified correction model; retrain'
            raise ValueError(msg)
        artifact = joblib.load(io.BytesIO(payload))
        if not artifact['accepted'] or (
            artifact['source'],
            artifact['field'],
            tuple(artifact['features']),
            artifact['units'],
        ) != (source.name, field, FEATURES, TARGETS[field][1]):
            msg = f'Incompatible {source.name} model for {field}'
            raise ValueError(msg)
        return cls(
            artifact['model'],
            field,
            digest,
            source.with_bbox(artifact['bbox']),
        )

    def correct_grid(
        self, day: date, raw: np.ndarray, lats: np.ndarray, lons: np.ndarray
    ) -> dict[str, np.ndarray]:
        days = np.full(raw.size, np.datetime64(day))
        corrected = model_predict(self.model, self.field, raw.ravel(), days)
        return {'corrected': corrected.reshape(len(lats), len(lons))}
