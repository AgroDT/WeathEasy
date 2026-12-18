"""Seasonal residual models for daily weather variables."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xarray as xr
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .climatology import ModelArtifacts, write_manifest
from weatheasy.storage import StorageError, open_dataset, point_indices


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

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


def _season(days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordinal = (days.astype('datetime64[D]') - days.astype('datetime64[Y]')).astype(int)
    phase = 2 * np.pi * ordinal / 365.25
    return np.sin(phase), np.cos(phase)


def features(raw: np.ndarray, days: np.ndarray) -> np.ndarray:
    return np.column_stack((raw, *_season(days)))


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


class _TrainingRows:
    """Shared station coordinates and calendar, with one cached field ordering."""

    def __init__(self, rows: pd.DataFrame, fields: Sequence[str], begin: date, end: date) -> None:
        required = ['station_id', 'date', 'lat', 'lon']
        targets = [TARGETS[field][0] for field in fields]
        obs = rows[[*required, *targets]].dropna(subset=required).dropna(subset=targets, how='all')
        dates = pd.to_datetime(obs['date'], utc=True).dt.tz_localize(None).dt.normalize()
        keep = dates.between(pd.Timestamp(begin), pd.Timestamp(end))
        obs = obs.loc[keep].reset_index(drop=True)
        obs['date'] = dates.loc[keep].array
        self.duplicates = obs.duplicated(['station_id', 'date'], keep=False).to_numpy()
        sites = obs.groupby(['lat', 'lon'], sort=False)
        self.sites = sites.size().index.to_frame(index=False).to_numpy(dtype=float)
        self.site = np.asarray(sites.ngroup(), dtype=np.intp)
        self.obs = obs.drop(columns=['lat', 'lon'])
        day, calendar = pd.factorize(obs['date'], sort=True)
        self.day = day
        self.calendar = pd.DatetimeIndex(calendar)
        self.season = _season(self.calendar.to_numpy())
        self.month = self.calendar.month.to_numpy()
        self._mask: np.ndarray | None = None
        self._order = np.empty(0, dtype=np.intp)
        self._blocks: list[slice] = []

    def valid_rows(self, target: str) -> np.ndarray:
        valid = pd.Series(np.isfinite(self.obs[target])).to_numpy(
            dtype=bool, na_value=False, copy=True
        )
        if (
            self.duplicates.any()
            and self.obs.loc[self.duplicates & valid].duplicated(['station_id', 'date']).any()
        ):
            msg = f'{target}: duplicate station/date observations'
            raise ValueError(msg)
        return valid

    def blocks(self, valid: np.ndarray) -> tuple[np.ndarray, list[slice]]:
        # Sorting equal dates is unstable: a different validity mask needs its own sort.
        if self._mask is None or not np.array_equal(valid, self._mask):
            self._order = self.obs.loc[valid, 'date'].sort_values().index.to_numpy()
            months = self.calendar.to_numpy().astype('datetime64[M]')
            starts = np.flatnonzero(months[1:] != months[:-1]) + 1
            cuts = np.searchsorted(self.day[self._order], starts)
            bounds = np.r_[0, cuts, len(self._order)]
            self._blocks = [slice(a, b) for a, b in pairwise(bounds) if a < b]
            self._mask = valid
        return self._order, self._blocks

    def matrix(self, frame: pd.DataFrame) -> np.ndarray:
        day = frame['_day'].to_numpy()
        return np.column_stack((frame['raw'].to_numpy(), *(part[day] for part in self.season)))


class _TrainingGrid:
    """Index the stations and dates separately for each source grid, including CFSv2 RH."""

    def __init__(self, ds: xr.Dataset, rows: _TrainingRows) -> None:
        self.ds = ds
        lats, lons = ds.latitude.to_numpy(), ds.longitude.to_numpy()
        self.cells = np.full((len(rows.sites), 2), -1, dtype=np.intp)
        for i, (lat, lon) in enumerate(rows.sites):
            try:
                self.cells[i] = point_indices(lats, lons, latitude=lat, longitude=lon)
            except StorageError:
                continue
        stamps = pd.Index(ds.time.to_numpy().astype('datetime64[D]'))
        self.time = stamps.get_indexer(rows.calendar)

    def sample(self, rows: _TrainingRows, field: str, valid: np.ndarray) -> pd.DataFrame:
        valid &= (self.time >= 0)[rows.day]
        valid &= (self.cells[:, 0] >= 0)[rows.site]
        order, blocks = rows.blocks(valid)
        if not blocks:
            msg = f'{field}: no station observations overlap the source grid and dates'
            raise ValueError(msg)
        variable = self.ds[field]
        raw = np.empty(len(order), dtype=variable.dtype)
        for part in blocks:
            block = order[part]
            lat, lon = self.cells[rows.site[block]].T
            raw[part] = variable.isel(
                time=xr.DataArray(self.time[rows.day[block]], dims='sample'),
                latitude=xr.DataArray(lat, dims='sample'),
                longitude=xr.DataArray(lon, dims='sample'),
            ).to_numpy()
        finite = np.isfinite(raw)
        index = order[finite]
        target = TARGETS[field][0]
        paired = (
            rows.obs[['station_id', 'date', target]]
            .iloc[index]
            .rename(columns={target: 'observed'})
        )
        paired['_day'] = rows.day[index]
        paired['month'] = rows.month[rows.day[index]]
        paired['raw'] = raw[finite]
        return paired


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
    return dict(
        train_fields(source, root, artifacts, station_rows, [field], train=train, test=test)
    )[field]


def train_fields(
    source: Source,
    root: Group,
    artifacts: FileStore,
    station_rows: pd.DataFrame,
    fields: Sequence[str],
    *,
    train: tuple[date, date] = TRAIN,
    test: tuple[date, date] = TEST,
    threads: int | None = None,
) -> Iterator[tuple[str, dict]]:
    """Share observation and grid preparation while fitting one field at a time."""
    if not fields:
        return
    rows = _TrainingRows(station_rows, fields, train[0], test[1])
    grids: dict[str, _TrainingGrid] = {}
    with ExitStack() as stack:
        for field in fields:
            current = source.for_field(field)
            valid = rows.valid_rows(TARGETS[field][0])
            path = current.path(root)
            if path not in grids:
                raw = stack.enter_context(open_dataset(root.store, path))
                grids[path] = _TrainingGrid(current.subset(raw), rows)
            paired = grids[path].sample(rows, field, valid)
            with threadpool_limits(limits=threads, user_api='openmp'):
                metadata = _fit_field(
                    current, artifacts, rows, paired, field, train=train, test=test
                )
            del paired
            yield field, metadata


def _fit_field(
    source: Source,
    artifacts: FileStore,
    rows: _TrainingRows,
    paired: pd.DataFrame,
    field: str,
    *,
    train: tuple[date, date],
    test: tuple[date, date],
) -> dict:
    unit = TARGETS[field][1]
    fit = paired.loc[paired['date'].between(pd.Timestamp(train[0]), pd.Timestamp(train[1]))].copy()
    check = paired.loc[paired['date'].between(pd.Timestamp(test[0]), pd.Timestamp(test[1]))].copy()
    if fit.empty or check.empty:
        msg = f'{field}: missing training or test pairs in requested periods'
        raise ValueError(msg)
    fit['residual'] = fit['observed'] - fit['raw']
    weight = 1 / fit.groupby('station_id')['station_id'].transform('size')
    model = HistGradientBoostingRegressor(**MODEL_PARAMS)
    model.fit(
        rows.matrix(fit),
        fit['residual'],
        sample_weight=weight / weight.mean(),
    )
    station_month = fit.groupby(['month', 'station_id'])['residual'].mean()
    offsets = station_month.groupby('month').mean()
    global_offset = fit.groupby('station_id')['residual'].mean().mean()
    check['monthly'] = bound(
        field, (check['raw'] + check['month'].map(offsets).fillna(global_offset)).to_numpy()
    )
    check['ml'] = bound(field, check['raw'].to_numpy() + model.predict(rows.matrix(check))).astype(
        np.float32
    )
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
        bundle = ModelArtifacts(directory, ('model.joblib',))
        with bundle.open('model.joblib') as stream:
            artifact = joblib.load(stream)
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
            bundle.hashes['model.joblib'],
            source.with_bbox(artifact['bbox']),
        )

    def correct_grid(
        self, day: date, raw: np.ndarray, lats: np.ndarray, lons: np.ndarray
    ) -> dict[str, np.ndarray]:
        days = np.full(raw.size, np.datetime64(day))
        corrected = model_predict(self.model, self.field, raw.ravel(), days)
        return {'corrected': corrected.reshape(len(lats), len(lons))}
