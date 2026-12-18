"""Offline correction on coordinate-aware Zarr groups."""

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from threading import Barrier
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from fsspec.implementations.memory import MemoryFileSystem
from zarr.abc.store import Store
from zarr.storage import MemoryStore

from weatheasy.correction import Source, apply, features, quality, training
from weatheasy.correction.climatology import Climatology, build_climatology
from weatheasy.correction.coastline import Coastline
from weatheasy.correction.precip import WET_FEAT, PrecipCorrector
from weatheasy.correction.sources import CFS2, CFS2_FORECAST, ERA5
from weatheasy.correction.temperature import FEATURE_COLS, TemperatureCorrector
from weatheasy.file_storage import FileStore, get_file_store
from weatheasy.query import Coords, get_cfs2_data, get_era5_data
from weatheasy.storage import get_store, open_dataset, prepare_dataset, write_batch
from weatheasy.util import get_storage


def _write_coastline(path: Path, coordinates: list[list[float]]) -> Path:
    path.write_text(
        json.dumps(
            {
                'type': 'FeatureCollection',
                'features': [
                    {
                        'type': 'Feature',
                        'properties': {},
                        'geometry': {'type': 'LineString', 'coordinates': coordinates},
                    }
                ],
            }
        )
    )
    return path


@pytest.fixture
def coastline_path(tmp_path: Path) -> Path:
    return _write_coastline(tmp_path / 'coastline.geojson', [[37, 54], [37, 57]])


@pytest.fixture(name='stubbed_models')
def init_stubbed_models(monkeypatch: pytest.MonkeyPatch):
    class FakeTemperature:
        artifact_id = 'test-artifact'
        terrain = None
        climatology: Climatology

        def __init__(self, source: Source, _artifacts_dir, _dem_store) -> None:  # noqa: ANN001
            self.source = source

        def load_artifacts(self):
            return self

        def correct_grid(self, _day, values, _lats, _lons):  # noqa: ANN001
            return {'corrected': values - 2}

    class FakePrecipitation(FakeTemperature):
        def correct_grid(self, _day, values, _lats, _lons):  # noqa: ANN001
            return {'corrected': values * self.source.precip_to_mm / 2}

    def set_grid(source: Source, root: zarr.Group) -> None:
        lats, lons = source.grid(root)
        FakeTemperature.climatology = Climatology(
            np.empty(0, dtype=np.float32),
            None,
            lats,
            lons,
            {'first_day': '', 'last_day': '', 'day_count': 0, 'days_sha256': ''},
        )

    monkeypatch.setattr(apply, 'selected_models', lambda *_args, **_kwargs: ['temp', 'precip'])
    monkeypatch.setattr(apply.features, 'load_dem', lambda _store, **_kwargs: {})
    monkeypatch.setattr(apply, 'TemperatureCorrector', FakeTemperature)
    monkeypatch.setattr(apply, 'PrecipCorrector', FakePrecipitation)
    return set_grid


@pytest.fixture(name='temperature_correction')
def create_temperature_correction(tmp_path: Path):
    root, first = raw_store(tmp_path)
    lats, lons = ERA5.grid(root)
    corrector = TemperatureCorrector(
        ERA5,
        get_file_store(tmp_path),
        features.load_dem(dem_store(tmp_path / 'dem.zarr', lats, lons)),
    )
    corrector.model = Constant(1.5)
    corrector.grid_lats, corrector.grid_lons = lats, lons
    corrector.climatology = build_climatology(ERA5, root, ERA5.temp_var, 1.0)
    corrector.seasonal_bias = {m: np.ones((len(lats), len(lons)), np.float32) for m in range(1, 13)}
    return root, first, corrector


@pytest.fixture(name='cell_observations', params=[ERA5, CFS2], ids=['era5', 'cfs2'])
def create_cell_observations(request: pytest.FixtureRequest, tmp_path: Path):
    source = request.param
    root, station, target = heterogeneous_store(tmp_path, source)
    return source, root, station, target


@pytest.fixture(name='temperature_climatology')
def create_temperature_climatology(cell_observations: tuple):
    source, root, _, _ = cell_observations
    return build_climatology(source, root, 'TMP', 1.0)


@pytest.fixture(name='precipitation_climatology')
def create_precipitation_climatology(cell_observations: tuple):
    source, root, _, _ = cell_observations
    return build_climatology(source, root, 'PRATE', source.precip_to_mm, wet_threshold=1.0)


@pytest.fixture(name='cell_terrain')
def create_cell_terrain(cell_observations: tuple, tmp_path: Path):
    source, root, _, _ = cell_observations
    return dem_store(tmp_path / 'dem.zarr', *source.grid(root))


@pytest.fixture(name='recording_corrector', params=['temperature', 'precipitation'])
def create_recording_corrector(
    request: pytest.FixtureRequest,
    cell_observations: tuple,
    cell_terrain: Store,
    tmp_path: Path,
    coastline_path: Path,
):
    source, root, station, _ = cell_observations
    if request.param == 'temperature':
        corrector = TemperatureCorrector(
            source, get_file_store(tmp_path), features.load_dem(cell_terrain)
        )
        corrector.model = RecordTemperature()
        corrector.climatology = build_climatology(source, root, 'TMP', 1.0)
        corrector.seasonal_bias = {
            m: np.ones_like(corrector.climatology.mean[0]) for m in range(1, 13)
        }
    else:
        corrector = PrecipCorrector(
            source, get_file_store(tmp_path), features.load_dem(cell_terrain)
        )
        corrector.clf = corrector.fallback_clf = RecordWet()
        corrector.reg = corrector.fallback_reg = Constant(np.log1p(8))
        corrector.climatology = build_climatology(
            source, root, 'PRATE', source.precip_to_mm, wet_threshold=1.0
        )
        lats, lons = corrector.climatology.lats, corrector.climatology.lons
        corrector.log_dist_coast = Coastline.load(coastline_path).log_distances(
            lats[:, None], lons[None, :]
        )
        corrector.train_coords = station[['lat', 'lon']].to_numpy()
        corrector.seasonal = {
            'log_ratio': {m: np.zeros_like(corrector.climatology.mean[0]) for m in range(1, 13)},
            'wet_bias': {m: np.full_like(corrector.climatology.mean[0], 0.5) for m in range(1, 13)},
        }
    corrector.grid_lats, corrector.grid_lons = source.grid(root)
    return corrector


@pytest.fixture(name='extra_raw_day')
def create_extra_raw_day(cell_observations: tuple, temperature_climatology: Climatology):
    source, _, _, _ = cell_observations
    climate = temperature_climatology
    return prepare_dataset(
        xr.Dataset(
            {
                'TMP': (
                    ('time', 'latitude', 'longitude'),
                    np.full((1, *climate.mean.shape[1:]), 100.0, np.float32),
                    {'units': 'degC'},
                ),
                'PRATE': (
                    ('time', 'latitude', 'longitude'),
                    np.full((1, *climate.mean.shape[1:]), 100.0 / source.precip_to_mm, np.float32),
                    {'units': 'kg m-2 s-1'},
                ),
            },
            coords={
                'time': [np.datetime64('2020-01-04')],
                'latitude': climate.lats,
                'longitude': climate.lons,
            },
        ),
        crs='EPSG:4326',
    )


@pytest.fixture(name='station_weather')
def create_station_weather(tmp_path: Path):
    root, first = raw_store(tmp_path)
    station = pd.DataFrame(
        {
            'station_id': [1],
            'lat': [55.5],
            'lon': [37.5],
            'date': [pd.Timestamp(first)],
            'temperature': [8.0],
        }
    )
    return root, first, station


@pytest.fixture(name='station_dem')
def create_station_dem(station_weather: tuple):
    root, _, _ = station_weather
    lats, lons = ERA5.grid(root)
    return {
        'lats': lats,
        'lons': lons,
        'elevation': np.full((len(lats), len(lons)), 150, np.float32),
        'slope_we': np.zeros((len(lats), len(lons)), np.float32),
        'slope_sn': np.zeros((len(lats), len(lons)), np.float32),
    }


@pytest.fixture(name='artifact_directory', params=['local', 'memory'])
def create_artifact_directory(request: pytest.FixtureRequest, tmp_path: Path) -> FileStore:
    if request.param == 'local':
        return get_file_store(tmp_path / 'models')
    return FileStore(MemoryFileSystem(), f'/models/{tmp_path.name}')


class Constant:
    def __init__(self, value: Any) -> None:
        self.value = value

    def predict(self, x: np.ndarray):
        return np.full(len(x), self.value, np.float32)


class AlwaysWet:
    def predict_proba(self, x: np.ndarray):
        return np.tile([0.1, 0.9], (len(x), 1))


class RecordTemperature:
    def predict(self, x: np.ndarray):
        self.captured = x.copy()
        return np.full(len(x), 1.0, np.float32)


class RecordWet(AlwaysWet):
    def predict_proba(self, x: np.ndarray):
        self.captured = x.copy()
        return super().predict_proba(x)


def dem_store(path: Path, lats: np.ndarray, lons: np.ndarray) -> Store:
    shape = (len(lats), len(lons))
    store = get_store(path)
    xr.Dataset(
        {
            'elevation': (('latitude', 'longitude'), np.full(shape, 150, np.float32)),
            'slope_we': (('latitude', 'longitude'), np.zeros(shape, np.float32)),
            'slope_sn': (('latitude', 'longitude'), np.zeros(shape, np.float32)),
        },
        coords={'latitude': lats, 'longitude': lons},
    ).to_zarr(store, zarr_format=3, consolidated=False)
    return store


def raw_store(
    tmp_path: Path,
    source: Source = ERA5,
    days: int = 2,
    day_offsets: tuple[int, ...] | None = None,
    lon_start: float = 37,
):
    root = get_storage(str(tmp_path / 'data'))
    if source == ERA5:
        lats, lons = 55 + np.arange(11) * 0.1, lon_start + np.arange(11) * 0.1
    else:
        lats, lons = np.arange(40, 84), np.arange(18, 182)
    start = date(2020, 1, 1)
    offsets = tuple(range(days)) if day_offsets is None else day_offsets
    shape = (len(offsets), len(lats), len(lons))
    tmp = np.full(shape, 10, np.float32)
    # Raw daily samples are rates; keep their scale independent of Source.precip_to_mm.
    prate = np.full(shape, 10 / (86400 if source == ERA5 else 21600), np.float32)
    prate[0, 1, 1] = np.nan
    ds = xr.Dataset(
        {
            'TMP': (('time', 'latitude', 'longitude'), tmp, {'units': 'degC'}),
            'PRATE': (
                ('time', 'latitude', 'longitude'),
                prate,
                {'units': 'kg m-2 s-1'},
            ),
        },
        coords={
            'time': [np.datetime64(start) + np.timedelta64(n, 'D') for n in offsets],
            'latitude': lats,
            'longitude': lons,
        },
    )
    write_batch(root.store, source.path(root), prepare_dataset(ds, crs='EPSG:4326'))
    if source == CFS2:
        root.attrs['updated'] = (start + timedelta(days=max(offsets) + 4)).isoformat()
    return root, start


def heterogeneous_store(tmp_path: Path, source: Source):
    root = get_storage(str(tmp_path / 'data'))
    if source == ERA5:
        lats, lons = [55.0, 56.0], [37.0, 38.0]
        station_lat, station_lon = 55.0, 37.0
    else:
        lats, lons = [40.0, 41.0, 42.0], [-173.0, -172.0, -171.0]
        station_lat, station_lon = 41.0, -172.0
    tmp = np.full((3, len(lats), len(lons)), 20.0, np.float32)
    precip = np.full_like(tmp, 8.0)
    li, lo = (0, 0) if source == ERA5 else (1, 1)
    tmp[:, li, lo] = [7.0, 13.0, np.nan]
    precip[:, li, lo] = [0.0, 8.0, np.nan]
    ds = xr.Dataset(
        {
            'TMP': (('time', 'latitude', 'longitude'), tmp, {'units': 'degC'}),
            'PRATE': (
                ('time', 'latitude', 'longitude'),
                precip / (86400 if source == ERA5 else 21600),
                {'units': 'kg m-2 s-1'},
            ),
        },
        coords={
            'time': np.array(['2020-01-01', '2020-01-02', '2020-01-03'], dtype='datetime64[D]'),
            'latitude': lats,
            'longitude': lons,
        },
    )
    write_batch(root.store, source.path(root), prepare_dataset(ds, crs='EPSG:4326'))
    station = pd.DataFrame(
        {
            'station_id': [1],
            'lat': [station_lat],
            'lon': [station_lon],
            'date': [pd.Timestamp('2020-01-02')],
            'temperature': [12.0],
            'precipitation': [7.0],
            'elevation': [150.0],
            'slope_we': [0.0],
            'slope_sn': [0.0],
        }
    )
    return root, station, (li, lo)


def test_correction_append_and_rebuild_resets_progress(
    stubbed_models: Callable,
    tmp_path: Path,
):
    root, first = raw_store(tmp_path)
    stubbed_models(ERA5, root)
    args = (ERA5, root, get_file_store(tmp_path / 'artifacts'), get_store(tmp_path / 'dem.zarr'))
    assert apply.correct_store(*args, end=first) == {'temp': 1, 'precip': 1}
    assert apply.correct_store(*args) == {'temp': 1, 'precip': 1}
    assert apply.correct_store(*args) == {'temp': 0, 'precip': 0}
    with open_dataset(root.store, ERA5.corrected_path(root) + '/PRATE') as ds:
        assert ds.sizes['time'] == 2
        assert ds.PRATE_corr.attrs['units'] == 'mm/day'
    result = get_era5_data(
        store=root.store,
        begin=first,
        end=first,
        coords=Coords(55.5, 37.5),
        variables=['TMP', 'TMP_corr', 'PRATE_corr'],
    )
    np.testing.assert_allclose(result[:, 0], [10, 8, 5])
    # Losing one field rebuilds only that field.
    del root[ERA5.correction_path + '/TMP']['TMP_corr']
    assert apply.correct_store(*args) == {'temp': 2, 'precip': 0}
    with open_dataset(root.store, ERA5.corrected_path(root) + '/TMP') as ds:
        assert ds.sizes['time'] == 2
        np.testing.assert_allclose(ds.TMP_corr[:, 5, 5], [8, 8])


def test_cfs_correction_is_queryable_at_grid_corner(stubbed_models: Callable, tmp_path: Path):
    root, first = raw_store(tmp_path, CFS2)
    stubbed_models(CFS2, root)
    assert apply.correct_store(
        CFS2, root, get_file_store(tmp_path), get_store(tmp_path / 'dem.zarr')
    ) == {'temp': 2, 'precip': 2, 'forecast_temp': 0, 'forecast_precip': 0}
    result = get_cfs2_data(
        store=root.store,
        begin=first,
        end=first,
        coords=Coords(40, 18),
        variables=['TMP', 'TMP_corr', 'PRATE_corr'],
    )
    np.testing.assert_allclose(result[:, 0], [10, 8, 5])


def test_cfs_correction_resumes_across_missing_calendar_day(
    stubbed_models: Callable, tmp_path: Path
):
    root, first = raw_store(tmp_path, CFS2, day_offsets=(0, 2))
    stubbed_models(CFS2, root)
    args = (CFS2, root, get_file_store(tmp_path), get_store(tmp_path / 'dem.zarr'))
    assert apply.correct_store(*args, end=first) == {
        'temp': 1,
        'precip': 1,
        'forecast_temp': 0,
        'forecast_precip': 0,
    }
    assert apply.correct_store(*args) == {
        'temp': 1,
        'precip': 1,
        'forecast_temp': 0,
        'forecast_precip': 0,
    }
    assert apply.correct_store(*args) == {
        'temp': 0,
        'precip': 0,
        'forecast_temp': 0,
        'forecast_precip': 0,
    }
    with open_dataset(root.store, CFS2.corrected_path(root) + '/TMP') as ds:
        np.testing.assert_array_equal(
            ds.time.to_numpy().astype('datetime64[D]'),
            [np.datetime64(first), np.datetime64(first + timedelta(days=2))],
        )
    result = get_cfs2_data(
        store=root.store,
        begin=first,
        end=first + timedelta(days=2),
        coords=Coords(55, 37),
        variables=['TMP', 'TMP_corr', 'PRATE_corr'],
    )
    np.testing.assert_allclose(result[:, [0, 2]], [[10, 10], [8, 8], [5, 5]])
    assert np.isnan(result[:, 1]).all()


def test_correction_rejects_skipping_prepared_day(stubbed_models: Callable, tmp_path: Path):
    root, first = raw_store(tmp_path, days=3)
    stubbed_models(ERA5, root)
    args = (ERA5, root, get_file_store(tmp_path), get_store(tmp_path / 'dem.zarr'))
    assert apply.correct_store(*args, end=first) == {'temp': 1, 'precip': 1}
    with pytest.raises(ValueError, match='cannot skip prepared day 2020-01-02'):
        apply.correct_store(*args, begin=first + timedelta(days=2))


def test_missing_precipitation_stays_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root, first = raw_store(tmp_path)
    lats, lons = ERA5.grid(root)
    corrector = PrecipCorrector(
        ERA5,
        get_file_store(tmp_path),
        features.load_dem(dem_store(tmp_path / 'dem.zarr', lats, lons)),
    )
    corrector.clf = corrector.fallback_clf = AlwaysWet()
    corrector.reg = corrector.fallback_reg = Constant(np.log1p(8))
    corrector.train_coords = np.array([[55.5, 37.5]], np.float32)
    corrector.grid_lats, corrector.grid_lons = lats, lons
    corrector.log_dist_coast = np.zeros((len(lats), len(lons)), np.float32)
    corrector.climatology = build_climatology(
        ERA5, root, ERA5.precip_var, ERA5.precip_to_mm, wet_threshold=1.0
    )
    corrector.seasonal = {
        'log_ratio': {m: np.zeros((len(lats), len(lons)), np.float32) for m in range(1, 13)},
        'wet_bias': {m: np.full((len(lats), len(lons)), 0.5, np.float32) for m in range(1, 13)},
    }
    calibration_targets: list[float] = []

    def record_target(_features, target: float):  # noqa: ANN001
        calibration_targets.append(target)
        return 0.5

    monkeypatch.setattr(corrector, '_calibrate', record_target)
    result = corrector.correct(root, first)
    assert np.isnan(result['corrected'][1, 1])
    assert result['corrected'][0, 0] == pytest.approx(8)
    # Every known cell is wet; the missing cell must not dilute the wet fraction.
    assert calibration_targets == pytest.approx([0.65])
    assert result['original'][0, 0] == pytest.approx(10)


def test_temperature_corrector_applies_bias(temperature_correction: tuple):
    root, first, corrector = temperature_correction
    corrected = corrector.correct(root, first)
    np.testing.assert_allclose(corrected['original'] - corrected['corrected'], 1.5)


def test_temperature_corrector_suppresses_small_bias(temperature_correction: tuple):
    root, first, corrector = temperature_correction
    corrector.seasonal_bias[1][:] = 0.1
    corrected = corrector.correct(root, first)
    np.testing.assert_allclose(corrected['original'], corrected['corrected'])


def test_temperature_climatology_cell_mean(cell_observations: tuple):
    source, root, _, (li, lo) = cell_observations
    climate = build_climatology(source, root, 'TMP', 1.0)
    assert climate.mean[0, li, lo] == pytest.approx(10.0)


def test_precipitation_climatology_cell_mean(cell_observations: tuple):
    source, root, _, (li, lo) = cell_observations
    climate = build_climatology(source, root, 'PRATE', source.precip_to_mm, wet_threshold=1.0)
    assert climate.mean[0, li, lo] == pytest.approx(4.0)


def test_precipitation_climatology_wet_fraction(cell_observations: tuple):
    source, root, _, (li, lo) = cell_observations
    climate = build_climatology(source, root, 'PRATE', source.precip_to_mm, wet_threshold=1.0)
    assert climate.require_wet_fraction()[0, li, lo] == pytest.approx(0.5)


def test_temperature_climatology_preserves_missing_month(cell_observations: tuple):
    source, root, _, _ = cell_observations
    climate = build_climatology(source, root, 'TMP', 1.0)
    assert np.isnan(climate.mean[1]).all()


def test_training_temperature_anomaly(
    cell_observations: tuple, temperature_climatology: Climatology
):
    source, root, station, _ = cell_observations
    sampled = training.sample_reanalysis(source, root, station, 'TMP', 1.0)
    rows = training._temp_features(sampled, temperature_climatology)
    assert rows.era5_anomaly.iloc[0] == pytest.approx(3.0)


@pytest.mark.parametrize(
    ('column', 'expected'), [('era5_precip_anom', 4.0), ('era5_wet_fraction', 0.5)]
)
def test_training_precipitation_features(
    cell_observations: tuple,
    precipitation_climatology: Climatology,
    column: str,
    expected: float,
    coastline_path: Path,
):
    source, root, station, _ = cell_observations
    sampled = training.sample_reanalysis(source, root, station, 'PRATE', source.precip_to_mm)
    rows = training._precip_features(
        sampled, precipitation_climatology, Coastline.load(coastline_path)
    )
    assert rows[column].iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize('recording_corrector', ['temperature'], indirect=True)
def test_temperature_application_matches_training_features(
    cell_observations: tuple, recording_corrector: TemperatureCorrector
):
    source, root, station, _ = cell_observations
    corrector = recording_corrector
    rows = training._temp_features(
        training.sample_reanalysis(source, root, station, 'TMP', 1.0), corrector.climatology
    )
    corrector.correct(root, date(2020, 1, 2))
    captured = corrector.model.captured
    at_station = (captured[:, FEATURE_COLS.index('lat')] == station.lat.iloc[0]) & (
        captured[:, FEATURE_COLS.index('lon')] == station.lon.iloc[0]
    )
    np.testing.assert_allclose(
        captured[at_station, FEATURE_COLS.index('era5_anomaly')], [rows.era5_anomaly.iloc[0]]
    )


@pytest.mark.parametrize('column', ['era5_precip_anom', 'era5_wet_fraction', 'log_dist_coast'])
@pytest.mark.parametrize('recording_corrector', ['precipitation'], indirect=True)
def test_precipitation_application_matches_training_features(
    cell_observations: tuple,
    recording_corrector: PrecipCorrector,
    column: str,
    coastline_path: Path,
):
    source, root, station, _ = cell_observations
    corrector = recording_corrector
    rows = training._precip_features(
        training.sample_reanalysis(source, root, station, 'PRATE', source.precip_to_mm),
        corrector.climatology,
        Coastline.load(coastline_path),
    )
    corrector.correct(root, date(2020, 1, 2))
    captured = corrector.clf.captured
    at_station = (captured[:, WET_FEAT.index('lat')] == station.lat.iloc[0]) & (
        captured[:, WET_FEAT.index('lon')] == station.lon.iloc[0]
    )
    np.testing.assert_allclose(captured[at_station, WET_FEAT.index(column)], [rows[column].iloc[0]])


@pytest.mark.parametrize('cell_observations', [ERA5], indirect=True, ids=['era5'])
@pytest.mark.parametrize('recording_corrector', ['temperature'], indirect=True)
def test_new_raw_days_do_not_change_frozen_temperature_features(
    cell_observations: tuple,
    recording_corrector: TemperatureCorrector,
    extra_raw_day: xr.Dataset,
):
    source, root, _, _ = cell_observations
    write_batch(root.store, source.path(root), extra_raw_day)
    corrector = recording_corrector
    corrector.correct(root, date(2020, 1, 2))
    assert corrector.model.captured[0, FEATURE_COLS.index('era5_anomaly')] == pytest.approx(3.0)


@pytest.mark.parametrize('cell_observations', [ERA5], indirect=True, ids=['era5'])
def test_correction_without_month_climatology_preserves_raw_and_returns_nan(
    cell_observations: tuple,
    extra_raw_day: xr.Dataset,
    recording_corrector: TemperatureCorrector | PrecipCorrector,
):
    source, root, _, _ = cell_observations
    corrector = recording_corrector
    february = extra_raw_day.assign_coords(time=[np.datetime64('2020-02-01')])
    write_batch(root.store, source.path(root), february)
    result = corrector.correct(root, date(2020, 2, 1))
    assert np.isnan(result['corrected']).all()
    assert np.isfinite(result['original']).all()


def test_training_discards_missing_observation_and_reanalysis(tmp_path: Path):
    csv = tmp_path / 'stations.csv'
    pd.DataFrame(
        {
            'station_id': [1, 2, 3],
            'lat': [55, 55, 55.1],
            'lon': [37, 37, 37.1],
            'date': ['2020-01-01'] * 3,
            'precipitation': [np.nan, 0, 3],
        }
    ).to_csv(csv, index=False)
    observations = pd.read_csv(csv)
    observations[['elevation', 'slope_we', 'slope_sn']] = 0
    loaded = training.prepare_stations(observations, ['precipitation'])
    assert len(loaded) == 2
    root, _ = raw_store(tmp_path)
    sampled = training.sample_reanalysis(ERA5, root, loaded, 'PRATE', 86400)
    assert len(sampled) == 1  # missing raw cell is not used as a dry observation
    assert sampled['precipitation'].iloc[0] == 0
    assert np.isfinite(sampled['reanalysis']).all()


def test_training_reports_and_skips_stations_outside_cell_bounds(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level('INFO', logger='weatheasy.correction.training')
    root, first = raw_store(tmp_path, lon_start=179)
    stations = pd.DataFrame(
        {
            'station_id': [1, 1, 2, 2, 3, 3],
            'lat': [55.5, 55.5, 54.94, 54.94, 55.5, 55.5],
            'lon': [179.5, 179.5, 179.5, 179.5, -180.0, -180.0],
            'date': [pd.Timestamp(first), pd.Timestamp(first + timedelta(days=1))] * 3,
        }
    )
    sampled = training.sample_reanalysis(ERA5, root, stations, 'TMP', 1)
    assert set(sampled.station_id) == {1, 3}
    assert len(sampled) == 4
    assert 'station 2 (lat=54.94, lon=179.5) outside prepared grid bounds' in caplog.text
    assert caplog.text.count('station 2 (') == 1
    assert 'skipping 2 station-days' in caplog.text
    assert '1 outside; skipped 2 station-days' in caplog.text
    with pytest.raises(RuntimeError, match='No station-days inside'):
        training.sample_reanalysis(ERA5, root, stations[stations.station_id == 2], 'TMP', 1)


@pytest.mark.parametrize('with_climate', [False, True], ids=['sample', 'combined'])
def test_training_tracks_station_moves_with_duplicate_row_labels(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, *, with_climate: bool
):
    root, _, _ = heterogeneous_store(tmp_path, ERA5)
    # Station B moves from the southwest cell to the northeast tie, then outside.
    stations = pd.DataFrame(
        {
            'station_id': ['B', 'A', 'B', 'B', 'A', 'B', 'A'],
            'lat': [55.5, 55, 55, 54, 55, 54, 55],
            'lon': [37.5, 37, 37, 37, 37, 37, 37],
            'date': pd.Timestamp('2020-01-01')
            + pd.to_timedelta([24, 0, 0, 48, 24, 72, 48], unit='h'),
        },
        index=[1, 1, 3, 5, 5, 1, 8],
    )
    original = stations.copy()
    if with_climate:
        sampled, _ = training._training_inputs(ERA5, root, stations, 'TMP', 1.0)
    else:
        sampled = training.sample_reanalysis(ERA5, root, stations, 'TMP', 1.0)

    expected = (
        original.iloc[[1, 2, 0, 4]]
        .reset_index(drop=True)
        .assign(
            reanalysis=np.array([7, 7, 20, 13], dtype=np.float32),
            _lat_index=[0, 0, 1, 0],
            _lon_index=[0, 0, 1, 0],
        )
    )
    pd.testing.assert_frame_equal(sampled, expected)
    pd.testing.assert_frame_equal(stations, original)
    assert caplog.text.count('station B (') == 1
    assert 'skipping 2 station-days' in caplog.text


def test_station_temperature_sampling(station_weather: tuple):
    root, _, station = station_weather
    sampled = training.sample_reanalysis(ERA5, root, station, 'TMP', 1.0)
    assert sampled['reanalysis'].iloc[0] == 10


def test_source_precipitation_units_and_grid(station_weather: tuple):
    root, first, _ = station_weather
    raw, lats, lons = ERA5.read_day(root, 'PRATE', first)
    assert lats[0] == pytest.approx(55)
    assert lons[-1] == pytest.approx(38)
    assert raw[5, 5] * ERA5.precip_to_mm == pytest.approx(10)


def test_longitude_scale_changes_hybrid_distance_and_idw_weights():
    target = np.array([[60.0, 0.0]])
    refs = np.array([[60.0, 2.0], [61.0, 0.0], [62.0, 0.0]])
    distance = features.point_distances_km(target, refs)[0]
    np.testing.assert_allclose(distance, [111, 111, 222], rtol=1e-12)
    assert distance[0] < 200  # unscaled longitude would be 222 km, selecting fallback
    frame = pd.DataFrame(
        {
            'station_id': [1, 2, 3],
            'month': [1, 1, 1],
            'lat': refs[:, 0],
            'lon': refs[:, 1],
            'bias': [0, 10, 0],
        }
    )
    seasonal = training.idw_seasonal(frame, 'bias', np.array([60.0]), np.array([0.0]))
    assert seasonal[1][0, 0] == pytest.approx(10 / 2.25)  # 1:1:1/4 inverse-square weights


@pytest.mark.parametrize('batch_rows', [1, 2])
def test_idw_reuses_only_matching_ordered_station_geometry(
    monkeypatch: pytest.MonkeyPatch, batch_rows: int
):
    # At (0, 0) and (0, 2) the relative weights are 9:9:1 and 1:9:9.
    # March swaps the outer stations. April lacks a third station.
    frame = pd.DataFrame(
        {
            'station_id': [1, 2, 3] * 3 + [1, 2],
            'month': [1] * 3 + [2] * 3 + [3] * 3 + [4] * 2,
            'lat': 0.0,
            'lon': [-1.0, 1.0, 3.0] * 2 + [3.0, 1.0, -1.0, -1.0, 1.0],
            'ratio': [19, 0, 0, 38, 0, 0, 19, 0, 0, 19, 0],
            'wet': [0, 0, 38, 0, 0, 57, 0, 0, 38, 0, 19],
        }
    )
    distances = features.point_distances_km
    calls = []

    def record(target: np.ndarray, reference: np.ndarray):
        calls.append((len(target), len(reference)))
        return distances(target, reference)

    monkeypatch.setattr(features, 'point_distances_km', record)
    monkeypatch.setattr(training, '_IDW_WORK_BYTES', batch_rows * 3 * training._IDW_BYTES_PER_PAIR)
    expected_calls = [(batch_rows, 3)] * (4 // batch_rows)
    fields = training._idw_seasonal(frame, ['ratio', 'wet'], np.array([0.0]), np.array([0.0, 2.0]))
    assert calls == expected_calls
    for name, expected in {
        'ratio': [[9, 1], [18, 2], [1, 9], [0, 0]],
        'wet': [[2, 18], [3, 27], [18, 2], [0, 0]],
    }.items():
        actual = np.vstack([fields[name][month] for month in range(1, 5)])
        np.testing.assert_array_equal(actual, np.array(expected, np.float32), strict=True)

    calls.clear()
    points = pd.DataFrame(
        {
            'month': [2, 1, 3, 4, 1, 2, 3, 2],
            'lat': 0.0,
            'lon': [2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0, 2.0],
        }
    )
    values = training._idw_points(frame, ['ratio', 'wet'], points)
    assert calls == expected_calls
    np.testing.assert_array_equal(
        values['ratio'], np.array([2, 9, 9, 0, 1, 18, 1, 2], np.float32), strict=True
    )
    np.testing.assert_array_equal(
        values['wet'], np.array([27, 2, 2, 0, 18, 3, 18, 27], np.float32), strict=True
    )


def test_separate_training_and_apply_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coastline_path: Path
):
    from weatheasy._cli import main

    root, first = raw_store(tmp_path)
    dem_path = tmp_path / 'dem.zarr'
    dem_store(dem_path, *ERA5.grid(root))
    stations = tmp_path / 'stations.parquet'
    rows = [
        (
            station,
            55.1 + station * 0.1,
            37.1 + station * 0.1,
            (first + timedelta(days=day)).isoformat(),
            8.0,
            3.0 if station % 2 else 0.0,
        )
        for station in range(6)
        for day in range(2)
    ]
    observations = pd.DataFrame(
        rows,
        columns=['station_id', 'lat', 'lon', 'date', 'temperature', 'precipitation'],
    )
    observations[['elevation', 'slope_we', 'slope_sn']] = 0
    observations.to_parquet(stations, index=False, compression='zstd')
    monkeypatch.setitem(training._XGB_PARAMS, 'n_estimators', 8)
    common = [
        'era5',
        '--store',
        str(tmp_path / 'data'),
        '--artifacts',
        str(tmp_path / 'artifacts'),
    ]
    for name in ('temp', 'precip'):
        main(
            [
                'correction',
                'train',
                *common,
                '--only',
                name,
                '--stations',
                str(stations),
                '--coastline',
                str(coastline_path),
            ]
        )
    main(['correction', 'apply', *common, '--dem', str(dem_path), '--end', first.isoformat()])
    old_id = root[ERA5.correction_path + '/TMP'].attrs['correction_artifact_id']
    with open_dataset(root.store, ERA5.corrected_path(root) + '/TMP') as ds:
        assert ds.sizes['time'] == 1
        assert np.isfinite(ds.TMP_corr).all()
        assert float(ds.TMP_corr.mean()) < 10
    with open_dataset(root.store, 'correction/PRATE') as ds:
        assert np.isnan(ds.PRATE_corr[0, 1, 1])
    main(['correction', 'train', *common, '--stations', str(stations), '--only', 'temp'])
    main(['correction', 'apply', *common, '--dem', str(dem_path)])
    assert root[ERA5.correction_path + '/TMP'].attrs['correction_artifact_id'] != old_id
    with open_dataset(root.store, ERA5.corrected_path(root) + '/TMP') as ds:
        assert ds.sizes['time'] == 2  # Rebuilt from the first day with the new temperature model.


def test_correction_rebuilds_after_reanalysis_repair(stubbed_models: Callable, tmp_path: Path):
    root, first = raw_store(tmp_path, CFS2, days=3)
    stubbed_models(CFS2, root)
    args = (CFS2, root, get_file_store(tmp_path / 'artifacts'), get_store(tmp_path / 'dem.zarr'))
    assert apply.correct_store(*args) == {
        'temp': 3,
        'precip': 3,
        'forecast_temp': 0,
        'forecast_precip': 0,
    }
    root[CFS2.group_path]['TMP'][1] = 20
    correction = root[CFS2.correction_path + '/TMP']
    correction.attrs.update(
        source_changed_from=str(first + timedelta(days=1)), write_state='writing'
    )
    assert apply.correct_store(*args) == {
        'temp': 2,
        'precip': 0,
        'forecast_temp': 0,
        'forecast_precip': 0,
    }
    with open_dataset(root.store, CFS2.corrected_path(root) + '/TMP') as result:
        np.testing.assert_array_equal(result.TMP_corr[0], 8)
        np.testing.assert_array_equal(result.TMP_corr[1], 18)
        np.testing.assert_array_equal(result.TMP_corr[2], 8)
    assert 'source_changed_from' not in root[CFS2.correction_path + '/TMP'].attrs
    assert apply.correct_store(*args) == {
        'temp': 0,
        'precip': 0,
        'forecast_temp': 0,
        'forecast_precip': 0,
    }


def test_filesystem_model_training_application_and_resume(
    artifact_directory: FileStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    coastline_path: Path,
):
    root, first = raw_store(tmp_path)
    terrain = dem_store(tmp_path / 'dem.zarr', *ERA5.grid(root))
    stations = pd.DataFrame(
        [
            (
                station,
                55.1 + station * 0.1,
                37.1 + station * 0.1,
                (first + timedelta(days=day)).isoformat(),
                8.0,
                3.0 if station % 2 else 0.0,
            )
            for station in range(6)
            for day in range(2)
        ],
        columns=['station_id', 'lat', 'lon', 'date', 'temperature', 'precipitation'],
    )
    monkeypatch.setitem(training._XGB_PARAMS, 'n_estimators', 8)
    stations[['elevation', 'slope_we', 'slope_sn']] = [150.0, 0.01, 0.02]
    original = stations.copy(deep=True)
    for name in ('temp', 'precip'):
        training.build_artifacts(
            ERA5, root, stations, artifact_directory, only=name, coastline=coastline_path
        )
    pd.testing.assert_frame_equal(stations, original)
    coastline_sha256 = hashlib.sha256(coastline_path.read_bytes()).hexdigest()
    coastline_path.unlink()
    # A fresh reader has no handles or in-memory model state from training.
    fresh = FileStore(artifact_directory.fs, artifact_directory.root)
    precip = PrecipCorrector(ERA5, fresh, None).load_artifacts()
    np.testing.assert_allclose(np.expm1(precip.log_dist_coast[:, 0]), 0, atol=0.5)
    assert (np.expm1(precip.log_dist_coast[:, -1]) > 50).all()
    assert precip.climatology.metadata['coastline_sha256'] == coastline_sha256
    reads = Counter()
    original_open = FileStore.open

    def track_open(directory: FileStore, name: str = '', mode: str = 'rb'):
        reads[directory.root, name] += 1
        return original_open(directory, name, mode)

    with monkeypatch.context() as patch:
        patch.setattr(FileStore, 'open', track_open)
        assert apply.correct_store(ERA5, root, fresh, terrain, end=first) == {
            'temp': 1,
            'precip': 1,
        }
    for model in ('temp', 'precip'):
        directory = fresh.child('era5', model)
        with directory.open('manifest.json') as stream:
            files = json.load(stream)['files']
        for name in ('manifest.json', *files):
            assert reads[directory.root, name] == 1
    assert apply.correct_store(ERA5, root, fresh, terrain) == {'temp': 1, 'precip': 1}
    assert apply.correct_store(ERA5, root, fresh, terrain) == {'temp': 0, 'precip': 0}
    with open_dataset(root.store, ERA5.corrected_path(root) + '/TMP') as ds:
        corrected = ds.TMP_corr.to_numpy()
        assert ds.sizes['time'] == 2
        assert np.isfinite(ds.TMP_corr[0, 0, 0])
        assert float(ds.TMP_corr[0, 0, 0]) < 10
    with open_dataset(root.store, 'correction/PRATE') as ds:
        assert np.isfinite(ds.PRATE_corr[0, 0, 0])
        assert np.isnan(ds.PRATE_corr[0, 1, 1])
    with fresh.child(ERA5.name, 'temp').open('model.joblib', 'wb') as stream:
        stream.write(b'interrupted retraining')
    with pytest.raises(ValueError, match='incomplete or modified correction artifacts'):
        apply.correct_store(ERA5, root, fresh, terrain)
    with open_dataset(root.store, ERA5.corrected_path(root) + '/TMP') as ds:
        np.testing.assert_array_equal(ds.TMP_corr.to_numpy(), corrected)


@pytest.mark.parametrize('damage', ['missing-manifest', 'missing-file', 'hash', 'schema'])
def test_manifest_validates_filesystem_bundle(artifact_directory: FileStore, damage: str):
    from weatheasy.correction.climatology import ModelArtifacts, write_manifest

    directory = artifact_directory
    directory.fs.makedirs(directory.root, exist_ok=True)
    for name, contents in [('a.joblib', b'first'), ('b.npz', b'second')]:
        with directory.open(name, 'wb') as stream:
            stream.write(contents)
    files = ('a.joblib', 'b.npz')
    write_manifest(directory, files)
    with directory.open('manifest.json') as stream:
        manifest = json.load(stream)
    assert manifest == {
        'schema': 'cell_month_v1',
        'files': {
            'a.joblib': hashlib.sha256(b'first').hexdigest(),
            'b.npz': hashlib.sha256(b'second').hexdigest(),
        },
    }
    bundle = ModelArtifacts(directory, files)
    assert bundle.open('a.joblib').read() == b'first'
    assert bundle.open('b.npz').read() == b'second'
    if damage == 'missing-manifest':
        directory.fs.rm(directory.child('manifest.json').root)
        message = 'missing correction manifest'
    elif damage == 'missing-file':
        directory.fs.rm(directory.child('b.npz').root)
        message = 'incomplete or modified correction artifacts'
    elif damage == 'hash':
        with directory.open('a.joblib', 'wb') as stream:
            stream.write(b'replaced')
        message = 'incomplete or modified correction artifacts'
    else:
        manifest['schema'] = 'incompatible'
        with directory.open('manifest.json', 'wb') as stream:
            stream.write(json.dumps(manifest).encode())
        message = 'incompatible correction artifacts'
    with pytest.raises(ValueError, match=message):
        ModelArtifacts(directory, files).open('b.npz' if damage == 'missing-file' else 'a.joblib')


def test_failed_manifest_publication_keeps_previous_manifest(
    artifact_directory: FileStore, monkeypatch: pytest.MonkeyPatch
):
    from weatheasy.correction import climatology

    directory = artifact_directory
    directory.fs.makedirs(directory.root, exist_ok=True)
    with directory.open('model.joblib', 'wb') as stream:
        stream.write(b'original')
    climatology.write_manifest(directory, ('model.joblib',))
    with directory.open('manifest.json') as stream:
        previous = stream.read()
    with directory.open('model.joblib', 'wb') as stream:
        stream.write(b'retrained')

    def failed_serialization(*_args, **_kwargs):
        msg = 'interrupted publication'
        raise RuntimeError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(climatology.json, 'dumps', failed_serialization)
        with pytest.raises(RuntimeError, match='interrupted publication'):
            climatology.write_manifest(directory, ('model.joblib',))
    with directory.open('manifest.json') as stream:
        assert stream.read() == previous
    with pytest.raises(ValueError, match='incomplete or modified correction artifacts'):
        climatology.ModelArtifacts(directory, ('model.joblib',)).open('model.joblib')


def _count_source_reads(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    counts: Counter[str] = Counter()
    original_get = MemoryStore.get
    original_get_sync = MemoryStore.get_sync

    def record(key: str) -> None:
        if key.startswith(('reanalysis/flx/TMP/c/', 'reanalysis/flx/PRATE/c/')):
            counts[key] += 1

    async def counted_get(self: MemoryStore, key: str, *args, **kwargs):
        record(key)
        return await original_get(self, key, *args, **kwargs)

    def counted_get_sync(self: MemoryStore, key: str, *args, **kwargs):
        record(key)
        return original_get_sync(self, key, *args, **kwargs)

    # Instrument the class so stores cloned by xarray retain the read counters.
    monkeypatch.setattr(MemoryStore, 'get', counted_get)
    monkeypatch.setattr(MemoryStore, 'get_sync', counted_get_sync)
    return counts


@pytest.mark.parametrize(
    ('buffer_bytes', 'climate_reads'),
    [pytest.param(None, (1, 1, 1), id='whole-chunks'), pytest.param(32, (2, 2, 1), id='two-grids')],
)
def test_training_reads_only_overlapping_time_chunks(
    monkeypatch: pytest.MonkeyPatch, buffer_bytes: int | None, climate_reads: tuple[int, ...]
):
    if buffer_bytes is not None:
        monkeypatch.setattr('weatheasy.correction.sources._GRID_BUFFER_BYTES', buffer_bytes)
    store = MemoryStore()
    dates = np.arange(np.datetime64('2020-01-30'), np.datetime64('2020-02-07'))
    values = np.full((8, 2, 2), 10, np.float32)
    values[:, 0, 1] = [-1, 2, 3, 4, np.nan, 6, 7, 8]
    raw = xr.Dataset(
        {'PRATE': (('time', 'latitude', 'longitude'), values, {'units': 'kg m-2 s-1'})},
        coords={'time': dates, 'latitude': [50, 51], 'longitude': [20, 21]},
    )
    write_batch(store, CFS2.group_path, prepare_dataset(raw, crs='EPSG:4326'), time_chunk=3)
    root = zarr.open_group(store, use_consolidated=False)
    counts = _count_source_reads(monkeypatch)
    stations = pd.DataFrame(
        {
            'station_id': 1,
            'lat': 50,
            'lon': 21,
            'date': pd.to_datetime(['2020-02-06', '2020-01-31', '2020-02-01', '2020-02-08']),
        }
    )
    sampled = training.sample_reanalysis(CFS2, root, stations, 'PRATE', 2)
    np.testing.assert_array_equal(sampled['reanalysis'], [4, 6, 16])
    assert counts == {f'reanalysis/flx/PRATE/c/{i}/0/0': 1 for i in (0, 2)}

    counts.clear()
    climate = build_climatology(CFS2, root, 'PRATE', 2, wet_threshold=8)
    np.testing.assert_allclose(climate.mean[:2, 0, 1], [2, 11.2])
    np.testing.assert_allclose(climate.require_wet_fraction()[:2, 0, 1], [0, 0.8])
    assert counts == {f'reanalysis/flx/PRATE/c/{i}/0/0': n for i, n in enumerate(climate_reads)}


def test_training_skips_data_reads_when_station_dates_miss_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    store = MemoryStore()
    raw = xr.Dataset(
        {
            'TMP': (
                ('time', 'latitude', 'longitude'),
                np.zeros((2, 2, 2), np.float32),
                {'units': 'degC'},
            )
        },
        coords={
            'time': pd.to_datetime(['2020-01-01', '2020-01-04']),
            'latitude': [50, 51],
            'longitude': [20, 21],
        },
    )
    write_batch(store, CFS2.group_path, prepare_dataset(raw, crs='EPSG:4326'))
    root = zarr.open_group(store, use_consolidated=False)
    counts = _count_source_reads(monkeypatch)
    stations = station_frame(date(2020, 1, 2), days=2).assign(lat=50, lon=21)
    with pytest.raises(RuntimeError, match='No station-days overlapped'):
        training.build_artifacts(CFS2, root, stations, get_file_store(tmp_path), only='temp')
    assert not counts


@pytest.mark.parametrize(('name', 'variable'), [('temp', 'TMP'), ('precip', 'PRATE')])
def test_training_samples_and_builds_climate_in_one_pass(
    name: str, variable: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, coastline_path: Path
):
    store = MemoryStore()
    dates = np.arange(np.datetime64('2020-01-30'), np.datetime64('2020-02-07'))
    values = np.full((8, 2, 2), 10, np.float32)
    values[:, 0, 1] = [-1, 2, 0, 4, np.nan, 6, 7, 8]
    units = 'degC'
    if name == 'precip':
        values /= CFS2.precip_to_mm
        units = 'kg m-2 s-1'
    raw = xr.Dataset(
        {variable: (('time', 'latitude', 'longitude'), values, {'units': units})},
        coords={'time': dates, 'latitude': [50, 51], 'longitude': [20, 21]},
    )
    write_batch(store, CFS2.group_path, prepare_dataset(raw, crs='EPSG:4326'), time_chunk=3)
    root = zarr.open_group(store, use_consolidated=False)
    counts = _count_source_reads(monkeypatch)
    stations = station_frame(date(2020, 1, 31), days=2).assign(lat=50, lon=21)
    monkeypatch.setitem(training._XGB_PARAMS, 'n_estimators', 2)
    training.build_artifacts(
        CFS2,
        root,
        stations,
        get_file_store(tmp_path),
        only=name,
        coastline=coastline_path,
        cv_folds=0,
    )
    with np.load(tmp_path / 'cfs2' / name / 'climatology.npz') as data:
        np.testing.assert_allclose(data['mean'][:2, 0, 1], [1 if name == 'precip' else 0.5, 5])
        if name == 'precip':
            np.testing.assert_allclose(data['wet_fraction'][:2, 0, 1], [0.5, 0.8])
    assert counts == {f'reanalysis/flx/{variable}/c/{i}/0/0': 1 for i in (0, 1, 2)}


def test_correction_reads_each_source_chunk_once_across_time_blocks(
    stubbed_models: Callable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store = MemoryStore()
    latitudes, longitudes = np.arange(40, 84), np.arange(-6, 64)
    dates = np.arange(np.datetime64('2020-01-01'), np.datetime64('2020-05-10'))
    values = (
        np.arange(130)[:, None, None] * 1000
        + np.arange(44)[None, :, None] * 10
        + np.arange(70)[None, None, :]
    ).astype(np.float32)
    values[4, 10, 10] = np.nan
    raw = xr.Dataset(
        {
            'TMP': (('time', 'latitude', 'longitude'), values, {'units': 'degC'}),
            'PRATE': (
                ('time', 'latitude', 'longitude'),
                values / 21600,
                {'units': 'kg m-2 s-1'},
            ),
        },
        coords={'time': dates, 'latitude': latitudes, 'longitude': longitudes},
    )
    write_batch(store, 'reanalysis/flx', prepare_dataset(raw, crs='EPSG:4326'))
    root = zarr.open_group(store, use_consolidated=False)
    stubbed_models(CFS2, root)
    counts = _count_source_reads(monkeypatch)
    assert apply.correct_store(
        CFS2, root, get_file_store(tmp_path / 'artifacts'), get_store(tmp_path / 'dem.zarr')
    ) == {'temp': 130, 'precip': 130, 'forecast_temp': 0, 'forecast_precip': 0}
    expected_reads = {
        f'reanalysis/flx/{var}/c/{time}/{lat}/{lon}': 1
        for var in ('TMP', 'PRATE')
        for time in (0, 1)
        for lat in (0, 1)
        for lon in (0, 1, 2)
    }
    assert counts == expected_reads
    with open_dataset(store, 'reanalysis/correction/TMP') as result:
        np.testing.assert_array_equal(result.time, dates.astype('datetime64[ns]'))
        np.testing.assert_array_equal(result.latitude, latitudes)
        np.testing.assert_array_equal(result.longitude, longitudes)
        np.testing.assert_array_equal(result.TMP_corr, values - 2)
    with open_dataset(store, 'reanalysis/correction/PRATE') as result:
        np.testing.assert_allclose(result.PRATE_corr, values / 2, rtol=1e-6)


def test_apply_loads_terrain_once_and_shares_it_between_correctors(
    stubbed_models: Callable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root, first = raw_store(tmp_path)
    stubbed_models(ERA5, root)
    shared = {'elevation': np.ones((2, 2), np.float32)}
    loaded = []
    used = []

    def read_terrain(store: Store, **_kwargs):
        loaded.append(store)
        return shared

    temp_method = apply.TemperatureCorrector.correct_grid
    precip_method = apply.PrecipCorrector.correct_grid

    def temp_correct(self, *args, **kwargs):  # noqa: ANN001
        used.append(self.terrain)
        return temp_method(self, *args, **kwargs)

    def precip_correct(self, *args, **kwargs):  # noqa: ANN001
        used.append(self.terrain)
        return precip_method(self, *args, **kwargs)

    monkeypatch.setattr(features, 'load_dem', read_terrain)
    monkeypatch.setattr(apply.TemperatureCorrector, 'correct_grid', temp_correct)
    monkeypatch.setattr(apply.PrecipCorrector, 'correct_grid', precip_correct)
    store = get_store(tmp_path / 'unused-terrain.zarr')
    assert apply.correct_store(ERA5, root, get_file_store(tmp_path), store, end=first) == {
        'temp': 1,
        'precip': 1,
    }
    assert loaded == [store]
    assert len(used) == 2
    assert all(value is shared for value in used)


def test_apply_does_not_load_terrain_without_pending_days(
    stubbed_models: Callable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root, first = raw_store(tmp_path)
    stubbed_models(ERA5, root)
    store = get_store(tmp_path / 'unused-terrain.zarr')
    assert apply.correct_store(ERA5, root, get_file_store(tmp_path), store, end=first) == {
        'temp': 1,
        'precip': 1,
    }

    def unexpected_load(_store: Store, **_kwargs):
        pytest.fail('Terrain must not be loaded without pending days')

    monkeypatch.setattr(features, 'load_dem', unexpected_load)
    assert apply.correct_store(ERA5, root, get_file_store(tmp_path), store, end=first) == {
        'temp': 0,
        'precip': 0,
    }


def forecast_store(root: zarr.Group, first: date, *, temperature: float = 20.0) -> None:
    """Write a coarser forecast grid than the CFS2 reanalysis, as T126 differs from 0.5 deg."""
    lats, lons = np.arange(39.0, 86.0, 2.0), np.arange(17.0, 184.0, 2.0)
    shape = (3, len(lats), len(lons))
    ds = xr.Dataset(
        {
            'TMP': (
                ('time', 'latitude', 'longitude'),
                np.full(shape, temperature, np.float32),
                {'units': 'degC'},
            ),
            'PRATE': (
                ('time', 'latitude', 'longitude'),
                np.full(shape, 10 / 21600, np.float32),
                {'units': 'kg m-2 s-1'},
            ),
        },
        coords={
            'time': [np.datetime64(first) + np.timedelta64(n, 'D') for n in range(3)],
            'latitude': lats,
            'longitude': lons,
        },
    )
    write_batch(root.store, CFS2_FORECAST.path(root), prepare_dataset(ds, crs='EPSG:4326'))


def test_forecast_correction_uses_reanalysis_models_on_reanalysis_grid(
    stubbed_models: Callable, tmp_path: Path
):
    root, first = raw_store(tmp_path, CFS2)
    stubbed_models(CFS2, root)
    issue = first + timedelta(days=3)  # updated - CFS2_REANALYSIS_LAST_DATE_OFFSET
    forecast_store(root, issue)
    args = (root, get_file_store(tmp_path / 'artifacts'), get_store(tmp_path / 'dem.zarr'))
    assert apply.correct_store(CFS2, *args) == {
        'temp': 2,
        'precip': 2,
        'forecast_temp': 3,
        'forecast_precip': 3,
    }
    assert apply.correct_store(CFS2, *args) == {
        'temp': 0,
        'precip': 0,
        'forecast_temp': 0,
        'forecast_precip': 0,
    }  # Current issue and models: nothing to redo.
    with open_dataset(root.store, CFS2_FORECAST.corrected_path(root) + '/TMP') as ds:
        lats, lons = CFS2.grid(root)
        np.testing.assert_array_equal(ds.latitude, lats)
        np.testing.assert_array_equal(ds.longitude, lons)
        np.testing.assert_allclose(ds.TMP_corr, 18)
    with open_dataset(root.store, 'forecast/correction/PRATE') as ds:
        np.testing.assert_allclose(ds.PRATE_corr, 5, rtol=1e-6)
    result = get_cfs2_data(
        store=root.store,
        begin=first,
        end=issue + timedelta(days=2),
        coords=Coords(55, 37),
        variables=['TMP', 'TMP_corr', 'PRATE_corr'],
    )
    np.testing.assert_allclose(result[:, :2], [[10, 10], [8, 8], [5, 5]])
    assert np.isnan(result[:, 2]).all()  # No reanalysis or forecast for this day.
    np.testing.assert_allclose(result[:, 3:], [[20] * 3, [18] * 3, [5] * 3], rtol=1e-6)

    # A new forecast issue hides the old correction until it is rebuilt.
    root.attrs['updated'] = (issue + timedelta(days=4)).isoformat()
    stale = get_cfs2_data(
        store=root.store,
        begin=issue + timedelta(days=1),
        end=issue + timedelta(days=2),
        coords=Coords(55, 37),
        variables=['TMP_corr'],
    )
    assert np.isnan(stale).all()
    assert apply.correct_store(CFS2, *args) == {
        'temp': 0,
        'precip': 0,
        'forecast_temp': 3,
        'forecast_precip': 3,
    }
    fresh = get_cfs2_data(
        store=root.store,
        begin=issue + timedelta(days=1),
        end=issue + timedelta(days=2),
        coords=Coords(55, 37),
        variables=['TMP_corr'],
    )
    np.testing.assert_allclose(fresh, [[18, 18]])


def test_global_forecast_interpolation_wraps_longitudes_and_reaches_poles():
    store = MemoryStore()
    lats = np.array([-60.0, -25.0, 25.0, 60.0], dtype=np.float32)
    lons = np.array([-135.0, -45.0, 45.0, 135.0], dtype=np.float32)
    values = lats[None, :, None] + np.array([10, 100, 200, 40], dtype=np.float32)
    ds = xr.Dataset(
        {'TMP': (('time', 'latitude', 'longitude'), values, {'units': 'degC'})},
        coords={'time': [np.datetime64('2020-01-01')], 'latitude': lats, 'longitude': lons},
    )
    write_batch(store, CFS2_FORECAST.group_path, prepare_dataset(ds, crs='EPSG:4326'))
    root = zarr.open_group(store, use_consolidated=False)
    target_lats = np.array([-90.0, 0.0, 90.0], dtype=np.float32)
    target_lons = np.array([-180.0, -157.5, 0.0, 157.5], dtype=np.float32)

    with apply.open_regridded(CFS2_FORECAST, root, target_lats, target_lons) as read:
        result = read(('TMP',), np.array([0], dtype=np.intp))

    np.testing.assert_array_equal(result.latitude, target_lats)
    np.testing.assert_array_equal(result.longitude, target_lons)
    np.testing.assert_allclose(
        result.TMP[0],
        [[-35, -42.5, 90, -27.5], [25, 17.5, 150, 32.5], [85, 77.5, 210, 92.5]],
    )


def test_cfs2_cli_applies_antimeridian_region_from_trained_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coastline_path: Path
):
    from weatheasy._cli import main

    weather = tmp_path / 'weather.zarr'
    root = get_storage(str(weather))
    lats, lons = np.arange(40, 61, 5), np.arange(-180, 180, 30)
    days = np.array(['2020-01-01', '2020-01-02'], dtype='datetime64[D]')
    temps = np.broadcast_to(np.arange(10, 22, dtype=np.float32), (2, 5, 12))
    raw = xr.Dataset(
        {
            'TMP': (('time', 'latitude', 'longitude'), temps, {'units': 'degC'}),
            'PRATE': (
                ('time', 'latitude', 'longitude'),
                np.full_like(temps, 4 / 21600),
                {'units': 'kg m-2 s-1'},
            ),
        },
        coords={'time': days, 'latitude': lats, 'longitude': lons},
    )
    write_batch(root.store, CFS2.group_path, prepare_dataset(raw, crs='EPSG:4326'))
    forecast = raw.assign_coords(time=days + np.timedelta64(4, 'D')).copy(deep=True)
    forecast['TMP'][0, 2, 0] = np.nan  # 50°N, 180°W
    write_batch(root.store, CFS2_FORECAST.group_path, prepare_dataset(forecast, crs='EPSG:4326'))
    root.attrs['updated'] = '2020-01-05'
    native = tmp_path / 'input-dem.zarr'
    xs, ys = np.arange(-177.5, 180, 5), np.arange(62.5, 35, -5)
    xr.Dataset(
        {'elevation': (('y', 'x'), np.full((len(ys), len(xs)), 123.0, np.float32))},
        coords={'y': ys, 'x': xs},
    ).to_zarr(native, zarr_format=3, consolidated=True)
    stations_path, terrain_path = tmp_path / 'stations.parquet', tmp_path / 'terrain.zarr'
    artifacts = tmp_path / 'artifacts'
    stations = station_frame(date(2020, 1, 1))
    stations['lon'] = np.repeat([150.0, -180.0, -150.0, 150.0, -180.0, -150.0], 2)
    stations['lat'] = np.repeat([45.0, 45.0, 45.0, 55.0, 55.0, 55.0], 2)
    stations['date'] = pd.to_datetime(stations['date'])
    stations.to_parquet(stations_path)
    monkeypatch.setitem(training._XGB_PARAMS, 'n_estimators', 4)
    bbox = ['--bbox', '55', '150', '45', '-150']

    main(
        [
            'correction',
            'prepare-dem',
            'cfs2',
            '--store',
            str(weather),
            '--dem-source',
            str(native),
            '--output',
            str(terrain_path),
            *bbox,
        ],
        configure_logging=False,
    )
    for name in ('temp', 'precip'):
        main(
            [
                'correction',
                'train',
                'cfs2',
                '--store',
                str(weather),
                '--only',
                name,
                '--stations',
                str(stations_path),
                '--artifacts',
                str(artifacts),
                '--cv-folds',
                '0',
                '--coastline',
                str(coastline_path),
                *bbox,
            ],
            configure_logging=False,
        )
    coastline_path.unlink()
    main(
        [
            'correction',
            'apply',
            'cfs2',
            '--store',
            str(weather),
            '--dem',
            str(terrain_path),
            '--artifacts',
            str(artifacts),
        ],
        configure_logging=False,
    )

    expected_lats, expected_lons = [45, 50, 55], [150, 180, 210]
    with xr.open_zarr(terrain_path, consolidated=True, chunks=None) as result:
        np.testing.assert_array_equal(result.latitude, expected_lats)
        np.testing.assert_array_equal(result.longitude, expected_lons)
        np.testing.assert_allclose(result.elevation, 123)
    for source in (CFS2, CFS2_FORECAST):
        with open_dataset(root.store, source.corrected_path(root) + '/TMP') as result:
            np.testing.assert_array_equal(result.latitude, expected_lats)
            np.testing.assert_array_equal(result.longitude, expected_lons)
            missing = np.argwhere(np.isnan(result.TMP_corr.to_numpy()))
            if source is CFS2_FORECAST:
                np.testing.assert_array_equal(missing, [[0, 1, 1]])
            else:
                assert missing.size == 0
    with open_dataset(root.store, CFS2.path(root)) as original:
        np.testing.assert_array_equal(original.longitude, lons)
        np.testing.assert_array_equal(original.TMP, temps)
    terrain = features.load_dem(get_store(terrain_path))
    model = TemperatureCorrector(CFS2, get_file_store(artifacts), terrain).load_artifacts()
    original = model.correct(root, date(2020, 1, 1))['original']
    np.testing.assert_array_equal(original, [[21, 10, 11]] * 3)
    sampled = training.sample_reanalysis(
        CFS2.with_bbox((55, 150, 45, -150)), root, stations, 'TMP', 1.0
    )
    assert set(sampled['lon']) == {150, 180, 210}


def test_forecast_correction_without_forecast_is_noop(stubbed_models: Callable, tmp_path: Path):
    root, _ = raw_store(tmp_path, CFS2)
    stubbed_models(CFS2, root)
    counts = apply.correct_store(
        CFS2, root, get_file_store(tmp_path / 'artifacts'), get_store(tmp_path / 'dem.zarr')
    )
    assert counts['forecast_temp'] == counts['forecast_precip'] == 0
    assert CFS2_FORECAST.correction_path not in root


def station_frame(first: date, days: int = 2, stations: int = 6) -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            (
                station,
                55.1 + station * 0.1,
                37.1 + station * 0.1,
                (first + timedelta(days=day)).isoformat(),
                8.0 + station * 0.1,
                3.0 if (station + day) % 2 else 0.0,
            )
            for station in range(stations)
            for day in range(days)
        ],
        columns=['station_id', 'lat', 'lon', 'date', 'temperature', 'precipitation'],
    )
    frame[['elevation', 'slope_we', 'slope_sn']] = [150.0, 0.01, 0.02]
    return frame


@pytest.mark.parametrize(
    ('cores', 'threads', 'jobs', 'folds', 'expected'),
    [
        (16, None, None, 5, (8, 1, 8)),
        (3, None, None, 5, (3, 1, 3)),
        (8, None, 2, 5, (8, 2, 4)),
        (8, None, 4, 2, (8, 2, 4)),
        (2, None, 4, 5, (2, 4, 1)),
        (8, 3, 4, 0, (3, 1, 3)),
        (8, 3, 4, 5, (3, 4, 3)),
    ],
)
def test_training_cpu_budget(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cores: int,
    threads: int | None,
    jobs: int | None,
    folds: int,
    expected: tuple[int, int, int],
):
    monkeypatch.setattr(
        joblib, 'cpu_count', lambda *, only_physical_cores: cores if only_physical_cores else 32
    )
    assert training._training_cpu(threads, jobs, folds) == expected


def test_precipitation_training_reuses_features_and_restores_seasonal_columns(
    monkeypatch: pytest.MonkeyPatch,
):
    original = np.arange(1, 4 * len(WET_FEAT) + 1, dtype=np.float32).reshape(4, -1)
    dataset = pd.DataFrame(original.copy(), columns=WET_FEAT).assign(
        obs_wet=[0, 1, 1, 0], obs_precip_log=[0.0, 1.5, 2.5, 0.0]
    )
    matrix = original.copy()
    fits = []
    predictions = []

    class Recorder:
        def __init__(self, *, n_jobs: int, **_kwargs) -> None:
            assert n_jobs == 3

        def fit(self, x: np.ndarray, y: np.ndarray, **_kwargs):
            fits.append((x.copy(), y.copy()))

        def predict_proba(self, x: np.ndarray):
            predictions.append(x.copy())
            # Two observed wet days. The first matching thresholds are 0.26 and 0.51.
            split = 0.25 if x[0, WET_FEAT.index('precip_wet_bias')] else 0.5
            probs = np.array([0.125, split, 0.75, 0.875])
            return np.column_stack((1 - probs, probs))

    monkeypatch.setattr(training.xgb, 'XGBClassifier', Recorder)
    monkeypatch.setattr(training.xgb, 'XGBRegressor', Recorder)
    full, fallback = training._train_precip_models(dataset, matrix, threads=3)
    assert (full[2], fallback[2]) == pytest.approx((0.26, 0.51))
    expected_far = original.copy()
    expected_far[
        :, [WET_FEAT.index('era5_seasonal_log_ratio'), WET_FEAT.index('precip_wet_bias')]
    ] = 0
    assert len(fits) == 4
    for i, expected in enumerate((original, expected_far)):
        np.testing.assert_array_equal(fits[2 * i][0], expected, strict=True)
        np.testing.assert_array_equal(fits[2 * i][1], [0, 1, 1, 0])
        np.testing.assert_array_equal(fits[2 * i + 1][0], expected[[1, 2]], strict=True)
        np.testing.assert_array_equal(fits[2 * i + 1][1], [1.5, 2.5])
        np.testing.assert_array_equal(predictions[i], expected, strict=True)
    np.testing.assert_array_equal(matrix, original, strict=True)


@pytest.mark.parametrize('jobs', [1, 2])
def test_cv_uses_fold_seasonality_and_preserves_feature_matrices(
    monkeypatch: pytest.MonkeyPatch, jobs: int
):
    # Three stations per fold. Two are near the opposite fold, one is far away.
    even, odd = np.arange(0, 6, 2), np.arange(1, 6, 2)
    monkeypatch.setattr(training, '_cv_splits', lambda *_args: iter([(even, odd), (odd, even)]))
    data = pd.DataFrame(0.0, index=range(6), columns=sorted(set(FEATURE_COLS + WET_FEAT))).assign(
        station_id=range(6),
        date=pd.Timestamp('2020-01-01'),
        month=1,
        lon=[0, 0, 1, 1, 90, -90],
        era5_seasonal_bias=[0.1, 1.0] * 3,
        era5_seasonal_log_ratio=[1.0, 2.0] * 3,
        precip_wet_bias=[0.2, 0.3] * 3,
        bias=1.0,
        reanalysis=10.0,
        temperature=9.0,
        obs_precip=1.0,
        era5_precip=12.0,
    )

    class SeasonalBias:
        def predict(self, x: np.ndarray):
            return x[:, FEATURE_COLS.index('era5_seasonal_bias')]

    barrier = Barrier(jobs, timeout=10)

    def train_temp(_matrix: np.ndarray, _target: np.ndarray, threads: int):
        assert threads == 3
        barrier.wait()
        return SeasonalBias()

    monkeypatch.setattr(training, '_train_bias_regressor', train_temp)
    temp = data[FEATURE_COLS].to_numpy(dtype=np.float32, copy=True)
    validated = training.cross_validate_temp(data, 2, matrix=temp, threads=3, jobs=jobs)
    assert validated is not None
    np.testing.assert_array_equal(validated[0]['corrected'], [9, 10, 9, 10, 9, 10])
    np.testing.assert_array_equal(temp, data[FEATURE_COLS].to_numpy(np.float32))

    class SeasonalAmount:
        def __init__(self, base: int) -> None:
            self.base = base

        def predict(self, x: np.ndarray):
            ratio = x[:, WET_FEAT.index('era5_seasonal_log_ratio')]
            wet_bias = x[:, WET_FEAT.index('precip_wet_bias')]
            return np.log1p(self.base + ratio + 10 * wet_bias)

    full = (AlwaysWet(), SeasonalAmount(1), 0.5)
    fallback = (AlwaysWet(), SeasonalAmount(9), 0.5)

    def train_precip(_data: pd.DataFrame, _matrix: np.ndarray, _rows: np.ndarray, threads: int):
        assert threads == 3
        barrier.wait()
        return full, fallback

    monkeypatch.setattr(training, '_train_precip_models', train_precip)
    precip = data[WET_FEAT].to_numpy(dtype=np.float32, copy=True)
    validated = training.cross_validate_precip(data, 2, matrix=precip, threads=3, jobs=jobs)
    assert validated is not None
    np.testing.assert_allclose(validated[0]['corrected'], [6, 4, 6, 4, 9, 9], rtol=1e-6)
    np.testing.assert_array_equal(precip, data[WET_FEAT].to_numpy(np.float32))


def test_training_writes_cross_validated_quality_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coastline_path: Path
):
    root, first = raw_store(tmp_path)
    artifacts = get_file_store(tmp_path / 'artifacts')
    monkeypatch.setitem(training._XGB_PARAMS, 'n_estimators', 8)
    for name in ('temp', 'precip'):
        training.build_artifacts(
            ERA5,
            root,
            station_frame(first),
            artifacts,
            only=name,
            coastline=coastline_path,
            cv_folds=3,
            jobs=2,
            threads=1,
        )
        with artifacts.child('era5', name).open('model.joblib') as stream:
            fitted = joblib.load(stream)
        models = (fitted,) if name == 'temp' else fitted
        assert all(model.n_jobs == -1 for model in models)
    report = json.loads((tmp_path / 'artifacts' / 'era5' / quality.REPORT_JSON).read_text())
    assert report['source'] == 'era5'
    temp = report['temp']
    assert (temp['folds'], temp['stations'], temp['station_days']) == (3, 6, 12)
    # Raw ERA5 is 10 degC against 8.0..8.5 degC observations.
    assert temp['raw']['bias'] == pytest.approx(10 - np.mean(8.0 + np.arange(6) * 0.1))
    assert temp['corrected']['rmse'] < temp['raw']['rmse']
    assert set(temp['monthly']) == {'1'}
    precip = report['precip']
    assert (precip['folds'], precip['station_days']) == (3, 11)  # One raw cell is missing.
    assert precip['observed_wet_fraction'] == pytest.approx(6 / 11)
    assert {'pod', 'far', 'csi', 'hss', 'total_ratio'} <= set(precip['corrected'])
    markdown = (tmp_path / 'artifacts' / quality.REPORT_MARKDOWN).read_text(encoding='utf-8')
    assert '## ERA5-Land reanalysis: temperature' in markdown
    assert '## ERA5-Land reanalysis: precipitation' in markdown
    assert '| RMSE, degC |' in markdown

    # Retraining one corrector keeps the other section; cv_folds=0 skips scores.
    training.build_artifacts(ERA5, root, station_frame(first), artifacts, only='temp', cv_folds=0)
    report = json.loads((tmp_path / 'artifacts' / 'era5' / quality.REPORT_JSON).read_text())
    assert 'skipped' in report['temp']
    assert report['precip']['folds'] == 3


def test_training_requires_coastline_before_writing_models(tmp_path: Path):
    root, first = raw_store(tmp_path)
    path = tmp_path / 'artifacts'
    with pytest.raises(ValueError, match='requires --coastline'):
        training.build_artifacts(ERA5, root, station_frame(first), get_file_store(path))
    assert not path.exists()


def test_held_out_station_gets_interpolated_seasonal_features():
    frame = pd.DataFrame(
        {
            'station_id': [1, 2, 3, 1],
            'month': [1, 1, 1, 2],
            'lat': [60.0, 61.0, 62.0, 60.0],
            'lon': [2.0, 0.0, 0.0, 2.0],
            'bias': [0.0, 10.0, 0.0, 5.0],
        }
    )
    points = pd.DataFrame({'lat': [60.0, 60.0, 60.0], 'lon': [0.0, 0.0, 0.0], 'month': [1, 2, 1]})
    values = training.idw_points(frame, 'bias', points)
    seasonal = training.idw_seasonal(frame, 'bias', np.array([60.0]), np.array([0.0]))
    np.testing.assert_allclose(values, [seasonal[1][0, 0], 0, seasonal[1][0, 0]], rtol=1e-6)
    assert values[1] == 0  # Fewer than three stations in February: no seasonal bias.


def test_evaluate_requires_forecast_before_reading_models_or_terrain(tmp_path: Path):
    root, _ = raw_store(tmp_path, CFS2)
    artifacts = get_file_store(tmp_path / 'artifacts')
    manifest = tmp_path / 'artifacts' / 'cfs2' / 'temp' / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{}')
    with pytest.raises(ValueError, match='no forecast available'):
        quality.evaluate_forecast(CFS2_FORECAST, root, artifacts, MemoryStore())


def test_cfs2_evaluate_reports_forecast_shift_next_to_reanalysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from weatheasy._cli import main

    root, first = raw_store(tmp_path, CFS2)
    forecast_store(root, first + timedelta(days=3), temperature=12.0)
    dem_store(tmp_path / 'dem.zarr', *CFS2.grid(root))
    artifacts = get_file_store(tmp_path / 'artifacts')
    monkeypatch.setitem(training._XGB_PARAMS, 'n_estimators', 8)
    training.build_artifacts(CFS2, root, station_frame(first), artifacts, only='temp')
    path = tmp_path / 'artifacts' / 'cfs2' / quality.REPORT_JSON
    trained = json.loads(path.read_text())
    assert 'forecast_temp' not in trained

    main(
        [
            'correction',
            'evaluate',
            'cfs2',
            '--store',
            str(tmp_path / 'data'),
            '--artifacts',
            str(tmp_path / 'artifacts'),
            '--dem',
            str(tmp_path / 'dem.zarr'),
        ],
        configure_logging=False,
    )
    report = json.loads(path.read_text())
    assert report['temp'] == trained['temp']
    forecast = report['forecast_temp']
    assert forecast['issued'] == root.attrs['updated']
    assert forecast['sampled_days'] == 1  # Every seventh of three forecast days.
    january = forecast['monthly']['1']
    assert january['forecast']['raw_mean'] == pytest.approx(12.0)
    assert january['forecast']['shift'] == pytest.approx(
        january['forecast']['corrected_mean'] - 12.0
    )
    assert january['reanalysis']['raw_mean'] == pytest.approx(10.0)
    assert january['reanalysis']['days'] == 2
    markdown = (tmp_path / 'artifacts' / quality.REPORT_MARKDOWN).read_text(encoding='utf-8')
    assert '## CFSv2 forecast: temperature' in markdown
    assert 'Forecast errors are not evaluated' in markdown


def test_download_requires_dem_before_fetching_weather_for_temperature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from weatheasy import download
    from weatheasy._cli import main

    calls = []
    monkeypatch.setattr(
        download, 'download_cfs2_data', lambda *args, **kwargs: calls.append((args, kwargs))
    )
    store = ['download', 'cfs2', '--store', str(tmp_path / 'cfs2.zarr')]
    manifest = tmp_path / 'artifacts' / 'cfs2' / 'temp' / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{}')
    with pytest.raises(ValueError, match='require --dem'):
        main([*store, '--artifacts', str(tmp_path / 'artifacts')])
    assert not calls  # Rejected before the long download starts.
