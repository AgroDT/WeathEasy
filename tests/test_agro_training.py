import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from zarr.abc.store import Store

from weatheasy.agro_summary import compare_russia, point_summary
from weatheasy.correction import agro
from weatheasy.correction.agro import train_field
from weatheasy.correction.apply import correct_store
from weatheasy.correction.sources import CFS2, ERA5
from weatheasy.file_storage import get_file_store
from weatheasy.storage import get_store, open_dataset, prepare_dataset, write_batch


def _write(store: Store, path: str, days: pd.DatetimeIndex, name: str, value: float):
    values = np.full((len(days), 2, 2), value, dtype=np.float32)
    dataset = xr.Dataset(
        {name: (('time', 'latitude', 'longitude'), values, {'units': 'm/s'})},
        coords={'time': days, 'latitude': [55.0, 56.0], 'longitude': [37.0, 38.0]},
    )
    write_batch(store, path, prepare_dataset(dataset, crs='EPSG:4326'))


def test_seasonal_wind_training_and_incremental_application(tmp_path: Path):
    store = get_store(tmp_path / 'weather.zarr')
    artifacts = get_file_store(tmp_path / 'models')
    days = pd.date_range('2019-12-01', '2020-01-31')
    _write(store, 'daily', days, 'WIND', 5)
    root = zarr.open_group(store, mode='a', zarr_format=3, use_consolidated=False)
    obs = pd.DataFrame(
        {
            'station_id': 'a',
            'date': days,
            'lat': 55.0,
            'lon': 37.0,
            'wind_spd_ms': 3.0,
        }
    )
    info = train_field(
        ERA5,
        root,
        artifacts,
        obs,
        'WIND',
        train=(date(2019, 12, 1), date(2019, 12, 31)),
        test=(date(2020, 1, 1), date(2020, 1, 31)),
    )
    assert info['accepted']
    assert info['validation']['ml']['bias'] == 0
    assert correct_store(ERA5, root, artifacts) == {'wind': len(days)}
    assert correct_store(ERA5, root, artifacts) == {'wind': 0}
    with open_dataset(store, 'daily') as raw:
        np.testing.assert_array_equal(raw.WIND, 5)
    with open_dataset(store, 'correction/WIND') as corrected:
        np.testing.assert_array_equal(corrected.WIND_corr, 3)

    later = pd.date_range('2020-02-01', periods=2)
    _write(store, 'daily', later, 'WIND', 5)
    assert correct_store(ERA5, root, artifacts) == {'wind': 2}

    rejected = obs.assign(wind_spd_ms=5.0)
    candidate = train_field(
        ERA5,
        root,
        artifacts,
        rejected,
        'WIND',
        train=(date(2019, 12, 1), date(2019, 12, 31)),
        test=(date(2020, 1, 1), date(2020, 1, 31)),
    )
    assert not candidate['accepted']
    assert artifacts.child('era5', 'wind', 'candidate').exists('model.joblib')
    _write(store, 'daily', pd.date_range('2020-02-03', periods=1), 'WIND', 5)
    assert correct_store(ERA5, root, artifacts) == {'wind': 1}
    with open_dataset(store, 'correction/WIND') as corrected:
        np.testing.assert_array_equal(corrected.WIND_corr, 3)


def test_shared_training_separates_field_masks_and_humidity_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store = get_store(tmp_path / 'weather.zarr')
    days = pd.date_range('2019-12-30', periods=5)
    dims = ('time', 'latitude', 'longitude')
    wind = np.full((5, 2, 2), 5, np.float32)
    wind[3, 0, 0] = np.nan
    flux = xr.Dataset(
        {
            'WIND': (dims, wind, {'units': 'm/s'}),
            'TMIN': (dims, np.full_like(wind, 10), {'units': 'degC'}),
        },
        coords={'time': days, 'latitude': [55.0, 56.0], 'longitude': [37.0, 38.0]},
    )
    humidity = np.full((4, 2, 2), 20, np.float32)
    humidity[:, 1, 1] = [50, 51, 60, 62]
    pgb = xr.Dataset(
        {'RH': (dims, humidity, {'units': '%'})},
        coords={'time': days.delete(2), 'latitude': [54.0, 55.0], 'longitude': [36.0, 37.0]},
    )
    write_batch(store, 'reanalysis/flx', prepare_dataset(flux, crs='EPSG:4326'))
    write_batch(store, 'reanalysis/pgb', prepare_dataset(pgb, crs='EPSG:4326'))
    root = zarr.open_group(store, mode='r', zarr_format=3, use_consolidated=False)
    # A duplicate station-day supplies disjoint fields. Coordinates select cell (0,0)
    # on the flux grid and (1,1) on the humidity grid.
    observations = pd.DataFrame(
        {
            'station_id': 'a',
            'date': days.append(days[2:3]),
            'lat': 55.25,
            'lon': 37.25,
            'wind_spd_ms': [3, 3, 2, 3, np.nan, np.nan],
            'Tmin_C': [8, 8, np.nan, 8, np.inf, 6],
            'rh_pct': [50, 50, 55, 55, 55, np.nan],
        }
    )
    original = observations.copy()
    opened = []

    def record_open(store: Store, path: str):
        opened.append(path)
        return open_dataset(store, path)

    monkeypatch.setattr(agro, 'open_dataset', record_open)
    monkeypatch.setitem(agro.MODEL_PARAMS, 'max_iter', 2)
    result = dict(
        agro.train_fields(
            CFS2,
            root,
            get_file_store(tmp_path / 'models'),
            observations,
            ['WIND', 'RH', 'TMIN'],
            train=(date(2019, 12, 30), date(2019, 12, 31)),
            test=(date(2020, 1, 1), date(2020, 1, 3)),
        )
    )
    assert opened == ['reanalysis/flx', 'reanalysis/pgb']
    for field, pairs, bias in [('WIND', 1, 3), ('RH', 2, 6), ('TMIN', 2, 3)]:
        raw = result[field]['validation']['raw']
        assert raw['station_days'] == pairs
        assert raw['bias'] == pytest.approx(bias)
    pd.testing.assert_frame_equal(observations, original)


def test_sampling_sorts_each_distinct_mask_before_excluding_missing_grid_values():
    days = pd.to_datetime(['2019-12-31', '2020-01-01', '2020-02-29'])
    dims = ('time', 'latitude', 'longitude')
    raw = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    raw[1, 0, 0] = np.nan
    ds = xr.Dataset(
        {'TMIN': (dims, raw), 'TMAX': (dims, raw.astype(np.float64))},
        coords={'time': days, 'latitude': [55.0, 56.0], 'longitude': [37.0, 38.0]},
    )
    obs = pd.DataFrame(
        {
            'station_id': np.repeat(np.arange(20), 3),
            'date': np.tile(days.to_numpy(), 20),
            'lat': 55.0,
            'lon': 37.0,
            'Tmin_C': np.arange(60, dtype=np.float32),
            'Tmax_C': np.arange(60, dtype=np.float32) + 10,
        }
    )
    obs.loc[::5, 'Tmax_C'] = np.nan
    rows = agro._TrainingRows(obs, ['TMIN', 'TMAX'], days[0].date(), days[-1].date())
    grid = agro._TrainingGrid(ds, rows)
    for field, target in [('TMIN', 'Tmin_C'), ('TMAX', 'Tmax_C')]:
        paired = grid.sample(rows, field, rows.valid_rows(target))
        expected = obs.dropna(subset=[target]).sort_values('date')
        expected = expected.loc[expected['date'] != days[1]]
        np.testing.assert_array_equal(paired['observed'], expected[target])
        sampled = np.where(expected['date'] == days[0], 0, 8).astype(ds[field].dtype)
        np.testing.assert_array_equal(paired['raw'], sampled, strict=True)
        np.testing.assert_array_equal(
            rows.matrix(paired), agro.features(sampled, expected['date'].to_numpy())
        )


def test_training_rejects_duplicate_observations_per_field():
    obs = pd.DataFrame(
        {
            'station_id': [1, 1],
            'lat': 55.0,
            'lon': 37.0,
            'date': ['2019-12-31T23:00:00+00:00', '2020-01-01T01:00:00+03:00'],
            'Tmin_C': [1.0, np.nan],
            'Tmax_C': [3.0, 5.0],
        }
    )
    rows = agro._TrainingRows(obs, ['TMIN', 'TMAX'], date(2019, 12, 31), date(2019, 12, 31))
    np.testing.assert_array_equal(rows.valid_rows('Tmin_C'), [True, False])
    with pytest.raises(ValueError, match='Tmax_C: duplicate station/date observations'):
        rows.valid_rows('Tmax_C')


def test_agro_period_uses_paired_cells_and_preserves_input(tmp_path: Path):
    store = get_store(tmp_path / 'weather.zarr')
    days = pd.date_range('2000-01-01', '2019-12-31')
    dimensions = ('time', 'latitude', 'longitude')
    fields = {'WIND': 5, 'TMIN': 10, 'TMAX': 20, 'TMP': 15, 'RH': 60, 'PRES': 1000, 'DSWRF': 120}
    daily = xr.Dataset(
        {
            name: (dimensions, np.full((len(days), 2, 2), value, dtype=np.float32))
            for name, value in fields.items()
        },
        coords={'time': days, 'latitude': [55.0, 56.0], 'longitude': [37.0, 38.0]},
    )
    units = {
        'WIND': 'm/s',
        'TMIN': 'degC',
        'TMAX': 'degC',
        'TMP': 'degC',
        'RH': '%',
        'PRES': 'hPa',
        'DSWRF': 'W m-2',
    }
    for name in fields:
        daily[name].attrs['units'] = units[name]
    write_batch(store, 'daily', prepare_dataset(daily, crs='EPSG:4326'))
    _write(store, 'correction/WIND', days, 'WIND_corr', 3)
    dem = get_store(tmp_path / 'elevation.zarr')
    xr.Dataset(
        {'elevation': (('latitude', 'longitude'), np.full((2, 2), 150.0))},
        coords={'latitude': daily.latitude, 'longitude': daily.longitude},
        attrs={'build_status': 'complete'},
    ).to_zarr(dem, zarr_format=3, consolidated=False)
    boundary = tmp_path / 'border.json'
    boundary.write_text(
        json.dumps(
            {
                'type': 'Polygon',
                'coordinates': [
                    [[36.5, 54.5], [38.5, 54.5], [38.5, 56.5], [36.5, 56.5], [36.5, 54.5]]
                ],
            }
        )
    )
    begin, end = date(2000, 1, 1), date(2019, 12, 31)
    national = compare_russia(store, 'era5', begin, end, boundary)['metrics']['WIND10_AVG']
    assert national['compared_cells'] == 4
    np.testing.assert_allclose(national['difference_mean'], -2)
    point = point_summary(store, 'era5', begin, end, latitude=55, longitude=37, corrected=True)
    assert point['metrics']['WIND10_AVG'] == 3
    assert point['coverage']['WIND']['source'] == 'corrected'

    compounds = compare_russia(store, 'era5', begin, end, boundary, dem=dem, gdd_base=5)['metrics']
    assert compounds['GDD']['raw_mean'] == 10 * len(days)
    assert compounds['GDD']['status'] == 'original_only'
    assert compounds['ET0_AVG']['status'] == 'corrected'
    assert compounds['ET0_AVG']['compared_cells'] == 4
    assert compounds['ET0_AVG']['difference_mean'] != 0
