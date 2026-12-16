import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from zarr.abc.store import Store

from weatheasy.agro_summary import compare_russia, point_summary
from weatheasy.correction.agro import train_field
from weatheasy.correction.apply import correct_store
from weatheasy.correction.sources import ERA5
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
