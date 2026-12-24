"""FAO published examples and prepared Zarr -> AquaCrop integration."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr
from numpy.typing import ArrayLike

from weatheasy.aquacrop_adapter import (
    et0_fao56,
    extraterrestrial_radiation,
    get_weather_data,
    net_longwave_radiation,
)
from weatheasy.storage import StorageError, get_store, prepare_dataset, write_batch
from weatheasy.util import get_storage


# Scalar FAO-56 equations 6, 21-25, 37 and 39 for days 59-62 at 50.8 N, 100 m.
# Rs = 10 MJ/m²/day, P = 100.1 kPa. Only the selected mean temperature changes.
DAILY_ET0 = (1.826886, 1.847970, 1.868562, 1.888669)
LOCAL_ET0 = (1.797562, np.nan, 1.841553, 1.862778)
DAILY_RAIN = (8, np.nan, 0, 2)
LOCAL_RAIN = (12, np.nan, 0, 1)


@pytest.fixture(name='regional_weather')
def create_regional_weather(tmp_path: Path):
    return weather_store(tmp_path, ('rain',))


def _et0_fao56_for_uccle(
    *,
    t_min: ArrayLike = 12.3,
    t_max: ArrayLike = 21.5,
    t_mean: ArrayLike = 16.9,
    rh_mean: ArrayLike = 100 * 1.409 / 1.997,
    wind: ArrayLike = 2.78,
    pressure: ArrayLike = 100.1,
    rs: ArrayLike = 22.07,
    rs0: ArrayLike = 30.90,
    wind_height: float = 10,
):
    """FAO-56 chapter 4, example 18, Uccle, July 6: https://www.fao.org/4/x0490e/x0490e08.htm.

    Published ea/es are translated to equivalent RHmean (not RHmin/RHmax mean).
    """

    return et0_fao56(
        t_min=t_min,
        t_max=t_max,
        t_mean=t_mean,
        rh_mean=rh_mean,
        wind=wind,
        pressure=pressure,
        rs=rs,
        rs0=rs0,
        wind_height=wind_height,
    )


@pytest.mark.parametrize(
    ('latitude', 'day', 'expected', 'tolerance'),
    [(-20, 246, 32.2, 0.05), (50.8, 187, 41.09, 0.02)],
)
def test_extraterrestrial_radiation_fao_examples(
    latitude: float, day: int, expected: float, tolerance: float
):
    # FAO-56 chapter 3, examples 8 and 11: https://www.fao.org/4/x0490e/x0490e07.htm.
    assert extraterrestrial_radiation(latitude, day) == pytest.approx(expected, abs=tolerance)


def test_longwave_radiation_fao_example():
    assert net_longwave_radiation(19.1, 25.1, 2.1, 14.5, 18.8) == pytest.approx(3.5, abs=0.05)


def test_et0_fao_uccle_example():
    assert _et0_fao56_for_uccle() == pytest.approx(3.88, abs=0.02)


def test_et0_broadcasts_mean_temperature_and_preserves_missing_values():
    # Scalar FAO-56 eq. 6 for example 18, varying only the daily mean.
    result = _et0_fao56_for_uccle(t_mean=[16.9, 19, np.nan])
    np.testing.assert_allclose(result, [3.879409, 3.964125, np.nan], atol=1e-6, rtol=0)


def test_et0_converts_wind_height():
    # FAO example 18 gives 2.078 m/s at 2 m from 2.78 m/s at 10 m.
    assert _et0_fao56_for_uccle(wind=2.078, wind_height=2) == pytest.approx(
        _et0_fao56_for_uccle(), abs=0.002
    )


def test_overcast_longwave_radiation():
    clear = net_longwave_radiation(19.1, 25.1, 2.1, 18.8, 18.8)
    assert net_longwave_radiation(19.1, 25.1, 2.1, 0, 18.8) == pytest.approx(clear * 0.05)


def test_longwave_radiation_caps_clear_sky_ratio():
    clear = net_longwave_radiation(19.1, 25.1, 2.1, 18.8, 18.8)
    assert net_longwave_radiation(19.1, 25.1, 2.1, 100, 18.8) == clear


@pytest.mark.parametrize(('latitude', 'day'), [(90, [1, 355]), (-90, 172)])
def test_polar_night_radiation(latitude: float, day: int | list[int]):
    np.testing.assert_allclose(extraterrestrial_radiation(latitude, day), 0)


def test_polar_day_radiation():
    assert extraterrestrial_radiation(90, 172) > 0


@pytest.mark.parametrize(('rs0', 'rs', 'expected'), [(0, 0, 1.008223), (1e-15, 22.07, 3.386873)])
def test_et0_handles_negligible_clear_sky_radiation(rs0: float, rs: float, expected: float):
    assert _et0_fao56_for_uccle(rs0=rs0, rs=rs) == pytest.approx(expected, abs=1e-6)


def weather_store(tmp_path: Path, extras: tuple[str, ...] = ()):
    root = get_storage(str(tmp_path / 'weather'))
    # Includes leap day and a month boundary; only WIND is provided, no U/V.
    dates = np.arange('2020-02-28', '2020-03-03', dtype='datetime64[D]')
    values = {
        'TMIN': 12.3,
        'TMAX': 21.5,
        'TMP': 16.9,
        'WIND': 2.78,
        'PRES': 1001,
        'RH': 100 * 1.409 / 1.997,
        # Stay below clear-sky radiation so the day of year affects ET0.
        'DSWRF': 10 / 0.0864,
        'PRATE': np.array([8, np.nan, 0.5, 2]),
    }
    coords = {'time': dates, 'latitude': [50.8, 50.9], 'longitude': [4.3, 4.4]}

    units = {
        'TMIN': 'degC',
        'TMAX': 'degC',
        'TMP': 'degC',
        'WIND': 'm/s',
        'PRES': 'hPa',
        'RH': '%',
        'DSWRF': 'W m-2',
        'PRATE': 'mm/day',
        't_local': 'degC',
        'rain': 'mm/day',
    }

    def dataset(fields: dict):
        return prepare_dataset(
            xr.Dataset(
                {
                    name: (
                        ('time', 'latitude', 'longitude'),
                        np.broadcast_to(
                            np.broadcast_to(value, (4,))[:, None, None], (4, 2, 2)
                        ).astype(np.float64),
                        {'units': units[name]},
                    )
                    for name, value in fields.items()
                },
                coords=coords,
            ),
            crs='EPSG:4326',
        )

    write_batch(root.store, 'daily', dataset(values))
    regional = {'t_local': [19, np.nan, 19, 19], 'rain': [12, np.nan, 0.25, 1]}
    for key in extras:
        path = 'extras/' + key
        write_batch(root.store, path, dataset({key: regional[key]}))
    return root


def read_weather(root: zarr.Group, **kwargs):
    return get_weather_data(
        store=root.store,
        latitude=50.8,
        longitude=4.3,
        altitude=100,
        start=date(2020, 2, 28),
        end=date(2020, 3, 2),
        **kwargs,
    )


@pytest.mark.parametrize(
    ('variables', 'rain', 'et0'),
    [
        ({}, DAILY_RAIN, DAILY_ET0),
        ({'TMP': 't_local'}, DAILY_RAIN, LOCAL_ET0),
        ({'PRATE': 'rain'}, LOCAL_RAIN, DAILY_ET0),
        ({'TMP': 't_local', 'PRATE': 'rain'}, LOCAL_RAIN, LOCAL_ET0),
    ],
    ids=['raw', 'temperature-only', 'precipitation-only', 'both-regional'],
)
def test_adapter_selects_independent_inputs_from_readonly_store(
    tmp_path: Path, variables: dict, rain: tuple, et0: tuple
):
    weather_store(tmp_path, tuple(variables.values()))
    readonly = zarr.open_group(get_store(tmp_path / 'weather'), mode='r')
    actual = read_weather(readonly, variables=variables)
    assert actual.dtype.names == ('tmin', 'tmax', 'pr', 'et0')
    np.testing.assert_array_equal(actual.pr, rain)
    np.testing.assert_allclose(actual.tmin, 12.3, atol=1e-6, rtol=0)
    np.testing.assert_allclose(actual.tmax, 21.5, atol=1e-6, rtol=0)
    np.testing.assert_allclose(actual.et0, et0, atol=1e-6, rtol=0)


def test_regional_precipitation_nan_does_not_fall_back(regional_weather: zarr.Group):
    regional_weather.get_array('extras/rain/rain')[3] = np.nan
    actual = read_weather(regional_weather, variables={'PRATE': 'rain'})
    assert np.isnan(actual.pr[3])
    assert read_weather(regional_weather).pr[3] == pytest.approx(2)


def test_nonpositive_et0_becomes_nan(regional_weather: zarr.Group):
    # Zero radiation and saturated air give negative net radiation and ET0.
    regional_weather.get_array('daily/DSWRF')[3] = 0
    regional_weather.get_array('daily/RH')[3] = 100
    assert np.isnan(read_weather(regional_weather).et0[3])


@pytest.mark.parametrize(
    ('name', 'message'),
    [('missing', 'Unknown era5 variable'), ('TMP', 'requires mm/day')],
    ids=['unknown-field', 'wrong-units'],
)
def test_adapter_rejects_invalid_precipitation_selection(
    regional_weather: zarr.Group, name: str, message: str
):
    with pytest.raises(ValueError, match=message):
        read_weather(regional_weather, variables={'PRATE': name})


def test_unpublished_rain_does_not_block_standard_precipitation(regional_weather: zarr.Group):
    regional_weather['extras/rain'].attrs['write_state'] = 'writing'
    with pytest.raises(StorageError, match='completed'):
        read_weather(regional_weather, variables={'PRATE': 'rain'})
    np.testing.assert_array_equal(read_weather(regional_weather).pr, DAILY_RAIN)


def test_adapter_can_use_one_array_for_multiple_inputs(regional_weather: zarr.Group):
    actual = read_weather(regional_weather, variables={'TMP': 'TMAX'})
    np.testing.assert_allclose(actual.tmin, 12.3, atol=1e-6, rtol=0)
    np.testing.assert_allclose(actual.tmax, 21.5, atol=1e-6, rtol=0)
    # Same four days with Tmean = Tmax = 21.5 °C.
    np.testing.assert_allclose(
        actual.et0, [1.764751, 1.788359, 1.811414, 1.833928], atol=1e-6, rtol=0
    )
