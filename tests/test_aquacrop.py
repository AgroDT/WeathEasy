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


def test_et0_array_matches_scalar():
    result = _et0_fao56_for_uccle(t_mean=[16.9, 16.9])
    assert result.shape == (2,)
    np.testing.assert_allclose(result, _et0_fao56_for_uccle())


def test_et0_uses_mean_temperature():
    result = _et0_fao56_for_uccle(t_mean=[16.9, 23])
    assert result[1] != result[0]


def test_et0_preserves_missing_temperature():
    result = _et0_fao56_for_uccle(t_mean=[16.9, np.nan])
    assert np.isfinite(result[0])
    assert np.isnan(result[1])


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


@pytest.mark.parametrize(('rs0', 'rs'), [(0, 0), (1e-15, 22.07)])
def test_et0_handles_negligible_clear_sky_radiation(rs0: float, rs: float):
    assert np.isfinite(_et0_fao56_for_uccle(rs0=rs0, rs=rs))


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
        'DSWRF': 22.07 / 0.0864,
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
    regional = {'t_local': [23, np.nan, 23, 23], 'rain': [12, np.nan, 0.25, 1]}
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
    'extras',
    [(), ('t_local',), ('rain',), ('t_local', 'rain')],
    ids=['raw', 'temperature-only', 'precipitation-only', 'both-regional'],
)
def test_adapter_selects_independent_inputs_from_readonly_store(
    tmp_path: Path,
    extras: tuple[str, ...],
):
    root = weather_store(tmp_path, extras)
    root = zarr.open_group(root.store, mode='r')
    raw = read_weather(root)
    roles = {'t_local': 'TMP', 'rain': 'PRATE'}
    actual = read_weather(root, variables={roles[name]: name for name in extras})
    np.testing.assert_allclose(raw.pr, [8, np.nan, 0, 2], rtol=1e-6)
    np.testing.assert_allclose(actual.pr, [12, np.nan, 0, 1] if 'rain' in extras else raw.pr)
    np.testing.assert_allclose(actual.tmin, 12.3)
    np.testing.assert_allclose(actual.tmax, 21.5)
    assert actual.dtype.names == ('tmin', 'tmax', 'pr', 'et0')
    if 't_local' in extras:
        regional_et0 = _et0_fao56_for_uccle(
            t_mean=23,
            rs0=0.752 * extraterrestrial_radiation(50.8, 59),
        )
        assert actual.et0[0] == pytest.approx(regional_et0)
        assert np.isnan(actual.et0[1])  # Existing regional NaN never falls back to raw.
    else:
        np.testing.assert_allclose(actual.et0, raw.et0)
    # Verify pressure/radiation conversions and leap/month day ordering through real getter.
    expected = _et0_fao56_for_uccle(rs0=0.752 * extraterrestrial_radiation(50.8, [59, 60, 61, 62]))
    np.testing.assert_allclose(raw.et0, np.where(expected > 0, expected, np.nan), rtol=1e-6)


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


def test_adapter_reads_regional_fields_from_store_path(tmp_path: Path):
    weather_store(tmp_path, ('t_local', 'rain'))
    actual = get_weather_data(
        store=get_store(tmp_path / 'weather'),
        variables={'TMP': 't_local', 'PRATE': 'rain'},
        latitude=50.8,
        longitude=4.3,
        altitude=100,
        start=date(2020, 2, 28),
        end=date(2020, 3, 2),
    )
    np.testing.assert_allclose(actual.pr, [12, np.nan, 0, 1])
    assert np.isnan(actual.et0[1])
    assert actual.et0[0] == pytest.approx(
        _et0_fao56_for_uccle(t_mean=23, rs0=0.752 * extraterrestrial_radiation(50.8, 59))
    )


def test_adapter_rejects_unavailable_or_incompatible_inputs(regional_weather: zarr.Group):
    with pytest.raises(ValueError, match='Unknown era5 variable'):
        read_weather(regional_weather, variables={'PRATE': 'missing'})
    with pytest.raises(ValueError, match='requires mm/day'):
        read_weather(regional_weather, variables={'PRATE': 'TMP'})
    regional_weather['extras/rain'].attrs['write_state'] = 'writing'
    with pytest.raises(StorageError, match='completed'):
        read_weather(regional_weather, variables={'PRATE': 'rain'})
    np.testing.assert_allclose(read_weather(regional_weather).pr, [8, np.nan, 0, 2])


def test_adapter_can_use_one_array_for_multiple_inputs(regional_weather: zarr.Group):
    actual = read_weather(regional_weather, variables={'TMP': 'TMAX'})
    np.testing.assert_allclose(actual.tmin, 12.3)
    np.testing.assert_allclose(actual.tmax, 21.5)
    expected = _et0_fao56_for_uccle(
        t_mean=21.5, rs0=0.752 * extraterrestrial_radiation(50.8, [59, 60, 61, 62])
    )
    np.testing.assert_allclose(actual.et0, expected, rtol=1e-6)
