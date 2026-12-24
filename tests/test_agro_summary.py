from __future__ import annotations

import json
from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from weatheasy._cli import main
from weatheasy.agro_summary import point_summary
from weatheasy.error import CoordsError
from weatheasy.storage import get_store, prepare_dataset, set_group_attrs, write_batch


if TYPE_CHECKING:
    from pathlib import Path


BEGIN, END = date(2020, 2, 28), date(2020, 3, 1)
DIMS = ('time', 'latitude', 'longitude')


@pytest.fixture(name='daily')
def create_daily():
    return prepare_dataset(
        xr.Dataset(
            {
                'TMP': (DIMS, np.full((3, 2, 2), 5.0), {'units': 'degC'}),
                'PRATE': (DIMS, np.full((3, 2, 2), 2.0), {'units': 'mm/day'}),
            },
            coords={
                'time': np.arange('2020-02-28', '2020-03-02', dtype='datetime64[D]'),
                'latitude': [54.0, 55.0],
                'longitude': [36.0, 37.0],
            },
        ),
        crs='EPSG:4326',
    )


@pytest.fixture(name='era5_path')
def create_era5_path(tmp_path: Path, daily: xr.Dataset):
    path = tmp_path / 'era5.zarr'
    store = get_store(path)
    write_batch(store, 'daily', daily)
    # The query point falls in the opposite corner of the local grid.
    local = daily.copy(deep=True).assign_coords(latitude=[55.0, 56.0], longitude=[37.0, 38.0])
    local = local.rename(TMP='air_local', PRATE='rain_local')
    local.air_local.values[:, 0, 0] = [10.0000001, 15.0000001, 20.0000001]
    local.rain_local.values[:, 0, 0] = 0.5
    write_batch(store, 'regional/north', local[['air_local']])
    write_batch(store, 'regional/gauges', local[['rain_local']].isel(time=[0, 2]))
    return path


def test_point_defaults_keep_standard_fields_and_mark_absent_roles(era5_path: Path):
    result = point_summary(get_store(era5_path), 'era5', BEGIN, END, latitude=55, longitude=37)
    assert result['metrics']['T_AVG'] == 5
    assert result['metrics']['P_SUM'] == 6
    assert result['coverage']['TMP'] == {'source': 'TMP', 'days': 3}
    assert result['coverage']['WIND'] == 'unavailable'
    assert result['metrics']['WIND10_AVG'] is None


def test_cli_selects_named_arrays_on_their_own_grids_and_dates(
    era5_path: Path, capsys: pytest.CaptureFixture
):
    main(
        [
            'agro',
            'point',
            'era5',
            '--store',
            str(era5_path),
            str(BEGIN),
            str(END),
            '55',
            '37',
            '--temperature',
            'air_local',
            '--precipitation',
            'rain_local',
        ],
        configure_logging=False,
    )
    result = json.loads(capsys.readouterr().out)
    assert result['metrics']['T_AVG'] == pytest.approx(15.0000001, abs=1e-12)
    assert result['coverage']['TMP'] == {'source': 'air_local', 'days': 3}
    assert result['coverage']['PRATE'] == {'source': 'rain_local', 'days': 2}
    assert result['expected_days'] == 3
    assert result['metrics']['P_SUM'] is None
    assert result['metrics']['P0_INT'] == 1


def test_point_rejects_outside_selected_grid_even_with_standard_field(era5_path: Path):
    with pytest.raises(CoordsError):
        point_summary(
            get_store(era5_path),
            'era5',
            BEGIN,
            END,
            latitude=54,
            longitude=36,
            variables={'TMP': 'air_local'},
        )


def agro_request(source: str, path: Path, **params):
    pytest.importorskip('fastapi')
    from starlette.testclient import TestClient

    from weatheasy.web import create_app
    from weatheasy.web.config import Settings, SourcesSettings

    sources = SourcesSettings.model_validate({source: {'store': str(path)}})
    with TestClient(create_app(Settings(sources=sources, _env_file=None))) as client:
        return client.get(
            f'/{source}/agroclimate',
            params={'begin': str(BEGIN), 'end': str(END), 'lat': 55, 'lon': 37, **params},
        )


@pytest.mark.parametrize(
    ('params', 'detail'),
    [
        ({'temperature': 'missing'}, 'missing'),
        ({'temperature': 'PRATE'}, 'degC'),
        ({'temperature': 'air_local', 'lat': 54}, 'out of'),
    ],
    ids=['unknown-name', 'wrong-units', 'outside-grid'],
)
def test_api_rejects_unusable_selection_without_fallback(
    era5_path: Path, params: dict, detail: str
):
    response = agro_request('era5', era5_path, **params)
    assert response.status_code == 422
    assert detail in response.json()['detail']


def test_api_keeps_selected_precision_and_missing_days(era5_path: Path):
    response = agro_request('era5', era5_path, temperature='air_local', precipitation='rain_local')
    assert response.status_code == 200
    result = response.json()
    assert result['metrics']['T_AVG'] == pytest.approx(15.0000001, abs=1e-12)
    assert result['metrics']['P_SUM'] is None
    assert result['coverage']['PRATE'] == {'source': 'rain_local', 'days': 2}


def test_cfs2_agro_uses_only_historical_inputs_for_degree_days(tmp_path: Path, daily: xr.Dataset):
    path = tmp_path / 'cfs2.zarr'
    store = get_store(path)
    history = daily.rename(TMP='low')
    history['high'] = (DIMS, np.full((3, 2, 2), 19.0), {'units': 'degC'})
    write_batch(store, 'reanalysis/region', history)
    forecast = history.copy(deep=True)
    forecast.high.values[:] = 30
    write_batch(store, 'forecast/region', forecast)
    set_group_attrs(store, '', updated='2020-03-04')
    response = agro_request('cfs2', path, tmin='low', tmax='high', gdd_base=10)
    assert response.status_code == 200
    result = response.json()
    # Three days at (5 + 19) / 2 = 12 degrees, including the forecast boundary.
    assert result['metrics']['GDD'] == 6
    assert result['coverage']['TMAX'] == {'source': 'high', 'days': 3}
    assert result['metrics']['P_SUM'] == 6


def test_api_keeps_other_metrics_when_soil_water_deficit_lacks_latent_flux(
    tmp_path: Path, daily: xr.Dataset
):
    path = tmp_path / 'era5.zarr'
    write_batch(get_store(path), 'daily', daily.rename(PRATE='PEVPR'))
    response = agro_request('era5', path)
    assert response.status_code == 200
    result = response.json()
    assert result['metrics']['SWD'] is None
    assert result['coverage']['PEVPR'] == {'source': 'PEVPR', 'days': 3}
    assert result['metrics']['T_AVG'] == 5


def test_cli_rejects_reversed_period_before_reading_store(
    tmp_path: Path, capsys: pytest.CaptureFixture
):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                'agro',
                'point',
                'era5',
                '--store',
                str(tmp_path / 'absent.zarr'),
                str(END),
                str(BEGIN),
                '55',
                '37',
            ],
            configure_logging=False,
        )
    assert exc.value.code == 2
    assert 'first date' in capsys.readouterr().err
