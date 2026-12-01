import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from weatheasy.storage import (
    delete_group,
    get_store,
    prepare_dataset,
    remove_group_attr,
    replace_blocks,
    set_group_attrs,
    write_batch,
)


def configured_api(sources: dict):
    pytest.importorskip('fastapi')
    from weatheasy.web import create_app
    from weatheasy.web.config import Settings, SourcesSettings

    return create_app(Settings(sources=SourcesSettings.model_validate(sources), _env_file=None))


def request(app: Any, path: str, **kwargs):
    from starlette.testclient import TestClient

    with TestClient(app) as client:
        return client.get(path, **kwargs)


def test_era5_only_discovery_and_disabled_sources_open_only_enabled_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip('fastapi')
    from starlette.testclient import TestClient
    from zarr.storage import MemoryStore

    from weatheasy.web import repository

    created = []

    def create_store(uri: str, **_kwargs):
        created.append(uri)
        return MemoryStore()

    def reject_store(*_args, **_kwargs):
        pytest.fail('Discovery and disabled sources must not open stores after startup')

    monkeypatch.setattr(repository, 'get_store', create_store)
    app = configured_api({'era5': {'store': str(tmp_path / 'missing.zarr')}})
    assert created == []
    with TestClient(app) as client:
        assert created == [str(tmp_path / 'missing.zarr')]
        monkeypatch.setattr(repository, 'get_store', reject_store)
        variables = client.get('/variables')
        assert variables.status_code == 200
        assert variables.json() == {'era5': {}}
        for source, variable in [('cfs2', 'TMP'), ('cmip6', 'tas')]:
            missing_query = client.get(f'/{source}')
            assert missing_query.status_code == 404
            response = client.get(
                f'/{source}',
                params={
                    'lat': 55,
                    'lon': 37,
                    'begin': '2020-03-01',
                    'end': '2020-03-01',
                    'var': variable,
                },
            )
            assert response.status_code == 404
            assert response.json() == {'detail': 'Not Found'}


def test_http_sources_read_independent_stores(tmp_path: Path):
    sources = {}
    for source, group, variable, value, units in [
        ('era5', 'daily', 'TMP', 11, 'degC'),
        ('cfs2', 'reanalysis/flx', 'TMP', 22, 'degC'),
        ('cmip6', 'tas', 'tas', 280, 'K'),
    ]:
        path = tmp_path / f'{source}.zarr'
        store = get_store(path)
        dataset = xr.Dataset(
            {
                variable: (
                    ('time', 'latitude', 'longitude'),
                    np.full((1, 2, 2), value, np.float32),
                    {'units': units},
                )
            },
            coords={
                'time': [np.datetime64('2020-03-01')],
                'latitude': [55.0, 56.0],
                'longitude': [37.0, 38.0],
            },
        )
        write_batch(store, group, prepare_dataset(dataset, crs='EPSG:4326'))
        if source == 'cfs2':
            set_group_attrs(store, '', updated='2020-03-05')
        sources[source] = {'store': str(path)}

    app = configured_api(sources)
    for source, variable, expected in [
        ('era5', 'TMP', 11),
        ('cfs2', 'TMP', 22),
        ('cmip6', 'tas', 280),
    ]:
        response = request(
            app,
            f'/{source}',
            params={
                'lat': 55,
                'lon': 37,
                'begin': '2020-03-01',
                'end': '2020-03-01',
                'var': variable,
            },
        )
        assert response.status_code == 200, response.text
        assert response.json() == [{variable: expected, 'date': '2020-03-01'}]

    # The downloader withdraws the issue marker while replacing both grids.
    remove_group_attr(get_store(tmp_path / 'cfs2.zarr'), '', 'updated')
    unavailable = request(
        app,
        '/cfs2',
        params={'lat': 55, 'lon': 37, 'begin': '2020-03-01', 'end': '2020-03-01', 'var': 'TMP'},
    )
    assert unavailable.status_code == 503


def test_source_environment_configuration_is_optional_and_lazy(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip('fastapi')
    from weatheasy.web import config, repository

    monkeypatch.setenv('WEATHEASY__SOURCES', '{}')
    monkeypatch.setenv('WEATHEASY__SOURCES__ERA5__STORE', 's3://weather/era5.zarr')
    monkeypatch.delenv('WEATHEASY__SOURCES__CFS2__STORE', raising=False)
    monkeypatch.delenv('WEATHEASY__SOURCES__CMIP6__STORE', raising=False)

    def reject_store(*_args, **_kwargs):
        pytest.fail('Parsing settings must not open stores or require S3 credentials')

    monkeypatch.setattr(repository, 'get_store', reject_store)
    settings = config.Settings(_env_file=None)
    assert settings.sources.cfs2 is None
    assert settings.sources.cmip6 is None
    assert settings.sources.era5 is not None
    assert settings.sources.era5.store == 's3://weather/era5.zarr'


@pytest.mark.parametrize('enabled', [[], ['era5'], ['cfs2'], ['cmip6'], ['era5', 'cmip6']])
def test_only_configured_routes_and_schemas_are_registered(enabled: list[str], tmp_path: Path):
    app = configured_api(
        {source: {'store': str(tmp_path / f'{source}.zarr')} for source in enabled}
    )
    # Schema generation must work before lifespan starts.
    schema = app.openapi()
    expected_paths = {'/variables', '/startupz', '/readyz', '/livez'}
    expected_paths.update(f'/{source}' for source in enabled)
    expected_paths.update(f'/{source}/agroclimate' for source in enabled if source != 'cmip6')
    assert set(schema['paths']) == expected_paths
    if enabled:
        row = schema['components']['schemas']['DataItem']
        assert row['required'] == ['date']
        assert {item['type'] for item in row['additionalProperties']['anyOf']} == {'number', 'null'}
    assert set(request(app, '/variables').json()) == set(enabled)


def test_applications_keep_routes_and_lifespan_state_independent(tmp_path: Path):
    pytest.importorskip('fastapi')
    from starlette.testclient import TestClient

    era5_app = configured_api({'era5': {'store': str(tmp_path / 'era5.zarr')}})
    cmip6_app = configured_api({'cmip6': {'store': str(tmp_path / 'cmip6.zarr')}})
    with TestClient(era5_app) as era5, TestClient(cmip6_app) as cmip6:
        assert set(era5.get('/variables').json()) == {'era5'}
        assert set(cmip6.get('/variables').json()) == {'cmip6'}
        assert era5.get('/cmip6').status_code == 404
        assert cmip6.get('/era5').status_code == 404
        assert set(era5.get('/variables').json()) == {'era5'}


def test_discovery_and_query_follow_publication_repair_and_rebuild(tmp_path: Path):
    pytest.importorskip('fastapi')
    from starlette.testclient import TestClient

    path = tmp_path / 'era5.zarr'
    app = configured_api({'era5': {'store': str(path)}})
    store = get_store(path)
    name = 'индекс "A"'
    params = {'lat': 55, 'lon': 37, 'begin': '2020-03-01', 'end': '2020-03-01', 'var': name}
    daily = prepare_dataset(
        xr.Dataset(
            {
                'TMP': (
                    ('time', 'latitude', 'longitude'),
                    np.full((1, 2, 2), 11, np.float32),
                    {'units': 'degC'},
                )
            },
            coords={
                'time': [np.datetime64('2020-03-01')],
                'latitude': [55, 56],
                'longitude': [37, 38],
            },
        ),
        crs='EPSG:4326',
    )
    regional = daily.copy(deep=True).rename(TMP=name)
    regional.attrs['depends_on'] = ['daily']
    regional[name][:] = 17
    regional[name].attrs.update(long_name='Heat index', long_name_ru='Индекс жары')
    with TestClient(app) as client:
        assert client.get('/variables').json() == {'era5': {}}
        assert client.get('/era5', params=params).status_code == 422
        write_batch(store, 'daily', daily)
        assert set(client.get('/variables').json()['era5']) == {'TMP'}
        assert client.get('/era5', params=params).status_code == 422
        write_batch(store, 'region/north', regional)
        assert client.get('/variables').json()['era5'][name] == {
            'units': 'degC',
            'en': 'Heat index',
            'ru': 'Индекс жары',
        }
        result = client.get('/era5', params={**params, 'var': [name, 'TMP', name]})
        assert json.loads(result.content, object_pairs_hook=list) == [
            [(name, 17), ('TMP', 11), ('date', '2020-03-01')]
        ]

        daily.TMP[:] = 15
        replace_blocks(store, 'daily', [daily], work_dir=tmp_path)
        assert set(client.get('/variables').json()['era5']) == {'TMP'}
        assert client.get('/era5', params=params).status_code == 503
        delete_group(store, 'region/north')
        regional[name][:] = 21
        write_batch(store, 'region/north', regional)
        assert name in client.get('/variables').json()['era5']
        assert client.get('/era5', params=params).json() == [{name: 21, 'date': '2020-03-01'}]


def test_query_rejects_reserved_date_and_group_paths(tmp_path: Path):
    pytest.importorskip('fastapi')
    from starlette.testclient import TestClient

    app = configured_api({'cmip6': {'store': str(tmp_path)}})
    dims = ('time', 'latitude', 'longitude')
    dataset = prepare_dataset(
        xr.Dataset(
            {
                key: (dims, np.full((1, 2, 2), 1, np.float32), {'units': 'K'})
                for key in ('date', 'heat')
            },
            coords={
                'time': [np.datetime64('2020-03-01')],
                'latitude': [55, 56],
                'longitude': [37, 38],
            },
        ),
        crs='EPSG:4326',
    )
    write_batch(get_store(tmp_path), 'region/north', dataset)
    params = {'lat': 55, 'lon': 37, 'begin': '2020-03-01', 'end': '2020-03-01'}
    with TestClient(app) as client:
        assert set(client.get('/variables').json()['cmip6']) == {'heat'}
        for name in ('date', 'region/north', 'region/north/heat', 'tas'):
            result = client.get('/cmip6', params={**params, 'var': name})
            assert result.status_code == 422
        assert client.get('/cmip6', params={**params, 'var': 'heat'}).json() == [
            {'heat': 1, 'date': '2020-03-01'}
        ]
