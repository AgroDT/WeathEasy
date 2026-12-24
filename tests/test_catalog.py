from __future__ import annotations

import asyncio
from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr
import zarr
from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper
from fsspec.implementations.local import LocalFileSystem
from zarr.storage import FsspecStore, MemoryStore

from weatheasy import storage
from weatheasy.catalog import UnknownVariableError, catalog, catalog_async
from weatheasy.storage import (
    StorageError,
    group_attrs,
    open_dataset,
    prepare_dataset,
    recover_group,
    replace_blocks,
    set_group_attrs,
    write_batch,
)


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(name='daily')
def create_daily():
    dims = ('time', 'latitude', 'longitude')
    return prepare_dataset(
        xr.Dataset(
            {'TMP': (dims, np.arange(12, dtype=np.float32).reshape(3, 2, 2), {'units': 'K'})},
            coords={
                'time': np.arange('2026-03-01', '2026-03-04', dtype='datetime64[D]'),
                'latitude': [20, 21],
                'longitude': [10, 11],
            },
        ),
        crs='EPSG:4326',
    )


def test_discovery_uses_metadata_only_and_rejects_non_fields(
    daily: xr.Dataset, monkeypatch: pytest.MonkeyPatch
):
    store = MemoryStore()
    derived = daily.rename(TMP='heat-index')
    derived['heat-index'].attrs.update(
        long_name='Heat index', long_name_ru='Индекс жары', ancillary_variables='uncertainty'
    )
    derived['uncertainty'] = daily.TMP
    write_batch(store, 'experimental/local', derived)
    original_get = MemoryStore.get

    async def read_metadata(self: MemoryStore, key: str, *args, **kwargs):
        if not key.endswith('zarr.json'):
            pytest.fail(f'Discovery read a chunk: {key}')
        return await original_get(self, key, *args, **kwargs)

    def unexpected_listing(*_args, **_kwargs):
        pytest.fail('Consolidated discovery must not list prefixes')

    monkeypatch.setattr(MemoryStore, 'get', read_metadata)
    monkeypatch.setattr(MemoryStore, 'list_dir', unexpected_listing)
    snapshot = asyncio.run(catalog_async(store, 'era5'))
    (field,) = snapshot.fields
    assert (field.group, field.name) == ('experimental/local', 'heat-index')
    assert field.dimensions == ('time', 'latitude', 'longitude')
    assert (field.units, field.en, field.ru) == ('K', 'Heat index', 'Индекс жары')
    with pytest.raises(UnknownVariableError, match='experimental/local'):
        snapshot.resolve(['experimental/local'], date(2026, 3, 1), date(2026, 3, 2))


@pytest.mark.parametrize(
    'defect',
    [
        {'write_state': 'writing'},
        {'storage_schema': 'other'},
        {'committed_length': 2},
        {'source_changed_from': '2026-03-02'},
    ],
    ids=['unpublished', 'unknown-schema', 'invalid-length', 'stale-input'],
)
def test_stale_index_cannot_publish_an_invalid_group(daily: xr.Dataset, defect: dict):
    store = MemoryStore()
    write_batch(store, 'daily', daily)
    group = zarr.open_group(store, path='daily', mode='r+', use_consolidated=False)
    group.attrs.update(defect)
    snapshot = catalog(store)
    assert not snapshot.fields
    with pytest.raises(StorageError, match='daily'):
        snapshot.resolve(['TMP'], date(2026, 3, 1), date(2026, 3, 2))


def test_cfs2_resolves_native_segments_and_hides_superseded_issue(daily: xr.Dataset):
    store = MemoryStore()
    write_batch(store, 'reanalysis/region', daily.rename(TMP='index'))
    forecast = daily.rename(TMP='index').assign_coords(longitude=[15, 20])
    forecast.attrs.update(depends_on=['forecast/flx'], forecast_updated='2026-03-05')
    write_batch(store, 'forecast/derived', forecast)
    write_batch(store, 'forecast/flx', daily)
    set_group_attrs(store, '', updated='2026-03-05')
    begin, end = date(2026, 3, 1), date(2026, 3, 3)
    snapshot = catalog(store)
    regions = snapshot.resolve(['TMP', 'index'], begin, end)
    assert [(r.group, r.rows, r.first, r.last) for r in regions] == [
        ('reanalysis/region', [1], begin, begin),
        ('forecast/flx', [0], date(2026, 3, 2), end),
        ('forecast/derived', [1], date(2026, 3, 2), end),
    ]
    set_group_attrs(store, '', updated='2026-03-06')
    (region,) = catalog(store).resolve(['index'], begin, end)
    assert (region.group, region.last) == ('reanalysis/region', date(2026, 3, 2))


def test_ambiguous_names_rejected_within_segment(daily: xr.Dataset):
    store = MemoryStore()
    write_batch(store, 'reanalysis/flx', daily)
    write_batch(store, 'reanalysis/regional', daily)
    with pytest.raises(StorageError, match='Ambiguous cfs2 reanalysis variable TMP'):
        catalog(store)


def test_failed_repair_hides_dependents_until_rebuilt(
    daily: xr.Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store = MemoryStore()
    write_batch(store, 'daily', daily)
    for path, name, dependency in (
        ('regional', 'heat', 'daily'),
        ('risk', 'danger', 'regional'),
        ('independent', 'clouds', 'satellite'),
    ):
        output = daily.rename(TMP=name)
        output.attrs['depends_on'] = [dependency]
        write_batch(store, path, output)
    assert {field.name for field in catalog(store).fields} == {'TMP', 'heat', 'danger', 'clouds'}

    def fail_replacement(*_args):
        msg = 'interrupted before first chunk'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(storage, '_replace_staged', fail_replacement)
        with pytest.raises(OSError, match='interrupted before first chunk'):
            replace_blocks(store, 'daily', [daily.isel(time=slice(1, 2))], work_dir=tmp_path)
    for path in ('regional', 'risk'):
        assert group_attrs(store, path)['source_changed_from'] == '2026-03-02'
    recover_group(store, 'daily')
    recover_group(store, 'regional')
    with pytest.raises(StorageError):
        open_dataset(store, 'regional')
    assert {field.name for field in catalog(store).fields} == {'TMP', 'clouds'}

    for index in (2, 0):
        replace_blocks(
            store, 'daily', [daily.isel(time=slice(index, index + 1))], work_dir=tmp_path
        )
        expected = '2026-03-02' if index == 2 else '2026-03-01'
        for path in ('regional', 'risk'):
            assert group_attrs(store, path)['source_changed_from'] == expected


def test_unconsolidated_store_uses_local_fallback_without_remote_listing(
    daily: xr.Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store = storage.get_store(tmp_path)
    write_batch(store, 'daily', daily)
    root = zarr.open_group(store, mode='r+', use_consolidated=False)
    root.update_attributes({})
    assert [field.name for field in catalog(store).fields] == ['TMP']

    def unexpected_listing(*_args, **_kwargs):
        pytest.fail('A missing index must not cause recursive S3 listing')

    remote = FsspecStore(
        fs=AsyncFileSystemWrapper(fs=LocalFileSystem(), asynchronous=True), path=str(tmp_path)
    )
    monkeypatch.setattr(FsspecStore, 'list_dir', unexpected_listing)
    with pytest.raises(StorageError, match='consolidated'):
        catalog(remote)


def test_cli_lists_and_queries_only_published_names(
    daily: xr.Dataset, tmp_path: Path, capsys: pytest.CaptureFixture
):
    from weatheasy._cli import main

    location = str(tmp_path / 'weather.zarr')
    store = storage.get_store(location)
    write_batch(store, 'daily', daily)
    main(['list-vars', '--store', location], configure_logging=False)
    initial = capsys.readouterr().out
    assert 'TMP [K]' in initial
    assert 'heat,index' not in initial

    extra = daily.rename(TMP='heat,index')
    extra['heat,index'].attrs.update(long_name='Heat index', long_name_ru='Индекс жары')
    write_batch(store, 'region/north', extra)
    main(['list-vars', '--store', location], configure_logging=False)
    listing = capsys.readouterr().out
    assert 'heat,index [K]' in listing
    assert 'Индекс жары' in listing
    query = ['query', 'era5', '--store', location, '2026-03-01', '2026-03-02', '21', '11']
    main([*query, 'heat,index'], configure_logging=False)
    assert capsys.readouterr().out == 'DATE,"heat,index"\n2026-03-01,3\n2026-03-02,7\n'
    with pytest.raises(SystemExit) as exc:
        main([*query, 'region/north'], configure_logging=False)
    assert exc.value.code == 2
    assert 'Unknown era5 variable: region/north' in capsys.readouterr().err
