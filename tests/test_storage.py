from __future__ import annotations

import asyncio
import builtins
import errno
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import zarr
from rasterio import CRS
from zarr.core.sync import sync
from zarr.storage import FsspecStore, LocalStore, MemoryStore, StoreLike

from weatheasy.storage import (
    SCHEMA,
    StorageError,
    _copy_staged,
    delete_group,
    get_store,
    open_dataset,
    prepare_dataset,
    recover_group,
    remove_group_attr,
    replace_blocks,
    select_point,
    set_group_attrs,
    truncate_group,
    write_batch,
    write_batches,
    write_blocks,
)
from weatheasy.util import get_storage


TYPE_CHECKING = False
if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(name='regional_field')
def create_regional_field():
    return field(longitude=(170, 175, -180, -175))


@pytest.fixture(name='tiled_field')
def create_tiled_field():
    values = np.arange(3 * 33 * 34, dtype=np.float32).reshape(3, 33, 34)
    precipitation = values + 10000
    values[1, 32, 33] = np.nan
    return prepare_dataset(
        xr.Dataset(
            {
                'TMP': (('time', 'latitude', 'longitude'), values, {'units': 'K'}),
                'PRATE': (('time', 'latitude', 'longitude'), precipitation, {'units': 'mm/day'}),
            },
            coords={
                'time': np.array(
                    ['2026-01-01', '2026-01-02', '2026-01-03'], dtype='datetime64[ns]'
                ),
                'latitude': np.arange(33),
                'longitude': np.arange(34),
            },
        ),
        crs='EPSG:4326',
    )


def field(
    *,
    latitude: tuple[float, ...] = (55.125, 55.375),
    longitude: tuple[float, ...] = (0.125, 0.375),
    day: str = '2026-01-01',
):
    values = np.arange(len(latitude) * len(longitude), dtype='float32').reshape(
        1, len(latitude), len(longitude)
    )
    ds = xr.Dataset(
        {'TMP': (('time', 'latitude', 'longitude'), values, {'units': 'K'})},
        coords={
            'latitude': list(latitude),
            'longitude': list(longitude),
            'time': [np.datetime64(day)],
        },
    )
    return prepare_dataset(ds, crs='EPSG:4326')


def test_replacement_updates_each_chunk_once_and_preserves_neighbors(
    tiled_field: xr.Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store = MemoryStore()
    write_batch(store, 'daily', tiled_field, time_chunk=2)
    written = []
    original_set = store.set

    async def record(key, value):  # noqa: ANN001
        if key.startswith(('daily/TMP/c/', 'daily/PRATE/c/')):
            written.append(key)
        await original_set(key, value)

    replacement = tiled_field.isel(time=slice(0, 2)).copy(deep=True)
    replacement.TMP.values += 100
    replacement.PRATE.values += 100
    with monkeypatch.context() as patch:
        patch.setattr(store, 'set', record)
        replace_blocks(
            store,
            'daily',
            [replacement.isel(time=slice(i, i + 1)) for i in range(2)],
            work_dir=tmp_path,
        )
    assert len(written) == len(set(written)) == 8
    with open_dataset(store, 'daily') as actual:
        np.testing.assert_array_equal(actual.time, tiled_field.time)
        np.testing.assert_array_equal(actual.TMP[:2], replacement.TMP)
        np.testing.assert_array_equal(actual.PRATE[:2], replacement.PRATE)
        np.testing.assert_array_equal(actual.TMP[2], tiled_field.TMP[2])
        np.testing.assert_array_equal(actual.PRATE[2], tiled_field.PRATE[2])


@pytest.mark.parametrize('time_chunk', [1, 2])
def test_replacement_failure_restores_present_and_absent_chunks(
    tiled_field: xr.Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, time_chunk: int
):
    from weatheasy import storage

    store = MemoryStore()
    original = tiled_field.copy(deep=True)
    original.TMP.values[1] = np.nan
    original.PRATE.values[1] = np.nan
    write_batch(store, 'daily', original, time_chunk=time_chunk)
    replacement = tiled_field.isel(time=slice(1, 2))
    original_replace = storage._replace_staged

    def fail(array, values, indices):  # noqa: ANN001
        original_replace(array, values, indices)
        msg = 'interrupted replacement'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(storage, '_replace_staged', fail)
        with pytest.raises(OSError, match='interrupted replacement'):
            replace_blocks(store, 'daily', [replacement], work_dir=tmp_path)
    with pytest.raises(StorageError, match='completed'):
        open_dataset(store, 'daily')
    if time_chunk == 2:
        original_set = store.set

        async def fail_restore(key, value):  # noqa: ANN001
            if key.startswith('daily/TMP/c/'):
                msg = 'interrupted restoration'
                raise OSError(msg)
            await original_set(key, value)

        with monkeypatch.context() as patch:
            patch.setattr(store, 'set', fail_restore)
            with pytest.raises(OSError, match='interrupted restoration'):
                recover_group(store, 'daily')
    recover_group(store, 'daily')
    with open_dataset(store, 'daily') as restored:
        np.testing.assert_array_equal(restored.TMP, original.TMP)
        np.testing.assert_array_equal(restored.PRATE, original.PRATE)
    replace_blocks(store, 'daily', [replacement], work_dir=tmp_path)
    with open_dataset(store, 'daily') as repaired:
        np.testing.assert_array_equal(repaired.TMP, tiled_field.TMP)
        np.testing.assert_array_equal(repaired.PRATE, tiled_field.PRATE)
    assert sync(store.is_empty('daily/.replace-backup/'))


def test_interrupted_derived_tail_truncation_preserves_retained_rows(
    tiled_field: xr.Dataset, monkeypatch: pytest.MonkeyPatch
):
    from weatheasy import storage

    store = MemoryStore()
    write_batch(store, 'derived', tiled_field)

    def interrupt(target, count):  # noqa: ANN001
        array = target.get_array('TMP')
        array.resize((count, *array.shape[1:]))
        msg = 'interrupted truncation'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(storage, '_truncate_uncommitted', interrupt)
        with pytest.raises(OSError, match='interrupted truncation'):
            truncate_group(store, 'derived', 2)
    recover_group(store, 'derived')
    with open_dataset(store, 'derived') as retained:
        np.testing.assert_array_equal(retained.time, tiled_field.time[:2])
        np.testing.assert_array_equal(retained.TMP, tiled_field.TMP[:2])
        np.testing.assert_array_equal(retained.PRATE, tiled_field.PRATE[:2])
        assert retained.attrs['committed_length'] == 2


def test_round_trip_metadata_nan_and_direct_xarray(tmp_path: Path):
    ds = field()
    ds.TMP.data[0, 0, 0] = np.nan
    path = tmp_path / 'weather.zarr'
    write_batch(get_store(path), 'ACCESS-CM2/historical/r1i1p1f1', ds, tile_size=2)
    with xr.open_zarr(
        path,
        group='ACCESS-CM2/historical/r1i1p1f1',
        consolidated=True,
        chunks=None,
        decode_coords='all',
    ) as result:
        assert result.attrs['write_state'] == 'complete'
        assert result.rio.crs == ds.rio.crs == CRS.from_epsg(4326)
        assert result.spatial_ref.attrs['grid_mapping_name'] == 'latitude_longitude'
        assert result.spatial_ref.attrs['semi_major_axis'] == 6378137
        assert result.spatial_ref.attrs['inverse_flattening'] == pytest.approx(298.257223563)
        assert result.latitude.attrs['standard_name'] == 'latitude'
        assert result.longitude.attrs['units'] == 'degrees_east'
        assert result.TMP.encoding['grid_mapping'] == 'spatial_ref'
        assert 'GeoTransform' not in result.spatial_ref.attrs
        assert result.TMP.attrs['units'] == 'K'
        np.testing.assert_array_equal(result.time, ds.time)
        np.testing.assert_array_equal(result.latitude, ds.latitude)
        np.testing.assert_array_equal(result.longitude, ds.longitude)
        np.testing.assert_array_equal(result.TMP, ds.TMP)
    root = zarr.open_group(path)
    arr = root.get_array('ACCESS-CM2/historical/r1i1p1f1/TMP')
    assert arr.metadata.zarr_format == 3
    assert arr.metadata.dimension_names == ('time', 'latitude', 'longitude')
    assert arr.chunks == (128, 2, 2)
    # A new process importing only xarray can read the artifact.
    script = """import xarray as xr, sys
x=xr.open_zarr(sys.argv[1],group='ACCESS-CM2/historical/r1i1p1f1',chunks=None,consolidated=True,decode_coords='all')
assert x.TMP.sel(latitude=55.375,longitude=0.375).item()==3
assert 'weatheasy' not in sys.modules
"""
    subprocess.run([sys.executable, '-c', script, str(path)], check=True)  # noqa: S603


def test_append_refreshes_consolidated_shape_and_commit_marker():
    store = MemoryStore()
    write_batch(store, 'forecast/flx', field())
    write_batch(store, 'forecast/flx', field(day='2026-01-02'))
    with xr.open_zarr(
        store, group='forecast/flx', consolidated=True, chunks=None, decode_coords='all'
    ) as ds:
        assert ds.sizes['time'] == ds.attrs['committed_length'] == 2
        assert ds.attrs['write_state'] == 'complete'
        np.testing.assert_array_equal(
            ds.time, np.array(['2026-01-01', '2026-01-02'], dtype='datetime64[ns]')
        )
        assert ds.TMP.isel(time=1, latitude=1, longitude=1).item() == 3


@pytest.mark.parametrize('group', ['', 'forecast/flx'])
def test_attribute_update_refreshes_consolidated_metadata(group: str):
    store = MemoryStore()
    write_batch(store, 'forecast/flx', field())
    set_group_attrs(store, group, description='original')

    set_group_attrs(store, group, description='updated')

    root = zarr.open_group(store, use_consolidated=True)
    target = root[group] if group else root
    assert target.attrs['description'] == 'updated'


def test_readiness_removal_refreshes_consolidated_metadata():
    store = MemoryStore()
    write_batch(store, 'forecast/flx', field())
    set_group_attrs(store, '', updated='2026-01-02')
    assert zarr.open_group(store, use_consolidated=True).attrs['updated'] == '2026-01-02'

    remove_group_attr(store, '', 'updated')

    assert 'updated' not in zarr.open_group(store, use_consolidated=True).attrs


def test_group_deletion_refreshes_consolidated_metadata_and_preserves_other_groups():
    store = MemoryStore()
    write_batch(store, 'forecast/flx', field())
    write_batch(store, 'reanalysis/pgb', field())
    assert 'forecast/flx' in zarr.open_group(store, use_consolidated=True)

    delete_group(store, 'forecast')

    root = zarr.open_group(store, use_consolidated=True)
    assert 'forecast' not in root
    assert 'reanalysis/pgb' in root
    with xr.open_zarr(store, group='reanalysis/pgb', consolidated=True, chunks=None) as ds:
        assert ds.TMP.isel(time=0, latitude=1, longitude=1).item() == 3


def test_group_recreation_replaces_consolidated_dates():
    store = MemoryStore()
    write_batch(store, 'forecast/flx', field())
    delete_group(store, 'forecast')

    write_batch(store, 'forecast/flx', field(day='2026-01-03'))

    with xr.open_zarr(store, group='forecast/flx', consolidated=True, chunks=None) as ds:
        assert ds.sizes['time'] == 1
        assert ds.time.to_numpy()[0] == np.datetime64('2026-01-03')


def test_point_selection_preserves_cmip6_latitude_orientation():
    ds = field(latitude=(-59.875, -25.125, 55.125, 89.875))
    assert select_point(ds, latitude=55.125, longitude=0.125).TMP.item() == 4
    descending = field(latitude=(89.875, 55.125, -25.125, -59.875))
    assert select_point(descending, latitude=55.125, longitude=0.125).TMP.item() == 2


@pytest.mark.parametrize('longitude', [-180, 180])
def test_global_longitude_seam(longitude: float):
    ds = field(longitude=(0, 90, 180, 270))
    assert select_point(ds, latitude=55.125, longitude=longitude).TMP.item() == 2
    assert select_point(ds, latitude=55.125, longitude=-1).TMP.item() == 0


def test_regional_longitudes_are_normalized(regional_field: xr.Dataset):
    np.testing.assert_allclose(regional_field.longitude, [170, 175, 180, 185])


def test_regional_point_wraps_dateline(regional_field: xr.Dataset):
    assert select_point(regional_field, latitude=55.125, longitude=-175).TMP.item() == 3


@pytest.mark.parametrize(('longitude', 'expected'), [(167.5, 0), (-172.5, 3)])
def test_regional_outer_half_cells_are_included(
    regional_field: xr.Dataset, longitude: float, expected: int
):
    assert select_point(regional_field, latitude=55.125, longitude=longitude).TMP.item() == expected


@pytest.mark.parametrize(
    ('latitude', 'longitude'),
    [(55.125, 160), (55.125, -170), (55.125, 0), (54.99, 175), (55.51, 175)],
)
def test_regional_point_outside_grid_is_rejected(
    regional_field: xr.Dataset, latitude: float, longitude: float
):
    with pytest.raises(StorageError, match='outside'):
        select_point(regional_field, latitude=latitude, longitude=longitude)


def test_nearest_ties_choose_larger_coordinate():
    ds = field()
    selected = select_point(ds, latitude=55.25, longitude=0.25)
    assert selected.latitude.item() == 55.375
    assert selected.longitude.item() == 0.375
    assert selected.TMP.item() == 3


def test_separate_grid_groups_reject_conflicting_append():
    store = MemoryStore()
    flx = field(latitude=(54.7, 55.65), longitude=(0, 0.9375))
    pgb = field(latitude=(54, 55), longitude=(0, 1))
    write_batch(store, 'forecast/flx', flx)
    write_batch(store, 'forecast/pgb', pgb)
    np.testing.assert_array_equal(open_dataset(store, 'forecast/flx').latitude, flx.latitude)
    np.testing.assert_array_equal(open_dataset(store, 'forecast/pgb').latitude, pgb.latitude)
    with pytest.raises(StorageError, match='conflicting'):
        write_batch(store, 'forecast/flx', pgb)


@pytest.mark.parametrize(
    ('day', 'units', 'message'),
    [('2026-01-02', 'K', 'follow'), ('2026-01-03', 'degC', 'conflicting')],
    ids=['duplicate-day', 'changed-units'],
)
def test_conflicting_append_leaves_committed_data_unchanged(day: str, units: str, message: str):
    store = MemoryStore()
    write_batch(store, 'reanalysis/flx', field())
    write_batch(store, 'reanalysis/flx', field(day='2026-01-02'))
    with open_dataset(store, 'reanalysis/flx') as actual:
        committed = actual.load().copy(deep=True)
        np.testing.assert_array_equal(
            actual.time, np.array(['2026-01-01', '2026-01-02'], dtype='datetime64[ns]')
        )
        assert CRS.from_wkt(actual.spatial_ref.attrs['crs_wkt']).to_epsg() == 4326
    changed = field(day=day)
    changed.TMP.attrs['units'] = units
    with pytest.raises(StorageError, match=message):
        write_batch(store, 'reanalysis/flx', changed)
    with open_dataset(store, 'reanalysis/flx') as after:
        xr.testing.assert_identical(after, committed)


def test_failed_append_is_not_published_and_retry_recovers_tail(monkeypatch: pytest.MonkeyPatch):
    store = MemoryStore()
    write_batch(store, 'grid', field())

    def fail_after_partial_write(_self, *_args, **_kwargs):  # noqa: ANN001
        target = zarr.open_group(store).get_group('grid')
        array = target.get_array('TMP')
        array.resize((2, 2, 2))
        array[:] = 999
        # Simulate corruption of the shared chunk, including committed cells.
        msg = 'Simulated interrupted upload'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr('weatheasy.storage._copy_staged', fail_after_partial_write)
        with pytest.raises(OSError, match='interrupted'):
            write_batch(store, 'grid', field(day='2026-01-02'))
        with pytest.raises(StorageError, match='completed'):
            open_dataset(store, 'grid')
        assert zarr.open_group(store).metadata.consolidated_metadata is None
        assert zarr.open_group(store).get_group('grid').attrs['write_state'] == 'writing'
        assert zarr.open_group(store).get_group('grid').attrs['committed_length'] == 1
    retry = field(day='2026-01-02')
    retry.TMP.data += 10
    write_batch(store, 'grid', retry)
    with open_dataset(store, 'grid') as recovered:
        np.testing.assert_array_equal(recovered.TMP, [[[0, 1], [2, 3]], [[10, 11], [12, 13]]])
        np.testing.assert_array_equal(
            recovered.time, np.array(['2026-01-01', '2026-01-02'], dtype='datetime64[ns]')
        )
    with xr.open_zarr(store, group='grid', consolidated=True, chunks=None) as ds:
        assert ds.sizes['time'] == ds.attrs['committed_length'] == 2
        assert ds.attrs['write_state'] == 'complete'


def test_streamed_month_is_published_only_after_iterator_finishes_and_retry_recovers():
    from weatheasy.storage import last_date

    store = MemoryStore()
    write_batch(store, 'grid', field())

    def broken_batches():
        incomplete = field(day='2026-01-02')
        incomplete.TMP.data[:] = 99
        yield incomplete
        assert zarr.open_group(store).get_group('grid').attrs['committed_length'] == 1
        with pytest.raises(StorageError, match='completed'):
            open_dataset(store, 'grid')
        # Represents failure while decoding the next day or publishing its cache.
        msg = 'interrupted before the month is complete'
        raise OSError(msg)

    with pytest.raises(OSError, match='interrupted'):
        write_batches(store, 'grid', broken_batches())
    assert str(last_date(store, 'grid')) == '2026-01-01'
    second, third = field(day='2026-01-02'), field(day='2026-01-03')
    second.TMP.data += 10
    third.TMP.data += 20
    write_batches(store, 'grid', iter([second, third]))
    with open_dataset(store, 'grid') as result:
        np.testing.assert_array_equal(
            result.time, np.arange('2026-01-01', '2026-01-04', dtype='datetime64[D]')
        )
        np.testing.assert_array_equal(
            result.TMP, [[[0, 1], [2, 3]], [[10, 11], [12, 13]], [[20, 21], [22, 23]]]
        )


@pytest.mark.parametrize('time_chunk', [64, 128])
def test_staged_blocks_commit_before_reading_next_day(tmp_path: Path, time_chunk: int):
    store = MemoryStore()

    def days():
        for index in range(257):
            if index and index % 128 == 0:
                with open_dataset(store, 'grid') as saved:
                    assert saved.sizes['time'] == index
                    np.testing.assert_array_equal(saved.TMP[:, 0, 0], np.arange(index))
            dataset = field(day=str(np.datetime64('2026-01-01') + np.timedelta64(index, 'D')))
            dataset.TMP.data[:] = index
            yield dataset

    write_blocks(store, 'grid', days(), work_dir=tmp_path, time_chunk=time_chunk)
    with open_dataset(store, 'grid') as saved:
        assert saved.sizes['time'] == 257
        np.testing.assert_array_equal(saved.TMP[:, 0, 0], np.arange(257))
        np.testing.assert_array_equal(
            saved.time, np.datetime64('2026-01-01') + np.arange(257).astype('timedelta64[D]')
        )


def test_staged_blocks_preserve_fields_and_values_across_spatial_tiles(
    tmp_path: Path, tiled_field: xr.Dataset
):
    store = MemoryStore()
    write_blocks(
        store,
        'grid',
        (tiled_field.isel(time=slice(day, day + 1)) for day in range(3)),
        work_dir=tmp_path,
    )
    with open_dataset(store, 'grid') as saved:
        assert saved.sizes == {'time': 3, 'latitude': 33, 'longitude': 34}
        assert saved.spatial_ref.ndim == 0
        for time, lat, lon, temperature, precipitation in (
            (0, 0, 0, 0, 10000),
            (0, 31, 31, 1085, 11085),
            (0, 31, 32, 1086, 11086),
            (0, 32, 31, 1119, 11119),
            (0, 32, 33, 1121, 11121),
            (1, 0, 0, 1122, 11122),
            (1, 32, 33, np.nan, 12243),
            (2, 32, 33, 3365, 13365),
        ):
            point = saved.isel(time=time, latitude=lat, longitude=lon)
            np.testing.assert_allclose(point.TMP, temperature, atol=0, rtol=0)
            np.testing.assert_allclose(point.PRATE, precipitation, atol=0, rtol=0)


@pytest.mark.parametrize('time_chunk', [64, 128])
def test_staged_blocks_append_across_partial_chunk(
    tmp_path: Path, time_chunk: int, tiled_field: xr.Dataset
):
    store = MemoryStore()
    write_blocks(store, 'grid', [tiled_field], work_dir=tmp_path, time_chunk=time_chunk)
    days = np.arange(3, 132)

    def additions():
        for day in days:
            data = tiled_field.isel(time=slice(0, 1)).copy(deep=True)
            data.TMP.data += day
            data.PRATE.data += 2 * day
            yield data.assign_coords(
                time=[np.datetime64('2026-01-01') + np.timedelta64(int(day), 'D')]
            )

    write_blocks(store, 'grid', additions(), work_dir=tmp_path, time_chunk=time_chunk)
    write_blocks(
        store,
        'grid',
        [tiled_field.isel(time=slice(2, 3)).assign_coords(time=[np.datetime64('2026-05-13')])],
        work_dir=tmp_path,
        time_chunk=time_chunk,
    )
    with open_dataset(store, 'grid') as saved:
        xr.testing.assert_equal(saved.isel(time=slice(0, 3)), tiled_field)
        np.testing.assert_array_equal(
            saved.time, np.arange('2026-01-01', '2026-05-14', dtype='datetime64[D]')
        )
        assert saved.attrs['committed_length'] == 133
        np.testing.assert_array_equal(saved.TMP[3:132, 32, 33], 1121 + days)
        np.testing.assert_array_equal(saved.PRATE[3:132, 32, 33], 11121 + 2 * days)
        assert saved.TMP[-1, 32, 33] == 3365


@pytest.mark.parametrize('missing_committed', [False, True])
def test_staged_partial_append_retry_preserves_committed_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiled_field: xr.Dataset,
    *,
    missing_committed: bool,
):
    from weatheasy import storage

    store = MemoryStore()
    before = xr.full_like(tiled_field, np.nan) if missing_committed else tiled_field
    write_blocks(store, 'grid', [before], work_dir=tmp_path)
    addition = tiled_field.copy(deep=True).assign_coords(
        time=np.arange('2026-01-04', '2026-01-07', dtype='datetime64[D]')
    )
    addition.TMP.data += 10
    addition.PRATE.data += 20
    original = storage._copy_staged

    def fail_after_copy(target, staged, count, written):  # noqa: ANN001
        original(target, staged, count, written)
        if 'TMP' in staged:
            # An interrupted chunk upload can damage previously committed cells.
            target.get_array('TMP')[:] = 999
            msg = 'append interrupted'
            raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(storage, '_copy_staged', fail_after_copy)
        with pytest.raises(OSError, match='append interrupted'):
            write_blocks(store, 'grid', [addition], work_dir=tmp_path)
    with pytest.raises(StorageError, match='completed'):
        open_dataset(store, 'grid')
    write_blocks(store, 'grid', [addition], work_dir=tmp_path)
    with open_dataset(store, 'grid') as saved:
        xr.testing.assert_equal(saved, xr.concat([before, addition], dim='time'))


def test_staged_blocks_keep_completed_block_when_next_input_fails(tmp_path: Path):
    store = MemoryStore()

    def days():
        for index in range(128):
            yield field(day=str(np.datetime64('2026-01-01') + np.timedelta64(index, 'D')))
        msg = 'next GRIB failed'
        raise OSError(msg)

    with pytest.raises(OSError, match='next GRIB failed'):
        write_blocks(store, 'grid', days(), work_dir=tmp_path)
    with open_dataset(store, 'grid') as saved:
        assert saved.sizes['time'] == saved.attrs['committed_length'] == 128
        np.testing.assert_array_equal(saved.TMP[:, 1, 1], np.full(128, 3))


def test_staged_block_removes_working_files_when_decoding_fails(tmp_path: Path):
    store = MemoryStore()

    def days():
        yield field()
        assert any(tmp_path.iterdir())
        msg = 'GRIB decoding failed'
        raise OSError(msg)

    with pytest.raises(OSError, match='GRIB decoding failed'):
        write_blocks(store, 'grid', days(), work_dir=tmp_path)
    assert not any(tmp_path.iterdir())


def test_staged_block_removes_working_files_when_zarr_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from weatheasy import storage

    store = MemoryStore()
    original = storage._copy_staged

    def fail_after_copy(target, staged, count, written):  # noqa: ANN001
        original(target, staged, count, written)
        if 'TMP' in staged:
            msg = 'Zarr write failed'
            raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(storage, '_copy_staged', fail_after_copy)
        with pytest.raises(OSError, match='Zarr write failed'):
            write_blocks(store, 'grid', [field()], work_dir=tmp_path)
    assert not any(tmp_path.iterdir())
    with pytest.raises(StorageError, match='completed'):
        open_dataset(store, 'grid')


def test_zarr_read_does_not_import_grib_decoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / 'prepared.zarr'
    store = get_store(path)
    write_batch(store, 'grid', field())
    original = builtins.__import__

    def reject_decoder(name: str, *args, **kwargs):
        if name.split('.', maxsplit=1)[0] in {'cfgrib', 'eccodes'}:
            msg = f'Unexpected decoder import: {name}'
            raise AssertionError(msg)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', reject_decoder)
    assert open_dataset(store, 'grid').TMP.sel(latitude=55.375, longitude=0.375).item() == 3


def test_local_uri_needs_no_s3_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    original = builtins.__import__

    def reject_s3fs(name: str, *args, **kwargs):
        if name == 's3fs':
            msg = 'Local storage must not import s3fs'
            raise AssertionError(msg)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', reject_s3fs)
    path = tmp_path / 'prepared.zarr'
    local = get_store(path)
    from_string = get_store(str(path))
    assert isinstance(local, LocalStore)
    assert isinstance(from_string, LocalStore)
    assert local.root == from_string.root == path


def test_s3_uri_reuses_supplied_filesystem_without_network():
    s3fs = pytest.importorskip('s3fs')
    filesystem = s3fs.S3FileSystem(asynchronous=True)
    weather = get_store('s3://weather-bucket/zarr', filesystem=filesystem)
    archive = get_store('s3://weather-bucket/archive.zarr', filesystem=filesystem)
    assert isinstance(weather, FsspecStore)
    assert isinstance(archive, FsspecStore)
    assert weather.fs is archive.fs is filesystem
    assert weather.path == 'weather-bucket/zarr'
    assert archive.path == 'weather-bucket/archive.zarr'


def test_open_dataset_resolves_s3_uri_for_metadata_and_xarray(
    monkeypatch: pytest.MonkeyPatch,
):
    s3fs = pytest.importorskip('s3fs')
    filesystem = s3fs.S3FileSystem(asynchronous=True)
    seen = []

    def get_group(group: str) -> SimpleNamespace:
        assert group == 'daily'
        return SimpleNamespace(
            attrs={
                'storage_schema': SCHEMA,
                'write_state': 'complete',
                'committed_length': 1,
            }
        )

    def open_group(
        store: StoreLike, *, mode: str, zarr_format: int, use_consolidated: bool
    ) -> SimpleNamespace:
        assert mode == 'r'
        assert zarr_format == 3
        assert use_consolidated is False
        seen.append(store)
        return SimpleNamespace(get_group=get_group)

    def open_zarr(store: StoreLike, *, group: str, **kwargs):
        assert group == 'daily'
        assert kwargs['decode_coords'] == 'all'
        seen.append(store)
        return field()

    monkeypatch.setattr(zarr, 'open_group', open_group)
    monkeypatch.setattr(xr, 'open_zarr', open_zarr)
    store = get_store('s3://weather-bucket/zarr', filesystem=filesystem)
    result = open_dataset(store, 'daily')
    assert result.TMP.sel(latitude=55.375, longitude=0.375).item() == 3
    assert len(seen) == 2
    assert seen[0] is seen[1]
    assert isinstance(seen[0], FsspecStore)
    assert seen[0].fs is filesystem
    assert seen[0].path == 'weather-bucket/zarr'


def test_get_storage_preserves_shared_s3_filesystem(monkeypatch: pytest.MonkeyPatch):
    s3fs = pytest.importorskip('s3fs')
    filesystem = s3fs.S3FileSystem(asynchronous=True)

    def open_group(
        store: StoreLike, *, mode: str, zarr_format: int, use_consolidated: bool
    ) -> StoreLike:
        assert isinstance(store, FsspecStore)
        assert store.fs is filesystem
        assert store.path == 'weather-bucket/zarr'
        assert mode == 'a'
        assert zarr_format == 3
        assert use_consolidated is False
        return store

    monkeypatch.setattr(zarr, 'open_group', open_group)
    result = get_storage('s3://weather-bucket/zarr', filesystem=filesystem)
    assert isinstance(result, FsspecStore)
    assert result.fs is filesystem


@pytest.mark.parametrize('uri', ['s3://', 's3:///without-bucket'])
def test_store_rejects_missing_s3_bucket(uri: str):
    with pytest.raises(StorageError, match='bucket'):
        get_store(uri)


def test_local_store_rejects_s3_filesystem(tmp_path: Path):
    s3fs = pytest.importorskip('s3fs')
    with pytest.raises(StorageError, match='only be used'):
        get_store(tmp_path / 'data', filesystem=s3fs.S3FileSystem(asynchronous=True))


@pytest.mark.parametrize(
    ('group', 'expected'),
    [
        ('daily', 128),
        ('reanalysis/flx', 128),
        ('reanalysis/pgb', 128),
        ('forecast/flx', 64),
        ('forecast/pgb', 64),
        ('derived', 128),
        ('tas', 128),
    ],
)
def test_source_chunk_policy(group: str, expected: int):
    store = MemoryStore()
    dataset = prepare_dataset(
        xr.Dataset(
            {
                'TMP': (
                    ('time', 'latitude', 'longitude'),
                    np.ones((1, 33, 34), np.float32),
                    {'units': 'K'},
                ),
            },
            coords={
                'time': [np.datetime64('2026-01-01')],
                'latitude': np.arange(33),
                'longitude': np.arange(34),
            },
        ),
        crs='EPSG:4326',
    )
    write_batch(store, group, dataset)
    assert zarr.open_group(store).get_group(group).get_array('TMP').chunks == (expected, 32, 32)
    assert zarr.open_group(store).get_group(group).get_array('time').chunks == (1024,)


@pytest.mark.parametrize('staged', [False, True], ids=['batches', 'staged'])
@pytest.mark.parametrize('committed', [1, 1023], ids=['within-chunk', 'across-chunk'])
def test_failed_append_restores_committed_time_chunk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, committed: int, *, staged: bool
):
    store = MemoryStore()
    dates = np.arange(
        np.datetime64('1950-01-01'),
        np.datetime64('1950-01-01') + np.timedelta64(committed + 2, 'D'),
    ).astype('datetime64[ns]')
    history = (
        field().isel(time=np.zeros(committed, dtype=int)).assign_coords(time=dates[:committed])
    )
    addition = field().isel(time=[0, 0]).assign_coords(time=dates[committed:])
    addition.TMP.data[0] += 10
    addition.TMP.data[1] += 20
    write_batch(store, 'daily', history)
    original_copy = _copy_staged

    def append(dataset):  # noqa: ANN001
        if staged:
            write_blocks(store, 'daily', [dataset], work_dir=tmp_path)
        else:
            write_batch(store, 'daily', dataset)

    def corrupt(target, arrays, count, written):  # noqa: ANN001
        original_copy(target, arrays, count, written)
        if 'time' in arrays:
            target.get_array('time')[0] = 0
            msg = 'interrupted after coordinate write'
            raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr('weatheasy.storage._copy_staged', corrupt)
        with pytest.raises(OSError, match='interrupted after coordinate write'):
            append(addition)
    append(addition)
    with open_dataset(store, 'daily') as result:
        np.testing.assert_array_equal(result.time, dates)
        np.testing.assert_array_equal(result.TMP[:committed], history.TMP)
        np.testing.assert_array_equal(result.TMP[-2:], [[[10, 11], [12, 13]], [[20, 21], [22, 23]]])


def test_failed_append_restores_absent_committed_chunk(monkeypatch: pytest.MonkeyPatch):
    store = MemoryStore()
    empty = field()
    empty.TMP.data[:] = np.nan
    write_batch(store, 'grid', empty)

    def corrupt(_self, *_args, **_kwargs):  # noqa: ANN001
        array = zarr.open_group(store).get_group('grid').get_array('TMP')
        array.resize((2, 2, 2))
        array[:] = 123
        msg = 'interrupted'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr('weatheasy.storage._copy_staged', corrupt)
        with pytest.raises(OSError, match='interrupted'):
            write_batch(store, 'grid', field(day='2026-01-02'))
    write_batch(store, 'grid', field(day='2026-01-02'))
    with open_dataset(store, 'grid') as result:
        assert np.isnan(result.TMP[0]).all()
        np.testing.assert_array_equal(result.TMP[1], field().TMP[0])


@pytest.mark.parametrize('restore_array', ['TMP', 'time'])
def test_restore_is_retryable(monkeypatch: pytest.MonkeyPatch, restore_array: str):
    store = MemoryStore()
    write_batch(store, 'grid', field(day='1950-01-01'))

    def corrupt(_self, *_args, **_kwargs):  # noqa: ANN001
        array = zarr.open_group(store).get_group('grid').get_array('TMP')
        array.resize((2, 2, 2))
        array[:] = 123
        msg = 'interrupted append'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr('weatheasy.storage._copy_staged', corrupt)
        with pytest.raises(OSError, match='interrupted append'):
            write_batch(store, 'grid', field(day='1950-01-02'))
    original_set = store.set

    async def fail_restore(key, value):  # noqa: ANN001
        if key.startswith(f'grid/{restore_array}/c/'):
            msg = 'interrupted restore'
            raise OSError(msg)
        await original_set(key, value)

    with monkeypatch.context() as patch:
        patch.setattr(store, 'set', fail_restore)
        with pytest.raises(OSError, match='interrupted restore'):
            write_batch(store, 'grid', field(day='1950-01-02'))
    write_batch(store, 'grid', field(day='1950-01-02'))
    with open_dataset(store, 'grid') as result:
        np.testing.assert_array_equal(result.TMP[0], field().TMP[0])
        np.testing.assert_array_equal(result.TMP[1], field().TMP[0])
        np.testing.assert_array_equal(
            result.time, np.array(['1950-01-01', '1950-01-02'], dtype='datetime64[ns]')
        )


def test_failed_backup_cleanup_does_not_roll_back_committed_append(monkeypatch: pytest.MonkeyPatch):
    store = MemoryStore()
    write_batch(store, 'grid', field())
    original_delete = store.delete_dir

    async def fail_cleanup(prefix):  # noqa: ANN001
        if '.append-backup' in prefix:
            msg = 'interrupted cleanup'
            raise OSError(msg)
        await original_delete(prefix)

    second = field(day='2026-01-02')
    second.TMP.data[:] = 123
    with monkeypatch.context() as patch:
        patch.setattr(store, 'delete_dir', fail_cleanup)
        with pytest.raises(OSError, match='interrupted cleanup'):
            write_batch(store, 'grid', second)
    write_batch(store, 'grid', field(day='2026-01-03'))
    with open_dataset(store, 'grid') as result:
        np.testing.assert_array_equal(result.TMP[0], field().TMP[0])
        np.testing.assert_array_equal(result.TMP[1], 123)
        np.testing.assert_array_equal(result.TMP[2], field().TMP[0])


def test_append_writes_all_days_across_partial_time_chunk_boundary():
    store = MemoryStore()
    write_batch(store, 'daily', field())
    dates = np.arange(np.datetime64('2026-01-02'), np.datetime64('2026-05-12'))
    values = np.arange(1, len(dates) + 1, dtype=np.float32)
    batch = xr.concat([field(day=str(day)) for day in dates], dim='time', join='exact')
    batch.TMP.data[:] = values[:, None, None]
    write_batch(store, 'daily', batch)
    with open_dataset(store, 'daily') as result:
        np.testing.assert_array_equal(result.TMP[0], field().TMP[0])
        np.testing.assert_array_equal(result.TMP[:, 0, 0], np.r_[field().TMP[0, 0, 0], values])
        np.testing.assert_array_equal(result.time[1:], dates.astype('datetime64[ns]'))


@pytest.mark.parametrize('backup', [True, False], ids=['backup', 'write'])
def test_parallel_append_drains_inflight_io_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiled_field: xr.Dataset, *, backup: bool
):
    from weatheasy import storage

    store = MemoryStore()
    history = tiled_field.isel(time=slice(0, 1))
    addition = tiled_field.isel(time=slice(1, None))
    write_blocks(store, 'daily', [history], work_dir=tmp_path)
    original_set = store.set
    prefix = 'daily/.append-backup/' if backup else 'daily/TMP/c/'
    started = []
    finished = []
    both_started = asyncio.Event()

    async def interrupt(key, value):  # noqa: ANN001
        if key.startswith(prefix):
            started.append(key)
            if len(started) == 2:
                both_started.set()
                msg = 'interrupted parallel operation'
                raise OSError(msg)
            await asyncio.wait_for(both_started.wait(), timeout=5)
            await asyncio.sleep(0)
            finished.append(key)
        await original_set(key, value)

    with monkeypatch.context() as patch:
        patch.setattr(storage, '_CHUNK_CONCURRENCY', 2)
        patch.setattr(store, 'set', interrupt)
        with pytest.raises(OSError, match='interrupted parallel operation'):
            write_blocks(store, 'daily', [addition], work_dir=tmp_path)
    assert len(started) == 2
    assert finished == started[:1]
    attrs = storage.group_attrs(store, 'daily')
    assert attrs['committed_length'] == 1
    if backup:
        assert 'append_backup' not in attrs
        assert attrs['write_state'] == 'complete'
    else:
        assert attrs['append_backup']
        assert attrs['write_state'] == 'writing'
    recover_group(store, 'daily')
    with open_dataset(store, 'daily') as saved:
        xr.testing.assert_equal(saved, history)
    write_blocks(store, 'daily', [addition], work_dir=tmp_path)
    with open_dataset(store, 'daily') as saved:
        xr.testing.assert_equal(saved, tiled_field)


@pytest.mark.parametrize('cli', [False, True], ids=['native', 'cli'])
def test_s3_backup_and_restore_use_server_copy_with_store_prefix(
    monkeypatch: pytest.MonkeyPatch, *, cli: bool
):
    from weatheasy import storage

    s3fs = pytest.importorskip('s3fs')
    from weatheasy.locations import Storage

    uri = 's3://weather/nested/daily.zarr/'
    if cli:
        client = Storage(uri)
        store = client.store(uri)
        fs = client.files(uri).fs
    else:
        store = get_store(uri)
        assert isinstance(store, FsspecStore)
        fs = store.fs
    assert isinstance(fs, s3fs.S3FileSystem)
    key = 'daily/TMP/c/0/1/2'
    prefix = 'daily/.append-backup'
    source = f'nested/daily.zarr/{key}'
    saved = f'nested/daily.zarr/{prefix}/{key}'
    objects = {source: b'committed'}

    async def copy(operation: str, *_args, **kwargs):
        assert operation == 'copy_object'
        if cli:
            assert asyncio.get_running_loop() is fs.loop
        assert kwargs['Bucket'] == kwargs['CopySource']['Bucket'] == 'weather'
        objects[kwargs['Key']] = objects[kwargs['CopySource']['Key']]

    monkeypatch.setattr(fs, '_call_s3', copy)
    storage._copy_backup(store, prefix, [key])
    assert objects[saved] == b'committed'
    objects[source] = b'damaged'
    storage._copy_backup(store, prefix, [key], restore=True)
    assert objects[source] == b'committed'
    assert fs.config_kwargs['max_pool_connections'] == storage._CHUNK_CONCURRENCY


def test_s3_backup_falls_back_only_for_unsupported_copy(monkeypatch: pytest.MonkeyPatch):
    from weatheasy import storage

    s3fs = pytest.importorskip('s3fs')
    fs = s3fs.S3FileSystem(asynchronous=True, skip_instance_cache=True)
    store = get_store('s3://weather/data', filesystem=fs)
    key = 'daily/time/c/0'
    prefix = 'daily/.append-backup'
    objects = {f'weather/data/{key}': b'committed'}
    error = errno.EACCES

    async def copy(*_args):
        raise OSError(error, 'copy failed')

    async def read(path: str):
        return objects[path]

    async def write(path: str, value: bytes):
        objects[path] = value

    monkeypatch.setattr(fs, '_copy_basic', copy)
    monkeypatch.setattr(fs, '_cat_file', read)
    monkeypatch.setattr(fs, '_pipe_file', write)
    with pytest.raises(PermissionError):
        storage._copy_backup(store, prefix, [key])
    assert len(objects) == 1
    error = errno.ENOSYS
    storage._copy_backup(store, prefix, [key])
    assert objects[f'weather/data/{prefix}/{key}'] == b'committed'
