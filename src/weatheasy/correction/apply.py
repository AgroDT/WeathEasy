"""Apply trained models to committed daily reanalysis as an external job."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import numpy as np
import xarray as xr
from xarray.coding.times import decode_cf_datetime

from . import features
from .agro import SeasonalCorrector
from .precip import PrecipCorrector
from .sources import CFS2_FORECAST, grid_indices, require_grid_indices
from .temperature import TemperatureCorrector
from weatheasy import const
from weatheasy.raw_cache import default_work_dir
from weatheasy.storage import (
    delete_group,
    group_attrs,
    group_exists,
    last_date,
    open_dataset,
    prepare_dataset,
    recover_group,
    remove_group_attr,
    set_group_attrs,
    truncate_group,
    write_batch,
    write_batches,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence

    import zarr
    from numpy.typing import NDArray
    from zarr.abc.store import Store

    from .sources import Source
    from weatheasy.file_storage import FileStore


_LOG = logging.getLogger(__name__)
type Corrector = TemperatureCorrector | PrecipCorrector | SeasonalCorrector
_FORECAST_BLOCK = 32  # days per forecast write; half of the forecast time chunk


def selected_models(
    source: Source, artifacts: FileStore, *, only: str | None, has_dem: bool
) -> list[str]:
    candidates = [only] if only else const.CORRECTION_FIELDS
    names = [
        name for name in candidates if artifacts.child(source.name, name).exists('manifest.json')
    ]
    if not names:
        msg = (
            f'{source.name}/{only}: no published model manifest'
            if only
            else f'{source.name}: no published correction models'
        )
        raise ValueError(msg)
    if not has_dem and any(name in ('temp', 'precip') for name in names):
        msg = 'Temperature and precipitation correction require --dem'
        raise ValueError(msg)
    return names


def correct_store(
    source: Source,
    root: zarr.Group,
    artifacts: FileStore,
    dem_store: Store | None = None,
    *,
    only: str | None = None,
    begin: date | None = None,
    end: date | None = None,
) -> dict[str, int]:
    """Apply published models independently on their native reanalysis grids."""
    names = selected_models(source, artifacts, only=only, has_dem=dem_store is not None)
    return apply_selected(source, root, artifacts, dem_store, names, begin=begin, end=end)


def apply_selected(
    source: Source,
    root: zarr.Group,
    artifacts: FileStore,
    dem_store: Store | None,
    names: list[str],
    *,
    begin: date | None = None,
    end: date | None = None,
) -> dict[str, int]:
    if begin is not None and end is not None and begin > end:
        msg = 'Correction begin must not follow end'
        raise ValueError(msg)
    terrain = _terrain_models(source, artifacts, names)
    counts = {}
    for name in names:
        field = const.CORRECTION_FIELDS[name]
        model = terrain.get(name) or SeasonalCorrector.load(
            source.for_field(field), artifacts, field
        )
        counts[name] = _correct_field(
            model.source, root, model, field, dem_store, begin=begin, end=end
        )
        if name in terrain:
            if source.name == 'cfs2':
                counts['forecast_' + name] = _correct_forecast(
                    root, terrain[name], field, dem_store
                )
            if name == 'temp' and 'precip' in terrain:
                terrain['precip'].terrain = terrain['temp'].terrain
    return counts


def _terrain_models(
    source: Source, artifacts: FileStore, names: list[str]
) -> dict[str, TemperatureCorrector | PrecipCorrector]:
    models = {}
    if 'temp' in names:
        models['temp'] = TemperatureCorrector(source, artifacts, None).load_artifacts()
    if 'precip' in names:
        models['precip'] = PrecipCorrector(source, artifacts, None).load_artifacts()
    if len(models) == 2:
        temp = models['temp'].climatology
        precip = models['precip'].climatology
        precip.require_grid(temp.lats, temp.lons)
        keys = ('first_day', 'last_day', 'day_count', 'days_sha256')
        if any(temp.metadata[key] != precip.metadata[key] for key in keys):
            msg = f'{source.name}: models use different raw snapshots; retrain both'
            raise ValueError(msg)
    return models


def _correct_field(  # noqa: C901, PLR0912, PLR0915
    source: Source,
    root: zarr.Group,
    model: Corrector,
    field: str,
    dem_store: Store | None,
    *,
    begin: date | None,
    end: date | None,
) -> int:
    with open_dataset(root.store, source.path(root)) as raw:
        if field not in raw:
            msg = f'{source.path(root)}: daily source field {field} is absent'
            raise ValueError(msg)
        raw_dates = [
            date.fromisoformat(str(value)) for value in raw.time.to_numpy().astype('datetime64[D]')
        ]
        crs = raw.rio.crs
        raw_lats = raw.latitude.to_numpy().astype(np.float32)
        raw_lons = raw.longitude.to_numpy().astype(np.float32)
    raw_first, raw_last = raw_dates[0], raw_dates[-1]
    if end is not None and end > raw_last:
        msg = f'Correction ends after the last committed {source.name} day {raw_last}'
        raise ValueError(msg)
    if begin is not None and begin < raw_first:
        msg = f'Correction begins before the first committed {source.name} day {raw_first}'
        raise ValueError(msg)

    if source.name == 'era5':
        if not isinstance(model, SeasonalCorrector):
            model.climatology.require_grid(raw_lats, raw_lons)
        lats, lons = raw_lats, raw_lons
        raw_rows, raw_cols = np.arange(len(lats)), np.arange(len(lons))
    else:
        if isinstance(model, SeasonalCorrector):
            lats, lons = source.grid(root)
        else:
            lats, lons = model.climatology.lats, model.climatology.lons
        raw_rows, raw_cols = require_grid_indices(raw_lats, raw_lons, lats, lons)
    group_path = f'{source.correction_path}/{field}'
    path = f'{source.corrected_path(root)}/{field}'
    _invalidate_changed_tail(root, group_path)
    rebuild = _requires_rebuild(root, group_path, lats, lons, model.artifact_id, field=field)
    if rebuild:
        _LOG.warning(
            '%s correction grid is incompatible; rebuilding from %s',
            source.name,
            raw_first,
        )
        frontier = None
        begin = raw_first  # Old progress no longer applies to the recreated arrays.
    else:
        frontier = last_date(root.store, path)

    if frontier is None:
        pending = [
            day
            for day in raw_dates
            if (begin is None or day >= begin) and (end is None or day <= end)
        ]
    else:
        pending = [day for day in raw_dates if day > frontier and (end is None or day <= end)]
        if begin is not None and pending and begin > pending[0]:
            msg = f'Correction cannot skip prepared day {pending[0]} after {frontier}'
            raise ValueError(msg)
    if not pending:
        return 0

    if not isinstance(model, SeasonalCorrector) and model.terrain is None:
        model.terrain = features.load_dem(cast('Store', dem_store), grid=(lats, lons))

    if crs is None:
        msg = f'{source.name} prepared data have no CRS'
        raise ValueError(msg)

    work_dir = default_work_dir()
    work_dir.mkdir(parents=True, exist_ok=True)
    if rebuild:
        delete_group(root.store, path)

    with open_dataset(root.store, source.path(root)) as raw:
        source_group = root.get_group(source.group_path)
        chunk_size = source_group.get_array(field).chunks[0]
        indices = np.flatnonzero(
            np.isin(
                raw.time.to_numpy().astype('datetime64[D]'),
                np.array(pending, dtype='datetime64[D]'),
            )
        )
        for chunk_index in np.unique(indices // chunk_size):
            selected = indices[indices // chunk_size == chunk_index]
            with TemporaryDirectory(prefix='weatheasy-correction-', dir=work_dir) as directory:
                block = raw[field].isel(time=selected)
                shape = (len(selected), len(lats), len(lons))
                inputs = np.memmap(
                    Path(directory) / 'input.raw', mode='w+', dtype=np.float32, shape=shape
                )
                output = np.memmap(
                    Path(directory) / 'output.raw', mode='w+', dtype=np.float32, shape=shape
                )
                _, lat_step, lon_step = source_group.get_array(field).chunks
                lat_chunks, lon_chunks = raw_rows // lat_step, raw_cols // lon_step
                for lat_chunk in np.unique(lat_chunks):
                    rows = np.flatnonzero(lat_chunks == lat_chunk)
                    for lon_chunk in np.unique(lon_chunks):
                        cols = np.flatnonzero(lon_chunks == lon_chunk)
                        inputs[:, rows[:, None], cols] = block.isel(
                            latitude=raw_rows[rows], longitude=raw_cols[cols]
                        ).to_numpy()
                for index, value in enumerate(block.time.to_numpy().astype('datetime64[D]')):
                    day = date.fromisoformat(str(value))
                    output[index] = model.correct_grid(day, inputs[index], lats, lons)['corrected']
                ds = _corrected_dataset(block, lats, lons, output)
                prepared = prepare_dataset(ds, crs=crs)
                prepared.attrs['correction_artifact_id'] = model.artifact_id
                write_batch(root.store, path, prepared)
                del inputs, output, ds, prepared
    return len(pending)


type BlockReader = Callable[[Sequence[str], NDArray[np.intp]], xr.Dataset]


@contextmanager
def open_regridded(
    source: Source,
    root: zarr.Group,
    lats: NDArray[np.float32],
    lons: NDArray[np.float32],
) -> Generator[BlockReader]:
    """Read time blocks of ``source`` on the model grid.

    CFS2 forecasts use the T126 Gaussian grid while the reanalysis models use the
    regular 0.5 degree grid, so differing grids are linearly interpolated.
    Global grids wrap at the longitude seam and use the outer Gaussian rows at the poles.
    """
    with open_dataset(root.store, source.path(root)) as raw:
        source_lats = raw.latitude.to_numpy()
        source_lons = raw.longitude.to_numpy()
        exact = grid_indices(source_lats, source_lons, lats, lons)
        lon_step = 360 / len(source_lons)
        cyclic = np.allclose(np.diff(source_lons), lon_step)
        lon_origin = float(source_lons[0])
        if cyclic:
            target_lons = (lons.astype(np.float64) - lon_origin) % 360 + lon_origin
        else:
            centre = (lon_origin + source_lons[-1]) / 2
            target_lons = (lons.astype(np.float64) - centre + 180) % 360 + centre - 180
        south, north = source_lats[0], source_lats[-1]
        # Gaussian centres stop short of the poles. The outside centres still
        # represent the polar caps on a global grid.
        covers_poles = (
            cyclic
            and south - (source_lats[1] - south) <= -90
            and north + (north - source_lats[-2]) >= 90
        )
        target_lats = np.clip(lats, south, north) if covers_poles else lats
        if exact is None:
            _LOG.info(
                '%s: interpolating %dx%d source grid onto %dx%d model grid',
                source.name,
                len(source_lats),
                len(source_lons),
                len(lats),
                len(lons),
            )

        def read(variables: Sequence[str], indices: NDArray[np.intp]) -> xr.Dataset:
            block = raw[list(variables)].isel(time=indices)
            if exact is not None:
                rows, cols = exact
                return (
                    block.isel(latitude=rows, longitude=cols)
                    .assign_coords(latitude=lats, longitude=lons)
                    .load()
                    .astype(np.float32)
                )
            block = block.load()
            if cyclic:
                wrap_column = block.isel(longitude=slice(0, 1)).assign_coords(
                    longitude=[lon_origin + 360]
                )
                block = xr.concat(
                    [block, wrap_column], dim='longitude', data_vars='minimal', coords='minimal'
                )
            result = block.interp(latitude=target_lats, longitude=target_lons, method='linear')
            return result.assign_coords(latitude=lats, longitude=lons).astype(np.float32)

        yield read


def _correct_forecast(
    root: zarr.Group,
    model: TemperatureCorrector | PrecipCorrector,
    field: str,
    dem_store: Store | None,
) -> int:
    """Replace one forecast field when its issue or model changes."""
    source = CFS2_FORECAST
    updated = root.attrs.get(const.CFS2_KEY_UPDATED)
    path = f'{source.corrected_path(root)}/{field}'
    if updated is None or source.group_path not in root:
        _LOG.info('%s: no published forecast to correct', source.name)
        return 0
    artifact_id = model.artifact_id
    lats, lons = model.climatology.lats, model.climatology.lons
    if group_exists(root.store, path):
        attrs = group_attrs(root.store, path)
        if (
            attrs.get(const.CFS2_KEY_FORECAST_UPDATED) == updated
            and attrs.get('correction_artifact_id') == artifact_id
        ):
            _LOG.info('%s: correction of the %s forecast is current', source.name, updated)
            return 0
    with open_dataset(root.store, source.path(root)) as raw:
        if field not in raw:
            msg = f'{source.path(root)}: forecast field {field} is absent'
            raise ValueError(msg)
        crs = raw.rio.crs
        days = raw.sizes['time']
    if crs is None:
        msg = f'{source.name} prepared data have no CRS'
        raise ValueError(msg)
    if model.terrain is None:
        model.terrain = features.load_dem(cast('Store', dem_store), grid=(lats, lons))
    delete_group(root.store, path)

    def blocks(read: BlockReader) -> Iterator[xr.Dataset]:
        for start in range(0, days, _FORECAST_BLOCK):
            block = read((field,), np.arange(start, min(start + _FORECAST_BLOCK, days)))[field]
            raw = block.to_numpy()
            output = np.empty_like(raw)
            for index, value in enumerate(block.time.to_numpy().astype('datetime64[D]')):
                day = date.fromisoformat(str(value))
                output[index] = model.correct_grid(day, raw[index], lats, lons)['corrected']
            ds = _corrected_dataset(block, lats, lons, output)
            prepared = prepare_dataset(ds, crs=crs)
            prepared.attrs['correction_artifact_id'] = artifact_id
            yield prepared

    with open_regridded(source, root, lats, lons) as read:
        write_batches(root.store, path, blocks(read))
    set_group_attrs(root.store, path, **{const.CFS2_KEY_FORECAST_UPDATED: str(updated)})
    _LOG.info('%s: corrected %d forecast days issued %s', source.name, days, updated)
    return days


def _corrected_dataset(
    raw: xr.DataArray,
    lats: NDArray[np.float32],
    lons: NDArray[np.float32],
    output: NDArray[np.float32],
) -> xr.Dataset:
    units = 'mm/day' if raw.name == 'PRATE' else raw.attrs['units']
    return xr.Dataset(
        {f'{raw.name}_corr': (('time', 'latitude', 'longitude'), output, {'units': units})},
        coords={'time': raw.time, 'latitude': lats, 'longitude': lons},
    )


def _invalidate_changed_tail(root: zarr.Group, group_path: str) -> None:
    path = '/'.join(filter(None, (root.path, group_path)))
    if not group_exists(root.store, path):
        return
    attrs = group_attrs(root.store, path)
    changed = attrs.get('source_changed_from')
    if changed is None:
        return
    recover_group(root.store, path)
    group = root.get_group(group_path)
    count = int(cast('int', group.attrs['committed_length']))
    keep = 0
    if count:
        time = group.get_array('time')
        dates = decode_cf_datetime(
            time[:count], cast('str', time.attrs['units']), cast('str', time.attrs['calendar'])
        )
        keep = int(np.searchsorted(dates, np.datetime64(str(changed))))
    truncate_group(root.store, path, keep)
    remove_group_attr(root.store, path, 'source_changed_from')
    _LOG.info('%s: invalidated correction tail from %s', path, changed)


def _requires_rebuild(
    root: zarr.Group,
    group_path: str,
    lats: np.ndarray,
    lons: np.ndarray,
    artifact_id: str,
    *,
    field: str,
) -> bool:
    if group_path not in root:
        return False
    group = cast('zarr.Group', root[group_path])
    if not group.attrs or not any(group.keys()):
        return False
    if group.attrs.get('correction_artifact_id') != artifact_id:
        return True
    # Inspect even an interrupted append: its published coordinate arrays stay
    # unchanged, and write_batch can recover the uncommitted time tail.
    try:
        with xr.open_zarr(
            root.store,
            group='/'.join(filter(None, (root.path, group_path))),
            consolidated=False,
            chunks=None,
            decode_coords='all',
            zarr_format=3,
        ) as ds:
            return (
                set(ds.data_vars) != {field + '_corr'}
                or not np.array_equal(ds.latitude, lats)
                or not np.array_equal(ds.longitude, lons)
            )
    except (KeyError, ValueError):
        return True
