"""Read prepared weather datasets at a requested point and date range."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from rasterio.coords import BoundingBox

from weatheasy import const
from weatheasy.catalog import catalog
from weatheasy.error import (
    CMIP6DateRangeError,
    CoordsError,
    DateRangeError,
    ERA5DateRangeError,
)
from weatheasy.storage import (
    StorageError,
    open_dataset,
    select_point,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from zarr.abc.store import Store

    from weatheasy.catalog import Catalog, Region


class Coords(NamedTuple):
    latitude: float
    longitude: float


def _query(
    store: Store,
    snapshot: Catalog,
    *,
    begin: date,
    end: date,
    coords: Coords,
    variables: Sequence[str],
) -> NDArray[np.float32]:
    regions = snapshot.resolve(variables, begin, end)
    result = np.full((len(variables), (end - begin).days + 1), np.nan, np.float32)
    for region in regions:
        values = _read_point(store, region, coords)
        offset = (region.first - begin).days
        result[region.rows, offset : offset + values.shape[1]] = values
    return result


def get_cfs2_data(
    *,
    store: Store,
    begin: date,
    end: date,
    coords: Coords,
    variables: Sequence[str],
) -> NDArray[np.float32]:
    """Read daily CFSv2 fields across the reanalysis and forecast boundary."""
    check_date_range(begin, end)
    return _query(
        store, catalog(store, 'cfs2'), begin=begin, end=end, coords=coords, variables=variables
    )


def get_cmip6_data(
    *,
    store: Store,
    begin: date,
    end: date,
    coords: Coords,
    variables: Sequence[str],
) -> NDArray[np.float32]:
    """Read daily CMIP6 fields; precipitation pr is returned in mm/day."""
    check_date_range(begin, end)
    first = date(const.CMIP6_FIRST_YEAR, 1, 1)
    last = date(const.CMIP6_LAST_YEAR, 12, 31)
    for value in (begin, end):
        if not first <= value <= last:
            raise CMIP6DateRangeError(value, first, last)
    return _query(
        store, catalog(store, 'cmip6'), begin=begin, end=end, coords=coords, variables=variables
    )


def get_era5_data(
    *,
    store: Store,
    begin: date,
    end: date,
    coords: Coords,
    variables: Sequence[str],
) -> NDArray[np.float32]:
    """Read completed ERA5 months; precipitation is returned in mm/day."""
    check_date_range(begin, end)
    return read_era5_point(
        store=store,
        snapshot=catalog(store, 'era5'),
        begin=begin,
        end=end,
        coords=coords,
        variables=variables,
    )


def read_era5_point(
    *,
    store: Store,
    snapshot: Catalog,
    begin: date,
    end: date,
    coords: Coords,
    variables: Sequence[str],
) -> NDArray[np.float32]:
    """Read an ERA5 selection using the same metadata snapshot as input validation."""
    # Load the preparation module only when ERA5 data is requested.
    from weatheasy.era5 import available_period  # noqa: PLC0415

    check_date_range(begin, end)
    first, last = available_period(store)
    for value in (begin, end):
        if not first <= value <= last:
            raise ERA5DateRangeError(value, first, last)
    return _query(store, snapshot, begin=begin, end=end, coords=coords, variables=variables)


def _read_point(store: Store, region: Region, coords: Coords) -> NDArray[np.float32]:
    dates = np.arange(
        np.datetime64(region.first), np.datetime64(region.last) + np.timedelta64(1, 'D')
    )
    with open_dataset(store, region.group) as dataset:
        try:
            point = select_point(dataset, latitude=coords.latitude, longitude=coords.longitude)
        except StorageError as err:
            bbox = BoundingBox(
                float(dataset.longitude.min()),
                float(dataset.latitude.min()),
                float(dataset.longitude.max()),
                float(dataset.latitude.max()),
            )
            raise CoordsError(coords, bbox) from err
        # Several input roles may select the same published array.
        selected = point[list(dict.fromkeys(region.variables))].reindex(time=dates).load()
        return np.stack([selected[name].to_numpy() for name in region.variables]).astype(np.float32)


def check_date_range(first: date, last: date) -> None:
    if first > last:
        raise DateRangeError
