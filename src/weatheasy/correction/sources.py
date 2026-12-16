"""Coordinate-aware inputs for offline reanalysis bias correction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from weatheasy import const
from weatheasy.storage import open_dataset


if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

    import xarray as xr
    import zarr
    from numpy.typing import NDArray


# Bound the decoded input buffer to 128 MiB or one grid, whichever is larger.
_GRID_BUFFER_BYTES = 128 * 1024**2


class DailyGridReader:
    """Cache one block for chronological reads without crossing a Zarr time chunk."""

    def __init__(self, field: xr.DataArray) -> None:
        self.field = field
        self.chunk = field.encoding['chunks'][field.get_axis_num('time')]
        grid_bytes = field.sizes['latitude'] * field.sizes['longitude'] * field.dtype.itemsize
        self.limit = max(1, _GRID_BUFFER_BYTES // grid_bytes)
        self.start = 0
        self.block: NDArray | None = None

    def read(self, index: int) -> NDArray:
        if self.block is None or not self.start <= index < self.start + len(self.block):
            stop = min(index + self.limit, (index // self.chunk + 1) * self.chunk)
            self.block = None  # Release the previous block before loading the next one.
            self.block = self.field.isel(time=slice(index, stop)).to_numpy()
            self.start = index
        return self.block[index - self.start]


@dataclass(frozen=True)
class Source:
    """Raw grid paths and precipitation rate conversion."""

    name: str
    group_path: str
    correction_path: str
    temp_var: str = 'TMP'
    precip_var: str = 'PRATE'
    precip_to_mm: float = 86400.0
    model_source: Source | None = None
    bbox: tuple[float, float, float, float] | None = None

    @property
    def model(self) -> Source:
        """Source whose trained artifacts correct this one (itself unless borrowed)."""
        return self.model_source or self

    def for_field(self, field: str) -> Source:
        if self.name == 'cfs2' and field == 'RH':
            return replace(self, group_path='reanalysis/pgb')
        return self

    def path(self, root: zarr.Group) -> str:
        return '/'.join(filter(None, (root.path, self.group_path)))

    def corrected_path(self, root: zarr.Group) -> str:
        return '/'.join(filter(None, (root.path, self.correction_path)))

    def with_bbox(self, bounds: Sequence[float] | None) -> Source:
        if bounds is None:
            return self
        if self.name != 'cfs2':
            msg = 'The correction --bbox option is only supported for CFSv2'
            raise ValueError(msg)
        north, west, south, east = bounds
        if not (-90 <= south < north <= 90 and -180 <= west <= 180 and -180 <= east <= 180):
            msg = 'Invalid CFSv2 correction bbox (north, west, south, east)'
            raise ValueError(msg)
        if west == east or (west, east) == (180, -180):
            msg = 'CFSv2 correction bbox must have a positive longitude width'
            raise ValueError(msg)
        return replace(self, bbox=(north, west, south, east))

    def subset(self, ds: xr.Dataset) -> xr.Dataset:
        """Select correction cells in an eastward longitude interval."""
        if self.bbox is None:
            return ds
        north, west, south, east = self.bbox
        ds = ds.sel(latitude=slice(south, north))
        if ds.sizes['latitude'] < 2:
            msg = 'CFSv2 correction bbox must include at least two cells on each axis'
            raise ValueError(msg)
        width = east - west if east >= west else east - west + 360
        if width < 360:
            raw_lons = ds.longitude.to_numpy()
            offsets = (raw_lons - west) % 360
            selected = np.flatnonzero(offsets <= width)
            selected = selected[np.argsort(offsets[selected])]
            lons = west + offsets[selected]
            if len(lons) < 2:
                msg = 'CFSv2 correction bbox must include at least two cells on each axis'
                raise ValueError(msg)
            steps = np.diff(selected)
            if np.any(steps != 1) and not (
                np.all((steps % len(raw_lons)) == 1)
                and np.allclose(np.diff(raw_lons), 360 / len(raw_lons))
            ):
                msg = 'CFSv2 correction bbox selects disconnected longitude intervals'
                raise ValueError(msg)
            lons -= 360 * np.floor((lons[0] + 180) / 360)
            ds = ds.isel(longitude=selected).assign_coords(longitude=lons)
        return ds

    def grid(self, root: zarr.Group) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        with open_dataset(root.store, self.path(root)) as raw:
            ds = self.subset(raw)
            return (
                ds.latitude.to_numpy().astype(np.float32),
                ds.longitude.to_numpy().astype(np.float32),
            )

    def read_day(
        self,
        root: zarr.Group,
        var: str,
        day: date,
        *,
        grid: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Read exactly one committed day and return its actual coordinate axes."""
        with open_dataset(root.store, self.path(root)) as raw:
            stamp = np.datetime64(day)
            if stamp not in raw.time.to_numpy().astype('datetime64[D]'):
                msg = f'{self.name}: {day} is not in the prepared reanalysis'
                raise IndexError(msg)
            if grid is not None:
                lats, lons = grid
                lat_indices, lon_indices = require_grid_indices(
                    raw.latitude.to_numpy(), raw.longitude.to_numpy(), lats, lons
                )
                ds = raw.isel(latitude=lat_indices, longitude=lon_indices)
            else:
                ds = self.subset(raw)
                lats = ds.latitude.to_numpy().astype(np.float32)
                lons = ds.longitude.to_numpy().astype(np.float32)
            return (
                ds[var].sel(time=stamp).to_numpy().astype(np.float32),
                lats,
                lons,
            )


def grid_indices(
    raw_lats: NDArray, raw_lons: NDArray, lats: NDArray[np.float32], lons: NDArray[np.float32]
) -> tuple[NDArray[np.intp], NDArray[np.intp]] | None:
    """Map a target grid to exact source cells, including longitude aliases."""
    raw_lats = raw_lats.astype(np.float32)
    lat_indices = np.minimum(np.searchsorted(raw_lats, lats), len(raw_lats) - 1)
    if not np.array_equal(raw_lats[lat_indices], lats):
        return None

    raw_lons = raw_lons.astype(np.float32).astype(np.float64)
    target = (lons.astype(np.float64) - raw_lons[0]) % 360 + raw_lons[0]
    extended = np.r_[raw_lons, raw_lons[0] + 360]
    right = np.searchsorted(extended, target).clip(1, len(extended) - 1)
    left = right - 1
    nearest = np.where(target - extended[left] <= extended[right] - target, left, right)
    # Aliases shifted by 360 degrees can differ by one float32 rounding step.
    if not np.allclose(extended[nearest], target, rtol=0, atol=np.spacing(np.float32(360))):
        return None
    return lat_indices, nearest % len(raw_lons)


def require_grid_indices(
    raw_lats: NDArray, raw_lons: NDArray, lats: NDArray[np.float32], lons: NDArray[np.float32]
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    indices = grid_indices(raw_lats, raw_lons, lats, lons)
    if indices is None:
        msg = 'Correction climatology grid differs from prepared reanalysis; retrain'
        raise ValueError(msg)
    return indices


ERA5 = Source('era5', 'daily', 'correction')
CFS2 = Source(
    'cfs2',
    'reanalysis/flx',
    'reanalysis/correction',
    precip_to_mm=21600.0,
)
# The forecast has no station-matched history of its own: it is corrected with the
# CFS2 reanalysis models, after interpolation onto the reanalysis grid.
CFS2_FORECAST = Source(
    'cfs2_forecast',
    'forecast/flx',
    const.CFS2_FORECAST_CORRECTION,
    precip_to_mm=21600.0,
    model_source=CFS2,
)
SOURCES: dict[str, Source] = {ERA5.name: ERA5, CFS2.name: CFS2}
FORECASTS: dict[str, Source] = {CFS2.name: CFS2_FORECAST}  # keyed by model source
