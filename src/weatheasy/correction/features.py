"""Shared terrain / geography features for the bias-correction models.

Station training uses native-resolution elevation and local slopes prepared in
advance. Inference reads source-grid mean elevation and slopes of that coarse
surface, prepared separately and shared by both correction models. This module
also contains geography features and standalone terrain interpolation helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np
import xarray as xr


if TYPE_CHECKING:
    from numpy.typing import NDArray
    from zarr.abc.store import Store


class Dem(TypedDict):
    lats: NDArray[np.float32]
    lons: NDArray[np.float32]
    elevation: NDArray[np.float32]
    slope_we: NDArray[np.float32]
    slope_sn: NDArray[np.float32]


def point_distances_km(target: NDArray, reference: NDArray) -> NDArray[np.float64]:
    """Pairwise local distances with longitude scaled at each target latitude."""
    delta_lat = target[:, None, 0] - reference[None, :, 0]
    delta_lon = (target[:, None, 1] - reference[None, :, 1] + 180) % 360 - 180
    return 111.0 * np.hypot(
        delta_lat,
        delta_lon * np.cos(np.deg2rad(target[:, None, 0])),
    )


def load_dem(
    store: Store, *, grid: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
) -> Dem:
    """Load terrain features from a prepared local or S3 Zarr store."""
    with xr.open_zarr(store, consolidated=False, chunks=None, decode_coords='all') as ds:
        if ds.attrs.get('build_status', 'complete') != 'complete':
            msg = 'DEM preparation is incomplete; finish preparation before using it'
            raise ValueError(msg)
        lats = ds['latitude'].to_numpy().astype(np.float32)
        lons = ds['longitude'].to_numpy().astype(np.float32)
        if grid is not None and not (
            np.array_equal(lats, grid[0]) and np.array_equal(lons, grid[1])
        ):
            msg = 'Terrain grid differs from the correction grid; run correction prepare-dem'
            raise ValueError(msg)
        dem: Dem = {
            'lats': lats,
            'lons': lons,
            'elevation': ds['elevation'].to_numpy().astype(np.float32),
            'slope_we': ds['slope_we'].to_numpy().astype(np.float32),
            'slope_sn': ds['slope_sn'].to_numpy().astype(np.float32),
        }
    return dem


def flat_dem(dem: Dem) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Flattened elevation / slope_we / slope_sn for prepared terrain."""
    return (
        dem['elevation'].ravel(),
        dem['slope_we'].ravel(),
        dem['slope_sn'].ravel(),
    )


def seasonal_field(  # noqa: PLR0917
    fields: dict[int, NDArray[np.float32]],
    grid_lats: NDArray,
    grid_lons: NDArray,
    month: int,
    lats: NDArray,
    lons: NDArray,
) -> NDArray[np.float32]:
    """Monthly field interpolated onto the target grid (no-op if grids already match)."""
    field = fields[month]
    if (
        field.shape == (len(lats), len(lons))
        and np.allclose(grid_lats, lats)
        and np.allclose(grid_lons, lons)
    ):
        return field
    da = xr.DataArray(
        field,
        coords={'latitude': grid_lats, 'longitude': grid_lons},
        dims=['latitude', 'longitude'],
    )
    return da.interp(latitude=lats, longitude=lons, method='linear').to_numpy().astype(np.float32)
