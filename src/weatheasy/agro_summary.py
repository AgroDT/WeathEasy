"""On-demand agroclimate summaries and area-weighted national comparisons."""

from __future__ import annotations

import json
from contextlib import ExitStack
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from affine import Affine
from rasterio.coords import BoundingBox
from rasterio.features import geometry_mask

from weatheasy.aquacrop_adapter import et0_fao56, extraterrestrial_radiation
from weatheasy.error import CoordsError
from weatheasy.query import Coords
from weatheasy.storage import StorageError, group_attrs, group_exists, open_dataset, select_point


if TYPE_CHECKING:
    from datetime import date
    from pathlib import Path

    from zarr.abc.store import Store

MODEL_FIELDS = ('TMIN', 'TMAX', 'WIND', 'RH', 'DPT')
METRICS = {
    'TMIN': ('TMIN_AVG',),
    'TMAX': ('TMAX_AVG',),
    'TMP': ('T_AVG',),
    'RH': ('RH_AVG',),
    'WIND': ('WIND10_AVG', 'WIND2_AVG'),
    'DPT': ('DPT_AVG',),
    'PRES': ('PRESSURE_AVG_KPA',),
    'DSWRF': ('RS_SUM_MJ_M2',),
    'EA': ('EA_AVG_KPA',),
    'LHTFL': ('AET',),
    'PEVPR': ('SWD',),
    'SOILW_0-0.1m': ('SWC',),
    'PRATE': ('P_SUM', 'P_MAX', 'P0_INT'),
}


def paths(source: str, field: str) -> tuple[str, str | None]:
    prefix = '' if source == 'era5' else 'reanalysis/'
    raw = 'daily' if source == 'era5' else prefix + ('pgb' if field == 'RH' else 'flx')
    if field in ('TMP', 'PRATE'):
        return raw, prefix + 'correction'
    if field in MODEL_FIELDS:
        return raw, f'{prefix}agro_correction/{field}'
    return raw, None


def check_correction(path: str, changed: object) -> None:
    if changed:
        msg = f'{path}: stored correction is awaiting a rebuild'
        raise ValueError(msg)


class _Datasets(ExitStack):
    """Keep each dataset open once for the duration of a summary."""

    def __init__(self, store: Store, source: str) -> None:
        super().__init__()
        self.store = store
        self.source = source
        self.raw: dict[str, xr.Dataset] = {}
        self.corrections: dict[str, xr.Dataset | None] = {}

    def pair(self, field: str, *, use_corrected: bool = True):
        raw_path, corrected_path = paths(self.source, field)
        if raw_path not in self.raw:
            self.raw[raw_path] = self.enter_context(open_dataset(self.store, raw_path))
        raw = self.raw[raw_path]
        if field not in raw:
            return None, None
        if not use_corrected or corrected_path is None:
            return raw, None
        if corrected_path not in self.corrections:
            view = None
            if group_exists(self.store, corrected_path):
                attrs = group_attrs(self.store, corrected_path)
                check_correction(corrected_path, attrs.get('source_changed_from'))
                view = self.enter_context(open_dataset(self.store, corrected_path))
            self.corrections[corrected_path] = view
        view = self.corrections[corrected_path]
        return raw, view.get(field + '_corr') if view is not None else None


def summary_days(begin: date, end: date) -> np.ndarray:
    if begin > end:
        msg = 'begin must not follow end'
        raise ValueError(msg)
    return np.arange(
        np.datetime64(begin), np.datetime64(end) + np.timedelta64(1, 'D'), dtype='datetime64[D]'
    )


def _metric(field: str, data: np.ndarray, source: str, *, latent: np.ndarray | None = None) -> dict:
    """Reduce time axis. Missing days invalidate totals and split dry spells."""
    if field == 'PRATE':
        values = data * (86400 if source == 'era5' else 21600)
        current = np.zeros(values.shape[1:], dtype=np.int32)
        longest = current.copy()
        for day in values:
            current = np.where(day < 1, current + 1, 0)
            longest = np.maximum(current, longest)
        longest = np.where(np.isfinite(values).any(axis=0), longest, np.nan)
        return dict(
            zip(
                METRICS[field],
                (
                    np.sum(values, axis=0),
                    np.max(values, axis=0),
                    longest,
                ),
                strict=True,
            )
        )
    if field == 'PEVPR':
        if latent is None:
            msg = 'Soil water deficit requires latent heat flux'
            raise ValueError(msg)
        data = data - latent * (86400 / 2.45e6)
    if field == 'LHTFL':
        data = data * (86400 / 2.45e6)
    if field == 'PRES':
        data = data * (0.1 if source == 'era5' else 0.001)
    if field == 'DSWRF':
        return {METRICS[field][0]: np.sum(data, axis=0) * 0.0864}
    if field == 'SOILW_0-0.1m':
        data = data * 100
    mean = np.mean(data, axis=0)
    if field == 'WIND':
        return {'WIND10_AVG': mean, 'WIND2_AVG': mean * (4.87 / np.log(67.8 * 10 - 5.42))}
    return {METRICS[field][0]: mean}


def _series(field: xr.DataArray, days: np.ndarray, **indexers) -> np.ndarray:
    return field.sel(**indexers).reindex(time=days).to_numpy().astype(np.float64, copy=False)


def _select_series(
    raw: xr.Dataset,
    field: str,
    corrected_field: xr.DataArray | None,
    *,
    latitude: float,
    longitude: float,
) -> tuple[xr.DataArray, dict, bool]:
    try:
        point = select_point(raw, latitude=latitude, longitude=longitude)
    except StorageError as exc:
        bbox = BoundingBox(
            float(raw.longitude.min()),
            float(raw.latitude.min()),
            float(raw.longitude.max()),
            float(raw.latitude.max()),
        )
        raise CoordsError(Coords(latitude, longitude), bbox) from exc
    selected = raw[field]
    indexers = {'latitude': point.latitude.item(), 'longitude': point.longitude.item()}
    if corrected_field is not None:
        try:
            cell = select_point(
                corrected_field.coords.to_dataset(), latitude=latitude, longitude=longitude
            )
        except StorageError:
            corrected_field = None
        else:
            selected = corrected_field
            indexers = {
                'latitude': cell.latitude.item(),
                'longitude': cell.longitude.item(),
            }
    return selected, indexers, corrected_field is not None


def point_summary(
    store: Store,
    source: str,
    begin: date,
    end: date,
    *,
    latitude: float,
    longitude: float,
    corrected: bool = False,
    altitude: float | None = None,
    gdd_base: float | None = None,
) -> dict:
    days = summary_days(begin, end)
    series = {}
    corrected_fields = set()
    with _Datasets(store, source) as datasets:
        for field in METRICS:
            raw, corrected_field = datasets.pair(field, use_corrected=corrected)
            if raw is None:
                continue
            selected, indexers, used_correction = _select_series(
                raw, field, corrected_field, latitude=latitude, longitude=longitude
            )
            series[field] = _series(selected, days, **indexers)
            if used_correction:
                corrected_fields.add(field)
    return summarize_point(
        source,
        days,
        series,
        corrected_fields,
        latitude=latitude,
        altitude=altitude,
        gdd_base=gdd_base,
    )


def summarize_point(
    source: str,
    days: np.ndarray,
    selected_series: dict[str, np.ndarray],
    corrected_fields: set[str],
    *,
    latitude: float,
    altitude: float | None,
    gdd_base: float | None,
) -> dict:
    values = {}
    provenance = {}
    for field, names in METRICS.items():
        if field not in selected_series:
            values.update(dict.fromkeys(names))
            provenance[field] = 'unavailable'
            continue
        data = selected_series[field]
        used_correction = field in corrected_fields
        if field == 'PRATE' and used_correction:
            # The existing corrected precipitation field is already mm/day.
            data = data / (86400 if source == 'era5' else 21600)
        result = _metric(field, data, source, latent=selected_series.get('LHTFL'))
        values.update(
            {key: float(value) if np.isfinite(value) else None for key, value in result.items()}
        )
        provenance[field] = {
            'source': 'corrected' if used_correction else 'original',
            'days': int(np.isfinite(data).sum()),
        }
    doy = (days - days.astype('datetime64[Y]')).astype(int) + 1
    ra = extraterrestrial_radiation(latitude, doy)
    values['RA_SUM_MJ_M2'] = float(ra.sum())
    if gdd_base is not None:
        gdd = (
            float(_gdd(selected_series, gdd_base))
            if {'TMIN', 'TMAX'}.issubset(selected_series)
            else np.nan
        )
        values['GDD'] = gdd if np.isfinite(gdd) else None
    if altitude is not None:
        fields = {'TMIN', 'TMAX', 'TMP', 'RH', 'WIND', 'PRES', 'DSWRF'}
        et0 = (
            float(_et0(selected_series, source, (0.75 + 2e-5 * altitude) * ra))
            if fields.issubset(selected_series)
            else np.nan
        )
        values['ET0_AVG'] = et0 if np.isfinite(et0) else None
    return {'metrics': values, 'coverage': provenance, 'expected_days': len(days)}


def _edges(coordinates: np.ndarray) -> np.ndarray:
    inner = (coordinates[1:] + coordinates[:-1]) * 0.5
    return np.r_[2 * coordinates[0] - inner[0], inner, 2 * coordinates[-1] - inner[-1]]


def _national_mask(lats: np.ndarray, lons: np.ndarray, shapes: list[dict]) -> np.ndarray:
    """Rasterize centre membership on native rows, including Gaussian latitude axes."""
    signed = (lons + 180) % 360 - 180
    order = np.argsort(signed)
    lon_step = float(np.median(np.diff(lons)))
    if not np.allclose(np.diff(lons), lon_step, rtol=0, atol=1e-4):
        msg = 'National comparison requires a regular longitude axis'
        raise ValueError(msg)
    breaks = np.flatnonzero(np.diff(signed[order]) > lon_step + 1e-4) + 1
    mask = np.zeros((len(lats), len(lons)), dtype=bool)
    for indices in np.split(order, breaks):
        for row, lat in enumerate(lats):
            affine = Affine(
                lon_step, 0, float(signed[indices[0]] - lon_step / 2), 0, -0.01, float(lat + 0.005)
            )
            mask[row, indices] = geometry_mask(
                shapes, out_shape=(1, len(indices)), transform=affine, invert=True
            )[0]
    return mask


def _geojson(path: Path) -> list[dict]:
    obj = json.loads(path.read_text(encoding='utf-8-sig'))
    if obj['type'] == 'FeatureCollection':
        shapes = [feature['geometry'] for feature in obj['features']]
    elif obj['type'] == 'Feature':
        shapes = [obj['geometry']]
    else:
        shapes = [obj]
    if not shapes or any(shape['type'] not in ('Polygon', 'MultiPolygon') for shape in shapes):
        msg = 'Boundary must contain WGS84 Polygon or MultiPolygon geometries'
        raise ValueError(msg)
    return shapes


def compare_russia(  # noqa: C901
    store: Store,
    source: str,
    begin: date,
    end: date,
    boundary: Path,
    *,
    dem: Store | None = None,
    gdd_base: float | None = None,
) -> dict:
    """Compare 20-year per-cell summaries and area-weight their paired differences."""
    try:
        anniversary = begin.replace(year=begin.year + 20)
    except ValueError as exc:
        msg = 'Begin must have a valid date at its 20-year anniversary'
        raise ValueError(msg) from exc
    if np.datetime64(end) + np.timedelta64(1, 'D') != np.datetime64(anniversary):
        msg = 'Comparison must cover exactly 20 calendar years, inclusive'
        raise ValueError(msg)
    days = summary_days(begin, end)
    shapes = _geojson(boundary)
    result = {}
    grids = {}
    with _Datasets(store, source) as stack:
        for field, names in METRICS.items():
            raw, corrected = stack.pair(field)
            if raw is None:
                result.update({name: {'status': 'unavailable'} for name in names})
                continue
            lats, lons = raw.latitude.to_numpy(), raw.longitude.to_numpy()
            grid_key = (lats.tobytes(), lons.tobytes())
            if grid_key not in grids:
                mask = _national_mask(lats, lons, shapes)
                area = np.outer(
                    np.diff(np.sin(np.deg2rad(np.clip(_edges(lats), -90, 90)))),
                    np.diff(np.deg2rad(_edges(lons))),
                )
                grids[grid_key] = mask, area
            mask, area = grids[grid_key]
            # weight, weighted original, corrected, difference, squared difference, cells
            totals = {metric: np.zeros(6) for metric in names}
            for row in range(0, len(lats), 8):
                for col in range(0, len(lons), 8):
                    spatial = (slice(row, row + 8), slice(col, col + 8))
                    inside = mask[spatial]
                    if not inside.any():
                        continue
                    coords = {'latitude': lats[spatial[0]], 'longitude': lons[spatial[1]]}
                    before = _series(raw[field], days, **coords)
                    after = before
                    if corrected is not None:
                        aligned = corrected.reindex(
                            latitude=coords['latitude'],
                            longitude=coords['longitude'],
                            method='nearest',
                            tolerance=1e-4,
                        )
                        after = _series(aligned, days)
                        if field == 'PRATE':
                            after /= 86400 if source == 'era5' else 21600
                    latent = _series(raw.LHTFL, days, **coords) if field == 'PEVPR' else None
                    left = _metric(field, before, source, latent=latent)
                    right = _metric(field, after, source, latent=latent)
                    for name, values in left.items():
                        totals[name] += _weighted_delta(values, right[name], inside, area[spatial])
            for name, values in totals.items():
                result[name] = _area_entry(
                    values,
                    mask,
                    area,
                    status='corrected' if corrected is not None else 'original_only',
                )
        result.update(_compound_period(stack, days, shapes, dem=dem, gdd_base=gdd_base))
    return {
        'source': source,
        'begin': str(begin),
        'end': str(end),
        'days': len(days),
        'metrics': result,
    }


def _compound_period(  # noqa: C901
    stack: _Datasets,
    days: np.ndarray,
    shapes: list[dict],
    *,
    dem: Store | None,
    gdd_base: float | None,
) -> dict:
    requested: dict[str, tuple[str, ...]] = {}
    if gdd_base is not None:
        requested['GDD'] = ('TMIN', 'TMAX')
    if dem is not None:
        requested['ET0_AVG'] = ('TMIN', 'TMAX', 'TMP', 'RH', 'WIND', 'PRES', 'DSWRF')
    if not requested:
        return {}

    source = stack.source
    inputs = {}
    for field in sorted(set().union(*requested.values())):
        raw, corrected = stack.pair(field)
        inputs[field] = (raw[field] if raw is not None else None, corrected)
    grid = inputs['TMIN'][0]
    if grid is None:
        return {name: {'status': 'unavailable'} for name in requested}
    lats, lons = grid.latitude.to_numpy(), grid.longitude.to_numpy()
    mask = _national_mask(lats, lons, shapes)
    area = np.outer(
        np.diff(np.sin(np.deg2rad(np.clip(_edges(lats), -90, 90)))),
        np.diff(np.deg2rad(_edges(lons))),
    )
    elevation = None
    if dem is not None:
        dem_ds = stack.enter_context(
            xr.open_zarr(dem, consolidated=False, chunks=None, decode_coords='all')
        )
        if dem_ds.attrs.get('build_status', 'complete') != 'complete':
            msg = 'National ET0 requires a completed prepared DEM'
            raise ValueError(msg)
        elevation = dem_ds['elevation']

    totals = {name: np.zeros(6) for name in requested}
    active = {
        name: fields
        for name, fields in requested.items()
        if all(inputs[field][0] is not None for field in fields)
    }
    for row in range(0, len(lats), 8):
        for col in range(0, len(lons), 8):
            slice_ = (slice(row, row + 8), slice(col, col + 8))
            inside = mask[slice_]
            if not inside.any() or not active:
                continue
            coordinates = {'latitude': lats[slice_[0]], 'longitude': lons[slice_[1]]}
            heights = (
                elevation.reindex(**coordinates, method='nearest', tolerance=1e-4).to_numpy()
                if elevation is not None
                else None
            )
            for name, fields in active.items():
                before, after = _compute_compound_tiles(
                    name,
                    fields,
                    inputs,
                    days,
                    coordinates,
                    source,
                    heights=heights,
                    gdd_base=gdd_base,
                )
                totals[name] += _weighted_delta(before, after, inside, area[slice_])
    return {
        name: _area_entry(
            totals[name],
            mask,
            area,
            status=(
                'unavailable'
                if name not in active
                else 'corrected'
                if any(inputs[field][1] is not None for field in requested[name])
                else 'original_only'
            ),
        )
        for name in requested
    }


def _compute_compound_tiles(  # noqa: PLR0917
    name: str,
    fields: tuple[str, ...],
    inputs: dict,
    days: np.ndarray,
    coords: dict,
    source: str,
    *,
    heights: np.ndarray | None,
    gdd_base: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    original = {}
    updated = {}
    for field in fields:
        raw, corrected = inputs[field]
        if source == 'cfs2' and field == 'RH':
            # RH has its own native grid. A tolerance of half a degree refers
            # to the CDAS PGB grid spacing and avoids extrapolation outside it.
            raw = raw.reindex(**coords, method='nearest', tolerance=0.51)
            if corrected is not None:
                corrected = corrected.reindex(**coords, method='nearest', tolerance=0.51)
        else:
            raw = raw.reindex(**coords, method='nearest', tolerance=1e-4)
            if corrected is not None:
                corrected = corrected.reindex(**coords, method='nearest', tolerance=1e-4)
        original[field] = _series(raw, days)
        updated[field] = original[field] if corrected is None else _series(corrected, days)
    if name == 'GDD':
        if gdd_base is None:
            msg = 'GDD needs a base temperature'
            raise ValueError(msg)
        return _gdd(original, gdd_base), _gdd(updated, gdd_base)

    if heights is None:
        msg = 'National ET0 needs elevation on the weather grid'
        raise ValueError(msg)
    doy = (days - days.astype('datetime64[Y]')).astype(int) + 1
    ra = extraterrestrial_radiation(coords['latitude'][None, :], doy[:, None])
    rs0 = ra[:, :, None] * (0.75 + 2e-5 * heights[None, :, :])
    return _et0(original, source, rs0), _et0(updated, source, rs0)


def _gdd(series: dict, base: float) -> np.ndarray:
    low, high = series['TMIN'], series['TMAX']
    mean = np.where(low <= high, (low + high) / 2, np.nan)
    return np.sum(np.maximum(mean - base, 0), axis=0)


def _et0(series: dict, source: str, rs0: np.ndarray) -> np.ndarray:
    low, high = series['TMIN'], series['TMAX']
    return np.mean(
        et0_fao56(
            t_min=np.where(low <= high, low, np.nan),
            t_max=high,
            t_mean=series['TMP'],
            rh_mean=series['RH'],
            wind=series['WIND'],
            pressure=series['PRES'] * (0.1 if source == 'era5' else 0.001),
            rs=series['DSWRF'] * 0.0864,
            rs0=rs0,
        ),
        axis=0,
    )


def _weighted_delta(
    original: np.ndarray,
    corrected: np.ndarray,
    inside: np.ndarray,
    area: np.ndarray,
) -> tuple:
    valid = inside & np.isfinite(original) & np.isfinite(corrected)
    w = area[valid]
    left, right = original[valid], corrected[valid]
    delta = right - left
    return w.sum(), w @ left, w @ right, w @ delta, w @ (delta**2), valid.sum()


def _area_entry(total: np.ndarray, mask: np.ndarray, area: np.ndarray, *, status: str) -> dict:
    weight, before, after, delta, squares, cells = total
    entry = {
        'status': status,
        'polygon_cells_in_store': int(mask.sum()),
        'compared_cells': int(cells),
    }
    if weight:
        entry.update(raw_mean=before / weight, area_coverage=weight / area[mask].sum())
        if status == 'corrected':
            mean = delta / weight
            entry.update(
                corrected_mean=after / weight,
                difference_mean=mean,
                difference_std=np.sqrt(max(0, squares / weight - mean**2)),
                difference_rmse=np.sqrt(squares / weight),
            )
    return entry
