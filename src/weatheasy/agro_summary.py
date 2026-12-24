"""On-demand agroclimate summaries for grid points."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from rasterio.coords import BoundingBox

from weatheasy.aquacrop_adapter import et0_fao56, extraterrestrial_radiation
from weatheasy.catalog import catalog
from weatheasy.error import CoordsError
from weatheasy.query import Coords, check_date_range
from weatheasy.storage import StorageError, open_dataset, select_point


if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import date

    from zarr.abc.store import Store

    from weatheasy.catalog import Field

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


def input_groups(inputs: Mapping[str, Field]) -> dict[str, list[str]]:
    """Read each array once, even if it supplies multiple roles."""
    groups: dict[str, list[str]] = {}
    for field in inputs.values():
        names = groups.setdefault(field.group, [])
        if field.name not in names:
            names.append(field.name)
    return groups


def summary_days(begin: date, end: date) -> np.ndarray:
    check_date_range(begin, end)
    return np.arange(
        np.datetime64(begin), np.datetime64(end) + np.timedelta64(1, 'D'), dtype='datetime64[D]'
    )


def summarize_field(
    field: str, data: np.ndarray, source: str, *, latent: np.ndarray | None = None
) -> dict:
    """Reduce time axis. Missing days invalidate totals and split dry spells."""
    if field == 'PRATE':
        values = data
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


def point_summary(
    store: Store,
    source: str,
    begin: date,
    end: date,
    *,
    latitude: float,
    longitude: float,
    variables: Mapping[str, str] | None = None,
    altitude: float | None = None,
    gdd_base: float | None = None,
) -> dict:
    """Summarize historical fields, optionally mapping roles to published names."""
    days = summary_days(begin, end)
    inputs = catalog(store, source).inputs(METRICS, variables, required=False)
    series = {}
    for path, names in input_groups(inputs).items():
        with open_dataset(store, path) as dataset:
            try:
                point = select_point(dataset, latitude=latitude, longitude=longitude)
            except StorageError as exc:
                bbox = BoundingBox(
                    float(dataset.longitude.min()),
                    float(dataset.latitude.min()),
                    float(dataset.longitude.max()),
                    float(dataset.latitude.max()),
                )
                raise CoordsError(Coords(latitude, longitude), bbox) from exc
            selected = point[names].reindex(time=days)
            for name in names:
                series[name] = selected[name].to_numpy().astype(np.float64, copy=False)
    return summarize_point(
        source,
        days,
        series,
        inputs,
        latitude=latitude,
        altitude=altitude,
        gdd_base=gdd_base,
    )


def summarize_point(
    source: str,
    days: np.ndarray,
    series: dict[str, np.ndarray],
    inputs: Mapping[str, Field],
    *,
    latitude: float,
    altitude: float | None,
    gdd_base: float | None,
) -> dict:
    selected_series = {role: series[field.name] for role, field in inputs.items()}
    values = {}
    provenance = {}
    for field, names in METRICS.items():
        if field not in selected_series:
            values.update(dict.fromkeys(names))
            provenance[field] = 'unavailable'
            continue
        data = selected_series[field]
        provenance[field] = {
            'source': inputs[field].name,
            'days': int(np.isfinite(data).sum()),
        }
        if field == 'PEVPR' and 'LHTFL' not in selected_series:
            values['SWD'] = None
            continue
        result = summarize_field(field, data, source, latent=selected_series.get('LHTFL'))
        values.update(
            {key: float(value) if np.isfinite(value) else None for key, value in result.items()}
        )
    doy = (days - days.astype('datetime64[Y]')).astype(int) + 1
    ra = extraterrestrial_radiation(latitude, doy)
    values['RA_SUM_MJ_M2'] = float(ra.sum())
    if gdd_base is not None:
        gdd = (
            float(growing_degree_days(selected_series, gdd_base))
            if {'TMIN', 'TMAX'}.issubset(selected_series)
            else np.nan
        )
        values['GDD'] = gdd if np.isfinite(gdd) else None
    if altitude is not None:
        fields = {'TMIN', 'TMAX', 'TMP', 'RH', 'WIND', 'PRES', 'DSWRF'}
        et0 = (
            float(mean_et0(selected_series, source, (0.75 + 2e-5 * altitude) * ra))
            if fields.issubset(selected_series)
            else np.nan
        )
        values['ET0_AVG'] = et0 if np.isfinite(et0) else None
    return {'metrics': values, 'coverage': provenance, 'expected_days': len(days)}


def growing_degree_days(series: dict, base: float) -> np.ndarray:
    low, high = series['TMIN'], series['TMAX']
    mean = np.where(low <= high, (low + high) / 2, np.nan)
    return np.sum(np.maximum(mean - base, 0), axis=0)


def mean_et0(series: dict, source: str, rs0: np.ndarray) -> np.ndarray:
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
