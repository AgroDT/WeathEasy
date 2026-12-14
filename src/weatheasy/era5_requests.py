"""Build ERA5-Land requests and stable raw-cache identities without doing I/O."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date

from weatheasy import const


EXTRA = {
    'd2m': '2m_dewpoint_temperature',
    'ssr': 'surface_net_solar_radiation',
    'str': 'surface_net_thermal_radiation',
}


def next_month(value: date) -> date:
    return date(value.year + (value.month == 12), value.month % 12 + 1, 1)


@dataclass(frozen=True)
class Part:
    month: date
    boundary: bool
    request: dict
    required: set[str]
    key: str

    @property
    def filename(self) -> str:
        return f'{self.month:%Y%m}-{self.key}.grib'


def _hourly_parts(first: date, last: date, bbox: tuple) -> list[Part]:
    names = {v.cds_name: v.nc_name for v in const.ERA5_VARS.values() if not v.accumulated}
    names[EXTRA['d2m']] = 'd2m'
    variables = sorted(names)
    return [
        _part(first, last, bbox, variables[offset : offset + 8], names)
        for offset in range(0, len(variables), 8)
    ]


def _accumulated_part(first: date, last: date, bbox: tuple, *, boundary: bool = False) -> Part:
    names = {v.cds_name: v.nc_name for v in const.ERA5_VARS.values() if v.accumulated}
    names.update({EXTRA[name]: name for name in ('ssr', 'str')})
    return _part(first, last, bbox, sorted(names), names, boundary=boundary, accumulated=True)


def month_parts(month: date, bbox: tuple, *, boundary: bool = False) -> list[Part]:
    if boundary:
        return [_accumulated_part(month, month, bbox, boundary=True)]
    last = next_month(month) - const.ONE_DAY
    return [*_hourly_parts(month, last, bbox), _accumulated_part(month, last, bbox)]


def boundary_part(month: date, latest: date, bbox: tuple) -> Part:
    following = next_month(month)
    # Reuse the following month's midnights unless its full request is unavailable.
    last = next_month(following) - const.ONE_DAY
    if last > latest:
        return _accumulated_part(following, following, bbox, boundary=True)
    return _accumulated_part(following, last, bbox)


def period_parts(
    first: date, last: date, latest: date, bbox: tuple
) -> tuple[list[Part], list[Part]]:
    following = next_month(first)
    midnight = last + const.ONE_DAY
    if first.day == 1 and midnight == following:
        return month_parts(first, bbox), [boundary_part(first, latest, bbox)]

    main = _hourly_parts(first, last, bbox)
    first_midnight = first + const.ONE_DAY
    last_in_month = min(midnight, following - const.ONE_DAY)
    if first_midnight <= last_in_month:
        main.append(_accumulated_part(first_midnight, last_in_month, bbox))
    boundary = [boundary_part(first, latest, bbox)] if midnight == following else []
    return main, boundary


def needed_files(first: date, latest: date, bbox: tuple) -> set[str]:
    """Protect pending months and prefetched midnights during working-cache cleanup."""
    # The first unprocessed month may already have prefetched midnights even
    # when its own following midnight is not available yet.
    month = first.replace(day=1)
    needed = {part.filename for part in month_parts(month, bbox)}
    while first < latest:
        last = min(next_month(first), latest) - const.ONE_DAY
        main, boundary = period_parts(first, last, latest, bbox)
        needed.update(part.filename for part in (*main, *boundary))
        first = last + const.ONE_DAY
    return needed


def _part(
    first: date,
    last: date,
    bbox: tuple,
    variables: list[str],
    names: dict[str, str],
    *,
    boundary: bool = False,
    accumulated: bool = False,
) -> Part:
    day = [f'{d:02d}' for d in range(first.day, last.day + 1)]
    time_ = ['00:00'] if accumulated else [f'{h:02d}:00' for h in range(24)]
    request = {
        'variable': variables,
        'year': str(first.year),
        'month': f'{first.month:02d}',
        'day': day,
        'time': time_,
        'area': list(bbox),
        'data_format': 'grib',
        'download_format': 'unarchived',
    }
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:20]
    return Part(first.replace(day=1), boundary, request, {names[name] for name in variables}, key)
