"""Discover committed weather fields without reading coordinate or weather chunks.

Each source owns one store. CFS2 groups live under reanalysis/ or forecast/.
A producer publishes floating (time, latitude, longitude) arrays with units,
long_name and long_name_ru. Derived groups declare store-relative input group
paths in depends_on and the root issue date in forecast_updated for forecasts.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

import numpy as np
from zarr import AsyncGroup
from zarr.api.asynchronous import open_group
from zarr.core.sync import sync
from zarr.storage import FsspecStore

from weatheasy import const
from weatheasy.error import BaseValueError, CFS2Error, DateRangeError
from weatheasy.storage import DIMS, StorageError, is_published


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from zarr import AsyncArray
    from zarr.abc.store import Store


class UnknownVariableError(BaseValueError):
    """The selected store does not publish the requested variable."""


@dataclass(frozen=True)
class Field:
    group: str
    name: str
    segment: str
    dimensions: tuple[str, ...]
    units: str
    en: str
    ru: str


@dataclass(frozen=True)
class Region:
    """One native grid and date interval, mapped to the requested result rows."""

    group: str
    segment: str
    variables: list[str]
    rows: list[int]
    first: date
    last: date


@dataclass(frozen=True)
class Catalog:
    """A single metadata snapshot. Refresh it before each new request."""

    source: str
    fields: tuple[Field, ...]
    updated: date | None
    _incomplete: dict[tuple[str, str], str]

    def _segments(self, begin: date, end: date):
        if begin > end:
            raise DateRangeError
        if self.source != 'cfs2':
            yield 'daily', begin, end
            return
        if self.updated is None:
            raise CFS2Error
        boundary = self.updated - const.CFS2_REANALYSIS_LAST_DATE_OFFSET
        if begin < boundary:
            yield 'reanalysis', begin, min(end, boundary - const.ONE_DAY)
        if end >= boundary:
            yield 'forecast', max(begin, boundary), end

    def inputs(
        self,
        roles: Collection[str],
        variables: Mapping[str, str] | None = None,
        *,
        required: bool = True,
    ) -> dict[str, Field]:
        """Match historical inputs to a calculation, checking each physical unit."""
        variables = variables or {}
        unknown = set(variables).difference(roles)
        if unknown:
            msg = f'Unknown input roles: {", ".join(sorted(unknown))}'
            raise UnknownVariableError(msg)
        segment = 'reanalysis' if self.source == 'cfs2' else 'daily'
        available = {field.name: field for field in self.fields if field.segment == segment}
        selected = {}
        for role in roles:
            name = variables.get(role, role)
            field = available.get(name)
            if field is None:
                if path := self._incomplete.get((segment, name)):
                    msg = f'{path} has no completed coordinate-aware dataset'
                    raise StorageError(msg)
                if required or role in variables:
                    msg = f'Unknown {self.source} variable: {name}'
                    raise UnknownVariableError(msg)
                continue
            units = const.daily_attrs(self.source, role)['units']
            if field.units != units:
                msg = f'{role} requires {units}, got {field.units} for {name}'
                raise BaseValueError(msg)
            selected[role] = field
        return selected

    def resolve(self, variables: Sequence[str], begin: date, end: date) -> list[Region]:
        """Resolve only published names. Missing segments leave their result rows empty."""
        by_key = {(field.segment, field.name): field for field in self.fields}
        names = {field.name for field in self.fields}
        regions = []
        for segment, first, last in self._segments(begin, end):
            groups: dict[str, Region] = {}
            for row, name in enumerate(variables):
                key = segment, name
                field = by_key.get(key)
                if field is None:
                    if key in self._incomplete:
                        msg = f'{self._incomplete[key]} has no completed coordinate-aware dataset'
                        raise StorageError(msg)
                    if name not in names:
                        msg = f'Unknown {self.source} variable: {name}'
                        raise UnknownVariableError(msg)
                    continue
                region = groups.setdefault(
                    field.group, Region(field.group, segment, [], [], first, last)
                )
                region.variables.append(name)
                region.rows.append(row)
            regions.extend(groups.values())
        return regions


def catalog(store: Store, source: str | None = None) -> Catalog:
    """Read the current store catalog, inferring the source from its layout if omitted."""
    return sync(catalog_async(store, source))


async def catalog_async(store: Store, source: str | None = None) -> Catalog:
    """Use the root's consolidated index when present, checking live commit markers."""
    root = await open_group(store, mode='r', zarr_format=3)
    if isinstance(store, FsspecStore) and root.metadata.consolidated_metadata is None:
        # Writers withdraw the index during publication. Avoid a recursive S3
        # listing for every request while publication is pending.
        msg = 'Remote weather store has no consolidated metadata'
        raise StorageError(msg)
    groups = {}
    arrays: dict[str, dict[str, AsyncArray]] = defaultdict(dict)
    async for path, node in root.members(max_depth=None):
        if isinstance(node, AsyncGroup):
            groups[path] = node
        else:
            group, _, name = path.rpartition('/')
            arrays[group][name] = node
    if source is None:
        if 'reanalysis' in groups or 'forecast' in groups:
            source = 'cfs2'
        else:
            source = 'era5' if 'daily' in groups else 'cmip6'
    issue = root.attrs.get(const.CFS2_KEY_UPDATED) if source == 'cfs2' else None
    updated = date.fromisoformat(str(issue)) if issue else None
    paths = sorted(path for path in arrays if path in groups)
    if root.metadata.consolidated_metadata is not None:
        # A writer can be interrupted between updating a group and reconsolidating.
        current = await asyncio.gather(*(_live_group(store, path) for path in paths))
        groups.update(zip(paths, current, strict=True))
    return _assemble(source, updated, groups, arrays)


def _assemble(
    source: str,
    updated: date | None,
    groups: dict[str, AsyncGroup | None],
    arrays: dict[str, dict[str, AsyncArray]],
) -> Catalog:
    fields = {}
    incomplete = {}
    for path in sorted(arrays):
        group = groups.get(path)
        if group is None:
            continue
        segment = path.partition('/')[0] if source == 'cfs2' else 'daily'
        if source == 'cfs2' and segment not in ('reanalysis', 'forecast'):
            continue
        if segment == 'forecast' and not _current_forecast(group, updated):
            continue
        committed = is_published(group.attrs) and _valid_grid(group, arrays[path])
        for field in _fields(path, segment, arrays[path]):
            key = segment, field.name
            if not committed:
                incomplete[key] = path
            elif key in fields:
                msg = (
                    f'Ambiguous {source} {segment} variable {field.name} '
                    f'in {fields[key].group} and {path}'
                )
                raise StorageError(msg)
            else:
                fields[key] = field
    return Catalog(source, tuple(fields.values()), updated, incomplete)


async def _live_group(store: Store, path: str) -> AsyncGroup | None:
    try:
        return await open_group(store, path=path, mode='r', zarr_format=3, use_consolidated=False)
    except FileNotFoundError:
        return None


def _current_forecast(group: AsyncGroup, updated: date | None) -> bool:
    issue = group.attrs.get(const.CFS2_KEY_FORECAST_UPDATED)
    return updated is not None and (
        (issue is None and not group.attrs.get('depends_on')) or issue == str(updated)
    )


def _valid_grid(group: AsyncGroup, arrays: dict[str, AsyncArray]) -> bool:
    if any(name not in arrays or arrays[name].metadata.dimension_names != (name,) for name in DIMS):
        return False
    shape = tuple(arrays[name].shape[0] for name in DIMS)
    return (
        shape[0] == group.attrs.get('committed_length')
        and shape[0] > 0
        and all(
            array.shape == shape
            for array in arrays.values()
            if array.metadata.dimension_names == DIMS
        )
    )


def _fields(path: str, segment: str, arrays: dict[str, AsyncArray]):
    auxiliary = {
        ref
        for array in arrays.values()
        for attr in ('ancillary_variables', 'coordinates')
        for ref in str(array.attrs.get(attr, '')).split()
    }
    for name, array in sorted(arrays.items()):
        units = array.attrs.get('units')
        if (
            name in auxiliary
            or array.metadata.dimension_names != DIMS
            or not np.issubdtype(array.dtype, np.floating)
            or not units
        ):
            continue
        en = str(array.attrs.get('long_name') or name)
        ru = str(array.attrs.get('long_name_ru') or en)
        yield Field(path, name, segment, DIMS, str(units), en, ru)
