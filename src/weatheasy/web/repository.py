from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from time import monotonic
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from anyio import CapacityLimiter, fail_after, to_thread

from .reader import PointReader, PointSelection
from weatheasy import const
from weatheasy.catalog import Catalog, UnknownVariableError, catalog_async
from weatheasy.error import (
    CMIP6DateRangeError,
    ERA5DateRangeError,
    S3ImportError,
)
from weatheasy.query import check_date_range
from weatheasy.storage import StorageError, get_store
from weatheasy.web.config import DEFAULT_STORAGE_OPERATION_TIMEOUT, DEFAULT_STORAGE_READ_TIMEOUT


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping

    from numpy.typing import NDArray
    from s3fs import S3FileSystem
    from zarr.abc.store import Store

    from .models import DataQuery, PointLocation


class StorageReadTimeoutError(TimeoutError):
    """The storage operation or query exceeded its budget."""


@dataclass
class ReadRegion:
    selection: PointSelection
    rows: list[int]
    first: date
    last: date


@dataclass
class ReadPlan:
    """Prepared regions assembled into chronological batches for one query."""

    variables: list[str]
    regions: list[ReadRegion]

    async def read(self, first: date, last: date, /) -> NDArray[np.float32]:
        result = np.full((len(self.variables), (last - first).days + 1), np.nan, np.float32)
        for region in self.regions:
            begin, end = max(first, region.first), min(last, region.last)
            if begin > end:
                continue
            values = await region.selection.read(begin, end)
            offset = (begin - first).days
            result[region.rows, offset : offset + values.shape[1]] = values
        return result


class RepositoryFactory:
    """Own one lazy S3 filesystem shared by the stores."""

    __slots__ = ('filesystem', 'operation_timeout', 'read_limiter', 'read_timeout')

    def __init__(
        self,
        read_limiter: CapacityLimiter,
        *,
        read_timeout: float = DEFAULT_STORAGE_READ_TIMEOUT,
        operation_timeout: float = DEFAULT_STORAGE_OPERATION_TIMEOUT,
    ) -> None:
        self.filesystem: S3FileSystem | None = None
        self.read_limiter = read_limiter
        self.read_timeout = read_timeout
        self.operation_timeout = operation_timeout

    def __call__(self, repo_cls: type[WeatherRepository], store: str) -> WeatherRepository:
        return repo_cls(
            get_store(store, filesystem=self._get_filesystem(store)),
            self.read_limiter,
            read_timeout=self.read_timeout,
            operation_timeout=self.operation_timeout,
        )

    def _get_filesystem(self, store: str) -> S3FileSystem | None:
        if not store.startswith('s3://'):
            return None
        if self.filesystem is None:
            try:
                import s3fs  # noqa: PLC0415
            except ImportError as exc:
                raise S3ImportError from exc
            self.filesystem = s3fs.S3FileSystem(asynchronous=True, skip_instance_cache=True)
        return self.filesystem


class WeatherRepository:
    """Read a ready store with the application's shared storage read budget."""

    __slots__ = ('_reader', 'read_limiter', 'read_timeout')

    source: ClassVar[str]

    def __init__(
        self,
        store: Store,
        read_limiter: CapacityLimiter,
        *,
        read_timeout: float = DEFAULT_STORAGE_READ_TIMEOUT,
        operation_timeout: float = DEFAULT_STORAGE_OPERATION_TIMEOUT,
    ) -> None:
        self._reader = PointReader(store, operation_timeout)
        self.read_limiter = read_limiter
        self.read_timeout = read_timeout

    async def read(self, query: DataQuery) -> NDArray[np.float32]:
        """Collect batches for callers that need an in-memory result."""
        return np.concatenate([values async for values in self.stream(query)], axis=1)

    async def agro_summary(
        self,
        query: PointLocation,
        *,
        variables: Mapping[str, str] | None = None,
        altitude: float | None = None,
        gdd_base: float | None = None,
    ) -> dict:
        from weatheasy.agro_summary import (  # noqa: PLC0415
            METRICS,
            input_groups,
            summarize_point,
            summary_days,
        )

        begin, end = query['begin'], query['end']
        check_date_range(begin, end)
        try:
            with fail_after(self.read_timeout):
                async with self.read_limiter:
                    snapshot = await self.catalog()
                    if snapshot is None:
                        msg = f'{self.source} weather store is unavailable'
                        raise StorageError(msg)
                    inputs = snapshot.inputs(METRICS, variables, required=False)
                    series = {}
                    for path, names in input_groups(inputs).items():
                        group = await self._reader.group(path)
                        selection = await self._reader.prepare(group, query['coords'], names)
                        series.update(await selection.read_named(begin, end))
                return await to_thread.run_sync(
                    lambda: summarize_point(
                        self.source,
                        summary_days(begin, end),
                        series,
                        inputs,
                        latitude=query['coords'].latitude,
                        altitude=altitude,
                        gdd_base=gdd_base,
                    ),
                    limiter=self.read_limiter,
                )
        except TimeoutError as exc:
            raise StorageReadTimeoutError from exc

    async def stream(
        self, query: DataQuery, *, batch_days: int = 64
    ) -> AsyncGenerator[NDArray[np.float32]]:
        """Read bounded batches, releasing the slot before yielding to the sender."""
        check_date_range(query['begin'], query['end'])
        if batch_days < 1:
            msg = 'batch_days must be positive'
            raise ValueError(msg)
        remaining = self.read_timeout
        plan = None
        days = (query['end'] - query['begin']).days + 1
        for offset in range(0, days, batch_days):
            first = query['begin'] + const.ONE_DAY * offset
            last = query['begin'] + const.ONE_DAY * (min(offset + batch_days, days) - 1)
            started = monotonic()
            try:
                if remaining <= 0:
                    raise StorageReadTimeoutError
                with fail_after(remaining):
                    async with self.read_limiter:
                        if plan is None:
                            plan = await self._prepare(query)
                        values = await plan.read(first, last)
            except TimeoutError as exc:
                raise StorageReadTimeoutError from exc
            remaining -= monotonic() - started
            if remaining <= 0:
                raise StorageReadTimeoutError
            yield values

    async def catalog(self) -> Catalog | None:
        """Fetch current metadata, allowing a store to be published after startup."""
        try:
            return await self._reader.wait(catalog_async(self._reader.store, self.source))
        except FileNotFoundError:
            return None

    async def _prepare(self, query: DataQuery, /) -> ReadPlan:
        """Resolve the request once, retaining only the selected point and arrays."""
        begin, end = query['begin'], query['end']
        variables = query['variables']
        if self.source == 'cmip6':
            first, last = date(const.CMIP6_FIRST_YEAR, 1, 1), date(const.CMIP6_LAST_YEAR, 12, 31)
            for value in (begin, end):
                if not first <= value <= last:
                    raise CMIP6DateRangeError(value, first, last)

        snapshot = await self.catalog()
        if snapshot is None:
            msg = f'Unknown {self.source} variable: {variables[0]}'
            raise UnknownVariableError(msg)
        resolved = snapshot.resolve(variables, begin, end)
        reader = self._reader
        daily = times = None
        if self.source == 'era5':
            daily = await reader.group('daily')
            times = await reader.times(daily)
            first, last = (
                date.fromisoformat(str(value.astype('datetime64[D]'))) for value in times[[0, -1]]
            )
            for value in (begin, end):
                if not first <= value <= last:
                    raise ERA5DateRangeError(value, first, last)

        regions = []
        for region in resolved:
            if daily is not None and region.group == 'daily':
                group = daily
            else:
                group = await reader.group(region.group)
            selection = await reader.prepare(
                group, query['coords'], region.variables, times=times if group is daily else None
            )
            regions.append(ReadRegion(selection, region.rows, region.first, region.last))
        return ReadPlan(variables, regions)


class Era5Repository(WeatherRepository):
    __slots__ = ()
    source = 'era5'


class Cmip6Repository(WeatherRepository):
    __slots__ = ()
    source = 'cmip6'


class Cfs2Repository(WeatherRepository):
    __slots__ = ()
    source = 'cfs2'
