from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, override

from zarr.storage import MemoryStore


if TYPE_CHECKING:
    from anyio import CapacityLimiter

    from weatheasy.web.repository import WeatherRepository


class RecordingStore(MemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.read_keys = []

    @override
    def with_read_only(self, read_only: bool = False) -> RecordingStore:
        store = copy(self)
        store._read_only = read_only
        return store

    async def get(self, key: str, *args, **kwargs):
        self.read_keys.append(key)
        return await super().get(key, *args, **kwargs)


def make_repository(
    source: str, store: MemoryStore, limiter: CapacityLimiter | None = None, **kwargs
) -> WeatherRepository:
    from anyio import CapacityLimiter

    from weatheasy.web.repository import Cfs2Repository, Cmip6Repository, Era5Repository

    repositories = {'cfs2': Cfs2Repository, 'cmip6': Cmip6Repository, 'era5': Era5Repository}
    return repositories[source](
        store, limiter if limiter is not None else CapacityLimiter(40), **kwargs
    )
