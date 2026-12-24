"""Sequential, restartable CDS jobs and atomic downloads to caller-owned paths."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from weatheasy.storage import group_attrs, set_group_attrs


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from zarr.abc.store import Store

    from weatheasy.era5_requests import Part


LOGGER = logging.getLogger(__name__)


class CdsRequests:
    """Track one processing job independently of its predecessor's download."""

    def __init__(self, client: Any, store: Store) -> None:
        self.client = client
        self.store = store
        attrs = group_attrs(store, '')
        self.requests: dict[str, str] = attrs.get('era5_requests', {})
        self.active: str | None = attrs.get('era5_active_request')
        self.retry_after: dict[str, float] = attrs.get('era5_retry_after', {})
        self.pending_remote: Any = None
        self.ready: dict[str, Any] = {}

    def release(self, keys: Iterable[str]) -> None:
        for key in keys:
            if key != self.active:
                self.requests.pop(key, None)
                self.ready.pop(key, None)
                self.retry_after.pop(key, None)
        self._save()

    def _save(self) -> None:
        set_group_attrs(
            self.store,
            '',
            era5_requests=self.requests,
            era5_active_request=self.active,
            era5_retry_after=self.retry_after,
        )

    def start_next(self, parts: Iterable[Part]) -> None:
        if self.active is None:
            for part in parts:
                if part.key not in self.ready:
                    if time.time() >= self.retry_after.get(part.key, 0):
                        self._start(part)
                    return

    def _start(self, part: Part) -> Any:
        delay = self.retry_after.get(part.key, 0) - time.time()
        if delay > 0:
            LOGGER.info('Retrying ERA5-Land request %s in %.1f s', part.key, delay)
            time.sleep(delay)
        remote = self._lookup(part.key)
        if remote is None:
            remote = self.client.submit('reanalysis-era5-land', part.request)
        self.retry_after.pop(part.key, None)
        self.requests[part.key] = remote.request_id
        self.active = part.key
        self.pending_remote = remote
        self._save()
        return remote

    def _lookup(self, key: str) -> Any | None:
        from requests import HTTPError  # noqa: PLC0415

        if not (request_id := self.requests.get(key)):
            return None
        try:
            remote = self.client.get_remote(request_id)
            if remote.status in ('dismissed', 'deleted'):
                return None
        except HTTPError as exc:
            if exc.response is None or exc.response.status_code not in (404, 410):
                raise
            LOGGER.info('ERA5-Land request %s is no longer available', request_id)
            return None
        LOGGER.info('Resuming ERA5-Land request %s', request_id)
        return remote

    def wait(self, part: Part) -> None:
        if part.key in self.ready:
            return
        if self.active is not None and self.active != part.key:
            # After a restart a predecessor may be ready while its successor runs.
            if (remote := self._lookup(part.key)) is not None and remote.results_ready:
                self.ready[part.key] = remote
                return
            self._wait_active()
        if (
            self.active == part.key
            and (remote := self.pending_remote or self._lookup(part.key)) is not None
        ):
            self._wait_active(remote)
        else:
            self._wait_active(self._start(part))

    def _wait_active(self, remote: Any = None) -> None:
        from ecmwf.datastores.processing import ProcessingFailedError  # noqa: PLC0415

        key = self.active
        if key is None:
            return
        if remote is None:
            remote = self.pending_remote or self._lookup(key)
        if remote is not None:
            delay = 10
            queued_at = time.monotonic()
            running_at = None
            try:
                while not remote.results_ready:
                    if running_at is None and getattr(remote, 'last_status', None) == 'running':
                        running_at = time.monotonic()
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
            except ProcessingFailedError as exc:
                self.active = None
                self.pending_remote = None
                # Let the next invocation retry a temporary service failure. Retain
                # other failures so a rejected request is not resubmitted unchanged.
                if any(
                    reason in str(exc).casefold()
                    for reason in (
                        'temporarily unavailable',
                        'service unavailable',
                        'too many requests',
                        'data is not available yet',
                    )
                ):
                    self.requests.pop(key, None)
                    self.retry_after[key] = time.time() + 15 * 60
                self._save()
                raise
            self.ready[key] = remote
            if running_at is not None:
                LOGGER.info(
                    'ERA5-Land CDS request %s observed queued %.1f s, running %.1f s',
                    remote.request_id,
                    running_at - queued_at,
                    time.monotonic() - running_at,
                )
        self.active = None
        self.pending_remote = None
        self._save()

    def download(self, key: str, path: Path) -> None:
        from requests import HTTPError  # noqa: PLC0415

        remote = self.ready[key]
        pending = path.with_name(path.name + '.part')
        LOGGER.info('Downloading ERA5-Land GRIB: %s', path.name)
        started = time.monotonic()
        # Use the CDS session for file downloads as well as API requests.
        remote.download_options['session'] = self.client.session
        try:
            remote.download(str(pending))
        except HTTPError as exc:
            if exc.response is not None and exc.response.status_code in (404, 410):
                # The job can still exist after the server removes its result.
                self.release([key])
            raise
        pending.replace(path)
        LOGGER.info('Downloaded %s in %.1f s', path.name, time.monotonic() - started)
