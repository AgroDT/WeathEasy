"""Orchestrate ERA5-Land cached inputs, daily reductions and restartable publication."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from typing import TYPE_CHECKING, cast

import numpy as np

from weatheasy import const
from weatheasy.era5_daily import process_day, validate_boundary
from weatheasy.era5_download import CdsRequests
from weatheasy.era5_grib import is_final_grib, merge_grib_fields, read_grib
from weatheasy.era5_requests import Part, month_parts, needed_files, next_month, period_parts
from weatheasy.era5_stage import DailyStage, month_marker, publish_stage, resume_stage
from weatheasy.raw_cache import DownloadCache, download_cache
from weatheasy.storage import (
    StorageError,
    group_attrs,
    group_exists,
    last_date,
    open_dataset,
    recover_group,
    replace_blocks,
    set_group_attrs,
)
from weatheasy.util import utc_now


if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path
    from typing import Any

    import xarray as xr
    from zarr.abc.store import Store

    from weatheasy.file_storage import FileStore


LOGGER = logging.getLogger(__name__)


class _PreliminaryGribError(Exception):
    """The CDS result still contains ERA5-Land-T messages."""


def available_period(store: Store) -> tuple[date, date]:
    """Return the committed time range, including incomplete years.

    last_month is a convenience marker. A crash after committing data but before
    updating that marker must neither hide data nor cause a duplicate append.
    """
    with open_dataset(store, 'daily') as ds:
        times = ds.time.to_numpy().astype('datetime64[D]')
        first = date.fromisoformat(str(times[0]))
        last = date.fromisoformat(str(times[-1]))
    return first, last


def download_era5_data(
    store: Store,
    download_dir: str | Path | FileStore | None = None,
    *,
    work_dir: str | Path | None = None,
    work_max_age_days: int = 7,
    bbox: tuple[float, float, float, float] | None = None,
    proxy: str | None = None,
) -> None:
    """Append complete UTC days, keeping whole-month requests for historical data."""
    bbox = bbox or (90.0, -180.0, -90.0, 180.0)
    _check_bbox(store, bbox)
    set_group_attrs(store, '', request_bbox=list(bbox))
    previous = last_date(store, 'daily')
    if previous:
        if 'replace_backup' in group_attrs(store, 'daily'):
            recover_group(store, 'daily')
        marker = month_marker(previous)
        if group_attrs(store, '').get('last_month') != marker:
            # Recover a crash after committing daily data but before journal cleanup.
            set_group_attrs(store, '', last_month=marker)
    stage, first, count = resume_stage(store, bbox, work_dir, previous)
    today = utc_now().date()
    latest = today - 5 * const.ONE_DAY
    cutoff = _months_before(today, 3)
    provisional = _provisional_months(store, previous)
    saved = group_attrs(store, '').get('era5_append')
    if first >= latest:
        if stage.written:
            publish_stage(stage, store)
            previous = last_date(store, 'daily')
        _complete_append(store)
        if not _due_months(provisional, cutoff, today, previous):
            return
    with (
        download_cache(download_dir, 'era5', work_dir=work_dir, target=str(store)) as cache,
        _cds_client(proxy) as client,
    ):
        jobs = CdsRequests(client, store)
        if first < latest:
            previous = _append_available(
                jobs,
                cache,
                bbox,
                stage,
                first,
                latest=latest,
                count=count,
                saved=saved,
                cutoff=cutoff,
                provisional=provisional,
                work_max_age_days=work_max_age_days,
            )
        _finalize_months(
            jobs, cache, bbox, provisional, cutoff=cutoff, today=today, previous=previous
        )


def _check_bbox(store: Store, bbox: tuple[float, float, float, float]) -> None:
    north, west, south, east = bbox
    if not np.isfinite(bbox).all() or not (
        -90 <= south < north <= 90 and -180 <= west < east <= 180
    ):
        msg = 'Invalid ERA5 bbox (north, west, south, east)'
        raise StorageError(msg)
    if (
        group_exists(store, '')
        and (stored_bbox := group_attrs(store, '').get('request_bbox')) is not None
        and stored_bbox != list(bbox)
    ):
        msg = 'Existing ERA5 store has a different requested bbox'
        raise StorageError(msg)


@contextmanager
def _cds_client(proxy: str | None) -> Generator[Any]:
    try:
        import cdsapi  # noqa: PLC0415
        import requests  # noqa: PLC0415
    except ImportError as err:
        msg = 'ERA5 preparation requires weatheasy[prepare]'
        raise ImportError(msg) from err
    with requests.Session() as session:
        if proxy is not None:
            session.trust_env = False
            session.proxies.update({'http': proxy, 'https': proxy})
        yield cast('Any', cdsapi.Client(wait_until_complete=False, session=session)).client


def _complete_append(store: Store) -> None:
    attrs = group_attrs(store, '')
    active = attrs.get('era5_active_request')
    requests = {
        key: value
        for key, value in attrs.get('era5_requests', {}).items()
        if key == active or key.startswith('final-')
    }
    set_group_attrs(store, '', era5_append=None, era5_requests=requests)


def _append_available(
    jobs: CdsRequests,
    cache: DownloadCache,
    bbox: tuple,
    stage: DailyStage,
    first: date,
    *,
    latest: date,
    count: int,
    saved: dict[str, str] | None,
    cutoff: date,
    provisional: dict[str, str],
    work_max_age_days: int,
) -> date:
    if saved is not None and first < date.fromisoformat(saved['latest']):
        bounds = [(date.fromisoformat(saved['first']), date.fromisoformat(saved['latest']))]
    else:
        count += stage.written
        publish_stage(stage, jobs.store)
        bounds = []
    bounds.append((max(first, bounds[-1][1]) if bounds else first, latest))
    for request_first, stop in bounds:
        if first >= stop:
            continue
        current_request = max(first.replace(day=1), request_first)
        needed = needed_files(current_request, stop, bbox)
        cache.cleanup(needed.__contains__, max_age_days=work_max_age_days)
        set_group_attrs(
            jobs.store,
            '',
            era5_append={'first': request_first.isoformat(), 'latest': stop.isoformat()},
        )
        staged = stage.written
        _prepare_months(
            _MonthlyInputs(jobs, cache, bbox),
            stage,
            first,
            latest=stop,
            request_first=request_first,
            cutoff=cutoff,
            provisional=provisional,
            count=count,
        )
        publish_stage(stage, jobs.store)
        count += staged + (stop - first).days
        first = stop
        _complete_append(jobs.store)
    return first - const.ONE_DAY


def _prepare_months(
    inputs: _MonthlyInputs,
    stage: DailyStage,
    first: date,
    *,
    latest: date,
    request_first: date,
    cutoff: date,
    provisional: dict[str, str],
    count: int,
) -> None:
    store = inputs.jobs.store
    month = first.replace(day=1)
    capacity = 128 - count % 128
    legacy_fields = ()
    if count:
        if group_attrs(store, 'daily').get('write_state') != 'complete':
            recover_group(store, 'daily')
        with open_dataset(store, 'daily') as existing:
            legacy_fields = tuple(name for name in ('DPT', 'EA') if name not in existing)
    elif stage.written:
        legacy_fields = tuple(name for name in ('DPT', 'EA') if name not in stage.template)
    while first < latest:
        started = time.monotonic()
        begin = max(month, request_first)
        last = min(next_month(month), latest) - const.ONE_DAY
        if month > cutoff and month.isoformat() not in provisional:
            provisional[month.isoformat()] = ''
            set_group_attrs(store, '', era5_provisional_months=provisional)
        inputs.plan(begin, latest)
        LOGGER.info(
            'Preparing ERA5-Land %s through %s; staging in %s', first, last, stage.directory
        )
        main, boundary = inputs.retrieve_period(begin, last, latest)
        try:
            validate_boundary(main, boundary)
            _validate_midnight(boundary, last + const.ONE_DAY)
            for index, day in enumerate(_daily_batches(main, boundary, first, last, inputs.bbox)):
                prepared = day.drop_vars(legacy_fields, errors='ignore')
                if index == 0:
                    stage.check_compatible(prepared)
                stage.append(prepared)
                if stage.written == capacity:
                    publish_stage(stage, store)
                    capacity = 128
        finally:
            main.close()
            if boundary is not main:
                boundary.close()
        # Daily reductions are checkpointed locally, so hourly files can be released.
        inputs.release(month)
        LOGGER.info('Staged ERA5-Land %s in %.1f s', month, time.monotonic() - started)
        first = last + const.ONE_DAY
        month = first.replace(day=1)


class _MonthlyInputs:
    """Reuse cached GRIB parts and keep next-month inputs until their reductions finish."""

    def __init__(
        self, jobs: CdsRequests, cache: DownloadCache, bbox: tuple, *, final: bool = False
    ) -> None:
        self.jobs = jobs
        self.cache = cache
        self.bbox = bbox
        self.final = final
        self.parts: dict[str, Part] = {}

    def plan(self, first: date, latest: date) -> None:
        # Prioritize this month's inputs, including the following midnights,
        # before prefetching inputs for the next month.
        following = next_month(first)
        main, boundary = period_parts(
            first, min(following, latest) - const.ONE_DAY, latest, self.bbox
        )
        self.parts.update((part.key, part) for part in (*main, *boundary))
        if next_month(following) <= latest:
            main, boundary = period_parts(
                following, next_month(following) - const.ONE_DAY, latest, self.bbox
            )
            self.parts.update((part.key, part) for part in (*main, *boundary))
        self._fill()

    def _fill(self) -> None:
        self.jobs.start_next(
            part for part in self.parts.values() if not self.cache.exists(part.filename)
        )

    def retrieve_period(
        self, first: date, last: date, latest: date
    ) -> tuple[xr.Dataset, xr.Dataset]:
        main, boundary = period_parts(first, last, latest, self.bbox)
        pieces = self._retrieve([*main, *boundary])
        merged = merge_grib_fields(*pieces[: len(main)])
        return merged, pieces[-1] if boundary else merged

    def retrieve(self, month: date, *, boundary: bool) -> xr.Dataset:
        return merge_grib_fields(*self._retrieve(month_parts(month, self.bbox, boundary=boundary)))

    def retrieve_final_month(self, month: date) -> tuple[xr.Dataset, xr.Dataset]:
        main = month_parts(month, self.bbox)
        boundary = month_parts(next_month(month), self.bbox, boundary=True)
        parts = [replace(part, key=f'final-{part.key}') for part in (*main, *boundary)]
        pieces = self._retrieve(parts)
        return merge_grib_fields(*pieces[:-1]), pieces[-1]

    def _retrieve(self, parts: list[Part]) -> list[xr.Dataset]:
        self.parts.update((part.key, part) for part in parts)
        self._fill()
        pieces = []
        for part in parts:
            if not self.cache.exists(part.filename):
                self.jobs.wait(part)
                # This result is ready; submit the successor before downloading it.
                self._fill()
                self.jobs.download(part.key, self.cache.file(part.filename))
            pieces.append(self._read(part))
        return pieces

    def release(self, month: date) -> None:
        # Retain full next-month midnight files; release a one-midnight boundary
        # together with the month that consumed it.
        parts = [
            part
            for part in self.parts.values()
            if part.month == month or (part.boundary and part.month == next_month(month))
        ]
        for part in parts:
            self.parts.pop(part.key)
        self.jobs.release(part.key for part in parts)
        self.cache.release(self.cache.root / part.filename for part in parts)

    def _read(self, part: Part) -> xr.Dataset:
        path = self.cache.file(part.filename)
        if self.final and not is_final_grib(path):
            path.unlink()
            self.jobs.release([part.key])
            raise _PreliminaryGribError(part.filename)
        # Also retry a publication that failed after a complete local download.
        started = time.monotonic()
        self.cache.publish([path])
        LOGGER.info('Cached %s in %.1f s', path.name, time.monotonic() - started)
        return read_grib(path, part.required)


def _daily_batches(main: xr.Dataset, boundary: xr.Dataset, first: date, last: date, bbox: tuple):
    """Reduce only days not already committed or checkpointed locally."""
    days = (last - first).days + 1
    for offset in range(days):
        day = first + offset * const.ONE_DAY
        LOGGER.info('Reducing and staging ERA5-Land %s (%s/%s)', day, offset + 1, days)
        ds = process_day(main, boundary, day)
        ds.attrs['request_bbox'] = list(bbox)
        yield ds
        del ds


def _months_before(day: date, count: int) -> date:
    month = day.replace(day=1)
    for _ in range(count):
        month = (month - const.ONE_DAY).replace(day=1)
    return month


def _provisional_months(store: Store, previous: date | None) -> dict[str, str]:
    saved = group_attrs(store, '').get('era5_provisional_months')
    if saved is not None:
        return dict(saved)
    provisional = {}
    if previous:
        # Legacy stores did not record provenance. Recheck their trailing months.
        recover_group(store, 'daily')
        first, _ = available_period(store)
        provisional = {
            month.isoformat(): ''
            for count in range(3)
            if (month := _months_before(previous, count)) >= first
        }
    set_group_attrs(store, '', era5_provisional_months=provisional)
    return provisional


def _due_months(
    provisional: dict[str, str], cutoff: date, today: date, previous: date | None
) -> list[date]:
    if previous is None:
        return []
    return [
        month
        for key, retry in sorted(provisional.items())
        if (month := date.fromisoformat(key)) <= cutoff
        and next_month(month) <= previous + const.ONE_DAY
        and (not retry or date.fromisoformat(retry) <= today)
    ]


def _finalize_months(
    jobs: CdsRequests,
    cache: DownloadCache,
    bbox: tuple,
    provisional: dict[str, str],
    *,
    cutoff: date,
    today: date,
    previous: date | None,
) -> None:
    for month in _due_months(provisional, cutoff, today, previous):
        inputs = _MonthlyInputs(jobs, cache.child('final', month.isoformat()), bbox, final=True)
        try:
            main, boundary = inputs.retrieve_final_month(month)
        except _PreliminaryGribError as exc:
            LOGGER.info('CDS has not consolidated ERA5-Land input %s; retrying next week', exc)
            provisional[month.isoformat()] = (today + 7 * const.ONE_DAY).isoformat()
            inputs.cache.release(
                inputs.cache.root / part.filename for part in inputs.parts.values()
            )
        else:
            try:
                validate_boundary(main, boundary)
                end = next_month(month) - const.ONE_DAY
                _validate_midnight(boundary, end + const.ONE_DAY)
                with open_dataset(jobs.store, 'daily') as existing:
                    legacy_fields = tuple(name for name in ('DPT', 'EA') if name not in existing)
                paths = (
                    'correction',
                    *(
                        f'agro_correction/{field}'
                        for field in ('TMIN', 'TMAX', 'WIND', 'RH', 'DPT')
                    ),
                )
                for path in paths:
                    if group_exists(jobs.store, path):
                        changed = group_attrs(jobs.store, path).get('source_changed_from')
                        earliest = min(str(month), str(changed or month))
                        set_group_attrs(
                            jobs.store, path, source_changed_from=earliest, write_state='writing'
                        )
                days = _daily_batches(main, boundary, month, end, bbox)
                replace_blocks(
                    jobs.store,
                    'daily',
                    (day.drop_vars(legacy_fields, errors='ignore') for day in days),
                    work_dir=inputs.cache.root,
                )
            finally:
                main.close()
                boundary.close()
            inputs.release(month)
            del provisional[month.isoformat()]
        set_group_attrs(jobs.store, '', era5_provisional_months=provisional)


def _validate_midnight(boundary: xr.Dataset, day: date) -> None:
    if np.datetime64(day) not in boundary.time:
        msg = f'ERA5-Land is missing the UTC midnight for {day}'
        raise StorageError(msg)
