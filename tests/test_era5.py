import os
import sys
import time
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from weatheasy import const, era5
from weatheasy.era5_download import CdsRequests
from weatheasy.era5_grib import read_grib
from weatheasy.era5_requests import EXTRA, needed_files
from weatheasy.file_storage import FileStore
from weatheasy.query import Coords, get_era5_data
from weatheasy.raw_cache import DownloadCache
from weatheasy.storage import StorageError, get_store, open_dataset, prepare_dataset, write_batches
from weatheasy.util import get_storage


FIXTURES = Path(__file__).parent / 'fixtures' / 'era5'
ACCUMULATED_VARIABLES = {
    'total_precipitation',
    'potential_evaporation',
    'surface_latent_heat_flux',
    'surface_sensible_heat_flux',
    'surface_solar_radiation_downwards',
    'surface_thermal_radiation_downwards',
    'surface_net_solar_radiation',
    'surface_net_thermal_radiation',
}


pytestmark = pytest.mark.usefixtures('isolated_work_dir')


@pytest.fixture(name='cds_client')
def create_cds_client(monkeypatch: pytest.MonkeyPatch):
    def read_response(path, required):  # noqa: ANN001
        with xr.open_dataset(path, engine='netcdf4', decode_coords='all') as ds:
            return ds[sorted(required)].load()

    monkeypatch.setattr(era5, 'read_grib', read_response)
    client = FakeCDSClient()

    def create_client(**kwargs):
        client.session = kwargs['session']
        return SimpleNamespace(client=client)

    monkeypatch.setitem(
        sys.modules,
        'cdsapi',
        SimpleNamespace(Client=create_client),
    )
    return client


@pytest.fixture(name='interrupted_job')
def create_interrupted_job(
    tmp_path: Path, cds_client: 'FakeCDSClient', monkeypatch: pytest.MonkeyPatch
):
    store_path = tmp_path / 'store'
    bbox = (55.3, 37.1, 55.2, 37.3)

    def interrupt(_self, _request, _call, path):  # noqa: ANN001
        # The journal must already be on disk before the SDK waits/downloads.
        saved = era5.group_attrs(get_store(store_path), '')['era5_requests']
        assert list(saved.values()) == ['job-1']
        Path(path).write_bytes(b'partial download')
        msg = 'download interrupted'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(FakeCDSClient, '_download', interrupt)
        with pytest.raises(OSError, match='download interrupted'):
            monthly_inputs(cds_client, tmp_path / 'cache', bbox, get_store(store_path)).retrieve(
                date(2000, 1, 1), boundary=True
            )
        saved = era5.group_attrs(get_store(store_path), '')['era5_requests']
    store = get_store(store_path)
    cache = tmp_path / 'cache'
    return monthly_inputs(cds_client, cache, bbox, store), store, saved, cache


@pytest.fixture(name='hourly_month')
def create_hourly_month():
    return hourly_inputs(date(2000, 2, 1), date(2000, 3, 1))


@pytest.fixture(name='january_store')
def create_january_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cds_client: 'FakeCDSClient'
):
    monkeypatch.setattr(const, 'ERA5_FIRST_YEAR', 2000)
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 6, tzinfo=UTC))
    root = get_storage(str(tmp_path / 'store'))
    bbox = (55.3, 37.1, 55.2, 37.3)
    era5.download_era5_data(root.store, bbox=bbox)
    return root, bbox, cds_client


@pytest.fixture(name='block_days')
def create_block_days(monkeypatch: pytest.MonkeyPatch, daily_fields: list[date]):
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 6, 6, tzinfo=UTC))
    return daily_fields


@pytest.fixture(name='daily_fields')
def create_daily_fields(monkeypatch: pytest.MonkeyPatch):
    """Supply daily fields for cache and publication tests."""
    monkeypatch.setattr(const, 'ERA5_FIRST_YEAR', 2000)
    template = prepare_dataset(
        xr.Dataset(
            {
                'TMP': (
                    ('time', 'latitude', 'longitude'),
                    np.zeros((1, 2, 3), 'float32'),
                    {'units': 'degC'},
                ),
                'WIND': (
                    ('time', 'latitude', 'longitude'),
                    np.full((1, 2, 3), 5, 'float32'),
                    {'units': 'm/s'},
                ),
                'PRATE': (
                    ('time', 'latitude', 'longitude'),
                    np.full((1, 2, 3), 8, 'float32'),
                    {'units': 'mm/day'},
                ),
            },
            coords={
                'time': [np.datetime64('2000-01-01')],
                'latitude': [55.2, 55.3],
                'longitude': [37.1, 37.2, 37.3],
            },
        ),
        crs=const.ERA5_CRS,
    )
    processed = []

    def reduce_day(_main, _boundary, day):  # noqa: ANN001
        processed.append(day)
        result = template.copy(deep=True).assign_coords(time=[np.datetime64(day)])
        result.TMP[:] = (day - date(2000, 1, 1)).days
        return result

    monkeypatch.setattr(era5, 'process_day', reduce_day)
    return processed


@pytest.fixture(name='staging_days')
def create_staging_days():
    return prepare_dataset(
        xr.Dataset(
            {
                'TMP': (
                    ('time', 'latitude', 'longitude'),
                    np.array([[[10, np.nan], [11, 12]], [[20, 21], [22, 23]]], dtype='float32'),
                    {'units': 'degC'},
                ),
            },
            coords={
                'time': np.array(['2000-01-01', '2000-01-02'], dtype='datetime64[D]'),
                'latitude': [50.0, 51.0],
                'longitude': [30.0, 31.0],
            },
        ),
        crs=const.ERA5_CRS,
    )


def assert_block_result(store, processed: list[date], work: Path):  # noqa: ANN001
    assert processed == [date(2000, 1, 1) + i * const.ONE_DAY for i in range(152)]
    with open_dataset(store, 'daily') as saved:
        np.testing.assert_array_equal(
            saved.time, np.arange('2000-01-01', '2000-06-01', dtype='datetime64[D]')
        )
        np.testing.assert_array_equal(saved.TMP[:, 0, 0], np.arange(152))
        np.testing.assert_allclose(saved.WIND, 5)
        np.testing.assert_allclose(saved.PRATE, 8)
    assert not list(work.rglob('*.raw'))


def hourly_inputs(month: date, following: date):
    main = source(month)
    boundary = source(following, boundary=True)
    # 23 UTC is deliberately wrong. Only the next midnight has the full accumulation.
    main['tp'][23::24] = 0.001
    boundary['tp'][:] = 0.012
    return month, main, boundary


def source(month: date, *, boundary: bool = False):
    first = np.datetime64(month, 'h')
    times = (
        [first]
        if boundary
        else np.arange(
            first,
            (first.astype('datetime64[M]') + np.timedelta64(1, 'M')).astype('datetime64[h]'),
            np.timedelta64(1, 'h'),
        )
    )
    values = {}
    defaults = {
        't2m': 293.15,
        'd2m': 293.15,
        'sp': 100000,
        'u10': 3,
        'v10': 4,
        'tp': 0.008,
        'pev': -0.004,
        'slhf': -8640000,
        'sshf': -4320000,
        'ssrd': 8640000,
        'ssr': 6480000,
        'strd': 17280000,
        'str': -864000,
        'sde': 0.1,
        'sd': 0.02,
    }
    names = {v.nc_name for v in const.ERA5_VARS.values()} | set(EXTRA)
    for name in names:
        val = defaults.get(name, 280 if name.startswith(('stl', 'skt')) else 0.2)
        array = np.full((len(times), 2, 3), val, dtype='float64')
        if name in ('u10', 'v10') and not boundary:
            array[1::2] *= -1
        values[name] = (('time', 'latitude', 'longitude'), array)
    return xr.Dataset(
        values, coords={'time': times, 'latitude': [55.3, 55.2], 'longitude': [37.1, 37.2, 37.3]}
    ).rio.write_crs('+proj=longlat +R=6367470 +no_defs')


class FakeCDSClient:
    __slots__ = ('calls', 'jobs', 'resumed', 'session', 'transform')

    def __init__(self) -> None:
        self.calls = []
        self.jobs = {}
        self.resumed = []
        self.session = None
        self.transform: Callable[[xr.Dataset, Mapping, int], xr.Dataset] = (
            lambda ds, _request, _call: ds
        )

    def submit(self, _dataset: str, request: Mapping):
        assert request['data_format'] == 'grib'
        assert len(request['variable']) <= 8
        assert len(request['variable']) * len(request['day']) * len(request['time']) * 2 <= 12000
        self.calls.append(request)
        call = len(self.calls)
        # Transport tests use a lightweight response; static GRIB tests below exercise cfgrib.
        remote = SimpleNamespace(
            request_id=f'job-{call}',
            status='successful',
            results_ready=True,
            download_options={},
            download=lambda path: self._download(request, call, path),
        )
        self.jobs[remote.request_id] = remote
        return remote

    def get_remote(self, request_id: str):
        self.resumed.append(request_id)
        return self.jobs[request_id]

    def _download(self, request: Mapping, call: int, path: str) -> None:
        month = date(int(request['year']), int(request['month']), 1)
        ds = self.transform(requested_source(month, request), request, call)
        ds.to_netcdf(path, engine='netcdf4')


def monthly_inputs(client, cache, bbox, store):  # noqa: ANN001
    cache = DownloadCache(cache) if isinstance(cache, Path) else cache
    era5.set_group_attrs(store, '')
    return era5._MonthlyInputs(CdsRequests(client, store), cache, bbox)


@pytest.mark.parametrize(
    ('month', 'following'),
    [(date(2000, 2, 1), date(2000, 3, 1)), (date(2000, 12, 1), date(2001, 1, 1))],
    ids=['leap-february', 'year-end'],
)
def test_daily_reduction_preserves_month_dates_and_last_midnight(month: date, following: date):
    _, main, boundary = hourly_inputs(month, following)
    days = np.arange(np.datetime64(month), np.datetime64(following))
    result = xr.concat([era5.process_day(main, boundary, day) for day in days.tolist()], dim='time')
    np.testing.assert_array_equal(result.time, days.astype('datetime64[ns]'))
    np.testing.assert_allclose(result.PRATE[:-1], 8, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.PRATE[-1], 12, atol=1e-6, rtol=0)


def test_daily_temperature_extrema_and_humidity_use_hourly_pairs(hourly_month: tuple):
    month, main, boundary = hourly_month
    # 18 cool hours (10 °C, dew point 0 °C) and 6 warm hours (20 °C, dew point 10 °C).
    main.t2m[:18] = 283.15
    main.d2m[:18] = 273.15
    main.d2m[18:24] = 283.15
    result = era5.process_day(main, boundary, month)
    np.testing.assert_allclose(result.TMIN, 10, atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.TMP, 12.5, atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.TMAX, 20, atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.DPT, 2.5, atol=1e-5, rtol=0)
    # Buck saturation pressures at 0, 10 and 20 °C are 611.21, 1227.86 and 2338.34 Pa.
    rh = 75 * 611.21 / 1227.86 + 25 * 1227.86 / 2338.34
    np.testing.assert_allclose(result.RH, rh, atol=0.001, rtol=0)
    np.testing.assert_allclose(result.EA, 0.76537, atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.QMIN, 0.003811, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.QMAX, 0.007673, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.SPFH, 0.004776, atol=1e-6, rtol=0)


def test_daily_wind_averages_speed_before_components(hourly_month: tuple):
    month, main, boundary = hourly_month
    result = era5.process_day(main, boundary, month)
    np.testing.assert_allclose(result.WIND, 5)
    np.testing.assert_allclose(result.UGRD, 0)
    np.testing.assert_allclose(result.VGRD, 0)


def test_daily_precipitation_metadata(hourly_month: tuple):
    month, main, boundary = hourly_month
    result = era5.process_day(main, boundary, month)
    assert result.PRATE.attrs['units'] == 'mm/day'
    assert result.PRATE.attrs['cell_methods'] == 'time: sum'
    assert result.PRATE.attrs['long_name_ru'] == 'Суточные осадки, мм/сутки'


@pytest.mark.parametrize(
    ('variable', 'expected'),
    [
        ('PRES', 1000),
        ('PEVPR', 4),
        ('LHTFL', 100),
        ('SHTFL', 50),
        ('DSWRF', 100),
        ('DLWRF', 200),
        ('USWRF', 25),
        ('ULWRF', 210),
        ('WEASD', 20),
        ('RH', 100),
    ],
)
def test_daily_unit_conversion(hourly_month: tuple, variable: str, expected: float):
    month, main, boundary = hourly_month
    result = era5.process_day(main, boundary, month)
    np.testing.assert_allclose(result[variable], expected)


def test_daily_temperature_preserves_missing_hour(hourly_month: tuple):
    month, main, boundary = hourly_month
    main['t2m'][0, 0, 0] = np.nan
    result = era5.process_day(main, boundary, month)
    for name in ('TMP', 'TMIN', 'TMAX'):
        np.testing.assert_allclose(
            result[name][0], [[20, 20, 20], [np.nan, 20, 20]], atol=1e-5, rtol=0
        )


def test_daily_reduction_uses_product_crs(hourly_month: tuple):
    month, main, boundary = hourly_month
    result = era5.process_day(main, boundary, month)
    assert result.spatial_ref.attrs['semi_major_axis'] == 6371229


def test_daily_reduction_normalizes_latitude(hourly_month: tuple):
    month, main, boundary = hourly_month
    result = era5.process_day(main, boundary, month)
    np.testing.assert_allclose(result.latitude, [55.2, 55.3])


@pytest.mark.parametrize('last_day', [False, True], ids=['first-day', 'last-day'])
def test_daily_reduction_does_not_mutate_inputs(hourly_month: tuple, *, last_day: bool):
    month, main, boundary = hourly_month
    original_main, original_boundary = main.copy(deep=True), boundary.copy(deep=True)
    day = date(2000, 2, 29) if last_day else month
    era5.process_day(main, boundary, day)
    xr.testing.assert_identical(main, original_main)
    xr.testing.assert_identical(boundary, original_boundary)


# Required ERA5-Land fields, independently of the production variable registry.
REQUIRED_INPUTS = (
    'd2m',
    'pev',
    'sd',
    'sde',
    'skt',
    'slhf',
    'sp',
    'sshf',
    'ssr',
    'ssrd',
    'stl1',
    'stl2',
    'stl3',
    'stl4',
    'str',
    'strd',
    'swvl1',
    'swvl2',
    'swvl3',
    'swvl4',
    't2m',
    'tp',
    'u10',
    'v10',
)


def test_boundary_grid_validation():
    main = source(date(2000, 12, 1))
    boundary = source(date(2001, 1, 1), boundary=True)
    with pytest.raises(StorageError, match='coordinates'):
        era5.validate_boundary(main, boundary.assign_coords(longitude=[38.1, 38.2, 38.3]))


def test_public_monthly_download_resume_getter_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cds_client: FakeCDSClient,
):
    monkeypatch.setattr(const, 'ERA5_FIRST_YEAR', 2000)
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 6, tzinfo=UTC))
    root = get_storage(str(tmp_path / 'store'))
    bbox = (55.3, 37.1, 55.2, 37.3)
    era5.download_era5_data(get_store(tmp_path / 'store'), tmp_path / 'cache', bbox=bbox)
    assert len(cds_client.calls) == 4
    hourly = [request for request in cds_client.calls if len(request['time']) == 24]
    assert len(hourly) == 2
    assert all(len(request['day']) == 31 for request in hourly)
    hourly_variables = [variable for request in hourly for variable in request['variable']]
    assert len(hourly_variables) == len(set(hourly_variables)) == 16
    assert not set(hourly_variables) & ACCUMULATED_VARIABLES
    accumulated = [request for request in cds_client.calls if request['time'] == ['00:00']]
    assert len(accumulated) == 2
    assert all(set(request['variable']) == ACCUMULATED_VARIABLES for request in accumulated)
    assert [(request['month'], request['day']) for request in accumulated] == [
        ('01', [f'{day:02d}' for day in range(1, 32)]),
        ('02', ['01']),
    ]
    assert all(request['area'] == list(bbox) for request in cds_client.calls)
    assert root[''].attrs['request_bbox'] == list(bbox)
    assert root[''].attrs['last_month'] == [2000, 1]
    assert root[''].attrs['era5_requests'] == {}
    root[''].attrs['last_month'] = [1999, 12]  # crash before convenience marker
    root[''].attrs['era5_requests'] = {'committed-month': 'job-4'}
    era5.download_era5_data(root.store, tmp_path / 'cache', bbox=bbox)
    assert len(cds_client.calls) == 4
    assert root[''].attrs['last_month'] == [2000, 1]
    assert root[''].attrs['era5_requests'] == {}
    values = get_era5_data(
        store=root.store,
        begin=date(2000, 1, 31),
        end=date(2000, 1, 31),
        coords=Coords(55.3, 37.2),
        variables=['WIND', 'TMP'],
    )
    np.testing.assert_allclose(values, [[5], [20]], atol=1e-5)
    before = dict(root[''].attrs)
    with pytest.raises(StorageError, match='different requested bbox'):
        era5.download_era5_data(get_store(tmp_path / 'store'), bbox=(55.3, 38.1, 55.2, 38.3))
    assert dict(root[''].attrs) == before
    with open_dataset(root.store, 'daily') as ds:
        assert ds.attrs['request_bbox'] == list(bbox)
        assert ds.spatial_ref.attrs['semi_major_axis'] == 6371229
        assert ds.WIND.attrs['units'] == 'm/s'
    from weatheasy.__main__ import main

    output = tmp_path / 'result.csv'
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'weatheasy',
            'query',
            'era5',
            '-d',
            str(tmp_path / 'store'),
            '-o',
            str(output),
            '2000-01-31',
            '2000-01-31',
            '55.3',
            '37.2',
            'WIND',
        ],
    )
    main(configure_logging=False)
    assert output.read_text() == 'DATE,WIND\n2000-01-31,5\n'


def test_failed_month_preserves_committed_period_and_recovers(
    january_store: tuple, monkeypatch: pytest.MonkeyPatch
):
    root, bbox, cds_client = january_store
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 3, 6, tzinfo=UTC))

    def corrupt_boundary(ds: xr.Dataset, request: Mapping, _call: int) -> xr.Dataset:
        return ds.drop_vars(list(ds.data_vars)) if request['month'] == '03' else ds

    with monkeypatch.context() as patch:
        patch.setattr(cds_client, 'transform', corrupt_boundary)
        with pytest.raises(KeyError):
            era5.download_era5_data(root.store, bbox=bbox)
        assert root[''].attrs['last_month'] == [2000, 1]
        assert era5.available_period(root.store)[1] == date(2000, 1, 31)
        assert len(root[''].attrs['era5_requests']) == 4
    era5.download_era5_data(root.store, bbox=bbox)
    assert era5.available_period(root.store) == (date(2000, 1, 1), date(2000, 2, 29))
    assert root['daily'].attrs['committed_length'] == 60
    assert len(cds_client.calls) == 8
    assert root[''].attrs['era5_requests'] == {}


def test_interrupted_month_append_preserves_commit_and_recovers(
    january_store: tuple, monkeypatch: pytest.MonkeyPatch
):
    root, bbox, cds_client = january_store
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 3, 6, tzinfo=UTC))
    from weatheasy import storage

    original = storage._copy_staged

    def fail_write(target, staged, count, written):  # noqa: ANN001
        original(target, staged, count, written)
        if 'TMP' in staged:
            target.get_array('TMP')[:count] = 999
            msg = 'interrupted after appending arrays'
            raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(storage, '_copy_staged', fail_write)
        with pytest.raises(OSError, match='interrupted'):
            era5.download_era5_data(root.store, bbox=bbox)
        assert root[''].attrs['last_month'] == [2000, 1]
        assert root['daily'].attrs['committed_length'] == 31
        with pytest.raises(StorageError, match='completed'):
            era5.available_period(root.store)
    era5.download_era5_data(root.store, bbox=bbox)
    assert era5.available_period(root.store) == (date(2000, 1, 1), date(2000, 2, 29))
    assert root['daily'].attrs['committed_length'] == 60
    assert len(cds_client.calls) == 8
    assert root[''].attrs['era5_requests'] == {}
    with open_dataset(root.store, 'daily') as saved:
        np.testing.assert_allclose(saved.TMP, 20)
        np.testing.assert_allclose(saved.WIND, 5)


def test_cache_includes_bbox(tmp_path: Path, cds_client: FakeCDSClient):
    client = cds_client
    for bbox in [(55.3, 37.1, 55.2, 37.3), (55.3, 38.1, 55.2, 38.3)]:
        monthly_inputs(client, tmp_path, bbox, get_store(tmp_path / 'store')).retrieve(
            date(2000, 1, 1), boundary=False
        )
    assert len(client.calls) == 6
    assert len(list(tmp_path.glob('*.grib'))) == 6


def fail_job_lookup(monkeypatch: pytest.MonkeyPatch, status: int):
    from requests import HTTPError, Response

    def lookup_error(_self, request_id):  # noqa: ANN001
        assert request_id == 'job-1'
        response = Response()
        response.status_code = status
        raise HTTPError(response=response)

    monkeypatch.setattr(FakeCDSClient, 'get_remote', lookup_error)


@pytest.mark.parametrize('state', ['accepted', 'running'])
def test_restart_waits_for_pending_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cds_client: FakeCDSClient, state: str
):
    from weatheasy import era5_download

    store = get_storage(str(tmp_path / 'store')).store
    part = era5.month_parts(date(2000, 1, 1), (55.3, 37.1, 55.2, 37.3), boundary=True)[0]
    CdsRequests(cds_client, store).start_next([part])
    job = cds_client.jobs['job-1']
    job.status = job.last_status = state
    job.results_ready = False

    def finish_job(_seconds: float):
        assert not job.results_ready
        job.status = 'successful'
        job.results_ready = True

    monkeypatch.setattr(
        era5_download,
        'time',
        SimpleNamespace(time=time.time, sleep=finish_job, monotonic=time.monotonic),
    )
    restarted = CdsRequests(cds_client, get_store(tmp_path / 'store'))
    restarted.wait(part)
    assert job.results_ready
    assert len(cds_client.calls) == 1
    assert cds_client.resumed == ['job-1']
    output = tmp_path / 'midnight.grib'
    restarted.download(part.key, output)
    with xr.open_dataset(output) as dataset:
        np.testing.assert_array_equal(dataset.time, [np.datetime64('2000-01-01')])


def test_restart_reuses_completed_job(interrupted_job: tuple, cds_client: FakeCDSClient):
    restarted, store, saved, cache = interrupted_job
    with restarted.retrieve(date(2000, 1, 1), boundary=True) as result:
        np.testing.assert_array_equal(result.time, [np.datetime64('2000-01-01')])
    assert len(cds_client.calls) == 1
    assert 'job-1' in cds_client.resumed
    assert era5.group_attrs(store, '')['era5_requests'] == saved
    assert len(list(cache.glob('*.grib'))) == 1
    assert not list(cache.glob('*.part'))


@pytest.mark.parametrize('status', [404, 410])
def test_restart_resubmits_missing_job(
    interrupted_job: tuple, monkeypatch: pytest.MonkeyPatch, cds_client: FakeCDSClient, status: int
):
    restarted, store, saved, cache = interrupted_job
    fail_job_lookup(monkeypatch, status)
    with restarted.retrieve(date(2000, 1, 1), boundary=True) as result:
        np.testing.assert_array_equal(result.time, [np.datetime64('2000-01-01')])
    assert len(cds_client.calls) == 2
    assert cds_client.calls[0] == cds_client.calls[1]
    assert era5.group_attrs(store, '')['era5_requests'] == dict.fromkeys(saved, 'job-2')
    assert len(list(cache.glob('*.grib'))) == 1


@pytest.mark.parametrize('status', [401, 503])
def test_restart_preserves_job_when_lookup_fails(
    interrupted_job: tuple, monkeypatch: pytest.MonkeyPatch, cds_client: FakeCDSClient, status: int
):
    from requests import HTTPError

    restarted, store, saved, cache = interrupted_job
    fail_job_lookup(monkeypatch, status)
    with pytest.raises(HTTPError) as exc:
        restarted.retrieve(date(2000, 1, 1), boundary=True)
    assert exc.value.response is not None
    assert exc.value.response.status_code == status
    assert len(cds_client.calls) == 1
    assert era5.group_attrs(store, '')['era5_requests'] == saved
    assert not list(cache.glob('*.grib'))


def test_grib_single_midnight():
    ds = read_grib(
        FIXTURES / 'midnight.grib',
        set(REQUIRED_INPUTS),
    )
    assert ds.sizes['time'] == 1
    np.testing.assert_allclose(ds.tp, 0.012, atol=1e-7)
    assert ds.rio.crs.to_dict()['R'] == 6371229


@pytest.mark.parametrize('different_coordinates', [False, True], ids=['same-grid', 'shifted-grid'])
def test_grib_uses_product_crs_and_actual_grid(tmp_path: Path, *, different_coordinates: bool):
    import eccodes

    path = tmp_path / 'mixed.grib'
    editions = set()
    with (FIXTURES / 'midnight.grib').open('rb') as source, path.open('wb') as target:
        while (message := eccodes.codes_grib_new_from_file(source)) is not None:
            try:
                if eccodes.codes_get(message, 'cfVarName') == 't2m':
                    eccodes.codes_set(message, 'edition', 1)
                    if different_coordinates:
                        eccodes.codes_set(message, 'longitudeOfFirstGridPointInDegrees', 38.1)
                        eccodes.codes_set(message, 'longitudeOfLastGridPointInDegrees', 38.3)
                if eccodes.codes_get(message, 'cfVarName') == 'sde':
                    eccodes.codes_set(message, 'shapeOfTheEarth', 8)
                editions.add(eccodes.codes_get(message, 'edition'))
                eccodes.codes_write(message, target)
            finally:
                eccodes.codes_release(message)
    assert editions == {1, 2}
    if different_coordinates:
        with pytest.raises(ValueError, match='longitude'):
            read_grib(path, set(REQUIRED_INPUTS))
    else:
        ds = read_grib(path, set(REQUIRED_INPUTS))
        np.testing.assert_allclose(ds.t2m, 293.15, atol=1e-4)
        np.testing.assert_allclose(ds.tp, 0.012, atol=1e-7)
        np.testing.assert_allclose(ds.latitude, [55.3, 55.2])
        np.testing.assert_allclose(ds.longitude, [37.1, 37.2, 37.3])
        assert ds.rio.crs.to_dict()['R'] == 6371229
        assert ds.t2m.attrs['GRIB_edition'] == 1
        assert ds.t2m.attrs['GRIB_radius'] == 6367470
        assert ds.tp.attrs['GRIB_radius'] == 6367470
        assert ds.sde.attrs['GRIB_edition'] == 2
        assert ds.sde.attrs['GRIB_radius'] == 6371200
        np.testing.assert_allclose(ds.sde, 0.1, atol=1e-7)


def test_grib_ignores_unrequested_variables():
    ds = read_grib(FIXTURES / 'midnight.grib', {'t2m'})
    assert set(ds.data_vars) == {'t2m'}
    np.testing.assert_allclose(ds.t2m, 293.15, atol=1e-4)


def test_grib_uses_source_timestamps():
    ds = read_grib(FIXTURES / 'day.grib', {'t2m'})
    np.testing.assert_array_equal(
        ds.time,
        np.arange('2000-01-01T00', '2000-01-02T01', dtype='datetime64[h]'),
    )


def test_grib_missing_hour_preserves_other_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import eccodes
    from cfgrib import dataset as grib_dataset

    decoded = []
    decode = grib_dataset.get_values_in_order

    def decode_field(message, shape):  # noqa: ANN001
        decoded.append(message['cfVarName'])
        return decode(message, shape)

    monkeypatch.setattr(grib_dataset, 'get_values_in_order', decode_field)

    path = tmp_path / 'missing-hour.grib'
    with (FIXTURES / 'day.grib').open('rb') as source, path.open('wb') as target:
        while (message := eccodes.codes_grib_new_from_file(source)) is not None:
            try:
                if (
                    eccodes.codes_get(message, 'cfVarName') == 't2m'
                    and eccodes.codes_get(message, 'validityTime') == 0
                    and eccodes.codes_get(message, 'validityDate') == 20000101
                ):
                    continue
                eccodes.codes_write(message, target)
            finally:
                eccodes.codes_release(message)
    main = read_grib(path, set(REQUIRED_INPUTS))
    boundary = read_grib(FIXTURES / 'midnight.grib', set(REQUIRED_INPUTS))
    assert not decoded
    assert main.sizes['time'] == 25
    assert np.isnan(main.t2m.isel(time=0)).all()
    assert not decoded
    np.testing.assert_allclose(main.t2m.isel(time=1), 293.15, atol=1e-4)
    assert decoded == ['t2m']
    selected = main.t2m.isel(time=[0, 2], latitude=0, longitude=[2, 0]).to_numpy()
    assert np.isnan(selected[0]).all()
    np.testing.assert_allclose(selected[1], 293.15, atol=1e-4)
    np.testing.assert_allclose(main.skt.isel(time=0), 280)
    daily = era5.process_day(main, boundary, date(2000, 1, 1))
    for name in ('TMP', 'TMIN', 'TMAX', 'RH'):
        assert np.isnan(daily[name]).all()
    np.testing.assert_allclose(daily.SPFH, 0.01467417, atol=1e-8)
    np.testing.assert_allclose(daily.WIND, 5)
    np.testing.assert_allclose(daily.PRATE, 12)
    main.close()
    boundary.close()


@pytest.mark.parametrize(
    'whole_hour', [False, True], ids=['missing-field-hour', 'missing-whole-hour']
)
def test_download_keeps_missing_hour_as_nan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cds_client: FakeCDSClient,
    *,
    whole_hour: bool,
):
    monkeypatch.setattr(const, 'ERA5_FIRST_YEAR', 2000)
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 1, 8, tzinfo=UTC))

    def missing_hour(ds: xr.Dataset, request: Mapping, call: int) -> xr.Dataset:
        if len(request['time']) == 24 and (whole_hour or call == 1):
            return ds.isel(time=slice(1, None))
        return ds

    cds_client.transform = missing_hour
    store = get_store(tmp_path / 'store')
    era5.download_era5_data(store, tmp_path / 'cache', bbox=(55.3, 37.1, 55.2, 37.3))
    with open_dataset(store, 'daily') as daily:
        np.testing.assert_array_equal(
            daily.time, np.arange('2000-01-01', '2000-01-03', dtype='M8[D]')
        )
        assert np.isnan(daily.TMP.isel(time=0)).all()
        np.testing.assert_allclose(daily.TMP.isel(time=slice(1, None)), 20)
        np.testing.assert_allclose(daily.PEVPR, 4)
        if whole_hour:
            assert np.isnan(daily.PRES.isel(time=0)).all()
        else:
            np.testing.assert_allclose(daily.PRES, 1000)


def test_download_cli_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys

    from weatheasy._cli import main

    calls = []
    monkeypatch.setattr(
        era5, 'download_era5_data', lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'weatheasy',
            'download',
            'era5',
            '-d',
            str(tmp_path / 'store'),
            '--bbox',
            '55.3',
            '37.1',
            '55.2',
            '37.3',
        ],
    )
    main(configure_logging=False)
    assert calls[0][1]['bbox'] == (55.3, 37.1, 55.2, 37.3)


def requested_source(month: date, request: Mapping):
    names = {v.cds_name: v.nc_name for v in const.ERA5_VARS.values()}
    names.update({cds: nc for nc, cds in EXTRA.items()})
    times = [
        np.datetime64(f'{month:%Y-%m}-{day}T{hour}')
        for day in request['day']
        for hour in request['time']
    ]
    return source(month)[[names[name] for name in request['variable']]].sel(time=times)


def test_partial_request_missing_variable_preserves_raw_but_never_publishes_daily(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cds_client: FakeCDSClient,
):
    import zarr

    monkeypatch.setattr(const, 'ERA5_FIRST_YEAR', 2000)
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 6, tzinfo=UTC))
    broken = True

    def drop_variable(ds: xr.Dataset, _request: Mapping, call: int) -> xr.Dataset:
        return ds.drop_vars([next(iter(ds.data_vars))]) if broken and call == 2 else ds

    cds_client.transform = drop_variable
    read = era5.read_grib
    read_paths = []

    def track_read(path, required):  # noqa: ANN001
        read_paths.append(path)
        return read(path, required)

    monkeypatch.setattr(era5, 'read_grib', track_read)
    root = get_storage(str(tmp_path / 'store'))
    bbox = (55.3, 37.1, 55.2, 37.3)
    with pytest.raises(KeyError):
        era5.download_era5_data(root.store, tmp_path / 'cache', bbox=bbox)
    assert 'last_month' not in root[''].attrs
    assert 'daily' not in root
    assert len(list((tmp_path / 'cache/era5').glob('*.grib'))) == 2
    # Failed reads retain raw responses; retry encounters the same missing variable.
    with pytest.raises(KeyError):
        era5.download_era5_data(root.store, tmp_path / 'cache', bbox=bbox)
    assert len(cds_client.calls) == 3
    assert 'daily' not in root
    # Explicitly discard the invalid response before fetching corrected source data.
    read_paths[-1].unlink()
    broken = False
    era5.download_era5_data(root.store, tmp_path / 'cache', bbox=bbox)
    assert len(cds_client.calls) == 4  # Reuse the interrupted job as well as the cached file.
    assert 'job-2' in cds_client.resumed
    readonly = zarr.open_group(str(tmp_path / 'store'), mode='r')
    result = get_era5_data(
        store=readonly.store,
        begin=date(2000, 1, 1),
        end=date(2000, 1, 1),
        coords=Coords(55.3, 37.2),
        variables=['WIND'],
    )
    np.testing.assert_allclose(result, [[5]])


@pytest.mark.usefixtures('daily_fields')
def test_cache_publish_failure_retains_jobs_until_month_commits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cds_client: FakeCDSClient,
):
    monkeypatch.setattr(const, 'ERA5_FIRST_YEAR', 2000)
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 6, tzinfo=UTC))

    def fail_publish(_self, _paths):  # noqa: ANN001
        msg = 'cache upload interrupted'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(era5.DownloadCache, 'publish', fail_publish)
        store = get_store(tmp_path / 'store')
        bbox = (55.3, 37.1, 55.2, 37.3)
        with pytest.raises(OSError, match='cache upload interrupted'):
            era5.download_era5_data(store, bbox=bbox)
        attrs = era5.group_attrs(store, '')
        assert 'last_month' not in attrs
        assert set(attrs['era5_requests'].values()) == {'job-1', 'job-2'}
        assert era5.last_date(store, 'daily') is None
    # The temporary raw directory disappears: retry recovers the first job.
    era5.download_era5_data(get_store(tmp_path / 'store'), bbox=bbox)
    assert len(cds_client.calls) == 4
    assert set(cds_client.resumed) == {'job-1', 'job-2'}
    assert era5.group_attrs(store, '')['era5_requests'] == {}
    assert era5.available_period(store) == (date(2000, 1, 1), date(2000, 1, 31))


@pytest.mark.usefixtures('daily_fields')
def test_s3_monthly_cache_reused_by_fresh_preparation(
    remote_cache: FileStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cds_client: FakeCDSClient,
):
    monkeypatch.setattr(const, 'ERA5_FIRST_YEAR', 2000)
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 6, tzinfo=UTC))
    bbox = (55.3, 37.1, 55.2, 37.3)
    era5.download_era5_data(get_store(tmp_path / 'first'), remote_cache, bbox=bbox)
    assert len(cds_client.calls) == 4
    assert len(remote_cache.child('era5').glob('*.grib')) == 4
    era5.download_era5_data(get_store(tmp_path / 'second'), remote_cache, bbox=bbox)
    assert len(cds_client.calls) == 4
    with era5.open_dataset(get_store(tmp_path / 'second'), 'daily') as ds:
        np.testing.assert_array_equal(ds.time, np.arange('2000-01-01', '2000-02-01', dtype='M8[D]'))
        np.testing.assert_array_equal(ds.TMP[:, 0, 0], np.arange(31))


def test_grib_daily_reduction_is_lazy_and_uses_next_midnight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from collections import Counter

    from cfgrib import dataset as grib_dataset

    decoded = Counter()
    decode = grib_dataset.get_values_in_order

    def decode_field(message, shape):  # noqa: ANN001
        decoded[message['cfVarName']] += 1
        assert shape == (2, 3)
        return decode(message, shape)

    monkeypatch.setattr(grib_dataset, 'get_values_in_order', decode_field)
    main = read_grib(FIXTURES / 'day.grib', set(REQUIRED_INPUTS))
    boundary = read_grib(FIXTURES / 'midnight.grib', set(REQUIRED_INPUTS))
    assert not decoded  # Opening/merging fields must not unpack hourly weather arrays.
    np.testing.assert_allclose(main.latitude, [55.3, 55.2])
    np.testing.assert_allclose(main.longitude, [37.1, 37.2, 37.3])
    assert np.isnan(main.t2m.isel(time=0).to_numpy()[0, 0])
    assert decoded == {'t2m': 1}  # Select the hour before materializing the field.
    decoded.clear()
    result = era5.process_day(main.isel(time=slice(0, 24)), boundary, date(2000, 1, 1))
    for name in ('t2m', 'd2m', 'sp', 'u10', 'v10', 'skt', 'swvl1'):
        assert decoded[name] == 24
    assert decoded['tp'] == 1
    for name, expected in {
        'WIND': 5,
        'UGRD': 0,
        'VGRD': 0,
        'PRES': 1000,
        'PEVPR': 4,
        'LHTFL': 100,
        'SHTFL': 50,
        'DSWRF': 100,
        'DLWRF': 200,
        'USWRF': 25,
        'ULWRF': 210,
        'WEASD': 20,
    }.items():
        np.testing.assert_allclose(result[name], expected, atol=1e-4)
    np.testing.assert_allclose(result.PRATE, 12, atol=1e-4)
    assert np.isnan(result.TMP[0, 1, 0])
    assert np.isnan(result.TMIN[0, 1, 0])
    assert result.spatial_ref.attrs['semi_major_axis'] == 6371229
    assert result.attrs['source_grib']['main']['t2m'] == {'edition': 2, 'radius': 6367470}
    assert result.attrs['source_grib']['boundary']['tp'] == {'edition': 2, 'radius': 6367470}
    store = get_store(tmp_path / 'daily.zarr')
    write_batches(store, 'daily', [result])
    with open_dataset(store, 'daily') as stored:
        assert stored.attrs['source_grib'] == result.attrs['source_grib']
        assert stored.rio.crs.to_dict()['R'] == 6371229


@pytest.mark.parametrize('remote', [False, True], ids=['local-cache', 'remote-cache'])
@pytest.mark.usefixtures('daily_fields')
def test_processing_failure_preserves_download_before_grib_read(
    remote_cache: FileStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cds_client: FakeCDSClient,
    *,
    remote: bool,
):
    monkeypatch.setattr(const, 'ERA5_FIRST_YEAR', 2000)
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 6, tzinfo=UTC))
    location = remote_cache if remote else tmp_path / 'cache'
    reads = []
    remote_reads = []
    original_open = remote_cache.fs.open

    def track_open(path, mode='rb', **kwargs):  # noqa: ANN001
        if mode == 'rb':
            remote_reads.append(path)
        return original_open(path, mode, **kwargs)

    monkeypatch.setattr(remote_cache.fs, 'open', track_open)

    def fail_read(path, _required):  # noqa: ANN001
        reads.append(path)
        if remote:
            assert remote_cache.child('era5').exists(path.name)
            old = time.time() - 30 * 86400
            os.utime(path, (old, old))
            obsolete = path.parent / 'obsolete.grib'
            obsolete.write_bytes(b'obsolete')
            os.utime(obsolete, (old, old))
        else:
            assert path.parent == tmp_path / 'cache' / 'era5'
            assert path.is_file()
        msg = 'GRIB processing interrupted'
        raise ValueError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(era5, 'read_grib', fail_read)
        store = get_store(tmp_path / 'store')
        bbox = (55.3, 37.1, 55.2, 37.3)
        with pytest.raises(ValueError, match='GRIB processing interrupted'):
            era5.download_era5_data(store, location, bbox=bbox)
        assert len(reads) == 1
        assert reads[0].is_file()
        assert len(cds_client.calls) == 2
        assert era5.last_date(store, 'daily') is None
    era5.download_era5_data(get_store(tmp_path / 'store'), location, bbox=bbox)
    if remote:
        assert remote_reads == []
        assert not reads[0].exists()
        assert not (reads[0].parent / 'obsolete.grib').exists()
    assert len(cds_client.calls) == 4
    assert set(cds_client.resumed) == {'job-2'}
    assert era5.available_period(store) == (date(2000, 1, 1), date(2000, 1, 31))


def test_successor_is_submitted_before_download_and_both_jobs_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cds_client: FakeCDSClient
):
    from weatheasy import era5_download

    store = get_store(tmp_path / 'store')
    bbox = (55.3, 37.1, 55.2, 37.3)
    cache = tmp_path / 'cache'
    month = date(2000, 1, 1)
    end = date(2000, 2, 1)
    loader = monthly_inputs(cds_client, cache, bbox, store)
    loader.plan(month, end)
    assert len(cds_client.calls) == 1
    cds_client.jobs['job-1'].results_ready = False

    def finish_first(_delay: float):
        assert len(cds_client.calls) == 1
        cds_client.jobs['job-1'].results_ready = True

    def interrupt_download(_self, _request, call, _path):  # noqa: ANN001
        assert call == 1
        attrs = era5.group_attrs(store, '')
        assert set(attrs['era5_requests'].values()) == {'job-1', 'job-2'}
        assert attrs['era5_requests'][attrs['era5_active_request']] == 'job-2'
        msg = 'interrupted after submitting successor'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(
            era5_download,
            'time',
            SimpleNamespace(time=time.time, sleep=finish_first, monotonic=time.monotonic),
        )
        patch.setattr(FakeCDSClient, '_download', interrupt_download)
        with pytest.raises(OSError, match='interrupted after submitting successor'):
            loader.retrieve_period(month, date(2000, 1, 31), end)

    restarted = monthly_inputs(cds_client, cache, bbox, get_store(tmp_path / 'store'))
    restarted.plan(month, end)
    main, boundary = restarted.retrieve_period(month, date(2000, 1, 31), end)
    main.close()
    boundary.close()
    assert len(cds_client.calls) == 4
    assert set(cds_client.resumed) == {'job-1', 'job-2'}
    restarted.release(month)
    assert era5.group_attrs(store, '')['era5_requests'] == {}


@pytest.mark.parametrize(
    ('month', 'following', 'end'),
    [
        (date(2000, 1, 1), date(2000, 2, 1), date(2000, 3, 1)),
        (date(2000, 2, 1), date(2000, 3, 1), date(2000, 4, 1)),
        (date(2000, 12, 1), date(2001, 1, 1), date(2001, 2, 1)),
    ],
    ids=['into-leap-month', 'out-of-leap-month', 'year-boundary'],
)
def test_rolling_months_reuse_midnights_with_correct_daily_values(
    tmp_path: Path,
    cds_client: FakeCDSClient,
    month: date,
    following: date,
    end: date,
):
    def distinguish_midnights(ds: xr.Dataset, request: Mapping, _call: int) -> xr.Dataset:
        if 'tp' in ds:
            requested_month = date(int(request['year']), int(request['month']), 1)
            if requested_month == following:
                ds['tp'][:] = 0.019
                ds['tp'][0] = 0.012
            elif requested_month == end:
                ds['tp'][:] = 0.023
        return ds

    cds_client.transform = distinguish_midnights
    loader = monthly_inputs(
        cds_client,
        tmp_path / 'cache',
        (55.3, 37.1, 55.2, 37.3),
        get_store(tmp_path / 'store'),
    )
    loader.plan(month, end)
    main, boundary = loader.retrieve_period(month, following - const.ONE_DAY, end)
    np.testing.assert_array_equal(
        boundary.time,
        np.arange(np.datetime64(following), np.datetime64(end)).astype('datetime64[ns]'),
    )
    daily = era5.process_day(main, boundary, following - const.ONE_DAY)
    np.testing.assert_allclose(daily.PRATE, 12)
    main.close()
    boundary.close()
    loader.release(month)

    loader.plan(following, end)
    main, boundary = loader.retrieve_period(following, end - const.ONE_DAY, end)
    daily = era5.process_day(main, boundary, following)
    np.testing.assert_allclose(daily.PRATE, 19)
    np.testing.assert_allclose(daily.TMP, 20)
    np.testing.assert_allclose(daily.WIND, 5)
    daily = era5.process_day(main, boundary, end - const.ONE_DAY)
    np.testing.assert_allclose(daily.PRATE, 23)
    main.close()
    boundary.close()
    loader.release(following)

    assert len(cds_client.calls) == 7
    midnights = [request for request in cds_client.calls if request['time'] == ['00:00']]
    assert len(midnights) == 3
    assert all(set(request['variable']) == ACCUMULATED_VARIABLES for request in midnights)
    assert [
        (int(request['year']), int(request['month']), len(request['day'])) for request in midnights
    ] == [
        (month.year, month.month, (following - month).days),
        (following.year, following.month, (end - following).days),
        (end.year, end.month, 1),
    ]


def test_available_next_month_midnights_survive_waiting_for_its_boundary(
    remote_cache: FileStore, tmp_path: Path, cds_client: FakeCDSClient
):
    store = get_store(tmp_path / 'store')
    cache = era5.DownloadCache(tmp_path / 'cache', remote_cache)
    bbox = (55.3, 37.1, 55.2, 37.3)
    loader = monthly_inputs(cds_client, cache, bbox, store)
    # All February midnights are available, but March 1 is still unavailable.
    latest = date(2000, 2, 29)
    loader.plan(date(2000, 1, 1), latest)
    main, boundary = loader.retrieve_period(date(2000, 1, 1), date(2000, 1, 31), latest)
    assert boundary.sizes['time'] == 29
    np.testing.assert_array_equal(
        boundary.time,
        np.arange('2000-02-01', '2000-03-01', dtype='datetime64[D]').astype('datetime64[ns]'),
    )
    main.close()
    boundary.close()
    loader.release(date(2000, 1, 1))
    remaining = list(cache.root.glob('*.grib'))
    assert len(remaining) == 1
    assert remaining[0].name.startswith('200002-')
    old = time.time() - 30 * 86400
    os.utime(remaining[0], (old, old))

    cache.cleanup(needed_files(date(2000, 2, 1), latest, bbox).__contains__, max_age_days=7)
    assert remaining[0].is_file()
    assert len(cds_client.calls) == 4


@pytest.mark.parametrize('existing_month', [False, True], ids=['new-store', 'existing-store'])
@pytest.mark.usefixtures('cds_client')
def test_historical_download_writes_aligned_blocks_across_months(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    block_days: list[date],
    *,
    existing_month: bool,
):
    from weatheasy import storage

    store = get_store(tmp_path / 'store')
    bbox = (55.3, 37.1, 55.2, 37.3)
    if existing_month:
        monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 6, tzinfo=UTC))
        era5.download_era5_data(store, tmp_path / 'cache', bbox=bbox)
    writes = []
    original = storage._copy_staged

    def record_block(target, staged, count, written):  # noqa: ANN001
        if 'TMP' in staged:
            writes.append((count, written))
        return original(target, staged, count, written)

    monkeypatch.setattr(storage, '_copy_staged', record_block)
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 6, 6, tzinfo=UTC))
    era5.download_era5_data(store, tmp_path / 'cache', bbox=bbox, work_dir=tmp_path / 'work')
    expected = [(31, 97), (128, 24)] if existing_month else [(0, 128), (128, 24)]
    assert writes == expected
    assert era5.group_attrs(store, '')['last_month'] == [2000, 5]
    assert_block_result(store, block_days, tmp_path / 'work')


@pytest.mark.usefixtures('cds_client')
def test_restart_after_reduction_failure_reuses_local_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    block_days: list[date],
):
    store = get_store(tmp_path / 'store')
    bbox = (55.3, 37.1, 55.2, 37.3)
    work = tmp_path / 'work'
    reduce_day = era5.process_day

    def fail_reduction(main, boundary, day):  # noqa: ANN001
        if day == date(2000, 5, 10):
            msg = 'reduction interrupted'
            raise OSError(msg)
        return reduce_day(main, boundary, day)

    with monkeypatch.context() as patch:
        patch.setattr(era5, 'process_day', fail_reduction)
        with pytest.raises(OSError, match='reduction interrupted'):
            era5.download_era5_data(store, tmp_path / 'cache', bbox=bbox, work_dir=work)
    assert list(work.rglob('state.json'))
    assert era5.last_date(store, 'daily') == date(2000, 5, 7)
    era5.download_era5_data(
        get_store(tmp_path / 'store'), tmp_path / 'cache', bbox=bbox, work_dir=work
    )
    assert_block_result(store, block_days, work)


@pytest.mark.usefixtures('cds_client')
def test_restart_after_upload_failure_reuses_complete_local_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block_days: list[date]
):
    from weatheasy import storage

    store = get_store(tmp_path / 'store')
    bbox = (55.3, 37.1, 55.2, 37.3)
    work = tmp_path / 'work'
    copy = storage._copy_staged

    def fail_upload(target, staged, count, written):  # noqa: ANN001
        copy(target, staged, count, written)
        if 'TMP' in staged:
            msg = 'upload interrupted'
            raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(storage, '_copy_staged', fail_upload)
        with pytest.raises(OSError, match='upload interrupted'):
            era5.download_era5_data(store, tmp_path / 'cache', bbox=bbox, work_dir=work)
    assert list(work.rglob('state.json'))
    assert era5.last_date(store, 'daily') is None
    with pytest.raises(StorageError, match='completed'):
        open_dataset(store, 'daily')
    era5.download_era5_data(
        get_store(tmp_path / 'store'), tmp_path / 'cache', bbox=bbox, work_dir=work
    )
    assert_block_result(store, block_days, work)


@pytest.mark.usefixtures('cds_client')
def test_restart_after_commit_discards_already_published_local_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block_days: list[date]
):
    from weatheasy.era5_stage import DailyStage

    store = get_store(tmp_path / 'store')
    bbox = (55.3, 37.1, 55.2, 37.3)
    work = tmp_path / 'work'

    def fail_acknowledgement(_self):  # noqa: ANN001
        msg = 'acknowledgement interrupted'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(DailyStage, 'clear', fail_acknowledgement)
        with pytest.raises(OSError, match='acknowledgement interrupted'):
            era5.download_era5_data(store, tmp_path / 'cache', bbox=bbox, work_dir=work)
    assert list(work.rglob('state.json'))
    assert era5.last_date(store, 'daily') == date(2000, 5, 7)
    with open_dataset(store, 'daily') as saved:
        np.testing.assert_array_equal(saved.TMP[:, 0, 0], np.arange(128))
    era5.download_era5_data(
        get_store(tmp_path / 'store'), tmp_path / 'cache', bbox=bbox, work_dir=work
    )
    assert_block_result(store, block_days, work)


def test_restart_rejects_changed_grid_before_appending_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cds_client: FakeCDSClient
):
    from weatheasy.era5_stage import DailyStage

    monkeypatch.setattr(const, 'ERA5_FIRST_YEAR', 2000)
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 6, tzinfo=UTC))
    store = get_store(tmp_path / 'store')
    work = tmp_path / 'work'
    bbox = (55.3, 37.1, 55.2, 37.3)
    reduce_day = era5.process_day

    def interrupt(main, boundary, day):  # noqa: ANN001
        if day == date(2000, 1, 3):
            msg = 'reduction interrupted'
            raise OSError(msg)
        return reduce_day(main, boundary, day)

    with monkeypatch.context() as patch:
        patch.setattr(era5, 'process_day', interrupt)
        with pytest.raises(OSError, match='reduction interrupted'):
            era5.download_era5_data(store, bbox=bbox, work_dir=work)
    directory = next(work.rglob('state.json')).parent
    assert DailyStage(directory).dates() == (date(2000, 1, 1), date(2000, 1, 2))
    checkpoint = {path.name: path.read_bytes() for path in directory.iterdir()}

    # The temporary raw cache is gone; resumed CDS jobs now return a shifted grid.
    cds_client.transform = lambda ds, _request, _call: ds.assign_coords(latitude=ds.latitude + 1)
    with pytest.raises(StorageError, match='staging has a conflicting grid'):
        era5.download_era5_data(store, bbox=bbox, work_dir=work)
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == checkpoint
    assert era5.last_date(store, 'daily') is None


def test_local_checkpoint_failure_overwrites_only_unacknowledged_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, staging_days: xr.Dataset
):
    from weatheasy.era5_stage import DailyStage

    days = staging_days
    directory = tmp_path / 'stage'
    stage = DailyStage(directory)
    stage.append(days.isel(time=slice(0, 1)))
    replace = Path.replace

    def fail_checkpoint(path, destination):  # noqa: ANN001
        if path.name == 'state.part':
            msg = 'checkpoint interrupted'
            raise OSError(msg)
        return replace(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'replace', fail_checkpoint)
        with pytest.raises(OSError, match='checkpoint interrupted'):
            stage.append(days.isel(time=slice(1, 2)))
    recovered = DailyStage(directory)
    assert recovered.written == 1
    assert recovered.dates() == (date(2000, 1, 1), date(2000, 1, 1))
    replacement = days.isel(time=slice(1, 2)).copy(deep=True)
    replacement.TMP[:] = 40
    recovered.append(replacement)
    store = get_store(tmp_path / 'store')
    recovered.publish(store)
    with open_dataset(store, 'daily') as saved:
        np.testing.assert_array_equal(saved.TMP[0], [[10, np.nan], [11, 12]])
        np.testing.assert_array_equal(saved.TMP[1], [[40, 40], [40, 40]])
        np.testing.assert_array_equal(saved.time, days.time)


def test_staging_metadata_preserves_numpy_numbers(tmp_path: Path, staging_days: xr.Dataset):
    from weatheasy.era5_stage import DailyStage

    day = staging_days.isel(time=slice(0, 1)).copy()
    day.attrs['source_grib'] = {'edition': np.int64(2), 'radius': np.float32(6371229)}
    stage = DailyStage(tmp_path / 'stage')
    stage.append(day)
    restarted = DailyStage(tmp_path / 'stage')
    store = get_store(tmp_path / 'store')
    restarted.publish(store)
    with open_dataset(store, 'daily') as saved:
        assert saved.attrs['source_grib'] == {'edition': 2, 'radius': 6371229}


def test_unsupported_staging_metadata_does_not_advance_checkpoint(
    tmp_path: Path, staging_days: xr.Dataset
):
    from weatheasy.era5_stage import DailyStage

    day = staging_days.isel(time=slice(0, 1)).copy()
    day.attrs['source_grib'] = {'radius': object()}
    stage = DailyStage(tmp_path / 'stage')
    with pytest.raises(TypeError, match='Unsupported ERA5 metadata type: object'):
        stage.append(day)
    assert stage.written == 0
    assert not (tmp_path / 'stage' / 'state.json').exists()


def test_daily_tail_and_month_end_only_request_missing_days(
    january_store: tuple, monkeypatch: pytest.MonkeyPatch
):
    root, bbox, client = january_store
    del root[''].attrs['era5_provisional_months']  # Store prepared before provenance tracking.
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 7, tzinfo=UTC))
    client.calls.clear()
    era5.download_era5_data(root.store, bbox=bbox)
    assert [(r['day'], len(r['time'])) for r in client.calls] == [
        (['01'], 24),
        (['01'], 24),
        (['02'], 1),
    ]
    assert era5.available_period(root.store)[1] == date(2000, 2, 1)
    assert root[''].attrs['last_month'] == [2000, 1]
    assert set(root[''].attrs['era5_provisional_months']) == {'2000-01-01', '2000-02-01'}

    def set_midnight(ds, request, _call):  # noqa: ANN001
        if request['month'] == '03' and 'tp' in ds:
            ds['tp'][:] = 0.021
        return ds

    client.transform = set_midnight
    client.calls.clear()
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 3, 6, tzinfo=UTC))
    era5.download_era5_data(root.store, bbox=bbox)
    hourly = [r for r in client.calls if len(r['time']) == 24]
    assert len(hourly) == 2
    assert all(
        r['month'] == '02' and r['day'] == [f'{d:02d}' for d in range(2, 30)] for r in hourly
    )
    assert [
        (r['month'], r['day'][0], r['day'][-1]) for r in client.calls if len(r['time']) == 1
    ] == [
        ('02', '03', '29'),
        ('03', '01', '01'),
    ]
    with open_dataset(root.store, 'daily') as ds:
        np.testing.assert_array_equal(ds.time, np.arange('2000-01-01', '2000-03-01', dtype='M8[D]'))
        np.testing.assert_allclose(ds.PRATE.sel(time='2000-02-29'), 21)
    assert root[''].attrs['last_month'] == [2000, 2]


def test_daily_tail_resumes_original_requests_and_catches_up_in_same_run(
    january_store: tuple, monkeypatch: pytest.MonkeyPatch
):
    root, bbox, client = january_store
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 7, tzinfo=UTC))

    def stop_after_submit(_self, _request, _call, _path):  # noqa: ANN001
        msg = 'interrupted'
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(FakeCDSClient, '_download', stop_after_submit)
        with pytest.raises(OSError, match='interrupted'):
            era5.download_era5_data(root.store, bbox=bbox)
    assert len(client.calls) == 6
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 2, 8, tzinfo=UTC))
    era5.download_era5_data(root.store, bbox=bbox)
    assert [(r['day'], len(r['time'])) for r in client.calls[4:]] == [
        (['01'], 24),
        (['01'], 24),
        (['02'], 1),
        (['02'], 24),
        (['02'], 24),
        (['03'], 1),
    ]
    assert {'job-5', 'job-6'} <= set(client.resumed)
    assert era5.available_period(root.store)[1] == date(2000, 2, 2)


def test_finalization_verifies_boundary_and_replaces_only_the_provisional_month(
    january_store: tuple, monkeypatch: pytest.MonkeyPatch
):
    root, bbox, client = january_store
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 4, 6, tzinfo=UTC))
    newly_final = False
    checked = []

    def final_grib(path: Path) -> bool:
        with xr.open_dataset(path) as ds:
            month = str(ds.time[0].to_numpy().astype('M8[M]'))
        checked.append(month)
        return month == '2000-01' or newly_final

    def revise(ds, request, _call):  # noqa: ANN001
        if request['month'] == '01' and 't2m' in ds:
            ds['t2m'][:] = 303.15
        if request['month'] == '02' and request['day'] == ['01'] and 'tp' in ds:
            ds['tp'][:] = 0.011
        return ds

    monkeypatch.setattr(era5, 'is_final_grib', final_grib)
    client.transform = revise
    era5.download_era5_data(root.store, bbox=bbox)
    assert checked == ['2000-01'] * 3 + ['2000-02']
    assert root[''].attrs['era5_provisional_months']['2000-01-01'] == '2000-04-13'
    with open_dataset(root.store, 'daily') as ds:
        np.testing.assert_allclose(ds.TMP.sel(time='2000-01'), 20, atol=1e-5)
        np.testing.assert_allclose(ds.PRATE.sel(time='2000-01-31'), 8)

    derived = root.require_group('derived/heat')
    derived.attrs.update(depends_on=['daily'], source_changed_from='2000-01-15')
    newly_final = True
    monkeypatch.setattr(era5, 'utc_now', lambda: datetime(2000, 4, 13, tzinfo=UTC))
    era5.download_era5_data(root.store, bbox=bbox)
    assert root['derived/heat'].attrs['source_changed_from'] == '2000-01-01'
    assert '2000-01-01' not in root[''].attrs['era5_provisional_months']
    with open_dataset(root.store, 'daily') as ds:
        np.testing.assert_allclose(ds.TMP.sel(time='2000-01'), 30, atol=1e-5)
        np.testing.assert_allclose(ds.TMP.sel(time='2000-02-01'), 20, atol=1e-5)
        np.testing.assert_allclose(ds.PRATE.sel(time='2000-01-31'), 11)
        assert len(np.unique(ds.time)) == ds.sizes['time']
        assert ds.time[-1] == np.datetime64('2000-04-07')


def test_final_grib_rejects_mixed_experiment_versions(tmp_path: Path):
    from eccodes import codes_grib_new_from_samples, codes_release, codes_set, codes_write

    path = tmp_path / 'mixed.grib'
    handle = codes_grib_new_from_samples('regular_ll_sfc_grib1')
    try:
        with path.open('wb') as stream:
            codes_set(handle, 'experimentVersionNumber', '0001')
            codes_write(handle, stream)
        assert era5.is_final_grib(path)
        with path.open('ab') as stream:
            codes_set(handle, 'experimentVersionNumber', '0005')
            codes_write(handle, stream)
    finally:
        codes_release(handle)
    assert not era5.is_final_grib(path)


def test_expired_result_releases_completed_job_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cds_client: FakeCDSClient
):
    from requests import HTTPError, Response

    def expired(_self, _request, _call, _path):  # noqa: ANN001
        response = Response()
        response.status_code = 410
        raise HTTPError(response=response)

    store = get_storage(str(tmp_path / 'store')).store
    bbox = (55.3, 37.1, 55.2, 37.3)
    part = era5.month_parts(date(2000, 1, 1), bbox, boundary=True)[0]
    jobs = CdsRequests(cds_client, store)
    jobs.wait(part)
    output = tmp_path / 'output.grib'
    with monkeypatch.context() as patch:
        patch.setattr(FakeCDSClient, '_download', expired)
        with pytest.raises(HTTPError):
            jobs.download(part.key, output)
    assert not output.exists()
    assert era5.group_attrs(store, '')['era5_requests'] == {}
    restarted = CdsRequests(cds_client, store)
    restarted.wait(part)
    restarted.download(part.key, output)
    assert len(cds_client.calls) == 2
    with xr.open_dataset(output) as ds:
        assert ds.time[0] == np.datetime64('2000-01-01')


@pytest.mark.parametrize(
    ('reason', 'retry'), [('cost limits exceeded', False), ('service unavailable', True)]
)
def test_cds_processing_failures_do_not_immediately_resubmit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cds_client: FakeCDSClient,
    reason: str,
    *,
    retry: bool,
):
    from ecmwf.datastores.processing import ProcessingFailedError

    from weatheasy import era5_download

    class FailedJob:
        request_id = 'job-1'
        status = 'failed'

        @property
        def results_ready(self):
            raise ProcessingFailedError(reason)

    original_submit = FakeCDSClient.submit

    def submit(client, dataset, request):  # noqa: ANN001
        if client.calls:
            return original_submit(client, dataset, request)
        client.calls.append(request)
        remote = FailedJob()
        client.jobs[remote.request_id] = remote
        return remote

    clock = 1000

    def pause(seconds: float) -> None:
        nonlocal clock
        assert len(cds_client.calls) == 1
        assert seconds == 900
        clock += int(seconds)

    monkeypatch.setattr(
        era5_download,
        'time',
        SimpleNamespace(time=lambda: clock, monotonic=time.monotonic, sleep=pause),
    )
    monkeypatch.setattr(FakeCDSClient, 'submit', submit)
    store = get_storage(str(tmp_path / 'store')).store
    bbox = (55.3, 37.1, 55.2, 37.3)
    part = era5.month_parts(date(2000, 1, 1), bbox, boundary=True)[0]
    with pytest.raises(ProcessingFailedError, match=reason):
        CdsRequests(cds_client, store).wait(part)
    assert era5.group_attrs(store, '')['era5_active_request'] is None

    if retry:
        CdsRequests(cds_client, store).wait(part)
        assert clock == 1900
        assert len(cds_client.calls) == 2
    else:
        with pytest.raises(ProcessingFailedError, match=reason):
            CdsRequests(cds_client, store).wait(part)
        assert clock == 1000
        assert len(cds_client.calls) == 1
