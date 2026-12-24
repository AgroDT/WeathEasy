from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import xarray as xr
import zarr
from zarr.abc.store import Store

from weatheasy import const, download
from weatheasy.error import CFS2Error
from weatheasy.query import Coords, get_cfs2_data, get_cmip6_data
from weatheasy.storage import StorageError, get_store, open_dataset, prepare_dataset, write_batch
from weatheasy.util import get_storage


@pytest.fixture(name='previous_forecast')
def create_previous_forecast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root, _ = prepare_cfs2(tmp_path, monkeypatch, missing_reanalysis=False)
    previous_reanalysis = prepare_previous_forecast(root)
    monkeypatch.setattr(download, 'utc_now', lambda: datetime(2026, 9, 23, tzinfo=UTC))
    monkeypatch.setattr(download._Cfs2ReanalysisDownloader, '__call__', lambda _self, _day: [])
    return root, previous_reanalysis, tmp_path / 'work'


@pytest.mark.parametrize('hour', [0, 12])
def test_cmip6_download_getter_resume_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hour: int,
):
    monkeypatch.setattr(const, 'CMIP6_FIRST_YEAR', 2000)
    monkeypatch.setattr(const, 'CMIP6_LAST_YEAR', 2000)
    monkeypatch.setattr(const, 'CMIP6_VARS', {'tas': const.CMIP6_VARS['tas']})
    times = np.arange(np.datetime64('2000-01-01'), np.datetime64('2001-01-01')) + np.timedelta64(
        hour, 'h'
    )
    values = np.full((366, 3, 2), 273.15, dtype='float32')
    values[:, 2] = 283.15
    values[59, 2] = 290
    source = tmp_path / 'source.nc'
    xr.Dataset(
        {'tas': (('time', 'lat', 'lon'), values, {'units': 'K'})},
        coords={'time': times, 'lat': [-25.125, 0.125, 55.125], 'lon': [0.125, 0.375]},
    ).to_netcdf(source)
    calls = []

    def load(*args):
        calls.append(args[2])
        return source

    monkeypatch.setattr(download, '_load_cmip6_dataset', load)
    root = get_storage(str(tmp_path / 'data'))
    download.download_cmip6_data(get_store(tmp_path / 'data'))
    download.download_cmip6_data(root.store)
    assert calls == [2000]
    np.testing.assert_allclose(
        get_cmip6_data(
            store=get_store(tmp_path / 'data'),
            begin=date(2000, 2, 28),
            end=date(2000, 3, 1),
            coords=Coords(55.125, 0.125),
            variables=['tas'],
        ),
        [[283.15, 290, 283.15]],
    )
    from weatheasy.__main__ import main

    target = tmp_path / 'result.csv'
    main(
        [
            'query',
            'cmip6',
            '-d',
            str(tmp_path / 'data'),
            '-o',
            str(target),
            '2000-02-29',
            '2000-02-29',
            '55.125',
            '0.125',
            'tas',
        ],
        configure_logging=False,
    )
    assert target.read_text() == 'DATE,tas\n2000-02-29,290\n'


def test_cmip6_daily_precipitation_integrates_mean_flux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(const, 'CMIP6_FIRST_YEAR', 2000)
    monkeypatch.setattr(const, 'CMIP6_LAST_YEAR', 2000)
    monkeypatch.setattr(const, 'CMIP6_VARS', {'pr': const.CMIP6_VARS['pr']})
    source = tmp_path / 'pr.nc'
    rates = np.array([[[0.0001, np.nan], [0, 0.00025]]], dtype='float32')
    xr.Dataset(
        {'pr': (('time', 'lat', 'lon'), rates, {'units': 'kg m-2 s-1'})},
        coords={'time': [np.datetime64('2000-01-01T12')], 'lat': [0, 1], 'lon': [0, 1]},
    ).to_netcdf(source)
    monkeypatch.setattr(download, '_load_cmip6_dataset', lambda *_: source)
    store = get_store(tmp_path / 'prepared')
    download.download_cmip6_data(store)
    with open_dataset(store, 'pr') as result:
        np.testing.assert_allclose(result.pr, [[[8.64, np.nan], [0, 21.6]]], rtol=1e-6)
        assert result.pr.attrs['units'] == 'mm/day'
        assert result.pr.attrs['cell_methods'] == 'time: sum'
        assert result.pr.attrs['long_name'] == 'Daily precipitation, mm/day'
        assert result.pr.attrs['long_name_ru'] == 'Суточные осадки, мм/сутки'
        assert result.attrs['source_units'] == {'pr': 'kg m-2 s-1'}


def write_grib(path: Path, when: datetime, values: list[tuple[int, ...]]):
    ec = pytest.importorskip('eccodes')
    with path.open('wb') as stream:
        for item in values:
            category, number, value = (0, *item) if len(item) == 2 else item
            h = ec.codes_grib_new_from_samples('regular_ll_sfc_grib2')
            for key, val in {
                'Ni': 3,
                'Nj': 2,
                'latitudeOfFirstGridPointInDegrees': 56,
                'latitudeOfLastGridPointInDegrees': 55,
                'longitudeOfFirstGridPointInDegrees': 0,
                'longitudeOfLastGridPointInDegrees': 2,
                'iDirectionIncrementInDegrees': 1,
                'jDirectionIncrementInDegrees': 1,
                'shapeOfTheEarth': 6,
                'dataDate': int(when.strftime('%Y%m%d')),
                'dataTime': when.hour * 100,
                'discipline': 0,
                'parameterCategory': category,
                'parameterNumber': number,
                'typeOfFirstFixedSurface': 103,
                'scaledValueOfFirstFixedSurface': 2,
            }.items():
                ec.codes_set(h, key, val)
            ec.codes_set_values(h, np.full(6, value))
            ec.codes_write(h, stream)
            ec.codes_release(h)


def forecast(self: download._Cfs2ForecastDownloader, begin: date, end: date):
    download_dir = self._download_dir
    day = begin
    while day < end:
        for kind in ('flx', 'pgb'):
            for hour in (0, 6, 12, 18):
                path = download_dir.file(f'{kind}{day:%Y%m%d}{hour:02d}.grb2')
                write_grib(
                    path,
                    datetime.combine(day, datetime.min.time()).replace(hour=hour),
                    [(0, 290), (4, 310 + hour), (5, 270 - hour), (1, 1, 60)],
                )
        day += const.ONE_DAY


def prepare_cfs2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, missing_reanalysis: bool):
    # Min and max are intentionally different fields; sharing the old band fails.
    flx = {name: const.CFS2_FLX_BANDS[name] for name in ('TMP', 'TMIN', 'TMAX')}
    monkeypatch.setattr(const, 'CFS2_FLX_BANDS', flx)
    monkeypatch.setattr(const, 'CFS2_REANALYSIS_FIRST_DATE', date(2026, 9, 17))
    monkeypatch.setattr(const, 'CFS2_FORECAST_DAYS', const.ONE_DAY * 2)
    monkeypatch.setattr(download, 'utc_now', lambda: datetime(2026, 9, 22, tzinfo=UTC))
    calls = []

    def reanalysis(_self: download._Cfs2ReanalysisDownloader, day: date):
        calls.append(day)
        if missing_reanalysis and day == date(2026, 9, 18):
            return []
        paths = []
        for hour in (0, 6, 12, 18):
            path = tmp_path / f'r{day}-{hour}.grb2'
            write_grib(
                path,
                datetime.combine(day, datetime.min.time()).replace(hour=hour),
                [(0, 280), (4, 300 + hour), (5, 260 - hour), (1, 1, 50)],
            )
            paths.append(path)
        return paths

    monkeypatch.setattr(
        download._Cfs2ReanalysisDownloader,
        '__call__',
        reanalysis,
    )

    monkeypatch.setattr(download._Cfs2ForecastDownloader, '__call__', forecast)
    root = get_storage(str(tmp_path / 'data'))
    download.download_cfs2_data(get_store(tmp_path / 'data'), work_dir=tmp_path / 'work')
    return root, calls


@pytest.mark.parametrize('missing_reanalysis', [False, True], ids=['complete', 'missing-history'])
def test_cfs2_public_download_extrema_missing_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, missing_reanalysis: bool
):
    root, calls = prepare_cfs2(tmp_path, monkeypatch, missing_reanalysis=missing_reanalysis)
    download.download_cfs2_data(root.store, work_dir=tmp_path / 'work')
    expected_calls = [date(2026, 9, 17), date(2026, 9, 18)]
    if missing_reanalysis:
        expected_calls.append(date(2026, 9, 18))
    assert calls == expected_calls
    result = get_cfs2_data(
        store=get_store(tmp_path / 'data'),
        begin=date(2026, 9, 18),
        end=date(2026, 9, 19),
        coords=Coords(55, 0),
        variables=['TMP', 'TMIN', 'TMAX', 'RH'],
    )
    expected = np.array([[6.85, 16.85], [-31.15, -21.15], [44.85, 54.85], [50, 60]])
    if missing_reanalysis:
        expected[:, 0] = np.nan
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-4)


def test_cfs2_rejects_uncommitted_reanalysis(tmp_path: Path):
    root = get_storage(str(tmp_path / 'data'))
    data = xr.Dataset(
        {'TMP': (('time', 'latitude', 'longitude'), np.full((1, 2, 2), 12.5), {'units': 'degC'})},
        coords={'time': [np.datetime64('2026-09-18')], 'latitude': [55, 56], 'longitude': [0, 1]},
    )
    write_batch(root.store, 'reanalysis/flx', prepare_dataset(data, crs='EPSG:4326'))
    root[''].attrs['updated'] = '2026-09-22'

    def read():
        return get_cfs2_data(
            store=get_store(tmp_path / 'data'),
            begin=date(2026, 9, 18),
            end=date(2026, 9, 18),
            coords=Coords(55, 0),
            variables=['TMP'],
        )

    np.testing.assert_array_equal(read(), [[12.5]])
    root['reanalysis/flx'].attrs['write_state'] = 'writing'
    with pytest.raises(StorageError, match='completed'):
        read()


def prepare_previous_forecast(root: zarr.Group):
    with open_dataset(root.store, 'forecast/pgb') as raw:
        output = prepare_dataset(raw[['RH']].rename(RH='humidity-index').load(), crs=raw.rio.crs)
    output.attrs.update(depends_on=['forecast/pgb'], forecast_updated='2026-09-22')
    write_batch(root.store, 'forecast/local', output)
    # Both previous provider grids must be removed before either new write.
    for path in ('forecast/flx', 'forecast/pgb'):
        root[path].attrs['old_forecast'] = True
    previous_reanalysis = {}
    for kind in ('flx', 'pgb'):
        with open_dataset(root.store, f'reanalysis/{kind}') as dataset:
            previous_reanalysis[kind] = dataset.load()
    return previous_reanalysis


def test_forecast_decode_failure_preserves_previous_issue(
    previous_forecast: tuple, monkeypatch: pytest.MonkeyPatch
):
    root, _, work_dir = previous_forecast
    original_read = download.read_cfs2

    def fail_decode(path: Path, *, kind: str, product: Literal['reanalysis', 'forecast']):
        if kind == 'pgb' and product == 'forecast':
            msg = 'invalid PGB input'
            raise ValueError(msg)
        return original_read(path, kind=kind, product=product)

    with monkeypatch.context() as patch:
        patch.setattr(download, 'read_cfs2', fail_decode)
        with pytest.raises(ValueError, match='invalid PGB input'):
            download.download_cfs2_data(root.store, work_dir=work_dir)
        assert root[''].attrs['updated'] == '2026-09-22'
        assert root['forecast/pgb'].attrs['old_forecast']
        assert 'source_changed_from' not in root['forecast/local'].attrs
        with open_dataset(root.store, 'forecast/pgb') as previous:
            np.testing.assert_allclose(previous.RH, 60)
        assert not list(work_dir.glob('weatheasy-forecast-*'))


def test_interrupted_second_grid_withdraws_forecast_until_retry(
    previous_forecast: tuple, monkeypatch: pytest.MonkeyPatch
):
    root, previous_reanalysis, work_dir = previous_forecast
    original_write = download.write_staged

    def fail_second_grid(
        store: Store,
        group: str,
        *args,
        **kwargs,
    ):
        assert const.CFS2_KEY_UPDATED not in root[''].attrs
        for path in ('forecast/flx', 'forecast/pgb'):
            assert path not in root or 'old_forecast' not in root[path].attrs
        assert root['forecast/local'].attrs['source_changed_from'] == '2026-09-19'
        if group == 'forecast/pgb':
            msg = 'simulated interrupted second-grid write'
            raise OSError(msg)
        return original_write(store, group, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(download, 'write_staged', fail_second_grid)
        with pytest.raises(OSError, match='second-grid'):
            download.download_cfs2_data(root.store, work_dir=work_dir)
        assert const.CFS2_KEY_UPDATED not in root[''].attrs

        with pytest.raises(CFS2Error):
            get_cfs2_data(
                store=root.store,
                begin=date(2026, 9, 23),
                end=date(2026, 9, 23),
                coords=Coords(55, 0),
                variables=['TMP'],
            )
        # Forecast replacement preserves the committed reanalysis.
        assert 'reanalysis/flx' in root
        for kind, before in previous_reanalysis.items():
            with open_dataset(root.store, f'reanalysis/{kind}') as after:
                xr.testing.assert_equal(after.isel(time=slice(0, 2)), before)
                assert after.time.to_numpy()[-1] == np.datetime64('2026-09-19')
                for field in after.data_vars.values():
                    assert np.isnan(field[-1]).all()
                previous_reanalysis[kind] = after.load()
    download.download_cfs2_data(root.store, work_dir=work_dir)
    for kind, before in previous_reanalysis.items():
        with open_dataset(root.store, f'reanalysis/{kind}') as after:
            xr.testing.assert_identical(after, before)
    assert root[''].attrs['updated'] == '2026-09-23'
    assert set(root.get_group('forecast').group_keys()) == {'flx', 'pgb', 'local'}
    assert root['forecast/local'].attrs['forecast_updated'] == '2026-09-22'
    assert root['forecast/flx'].attrs['forecast_updated'] == '2026-09-23'
    # Direct consumers use a permanent group path; no pointer lookup is needed.
    with xr.open_zarr(root.store, group='forecast/flx', consolidated=False, chunks=None) as direct:
        np.testing.assert_allclose(direct.TMP.to_numpy(), 16.85, atol=1e-4)
    actual = get_cfs2_data(
        store=root.store,
        begin=date(2026, 9, 23),
        end=date(2026, 9, 23),
        coords=Coords(55, 0),
        variables=['TMP', 'RH'],
    )
    np.testing.assert_allclose(actual, [[16.85], [60]], atol=1e-4)


def test_http_prepared_data_uses_getter_without_prepare_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import sys

    pytest.importorskip('fastapi')
    from starlette.testclient import TestClient

    from weatheasy.web import create_app
    from weatheasy.web.config import Settings, SourceSettings, SourcesSettings

    root = get_storage(str(tmp_path / 'store'))
    ds = xr.Dataset(
        {
            'tas': (
                ('time', 'latitude', 'longitude'),
                np.full((1, 2, 2), 280, dtype='float32'),
                {'units': 'K'},
            )
        },
        coords={
            'time': [np.datetime64('2000-01-01')],
            'latitude': [54.0, 55.0],
            'longitude': [0.0, 1.0],
        },
    )
    write_batch(root.store, 'tas', prepare_dataset(ds, crs='EPSG:4326'))
    app = create_app(
        Settings(
            sources=SourcesSettings(cmip6=SourceSettings(store=str(tmp_path / 'store'))),
            _env_file=None,
        )
    )
    monkeypatch.setitem(sys.modules, 'cfgrib', None)
    monkeypatch.setitem(sys.modules, 'eccodes', None)

    with TestClient(app) as client:
        response = client.get(
            '/cmip6',
            params={
                'begin': '2000-01-01',
                'end': '2000-01-01',
                'lat': 55,
                'lon': 0,
                'var': 'tas',
            },
        )
    assert response.status_code == 200, response.text
    assert response.json() == [{'tas': 280, 'date': '2000-01-01'}]


@pytest.mark.parametrize('file_count', [0, 1, 2, 3, 4])
def test_daily_cfs2_requires_all_files_for_every_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_count: int
):
    names = ('TMP', 'TMIN', 'TMAX')
    monkeypatch.setattr(
        const, 'CFS2_FLX_BANDS', {name: const.CFS2_FLX_BANDS[name] for name in names}
    )
    paths = []
    for hour in (0, 6, 12, 18):
        path = tmp_path / f'sample-{hour}.grb2'
        write_grib(
            path,
            datetime(2026, 9, 22, hour, tzinfo=UTC),
            [(0, 280 + hour), (4, 300 + hour), (5, 260 - hour)],
        )
        paths.append(path)
    template = download.read_cfs2(paths[0], kind='flx')
    daily = download._daily_cfs2(paths[:file_count], 'flx', date(2026, 9, 22), template)
    np.testing.assert_array_equal(daily.time, [np.datetime64('2026-09-22')])
    # The GRIB temperatures in kelvin are converted to degrees Celsius.
    for name, expected in (('TMP', 15.85), ('TMIN', -31.15), ('TMAX', 44.85)):
        np.testing.assert_allclose(
            daily[name], expected if file_count == 4 else np.nan, rtol=0, atol=1e-4
        )


def test_cfs2_parallel_days_preserve_order_missing_days_and_daily_means(tmp_path: Path):
    days = []
    for index in range(9):
        day = date(2026, 9, 1) + index * const.ONE_DAY
        paths = []
        if index != 3:
            for hour in (0, 6, 12, 18):
                path = tmp_path / f'pgb{day:%Y%m%d}{hour:02d}.grb2'
                write_grib(
                    path,
                    datetime(2026, 9, index + 1, hour, tzinfo=UTC),
                    [(1, 1, 40 + index + hour)],
                )
                paths.append(path)
        days.append((day, paths))
    template = download.read_cfs2(days[0][1][0], kind='pgb', product='forecast')
    results = list(download._cfs2_days(days, 'pgb', template, product='forecast'))
    assert len(results) == 9
    for index, result in enumerate(results):
        np.testing.assert_array_equal(result.time, [np.datetime64('2026-09-01') + index])
        np.testing.assert_array_equal(result.RH, np.nan if index == 3 else 49 + index)
        assert result.RH.attrs['cell_methods'] == 'time: mean'
