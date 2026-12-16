"""Command metadata and lazy command dispatch."""

from __future__ import annotations

import importlib
import logging
from argparse import (
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    ArgumentTypeError,
    _SubParsersAction,
)
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from weatheasy import const


if TYPE_CHECKING:
    from collections.abc import Iterator


try:
    from weatheasy._version import version
except ImportError:
    version = 'unknown version'


def _store(parser: ArgumentParser, *, source: str = '', required: bool = False) -> None:
    parser.add_argument(
        '--store',
        '-d',
        '--data',
        required=required,
        default=None if required else str(Path.cwd() / 'weatheasy' / f'{source}.zarr'),
        help='weather Zarr store, local path or s3:// URI',
    )


def _training_count(value: str) -> int | None:
    if value == 'auto':
        return None
    if not value.isdecimal() or int(value) < 1:
        msg = "expected 'auto' or a positive integer"
        raise ArgumentTypeError(msg)
    return int(value)


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        'weatheasy',
        description=(
            'Prepare and query weather data, correct biases, and interpolate station observations.'
        ),
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '-v', '--version', action='version', version=version, help='show version and exit'
    )
    groups = parser.add_subparsers(required=True)
    groups.add_parser(
        'list-vars',
        help='list available weather variables',
        description='List weather variable names and descriptions for each source.',
    ).set_defaults(handler='list_vars')
    _add_query(groups)
    _add_download(groups)
    _add_correction(groups)
    _add_agro(groups)
    _add_emdna(groups)
    return parser


def main(argv: list[str] | None = None, *, configure_logging: bool = True) -> None:
    args = _build_parser().parse_args(argv)
    if configure_logging:
        logging.basicConfig(
            format='%(asctime)s %(name)s [%(levelname)s] %(message)s', level=logging.INFO
        )
    command = importlib.import_module(f'weatheasy._cli.commands.{args.handler}')
    command.run(args)


def _add_query(groups: _SubParsersAction[ArgumentParser]) -> None:
    query = groups.add_parser(
        'query',
        help='query prepared weather data',
        description=(
            'Export daily weather variables for a point and an inclusive date range to CSV.'
        ),
    )
    sources = query.add_subparsers(dest='source', required=True)
    for source, variables in (
        ('cfs2', (*const.CFS2_BANDS, *const.CORRECTION_INFO)),
        ('cmip6', const.CMIP6_VARS),
        ('era5', (*const.ERA5_ALL_VARS, *const.CORRECTION_INFO)),
    ):
        sub = sources.add_parser(
            source,
            help=f'query prepared {source.upper()} weather data',
            description=f'Export daily {source.upper()} weather variables for a point to CSV.',
            formatter_class=ArgumentDefaultsHelpFormatter,
        )
        sub.set_defaults(handler='query')
        _store(sub, source=source)
        sub.add_argument(
            'begin', type=date.fromisoformat, help='first date, inclusive (YYYY-MM-DD)'
        )
        sub.add_argument('end', type=date.fromisoformat, help='last date, inclusive (YYYY-MM-DD)')
        sub.add_argument(
            'latitude', type=float, help='latitude in decimal degrees WGS84 (EPSG:4326)'
        )
        sub.add_argument(
            'longitude', type=float, help='longitude in decimal degrees WGS84 (EPSG:4326)'
        )
        sub.add_argument(
            'variables',
            choices=variables,
            nargs='+',
            metavar='var',
            help='weather variable names; use list-vars to see available variables',
        )
        sub.add_argument(
            '-o', '--output', default='stdout', help='CSV output path, s3:// URI or stdout'
        )
        sub.add_argument(
            '-p',
            '--precision',
            type=int,
            choices=range(1, 7),
            default=6,
            help='number of decimal places in CSV values',
        )


def _add_download(groups: _SubParsersAction[ArgumentParser]) -> None:
    download = groups.add_parser(
        'download',
        help='download and prepare weather data',
        description=(
            'Download source weather files and write prepared data to a source-specific Zarr store.'
        ),
    )
    sources = download.add_subparsers(dest='source', required=True)
    for source in ('cfs2', 'cmip6', 'era5'):
        sub = sources.add_parser(
            source,
            help=f'download and prepare {source.upper()} weather data',
            description=(
                f'Download {source.upper()} weather data and update its prepared Zarr store.'
            ),
            formatter_class=ArgumentDefaultsHelpFormatter,
        )
        sub.set_defaults(handler='download_cmip6' if source == 'cmip6' else 'download_reanalysis')
        _store(sub, source=source)
        sub.add_argument('--proxy', metavar='URL', help='proxy URL for weather source requests')
        sub.add_argument(
            '--download-cache',
            help='persistent raw-file cache, local path or s3:// URI; omitted uses temporary files',
        )
        sub.add_argument(
            '--work-dir',
            type=Path,
            help=(
                'local directory for remote cache files and CFS2/ERA5 weather blocks; '
                'unset uses the platform state directory'
            ),
        )
        sub.add_argument(
            '--work-max-age-days',
            type=int,
            default=7,
            help='retention of unneeded working files in days; needed files are always retained',
        )
        if source in ('era5', 'cfs2'):
            sub.add_argument(
                '--artifacts', help='apply published models from this directory after download'
            )
            sub.add_argument('--dem', help='prepared terrain for temp and precip correction')
            _only(sub)
        if source == 'cfs2':
            sub.add_argument(
                '--reanalysis-recheck-days',
                type=int,
                default=30,
                help='recheck incomplete reanalysis days within this many past days; 0 disables',
            )
        if source == 'era5':
            sub.add_argument(
                '--bbox',
                type=float,
                nargs=4,
                metavar=('NORTH', 'WEST', 'SOUTH', 'EAST'),
                help=(
                    'bounding box in decimal degrees WGS84, without antimeridian '
                    'crossing; omitted covers the globe'
                ),
            )


def _correction_bbox(parser: ArgumentParser) -> None:
    parser.add_argument(
        '--bbox',
        type=float,
        nargs=4,
        metavar=('NORTH', 'WEST', 'SOUTH', 'EAST'),
        help=(
            'CFSv2 correction bounds in WGS84 degrees; WEST > EAST crosses the '
            'antimeridian, omitted uses the whole prepared grid'
        ),
    )


def _dem_source(parser: ArgumentParser) -> None:
    parser.add_argument(
        '--dem-source',
        required=True,
        help=(
            'source elevation Zarr path, s3:// URI or HTTP(S) URL; '
            'requires EPSG:4326 (WGS84), assumed when CRS metadata is absent'
        ),
    )
    parser.add_argument(
        '--dem-elevation', default='elevation', help='source elevation variable in metres'
    )
    parser.add_argument('--dem-x', default='x', help='source longitude coordinate name')
    parser.add_argument('--dem-y', default='y', help='source latitude coordinate name')
    parser.add_argument(
        '--dem-headers-file',
        help=(
            'local JSON file of HTTP request headers, including authorization; HTTP(S) '
            'sources also support .netrc'
        ),
    )


def _correction_sources(parser: ArgumentParser, *, bbox: bool) -> Iterator[ArgumentParser]:
    sources = parser.add_subparsers(dest='source', required=True)
    for source, label in (('cfs2', 'CFSv2'), ('era5', 'ERA5')):
        sub = sources.add_parser(
            source,
            help=f'use {label} weather data',
            description=parser.description,
            formatter_class=ArgumentDefaultsHelpFormatter,
        )
        _store(sub, required=True)
        if bbox:
            if source == 'cfs2':
                _correction_bbox(sub)
            else:
                sub.set_defaults(bbox=None)
        yield sub


def _only(parser: ArgumentParser) -> None:
    parser.add_argument(
        '--only',
        choices=tuple(const.CORRECTION_FIELDS),
        help='select one model; omit to train all or apply all published models',
    )


def _add_correction(groups: _SubParsersAction[ArgumentParser]) -> None:
    correction = groups.add_parser(
        'correction',
        help='prepare terrain, train and evaluate models, and apply bias correction',
        description=(
            'Prepare terrain and station features, train source-specific models, and '
            'correct daily weather.'
        ),
    )
    actions = correction.add_subparsers(required=True)
    prepare = actions.add_parser(
        'prepare-dem',
        help='prepare terrain on a weather source correction grid',
        description=(
            'Aggregate source DEM heights onto the weather correction grid and save '
            'elevation and slopes to a separate Zarr store for apply.'
        ),
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    prepare.set_defaults(handler='correction_prepare_dem')
    for sub in _correction_sources(prepare, bbox=True):
        sub.add_argument('--output', '-o', required=True, help='terrain Zarr path or s3:// URI')
        _dem_source(sub)
        sub.add_argument('--overwrite', action='store_true', help='replace an existing output')

    stations = actions.add_parser(
        'prepare-stations',
        help='add native DEM features to station observations',
        description=(
            'Sample elevation and local slopes from the source DEM at station '
            'coordinates and write enriched observations for train.'
        ),
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    stations.set_defaults(handler='correction_prepare_stations')
    stations.add_argument(
        '--stations',
        required=True,
        help='station observations with lat/lon columns, Parquet path or s3:// URI',
    )
    stations.add_argument(
        '--output', '-o', required=True, help='enriched station Parquet path or s3:// URI'
    )
    _dem_source(stations)
    stations.add_argument('--overwrite', action='store_true', help='replace an existing output')

    train = actions.add_parser(
        'train',
        help='train daily weather correction models',
        description=(
            'Train daily models. Only temp and precip need terrain-enriched observations.'
        ),
    )
    train.set_defaults(handler='correction_train')
    for sub in _correction_sources(train, bbox=True):
        sub.add_argument(
            '--artifacts', default='artifacts', help='output model directory or s3:// URI'
        )
        sub.add_argument(
            '--coastline',
            type=Path,
            help='local WGS 84 coastline GeoJSON, required for precipitation training',
        )
        sub.add_argument(
            '--stations',
            required=True,
            help='station Parquet, local path or s3:// URI',
        )
        _only(sub)
        for name, value in (
            ('train-begin', '2000-01-01'),
            ('train-end', '2019-12-31'),
            ('test-begin', '2020-01-01'),
            ('test-end', '2025-12-31'),
        ):
            sub.add_argument(
                '--' + name,
                type=date.fromisoformat,
                default=value,
                help='inclusive date for tmin, tmax, wind, rh and dpt',
            )
        sub.add_argument(
            '--threads',
            type=_training_count,
            default='auto',
            metavar='N|auto',
            help='CPU threads per model for XGBoost and seasonal training',
        )
        sub.add_argument(
            '--jobs',
            type=_training_count,
            default='auto',
            metavar='N|auto',
            help='concurrent station CV folds for temp and precip',
        )
        sub.add_argument(
            '--cv-folds',
            type=int,
            default=5,
            help='station-grouped folds for temp and precip; 0 skips the scores',
        )

    evaluate = actions.add_parser(
        'evaluate',
        help='compare forecast and reanalysis corrections',
        description='Update the quality report using published models and the current forecast.',
    )
    sources = evaluate.add_subparsers(dest='source', required=True)
    cfs2 = sources.add_parser(
        'cfs2',
        help='check CFSv2 forecast consistency',
        description=evaluate.description,
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    cfs2.set_defaults(handler='correction_evaluate')
    _store(cfs2, required=True)
    cfs2.add_argument(
        '--artifacts', default='artifacts', help='model and report directory or s3:// URI'
    )
    cfs2.add_argument(
        '--dem', required=True, help='CFSv2 terrain from prepare-dem, Zarr path or s3:// URI'
    )
    cfs2.add_argument(
        '--only',
        choices=('temp', 'precip'),
        help='check one model; omit to check all published temperature and precipitation models',
    )

    apply = actions.add_parser(
        'apply',
        help='append corrected daily weather to the store',
        description=(
            'Apply published models and write '
            'corrected fields to the weather store. Resume after the last corrected day.'
        ),
    )
    apply.set_defaults(handler='correction_apply')
    for sub in _correction_sources(apply, bbox=False):
        sub.add_argument(
            '--artifacts', default='artifacts', help='trained model directory or s3:// URI'
        )
        _only(sub)
        sub.add_argument('--dem', help='prepared terrain required for temp and precip')
        sub.add_argument(
            '--begin',
            type=date.fromisoformat,
            help=('first date, inclusive (YYYY-MM-DD); omitted starts from the first pending day'),
        )
        sub.add_argument(
            '--end',
            type=date.fromisoformat,
            help=('last date, inclusive (YYYY-MM-DD); omitted includes all committed weather days'),
        )


def _add_emdna(groups: _SubParsersAction[ArgumentParser]) -> None:
    emdna = groups.add_parser(
        'emdna',
        help='interpolate station observations',
        description=(
            'Interpolate daily station observations and generate spatially correlated ensembles.'
        ),
    )
    kinds = emdna.add_subparsers(dest='kind', required=True)
    for kind in ('temperature', 'precipitation'):
        sub = kinds.add_parser(
            kind,
            help=f'interpolate {kind} and generate ensembles',
            description=(
                f'Interpolate daily {kind} observations and save ensembles, '
                f'uncertainty, and restart state.'
            ),
            formatter_class=ArgumentDefaultsHelpFormatter,
        )
        sub.set_defaults(handler='emdna')
        sub.add_argument('stations', help='station Parquet path or s3:// URI')
        sub.add_argument(
            'begin',
            nargs='?',
            type=date.fromisoformat,
            help='first date, inclusive (YYYY-MM-DD); omitted uses remaining observation dates',
        )
        sub.add_argument(
            'end',
            nargs='?',
            type=date.fromisoformat,
            help='last date, inclusive (YYYY-MM-DD); omitted includes all observation dates',
        )
        sub.add_argument(
            '-o', '--output', default=f'emdna_{kind}_results', help='result directory or s3:// URI'
        )
        sub.add_argument(
            '--era5',
            help=(
                'optional ERA5 predictors: directory of monthly daily NetCDF files, '
                'local or s3:// URI'
            ),
        )
        sub.add_argument('--n-ensemble', type=int, default=100, help='number of ensemble members')
        sub.add_argument(
            '--min-stations',
            type=int,
            default=20,
            help=(
                'minimum stations required per day and sought for each cell, extending '
                'beyond the search radius if needed'
            ),
        )
        sub.add_argument(
            '--max-stations',
            type=int,
            default=30,
            help='maximum nearest stations selected per cell',
        )
        sub.add_argument(
            '--search-radius', type=float, default=400.0, help='station search radius in km'
        )


def _add_agro(groups: _SubParsersAction[ArgumentParser]) -> None:
    agro = groups.add_parser('agro', help='calculate and compare agroclimate summaries')
    actions = agro.add_subparsers(required=True)
    for action in ('compare', 'point'):
        sub = actions.add_parser(action)
        sub.set_defaults(handler='agro_' + action)
        sub.add_argument('source', choices=('era5', 'cfs2'))
        _store(sub, required=True)
        sub.add_argument('begin', type=date.fromisoformat)
        sub.add_argument('end', type=date.fromisoformat)
        if action == 'compare':
            sub.add_argument('--boundary', required=True, type=Path, help='Russia WGS84 GeoJSON')
            sub.add_argument('--dem', help='prepared elevation Zarr for national ET0')
            sub.add_argument('--gdd-base', type=float, help='base temperature in degC for GDD')
        if action == 'point':
            sub.add_argument('latitude', type=float)
            sub.add_argument('longitude', type=float)
            sub.add_argument('--corrected', action='store_true')
            sub.add_argument('--altitude', type=float, help='metres above sea level for ET0')
            sub.add_argument('--gdd-base', type=float, help='base temperature in degC for GDD')
