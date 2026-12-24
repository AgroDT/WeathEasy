"""Command metadata and lazy command dispatch."""

from __future__ import annotations

import logging
from argparse import (
    ArgumentDefaultsHelpFormatter,
    ArgumentError,
    ArgumentParser,
    _SubParsersAction,
)
from datetime import date
from importlib.metadata import entry_points
from pathlib import Path

from weatheasy.cli import add_store_argument, lazy_command


try:
    from weatheasy._version import version
except ImportError:
    version = 'unknown version'


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        'weatheasy',
        description='Prepare and query weather data.',
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '-v', '--version', action='version', version=version, help='show version and exit'
    )
    groups = parser.add_subparsers(required=True)
    listing = groups.add_parser(
        'list-vars',
        help='list available weather variables',
        description='List published variables, descriptions and units in a weather store.',
    )
    listing.set_defaults(handler=lazy_command('weatheasy._cli.commands.list_vars'))
    add_store_argument(listing, required=True)
    _add_query(groups)
    _add_download(groups)
    agro = _add_agro(groups)
    for plugin in entry_points(group='weatheasy.commands'):
        register = plugin.load()
        try:
            register({'': groups, 'agro': agro})
        except (ArgumentError, ValueError) as exc:
            parser.error(f'Cannot register {plugin.name}: {exc}')
    return parser


def main(argv: list[str] | None = None, *, configure_logging: bool = True) -> None:
    args = _build_parser().parse_args(argv)
    if configure_logging:
        logging.basicConfig(
            format='%(asctime)s %(name)s [%(levelname)s] %(message)s', level=logging.INFO
        )
    args.handler(args)


def _add_query(groups: _SubParsersAction[ArgumentParser]) -> None:
    query = groups.add_parser(
        'query',
        help='query prepared weather data',
        description=(
            'Export daily weather variables for a point and an inclusive date range to CSV.'
        ),
    )
    sources = query.add_subparsers(dest='source', required=True)
    for source in ('cfs2', 'cmip6', 'era5'):
        sub = sources.add_parser(
            source,
            help=f'query prepared {source.upper()} weather data',
            description=f'Export daily {source.upper()} weather variables for a point to CSV.',
            formatter_class=ArgumentDefaultsHelpFormatter,
        )
        sub.set_defaults(handler=lazy_command('weatheasy._cli.commands.query'), parser=sub)
        add_store_argument(sub, source=source)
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
        sub.set_defaults(
            handler=lazy_command(
                'weatheasy._cli.commands.download_cmip6'
                if source == 'cmip6'
                else 'weatheasy._cli.commands.download_reanalysis'
            )
        )
        add_store_argument(sub, source=source)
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


def _add_agro(groups: _SubParsersAction[ArgumentParser]) -> _SubParsersAction[ArgumentParser]:
    agro = groups.add_parser('agro', help='calculate agroclimate summaries')
    actions = agro.add_subparsers(required=True)
    sub = actions.add_parser('point', help='calculate an agroclimate summary at a point')
    sub.set_defaults(handler=lazy_command('weatheasy._cli.commands.agro_point'), parser=sub)
    sub.add_argument('source', choices=('era5', 'cfs2'))
    add_store_argument(sub, required=True)
    sub.add_argument('begin', type=date.fromisoformat)
    sub.add_argument('end', type=date.fromisoformat)
    sub.add_argument('latitude', type=float)
    sub.add_argument('longitude', type=float)
    for role in ('TMIN', 'TMAX', 'RH', 'WIND', 'DPT', 'PRES', 'DSWRF', 'EA', 'LHTFL', 'PEVPR'):
        sub.add_argument(f'--{role.lower()}', dest=role, metavar='NAME', help=f'field for {role}')
    sub.add_argument('--temperature', dest='TMP', metavar='NAME', help='field for TMP')
    sub.add_argument('--precipitation', dest='PRATE', metavar='NAME', help='field for PRATE')
    sub.add_argument(
        '--soil-water', dest='SOILW_0-0.1m', metavar='NAME', help='field for SOILW_0-0.1m'
    )
    sub.add_argument('--altitude', type=float, help='metres above sea level for ET0')
    sub.add_argument('--gdd-base', type=float, help='base temperature in degC for GDD')
    return actions
