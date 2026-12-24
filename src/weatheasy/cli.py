"""Shared command registration helpers."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from argparse import ArgumentParser, Namespace
    from collections.abc import Callable


def lazy_command(module: str) -> Callable[[Namespace], None]:
    """Import the selected command only after parsing its arguments."""

    def run(args: Namespace) -> None:
        import_module(module).run(args)

    return run


def add_store_argument(parser: ArgumentParser, *, source: str = '', required: bool = False) -> None:
    parser.add_argument(
        '--store',
        '-d',
        '--data',
        required=required,
        default=None if not source else str(Path.cwd() / 'weatheasy' / f'{source}.zarr'),
        help='weather Zarr store, local path or s3:// URI',
    )
