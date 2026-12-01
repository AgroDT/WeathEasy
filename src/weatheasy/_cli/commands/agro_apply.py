# ruff: noqa: T201 - command writes JSON to stdout

import json
from argparse import Namespace

from weatheasy._cli._storage import Storage


def apply_downloaded(source: str, store: str, artifacts: str, storage: Storage) -> None:
    from weatheasy.correction.agro import apply_pending  # noqa: PLC0415

    print(json.dumps(apply_pending(source, storage.group(store), storage.files(artifacts))))


def run(args: Namespace) -> None:
    apply_downloaded(args.source, args.store, args.artifacts, Storage(args.store, args.artifacts))
