# ruff: noqa: T201 - command writes JSON to stdout

import json
from argparse import Namespace

from weatheasy._cli._storage import Storage
from weatheasy.agro_summary import compare_russia


def run(args: Namespace) -> None:
    storage = Storage(args.store, args.dem)
    store = storage.store(args.store)
    print(
        json.dumps(
            compare_russia(
                store,
                args.source,
                args.begin,
                args.end,
                args.boundary,
                dem=storage.store(args.dem) if args.dem else None,
                gdd_base=args.gdd_base,
            ),
            allow_nan=False,
            indent=2,
        )
    )
