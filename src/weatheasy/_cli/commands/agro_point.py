# ruff: noqa: T201 - command writes JSON to stdout

import json
from argparse import Namespace

from weatheasy._cli._storage import Storage
from weatheasy.agro_summary import point_summary


def run(args: Namespace) -> None:
    store = Storage(args.store).store(args.store)
    print(
        json.dumps(
            point_summary(
                store,
                args.source,
                args.begin,
                args.end,
                latitude=args.latitude,
                longitude=args.longitude,
                corrected=args.corrected,
                altitude=args.altitude,
                gdd_base=args.gdd_base,
            ),
            allow_nan=False,
            indent=2,
        )
    )
