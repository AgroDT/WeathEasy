# ruff: noqa: T201 - command writes JSON to stdout

import json
from argparse import Namespace

from weatheasy.agro_summary import METRICS, point_summary
from weatheasy.error import BaseValueError
from weatheasy.locations import Storage


def run(args: Namespace) -> None:
    store = Storage(args.store).store(args.store)
    variables = {role: name for role in METRICS if (name := getattr(args, role)) is not None}
    try:
        summary = point_summary(
            store,
            args.source,
            args.begin,
            args.end,
            latitude=args.latitude,
            longitude=args.longitude,
            variables=variables,
            altitude=args.altitude,
            gdd_base=args.gdd_base,
        )
    except BaseValueError as exc:
        args.parser.error(str(exc))
    print(json.dumps(summary, allow_nan=False, indent=2))
