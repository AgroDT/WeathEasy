# ruff: noqa: T201 - command writes JSON to stdout

import json
from argparse import Namespace

from weatheasy._cli._inputs import read_stations
from weatheasy._cli._storage import Storage
from weatheasy.correction.agro import TARGETS, train_field


def run(args: Namespace) -> None:
    storage = Storage(args.store, args.artifacts, args.stations)
    fields = [args.only] if args.only else list(TARGETS)
    observations = read_stations(
        storage.files(args.stations),
        columns=[
            'station_id',
            'lat',
            'lon',
            'date',
            *(TARGETS[field][0] for field in fields),
        ],
    )
    root = storage.group(args.store)
    for field in fields:
        report = train_field(
            args.source,
            root,
            storage.files(args.artifacts),
            observations,
            field,
            train=(args.train_begin, args.train_end),
            test=(args.test_begin, args.test_end),
        )
        print(json.dumps({field: report}, allow_nan=False))
