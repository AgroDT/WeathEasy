import logging
from argparse import Namespace

from weatheasy._cli._storage import Storage
from weatheasy.correction import apply
from weatheasy.correction.sources import SOURCES


def run(args: Namespace) -> None:
    storage = Storage(args.store, args.dem, args.artifacts)
    counts = apply.correct_store(
        SOURCES[args.source],
        storage.group(args.store),
        storage.files(args.artifacts),
        storage.store(args.dem) if args.dem else None,
        only=args.only,
        begin=args.begin,
        end=args.end,
    )
    log_counts(args.source, counts)


def log_counts(source: str, counts: dict[str, int]) -> None:
    for model, days in counts.items():
        logging.getLogger(__name__).info('%s %s: corrected %d days', source, model, days)
