from argparse import Namespace

from weatheasy._cli._storage import Storage
from weatheasy.correction import quality
from weatheasy.correction.sources import FORECASTS


def run(args: Namespace) -> None:
    storage = Storage(args.store, args.artifacts, args.dem)
    quality.evaluate_forecast(
        FORECASTS[args.source],
        storage.group(args.store),
        storage.files(args.artifacts),
        storage.store(args.dem),
        only=args.only,
    )
