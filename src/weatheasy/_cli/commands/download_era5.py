from argparse import Namespace
from os import getenv

from weatheasy import era5
from weatheasy._cli._storage import Storage


def run(args: Namespace) -> None:
    agro_artifacts = getattr(args, 'agro_artifacts', None) or getenv('WEATHEASY_AGRO_ARTIFACTS')
    storage = Storage(args.store, args.download_cache, agro_artifacts)
    cache = storage.files(args.download_cache) if args.download_cache else None
    era5.download_era5_data(
        storage.store(args.store),
        cache,
        work_dir=args.work_dir,
        work_max_age_days=args.work_max_age_days,
        proxy=args.proxy,
        bbox=tuple(args.bbox) if args.bbox else None,
        max_pending_requests=args.max_pending_requests,
    )

    if agro_artifacts:
        from weatheasy._cli.commands.agro_apply import apply_downloaded  # noqa: PLC0415

        apply_downloaded('era5', args.store, agro_artifacts, storage)
