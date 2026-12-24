from argparse import Namespace

from weatheasy.locations import Storage


def run(args: Namespace) -> None:
    storage = Storage(args.store, args.download_cache)
    store = storage.store(args.store)
    cache = storage.files(args.download_cache) if args.download_cache else None
    if args.source == 'cfs2':
        from weatheasy import download  # noqa: PLC0415

        download.download_cfs2_data(
            store,
            cache,
            work_dir=args.work_dir,
            work_max_age_days=args.work_max_age_days,
            proxy=args.proxy,
            reanalysis_recheck_days=args.reanalysis_recheck_days,
        )
    else:
        from weatheasy import era5  # noqa: PLC0415

        era5.download_era5_data(
            store,
            cache,
            work_dir=args.work_dir,
            work_max_age_days=args.work_max_age_days,
            proxy=args.proxy,
            bbox=tuple(args.bbox) if args.bbox else None,
        )
