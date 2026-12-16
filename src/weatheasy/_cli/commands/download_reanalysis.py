from argparse import Namespace

from weatheasy._cli._storage import Storage


def run(args: Namespace) -> None:
    if not args.artifacts and (args.dem or args.only):
        msg = 'Download correction options require --artifacts'
        raise ValueError(msg)
    storage = Storage(args.store, args.download_cache, args.dem, args.artifacts)
    if args.artifacts:
        from weatheasy._cli.commands.correction_apply import log_counts  # noqa: PLC0415
        from weatheasy.correction import apply  # noqa: PLC0415
        from weatheasy.correction.sources import SOURCES  # noqa: PLC0415

        source = SOURCES[args.source]
        artifacts = storage.files(args.artifacts)
        names = apply.selected_models(source, artifacts, only=args.only, has_dem=bool(args.dem))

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
    if args.artifacts:
        dem = storage.store(args.dem) if args.dem else None
        counts = apply.apply_selected(source, storage.group(args.store), artifacts, dem, names)
        log_counts(args.source, counts)
