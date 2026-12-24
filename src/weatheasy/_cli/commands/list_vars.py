from argparse import Namespace

from weatheasy.catalog import catalog
from weatheasy.storage import get_store


def run(args: Namespace) -> None:
    snapshot = catalog(get_store(args.store))
    for field in snapshot.fields:
        print(f'{field.name} [{field.units}] ({field.group})')  # noqa: T201
        print(f'  {field.en}')  # noqa: T201
        if field.ru != field.en:
            print(f'  {field.ru}')  # noqa: T201
