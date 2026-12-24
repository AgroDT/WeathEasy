from argparse import Namespace
from importlib.metadata import EntryPoint

import pytest

from weatheasy import _cli
from weatheasy.cli import CommandGroups


def register(groups: CommandGroups) -> None:
    def emit(args: Namespace) -> None:
        print(args.value)  # noqa: T201

    for parent in ('', 'agro'):
        sub = groups[parent].add_parser('sample', help='sample')
        sub.add_argument('value')
        sub.set_defaults(handler=emit)


def plugins(*, group: str) -> list[EntryPoint]:
    if group != 'weatheasy.commands':
        return []
    return [EntryPoint('sample', f'{__name__}:register', group)]


def test_plugin_discovery_and_dispatch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    monkeypatch.setattr(_cli, 'entry_points', plugins)
    _cli.main(['sample', 'first'], configure_logging=False)
    _cli.main(['agro', 'sample', 'second'], configure_logging=False)
    assert capsys.readouterr().out == 'first\nsecond\n'

    monkeypatch.setattr(_cli, 'entry_points', lambda **_: [])
    with pytest.raises(SystemExit) as exc:
        _cli.main(['sample', 'third'], configure_logging=False)
    assert exc.value.code == 2


def test_duplicate_registration_cannot_replace_handler(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    monkeypatch.setattr(_cli, 'entry_points', lambda **kwargs: plugins(**kwargs) * 2)
    with pytest.raises(SystemExit) as exc:
        _cli.main(['sample', 'ambiguous'], configure_logging=False)
    assert exc.value.code == 2
    assert 'Cannot register sample' in capsys.readouterr().err
