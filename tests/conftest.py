import os
from pathlib import Path

import pytest
from fsspec.implementations.memory import MemoryFileSystem

from weatheasy.file_storage import FileStore


@pytest.fixture(name='isolated_settings', autouse=True)
def init_isolated_settings(monkeypatch: pytest.MonkeyPatch):
    for key in list(os.environ):
        if key.upper().startswith('WEATHEASY__'):
            monkeypatch.delenv(key)


@pytest.fixture(name='anyio_backend')
def get_anyio_backend():
    return 'asyncio'


@pytest.fixture(name='isolated_work_dir')
def init_isolated_work_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('USERPROFILE', str(tmp_path / 'home'))


@pytest.fixture(name='memory_fs')
def create_memory_fs():
    return MemoryFileSystem(global_store=False, skip_instance_cache=True)


@pytest.fixture(name='remote_cache')
def create_remote_cache(memory_fs: MemoryFileSystem):
    return FileStore(memory_fs, 'weather/raw')
