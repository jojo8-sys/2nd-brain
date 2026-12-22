"""Shared fixtures. Every test runs against a temporary data folder, a fake keychain and no network."""

from __future__ import annotations

import os
import shutil
import socket
from pathlib import Path

import keyring
import pytest
from keyring.backend import KeyringBackend

from core import config
from core.storage import FileRecord, Storage

FIXTURE_VAULT = Path(__file__).parent / "fixtures" / "vault"
LOOPBACK = {"127.0.0.1", "::1", "localhost", "", None}


class MemoryKeyring(KeyringBackend):
    priority = 1

    def __init__(self) -> None:
        super().__init__()
        self.entries: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.entries.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.entries[service, username] = password

    def delete_password(self, service: str, username: str) -> None:
        if (service, username) not in self.entries:
            raise keyring.errors.PasswordDeleteError("not found")
        del self.entries[service, username]


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MemoryKeyring:
    """Keep tests away from the real data folder, home folder, keychain, API key and network."""
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC_", "SECOND_BRAIN_", "CLAUDE_")):
            monkeypatch.delenv(name)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv(config.DATA_DIR_ENV, str(tmp_path / "data"))

    backend = MemoryKeyring()
    previous = keyring.get_keyring()
    keyring.set_keyring(backend)

    real_connect, real_getaddrinfo = socket.socket.connect, socket.getaddrinfo

    def guarded_connect(self, address):
        if isinstance(address, tuple) and address[0] not in LOOPBACK:
            raise AssertionError(f"A test tried to reach the network: {address[0]}")
        return real_connect(self, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if host not in LOOPBACK:
            raise AssertionError(f"A test tried to look up a network name: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    yield backend
    keyring.set_keyring(previous)


@pytest.fixture
def paths() -> config.AppPaths:
    return config.app_paths()


@pytest.fixture
def storage(paths: config.AppPaths) -> Storage:
    store = Storage(paths.database)
    yield store
    store.close()


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    """A private copy of the fixture vault that a test may change."""
    return Path(shutil.copytree(FIXTURE_VAULT, tmp_path / "vault"))


@pytest.fixture
def make_file():
    """Build a FileRecord without touching the disk, for storage tests."""

    def make(folder_id: int, rel_path: str, **changes) -> FileRecord:
        values = {
            "folder_id": folder_id,
            "file_path": f"/vault/{folder_id}/{rel_path}",
            "rel_path": rel_path,
            "file_type": rel_path.rsplit(".", 1)[-1],
            "size_bytes": 10,
            "mtime_ns": 1,
            "modified_at": "2026-01-02T03:04:05Z",
            "sha256_hash": f"hash-of-{rel_path}",
        }
        return FileRecord(**{**values, **changes})

    return make


def database_bytes(storage: Storage) -> bytes:
    """Everything SQLite has on disk, including the write-ahead log."""
    files = storage.database.parent.glob(storage.database.name + "*")
    return b"".join(path.read_bytes() for path in files if not path.name.endswith("-shm"))
