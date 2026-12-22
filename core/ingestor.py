"""Keeps the index in step with the watched folders.

Comparing the folders with the database is the only source of truth. File system events just say when to
compare, so renames, missed events and changes made while the app was closed are all handled the same way.
"""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import stat
import threading
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import filelock
import watchfiles

from core.config import AppPaths, log
from core.parsers import UnreadableFile, chunk_sections, clean_text, parse
from core.storage import FileRecord, Folder, KnownFile, Storage
from core.tagging import local_tags

FILE_TYPES = {".pdf": "pdf", ".md": "md", ".markdown": "md", ".txt": "txt", ".csv": "csv"}
SKIPPED_FOLDERS = {"node_modules", "__pycache__", "site-packages", "venv", "$recycle.bin"}
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_ATTEMPTS = 3
INDEX_VERSION = 1  # raise this when parsing or tagging improves, so every file is read again

# Files that OneDrive and iCloud list but haven't downloaded. Opening one would download it.
_WINDOWS_NOT_LOCAL = 0x1000 | 0x40000 | 0x400000  # OFFLINE, RECALL_ON_OPEN, RECALL_ON_DATA_ACCESS
_MACOS_DATALESS = 0x40000000

CLOUD_ONLY = "This file is only in the cloud. Download it to this computer to include it."
CANNOT_OPEN = "This file couldn't be opened. Another program may be using it, or you may not have access."
TOO_LARGE = f"This file is larger than {MAX_FILE_BYTES // 1024**2} MB, so it isn't included."
CRASHED = "The app stopped unexpectedly while reading this file, so it was set aside. Rescan to try again."
APP_PROBLEM = "The app had a problem reading this file."


@dataclass
class ScanReport:
    added: int = 0
    updated: int = 0
    moved: int = 0
    removed: int = 0
    unchanged: int = 0
    waiting: int = 0  # can't be read right now, so try again soon
    complete: bool = True


@dataclass
class _Listing:
    files: list[tuple[str, os.stat_result]]
    hidden_from_us: list[str]  # paths that exist but couldn't be opened


class _Gone:
    """Entries whose file is no longer where it was. Some of them turn up under a new path."""

    def __init__(self, entries: Iterable[KnownFile]) -> None:
        self.ids = {entry.id for entry in entries}
        self._by_hash: dict[str, list[KnownFile]] = defaultdict(list)
        for entry in entries:
            self._by_hash[entry.sha256_hash].append(entry)

    def take(self, sha256_hash: str) -> KnownFile | None:
        if not self._by_hash.get(sha256_hash):
            return None
        entry = self._by_hash[sha256_hash].pop()
        self.ids.remove(entry.id)
        return entry


class Ingestor:
    """Indexes the watched folders. Only one process at a time does this; the others wait to take over."""

    tick_seconds = 1.0
    retry_seconds = 60.0  # after a locked file, and between scans where watching isn't possible
    compare_seconds = 15 * 60.0  # a full comparison even if no event arrived
    offline_check_seconds = 30.0
    purge_after_seconds = 120.0

    def __init__(self, storage: Storage, paths: AppPaths) -> None:
        self._storage = storage
        self._paths = paths
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = filelock.FileLock(paths.index_lock, thread_local=False)
        self._reading: tuple[str, float] | None = None  # hash of the file being parsed, and since when
        self._progress_written = 0.0
        self.active = False  # True while this process does the indexing

    # --- running in the background ---------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="indexer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5) -> None:
        self._stop.set()
        if self._thread is None:
            return
        self._thread.join(timeout)
        reading = self._reading
        if self._thread.is_alive() and reading and time.monotonic() - reading[1] < 600:
            self._end_attempt(reading[0])  # closing the app during a long PDF is not a crash

    def request_rescan(self) -> None:
        """Ask whichever process is indexing to read every file again."""
        self._storage.set_state("rescan_request", True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._lock.acquire(blocking=False)
            except filelock.Timeout:
                self._stop.wait(5 * self.tick_seconds)
                continue
            try:
                self.active = True
                self._watch()
            except Exception:
                log.exception("The indexer failed and will start again")
                self._stop.wait(30 * self.tick_seconds)
            finally:
                self.active = False
                self._lock.release()

    def _watch(self) -> None:
        """Scan whenever something may have changed, until asked to stop."""
        last_offline_check = quiet_since = time.monotonic()
        first = True
        while not self._stop.is_set():
            folders = self._storage.list_folders()
            online = [folder.path for folder in folders if Path(folder.path).is_dir()]
            next_scan = earliest = 0.0
            # The first tick arrives when the watcher is already listening, so no change is missed.
            for changed in self._ticks(online):
                now = time.monotonic()
                rescan = bool(self._storage.get_state("rescan_request"))
                if rescan:
                    self._storage.delete_state("rescan_request")
                if changed or rescan:
                    next_scan = min(next_scan, max(now, earliest))
                    quiet_since = now
                if now >= next_scan or rescan:
                    report = self.scan(rehash=rescan)
                    done = time.monotonic()
                    earliest = done + 10 * (done - now)  # stay below a tenth of the computer's time
                    next_scan = done + (self.retry_seconds if report.waiting else self.compare_seconds)
                    if first:
                        first, quiet_since = False, -math.inf  # don't make last session's removals wait
                if now - quiet_since > self.purge_after_seconds and self._storage.get_state("purge_due"):
                    self._storage.purge_deleted_text()
                    self._storage.delete_state("purge_due")
                current = self._storage.list_folders()
                if [folder.path for folder in current] != [folder.path for folder in folders]:
                    break
                if now - last_offline_check > self.offline_check_seconds:
                    last_offline_check = now
                    if online != [folder.path for folder in folders if Path(folder.path).is_dir()]:
                        break

    def _ticks(self, folders: Sequence[str]) -> Iterator[bool]:
        """Yield about once a second, with True if something in the folders changed."""
        excluded = tuple(str(path.resolve()) + os.sep for path in self._excluded_paths())

        def matters(_change: watchfiles.Change, path: str) -> bool:
            if path.startswith(excluded):
                return False
            root = next((folder for folder in folders if path.startswith(folder)), "")
            if f"{os.sep}." in path[len(root) :]:
                return False
            return _file_type(path) is not None or not Path(path).is_file()

        if folders:
            try:
                for changes in watchfiles.watch(
                    *folders,
                    watch_filter=matters,
                    stop_event=self._stop,
                    rust_timeout=int(self.tick_seconds * 1000),
                    yield_on_timeout=True,
                    raise_interrupt=False,
                ):
                    yield bool(changes)
            except (OSError, RuntimeError):
                log.exception("Folders can't be watched, so they are compared regularly instead")
        started = time.monotonic()
        while not self._stop.wait(self.tick_seconds):
            due = bool(folders) and time.monotonic() - started > self.retry_seconds
            if due:
                started = time.monotonic()
            yield due

    # --- one comparison ----------------------------------------------------------------------------------------

    def scan(self, *, rehash: bool = False) -> ScanReport:
        """Compare every watched folder with the index once and apply the differences.

        Files with the same size and time are taken as unchanged. `rehash` reads them anyway, and also
        retries files that caused problems.
        """
        report = ScanReport()
        if self._storage.get_state("index_version") != INDEX_VERSION:
            self._storage.forget_hashes()
            self._storage.set_state("index_version", INDEX_VERSION)
        if rehash:
            self._storage.delete_state("attempts")

        missing = self._storage.known_files()
        changed: list[tuple[FileRecord, os.stat_result, KnownFile | None]] = []
        scanned: list[Folder] = []
        excluded = {_identity(path) for path in self._excluded_paths()} - {None}
        for folder in self._storage.list_folders():
            listing = self._list_files(folder.path, excluded)
            if listing is None:  # an unplugged drive, for example; keep what is known about it
                missing = {path: old for path, old in missing.items() if old.folder_id != folder.id}
                self._storage.set_folder_status(folder.id, "offline")
                continue
            scanned.append(folder)
            for path, info in listing.files:
                old = missing.pop(path, None)
                file = _record(folder, path, info)
                same = old and (old.size_bytes, old.mtime_ns) == (file.size_bytes, file.mtime_ns)
                if same and old.sha256_hash and not rehash:
                    report.unchanged += 1
                else:
                    changed.append((file, info, old))
            for blocked in listing.hidden_from_us:
                below = blocked + os.sep
                missing = {
                    path: old
                    for path, old in missing.items()
                    if path != blocked and not path.startswith(below)
                }
        if self._stop.is_set():
            report.complete = False
            return report

        # Quick files first, then newest first. Copies wait until their originals have been read.
        changed.sort(
            key=lambda item: (
                item[2] is not None and item[2].status == "duplicate",
                item[0].file_type == "pdf",
                -item[0].mtime_ns,
            )
        )
        gone = _Gone(missing.values())
        for number, (file, info, old) in enumerate(changed):
            if self._stop.is_set():
                report.complete = False
                return report
            self._write_progress(number, len(changed))
            self._update(file, info, old, gone, report, retry_problems=rehash)

        if gone.ids:
            self._storage.delete_documents(gone.ids)
            self._storage.set_state("purge_due", True)
            report.removed = len(gone.ids)
        for copy in self._storage.orphaned_duplicates():
            self._promote(copy, scanned, report)
        for folder in scanned:
            self._storage.set_folder_status(folder.id, "ok", scanned=True)
        self._write_progress(len(changed), len(changed), force=True)
        if report.added or report.updated or report.moved or report.removed:
            log.info(
                "Scan: %d added, %d updated, %d moved, %d removed, %d unchanged",
                report.added,
                report.updated,
                report.moved,
                report.removed,
                report.unchanged,
            )
        return report

    def _update(
        self,
        file: FileRecord,
        info: os.stat_result,
        old: KnownFile | None,
        gone: _Gone,
        report: ScanReport,
        *,
        retry_problems: bool = False,
    ) -> None:
        """Bring one file's entry up to date."""
        try:
            if info.st_size > MAX_FILE_BYTES:
                self._set_aside(file, old, "skipped", TOO_LARGE)
            elif _is_cloud_only(info):
                self._not_now(file, old, "skipped", CLOUD_ONLY)
            else:
                self._read(file, old, gone, report, retry_problems)
        except sqlite3.IntegrityError:
            if any(folder.id == file.folder_id for folder in self._storage.list_folders()):
                raise
            log.info("A folder was removed while its files were being read")

    def _read(
        self, file: FileRecord, old: KnownFile | None, gone: _Gone, report: ScanReport, retry_problems: bool
    ) -> None:
        try:
            # Hash and parse the same bytes, so the hash always describes the text that was indexed.
            with Path(file.file_path).open("rb") as source:
                data = source.read(MAX_FILE_BYTES + 1)
        except FileNotFoundError:
            report.waiting += 1  # removed since the folder was listed
            return
        except OSError:
            report.waiting += 1
            self._not_now(file, old, "error", CANNOT_OPEN)
            return
        file = replace(file, sha256_hash=hashlib.sha256(data).hexdigest())

        if old and old.sha256_hash == file.sha256_hash and not (retry_problems and old.status == "error"):
            if (old.size_bytes, old.mtime_ns) != (file.size_bytes, file.mtime_ns):
                self._storage.update_file_location(old.id, file)  # saved again without changes
            report.unchanged += 1
            return
        if old:
            report.updated += 1
        elif old := gone.take(file.sha256_hash):  # moved or renamed: keep its id, so citations stay valid
            report.moved += 1
            if Path(old.file_path).name == Path(file.file_path).name:
                self._storage.update_file_location(old.id, file)
                return
        else:
            report.added += 1
        self._index(file, data, old)

    def _index(self, file: FileRecord, data: bytes, old: KnownFile | None) -> None:
        original = self._storage.find_original(file.sha256_hash)
        if original is not None and not (old and old.id == original):
            self._store(file, old, status="duplicate", duplicate_of=original)
            return
        if not self._begin_attempt(file.sha256_hash):
            self._store(file, old, status="error", status_detail=CRASHED)
            return
        self._reading = (file.sha256_hash, time.monotonic())
        try:
            parsed = parse(data, file.file_type, _title_from_name(file))
            chunks, cut = chunk_sections(parsed.sections)
            tags = local_tags(parsed.title, parsed.sections, parsed.tags)
        except UnreadableFile as error:
            self._store(file, old, status=error.status, status_detail=str(error))
        except Exception:
            log.exception("A %s file could not be parsed", file.file_type)
            self._store(file, old, status="error", status_detail=APP_PROBLEM)
        else:
            notes = [parsed.note, "It is very long, so only the first part is included." if cut else None]
            detail = " ".join(filter(None, notes)) or None
            self._store(file, old, title=parsed.title, tags=tags, chunks=chunks, status_detail=detail)
        self._reading = None
        self._end_attempt(file.sha256_hash)

    def _store(self, file: FileRecord, old: KnownFile | None, **values: Any) -> None:
        if old and old.status == "ok":
            self._storage.set_state("purge_due", True)  # the text it replaces
        values.setdefault("title", _title_from_name(file))
        self._storage.save_document(file, doc_id=old.id if old else None, **values)

    def _promote(self, copy: KnownFile, folders: Sequence[Folder], report: ScanReport) -> None:
        """Index a copy whose original is gone or has changed."""
        folder = next((folder for folder in folders if folder.id == copy.folder_id), None)
        if folder is None or self._stop.is_set():
            return
        try:
            info = os.lstat(copy.file_path)
        except OSError:
            return
        file = _record(folder, copy.file_path, info)
        self._update(file, info, replace(copy, sha256_hash=""), _Gone([]), report)

    def _not_now(self, file: FileRecord, old: KnownFile | None, status: str, reason: str) -> None:
        """A file that should be readable later. Text that was indexed before stays until then."""
        if not old or old.status not in ("ok", "duplicate"):
            self._set_aside(file, old, status, reason)

    def _set_aside(self, file: FileRecord, old: KnownFile | None, status: str, reason: str) -> None:
        """List a file with the reason it isn't searchable. Without a hash, every scan tries it again."""
        entry = (status, reason, file.size_bytes, file.mtime_ns)
        if not old or (old.status, old.status_detail, old.size_bytes, old.mtime_ns) != entry:
            self._store(file, old, status=status, status_detail=reason)

    def _begin_attempt(self, digest: str) -> bool:
        """Note which file is being read. The note survives a crash, so after three of them this returns False
        and the file is left out. Otherwise one bad file could stop the app from ever finishing a scan.
        """
        attempts = self._storage.get_state("attempts", {})
        if attempts.get(digest, 0) >= MAX_ATTEMPTS:
            return False
        self._storage.set_state("attempts", {**attempts, digest: attempts.get(digest, 0) + 1})
        return True

    def _end_attempt(self, digest: str) -> None:
        attempts = self._storage.get_state("attempts", {})
        attempts.pop(digest, None)
        self._storage.set_state("attempts", attempts)

    def _write_progress(self, done: int, total: int, *, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._progress_written >= 1:
            self._progress_written = now
            self._storage.set_state("progress", {"done": done, "total": total})

    def _excluded_paths(self) -> list[Path]:
        """This app's own folders. Briefs must never become sources for new briefs."""
        return [self._paths.data_dir, self._paths.briefs_dir(self._storage.load_settings())]

    def _list_files(self, root: str, excluded: set[tuple[int, int] | None]) -> _Listing | None:
        """Find all supported files below a folder, or return None if the folder itself can't be opened."""
        listing = _Listing([], [])
        folders = [root]
        while folders and not self._stop.is_set():
            current = folders.pop()
            try:
                with os.scandir(current) as found:
                    entries = list(found)
            except FileNotFoundError:
                if current == root:
                    return None
                continue
            except OSError:
                if current == root:
                    return None
                listing.hidden_from_us.append(current)
                continue
            for entry in entries:
                try:
                    info = entry.stat(follow_symlinks=False)
                    if _is_hidden(entry.name, info):
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        if (
                            entry.name.lower() not in SKIPPED_FOLDERS
                            and not _is_junction(info)
                            and _identity(entry.path) not in excluded
                        ):
                            folders.append(entry.path)
                    elif stat.S_ISREG(info.st_mode) and _file_type(entry.name):
                        if os.name == "nt":  # directory listings there can show an outdated size and time
                            info = os.lstat(entry.path)
                        entry.path.encode("utf-8")  # rare names that aren't valid text can't be stored
                        listing.files.append((entry.path, info))
                except (FileNotFoundError, UnicodeEncodeError):
                    continue
                except OSError:
                    listing.hidden_from_us.append(entry.path)
        return listing


def _file_type(path: str) -> str | None:
    return FILE_TYPES.get(Path(path).suffix.lower())


def _title_from_name(file: FileRecord) -> str:
    return " ".join(clean_text(Path(file.file_path).stem).split()) or "Untitled"


def _identity(path: str | Path) -> tuple[int, int] | None:
    """What a folder really is, whatever its path is written like."""
    try:
        info = Path(path).stat()
    except OSError:
        return None
    return info.st_dev, info.st_ino


def _is_hidden(name: str, info: os.stat_result) -> bool:
    windows = getattr(info, "st_file_attributes", 0) & (
        stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM
    )
    macos = getattr(info, "st_flags", 0) & stat.UF_HIDDEN
    return name.startswith((".", "~$")) or bool(windows or macos)


def _is_junction(info: os.stat_result) -> bool:
    """A Windows folder that is really a link to another place."""
    tag = getattr(info, "st_reparse_tag", 0)
    return bool(tag) and tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)


def _is_cloud_only(info: os.stat_result) -> bool:
    windows = getattr(info, "st_file_attributes", 0) & _WINDOWS_NOT_LOCAL
    macos = getattr(info, "st_flags", 0) & _MACOS_DATALESS
    return bool(windows or macos)


def _record(folder: Folder, path: str, info: os.stat_result) -> FileRecord:
    relative = Path(os.path.relpath(path, folder.path)).as_posix()
    try:
        modified = datetime.fromtimestamp(info.st_mtime, UTC)
    except (OverflowError, OSError, ValueError):
        modified = datetime.fromtimestamp(0, UTC)
    return FileRecord(
        folder_id=folder.id,
        file_path=path,
        rel_path=" ".join(clean_text(relative).split("\n")),
        file_type=_file_type(path),
        size_bytes=info.st_size,
        mtime_ns=max(-(2**63), min(info.st_mtime_ns, 2**63 - 1)),
        modified_at=modified.isoformat(timespec="seconds").replace("+00:00", "Z"),
    )
