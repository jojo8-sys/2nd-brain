"""SQLite storage. Every SQL statement in the project lives here.

Each operation opens its own connection, so any thread or process can use a `Storage` safely. One idle
connection stays open to stop SQLite from checkpointing the write-ahead log after every small write.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from core import SecondBrainError
from core.config import Settings, make_private_dir

BUSY_TIMEOUT_SECONDS = 15
FTS_TOKENIZER = "porter unicode61 remove_diacritics 2"

# Append new migrations; never edit one that has shipped. PRAGMA user_version counts those applied.
MIGRATIONS: tuple[tuple[str, ...], ...] = (
    (
        """CREATE TABLE watched_folders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL DEFAULT 'ok' CHECK (status IN ('ok', 'offline')),
            last_scan_at TEXT
        )""",
        # AUTOINCREMENT never reuses an id, so an old citation can't point at a different file.
        """CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            folder_id INTEGER NOT NULL REFERENCES watched_folders(id) ON DELETE CASCADE,
            file_path TEXT NOT NULL UNIQUE,
            rel_path TEXT NOT NULL,
            title TEXT NOT NULL,
            file_type TEXT NOT NULL CHECK (file_type IN ('pdf', 'md', 'txt', 'csv')),
            sha256_hash TEXT NOT NULL,
            modified_at TEXT NOT NULL,
            tags_json TEXT NOT NULL DEFAULT '[]',
            tags_source TEXT NOT NULL DEFAULT 'local' CHECK (tags_source IN ('local', 'claude')),
            size_bytes INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            indexed_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ok'
                CHECK (status IN ('ok', 'no_text', 'error', 'duplicate', 'skipped')),
            status_detail TEXT,
            duplicate_of INTEGER REFERENCES documents(id) ON DELETE SET NULL
        )""",
        "CREATE INDEX documents_by_hash ON documents(sha256_hash)",
        "CREATE INDEX documents_by_folder ON documents(folder_id)",
        "CREATE INDEX documents_by_modified ON documents(modified_at)",
        "CREATE INDEX documents_by_original ON documents(duplicate_of)",
        """CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            section_heading TEXT NOT NULL DEFAULT '',
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            UNIQUE (doc_id, chunk_index)
        )""",
        """CREATE TABLE briefs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workflow_type TEXT NOT NULL
                CHECK (workflow_type IN ('contradiction_audit', 'decision_matrix', 'active_recall')),
            title TEXT NOT NULL,
            source_doc_ids TEXT NOT NULL,
            markdown_output TEXT NOT NULL,
            created_at TEXT NOT NULL,
            file_path TEXT NOT NULL,
            origin TEXT NOT NULL CHECK (origin IN ('api', 'mcp')),
            meta_json TEXT NOT NULL DEFAULT '{}'
        )""",
        "CREATE TABLE app_state (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)",
        f"""CREATE VIRTUAL TABLE chunks_fts USING fts5(
            section_heading, content, content='chunks', content_rowid='id',
            tokenize="{FTS_TOKENIZER}", prefix='2 3'
        )""",
        # Indexes rel_path, not file_path: every absolute path contains the user's name and parent folders.
        f"""CREATE VIRTUAL TABLE documents_fts USING fts5(
            title, rel_path, tags_json, content='documents', content_rowid='id',
            tokenize="{FTS_TOKENIZER}", prefix='2 3'
        )""",
        """CREATE TRIGGER chunks_after_insert AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, section_heading, content)
            VALUES (new.id, new.section_heading, new.content);
        END""",
        """CREATE TRIGGER chunks_after_delete AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, section_heading, content)
            VALUES ('delete', old.id, old.section_heading, old.content);
        END""",
        """CREATE TRIGGER chunks_after_update AFTER UPDATE OF section_heading, content ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, section_heading, content)
            VALUES ('delete', old.id, old.section_heading, old.content);
            INSERT INTO chunks_fts(rowid, section_heading, content)
            VALUES (new.id, new.section_heading, new.content);
        END""",
        """CREATE TRIGGER documents_after_insert AFTER INSERT ON documents BEGIN
            INSERT INTO documents_fts(rowid, title, rel_path, tags_json)
            VALUES (new.id, new.title, new.rel_path, new.tags_json);
        END""",
        """CREATE TRIGGER documents_after_delete AFTER DELETE ON documents BEGIN
            INSERT INTO documents_fts(documents_fts, rowid, title, rel_path, tags_json)
            VALUES ('delete', old.id, old.title, old.rel_path, old.tags_json);
        END""",
        """CREATE TRIGGER documents_after_update AFTER UPDATE OF title, rel_path, tags_json ON documents BEGIN
            INSERT INTO documents_fts(documents_fts, rowid, title, rel_path, tags_json)
            VALUES ('delete', old.id, old.title, old.rel_path, old.tags_json);
            INSERT INTO documents_fts(rowid, title, rel_path, tags_json)
            VALUES (new.id, new.title, new.rel_path, new.tags_json);
        END""",
    ),
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class Folder:
    id: int
    path: str
    status: str
    last_scan_at: str | None
    document_count: int = 0


@dataclass(frozen=True)
class FileRecord:
    """What the indexer knows about a file before parsing it."""

    folder_id: int
    file_path: str
    rel_path: str
    file_type: str
    size_bytes: int
    mtime_ns: int
    modified_at: str
    sha256_hash: str = ""


@dataclass(frozen=True)
class KnownFile:
    """The stored counterpart used to decide whether a file changed."""

    id: int
    folder_id: int
    file_path: str
    rel_path: str
    sha256_hash: str
    size_bytes: int
    mtime_ns: int
    status: str
    duplicate_of: int | None


@dataclass(frozen=True)
class Document:
    id: int
    folder_id: int
    rel_path: str
    title: str
    file_type: str
    modified_at: str
    indexed_at: str
    size_bytes: int
    tags: list[str]
    tags_source: str
    status: str
    status_detail: str | None
    duplicate_of: int | None


@dataclass(frozen=True)
class Chunk:
    id: int
    doc_id: int
    section_heading: str
    chunk_index: int
    content: str


@dataclass(frozen=True)
class Brief:
    id: int
    workflow_type: str
    title: str
    source_doc_ids: list[int]
    markdown_output: str
    created_at: str
    file_path: str
    origin: str
    meta: dict[str, Any] = field(default_factory=dict)


_DOCUMENT_COLUMNS = (
    "d.id, d.folder_id, d.rel_path, d.title, d.file_type, d.modified_at, d.indexed_at, d.size_bytes, "
    "d.tags_json, d.tags_source, d.status, d.status_detail, d.duplicate_of"
)


def _document(row: sqlite3.Row) -> Document:
    values = dict(row)
    values["tags"] = json.loads(values.pop("tags_json"))
    return Document(**values)


def _brief(row: sqlite3.Row) -> Brief:
    values = dict(row)
    values["source_doc_ids"] = json.loads(values["source_doc_ids"])
    values["meta"] = json.loads(values.pop("meta_json"))
    return Brief(**values)


class Storage:
    def __init__(self, database: Path) -> None:
        self.database = Path(database)
        make_private_dir(self.database.parent)
        if not self.database.exists():
            # Create the file first so it is private from the start; SQLite copies its mode to -wal and -shm.
            os.close(os.open(self.database, os.O_CREAT | os.O_RDWR, 0o600))
        try:
            self._anchor = self._connect()
            self._enable_wal(self._anchor)
            self._migrate(self._anchor)
        except sqlite3.DatabaseError as error:
            self.close()
            if isinstance(error, sqlite3.OperationalError):
                raise
            raise SecondBrainError(
                "The index file is damaged. Move or delete vault.sqlite3 in the app's data folder, "
                "then start again. Your own files are not affected."
            ) from None

    def close(self) -> None:
        anchor = getattr(self, "_anchor", None)
        if anchor is not None:
            anchor.close()

    # --- connections -------------------------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database, timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None, check_same_thread=False
        )
        try:
            connection.row_factory = sqlite3.Row
            for pragma in (
                "synchronous=NORMAL",
                "foreign_keys=ON",
                "secure_delete=ON",  # overwrite deleted content with zeros
                "temp_store=MEMORY",  # never spill document text into a temp file
                "trusted_schema=OFF",
            ):
                connection.execute(f"PRAGMA {pragma}")
        except BaseException:
            connection.close()
            raise
        return connection

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One transaction. BEGIN IMMEDIATE takes the write lock up front, so it can't fail half way."""
        with self._read() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")

    @staticmethod
    def _enable_wal(connection: sqlite3.Connection) -> None:
        """Let readers and one writer work at the same time. The mode is stored in the file, so this runs once.

        SQLite ignores the busy timeout while it switches a new file to WAL, so the app and the MCP server
        starting together for the first time would fail with "database is locked" without these retries.
        """
        deadline = time.monotonic() + BUSY_TIMEOUT_SECONDS
        while True:
            try:
                connection.execute("PRAGMA journal_mode=WAL")
                return  # where WAL isn't possible, such as some network drives, SQLite keeps its default mode
            except sqlite3.OperationalError:
                if time.monotonic() > deadline:
                    raise
            time.sleep(0.02)

    @staticmethod
    def _migrate(connection: sqlite3.Connection) -> None:
        def version() -> int:
            return connection.execute("PRAGMA user_version").fetchone()[0]

        if version() > len(MIGRATIONS):
            raise SecondBrainError(
                "This index was made by a newer version of the app. Please update the app."
            )
        if version() == len(MIGRATIONS):
            return
        connection.execute("BEGIN IMMEDIATE")
        try:
            # Read the version again: another process may have migrated while this one waited for the lock.
            for number in range(version(), len(MIGRATIONS)):
                for statement in MIGRATIONS[number]:
                    connection.execute(statement)
                connection.execute(f"PRAGMA user_version = {number + 1}")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        connection.execute("COMMIT")

    # --- app state and settings ----------------------------------------------------------------------------

    def get_state(self, key: str, default: Any = None) -> Any:
        with self._read() as db:
            row = db.execute("SELECT value_json FROM app_state WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value_json"]) if row else default

    def set_state(self, key: str, value: Any) -> None:
        with self._write() as db:
            db.execute(
                "INSERT INTO app_state(key, value_json) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                (key, json.dumps(value)),
            )

    def delete_state(self, key: str) -> None:
        with self._write() as db:
            db.execute("DELETE FROM app_state WHERE key = ?", (key,))

    def load_settings(self) -> Settings:
        stored = self.get_state("settings", {})
        try:
            return Settings.model_validate(stored)
        except ValidationError as error:
            # Drop only the fields this version doesn't accept, such as a model name from a newer version.
            bad = {item["loc"][0] for item in error.errors() if item["loc"]}
            return Settings.model_validate({k: v for k, v in stored.items() if k not in bad})

    def save_settings(self, settings: Settings) -> None:
        self.set_state("settings", settings.model_dump())

    # --- watched folders -------------------------------------------------------------------------------------

    def add_folder(self, path: Path) -> Folder:
        try:
            with self._write() as db:
                row = db.execute(
                    "INSERT INTO watched_folders(path) VALUES (?) RETURNING *", (str(path),)
                ).fetchone()
        except sqlite3.IntegrityError:
            raise SecondBrainError("That folder is already being watched.") from None
        return Folder(**dict(row))

    def list_folders(self) -> list[Folder]:
        with self._read() as db:
            rows = db.execute(
                "SELECT f.*, (SELECT COUNT(*) FROM documents d WHERE d.folder_id = f.id) AS document_count "
                "FROM watched_folders f ORDER BY f.id"
            ).fetchall()
        return [Folder(**dict(row)) for row in rows]

    def set_folder_status(self, folder_id: int, status: str, *, scanned: bool = False) -> None:
        with self._write() as db:
            db.execute(
                "UPDATE watched_folders SET status = ?, last_scan_at = COALESCE(?, last_scan_at) WHERE id = ?",
                (status, utc_now() if scanned else None, folder_id),
            )

    def remove_folder(self, folder_id: int) -> None:
        """Forget a folder and wipe the text that came from it. The user's own files are not touched."""
        with self._write() as db:
            if not db.execute("DELETE FROM watched_folders WHERE id = ?", (folder_id,)).rowcount:
                raise SecondBrainError("That folder is no longer in the list.")
        self.purge_deleted_text()

    def purge_deleted_text(self) -> None:
        """Physically remove deleted words.

        FTS5 keeps deleted terms in older index segments until they merge, so a removed file's vocabulary
        would stay readable in the database file. Merging everything into one segment drops them, and
        truncating the write-ahead log removes the copy there.
        """
        with self._write() as db:
            db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
            db.execute("INSERT INTO documents_fts(documents_fts) VALUES ('optimize')")
        with self._read() as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def erase_all(self) -> None:
        """Delete everything this app stored in the database, then rewrite the file without free pages."""
        with self._write() as db:
            for table in ("watched_folders", "documents", "briefs", "app_state"):
                db.execute(f"DELETE FROM {table}")  # noqa: S608 - fixed table names
        self.purge_deleted_text()
        with self._read() as db:
            db.execute("VACUUM")
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # --- documents -------------------------------------------------------------------------------------------

    def known_files(self) -> dict[str, KnownFile]:
        with self._read() as db:
            rows = db.execute(
                "SELECT id, folder_id, file_path, rel_path, sha256_hash, size_bytes, mtime_ns, status, "
                "duplicate_of FROM documents ORDER BY id"
            ).fetchall()
        return {row["file_path"]: KnownFile(**dict(row)) for row in rows}

    def save_document(
        self,
        file: FileRecord,
        *,
        title: str,
        tags: Sequence[str] = (),
        chunks: Sequence[tuple[str, str]] = (),
        status: str = "ok",
        status_detail: str | None = None,
        duplicate_of: int | None = None,
        doc_id: int | None = None,
    ) -> int:
        """Insert a document, or replace the one with `doc_id`, together with its chunks."""
        values = {
            "folder_id": file.folder_id,
            "file_path": file.file_path,
            "rel_path": file.rel_path,
            "title": title,
            "file_type": file.file_type,
            "sha256_hash": file.sha256_hash,
            "modified_at": file.modified_at,
            "tags_json": json.dumps(list(tags), ensure_ascii=False),
            "tags_source": "local",
            "size_bytes": file.size_bytes,
            "mtime_ns": file.mtime_ns,
            "indexed_at": utc_now(),
            "status": status,
            "status_detail": status_detail,
            "duplicate_of": duplicate_of,
        }
        with self._write() as db:
            if doc_id is None:
                columns = ", ".join(values)
                marks = ", ".join(f":{name}" for name in values)
                doc_id = db.execute(
                    f"INSERT INTO documents({columns}) VALUES ({marks})",  # noqa: S608 - fixed column names
                    values,
                ).lastrowid
            else:
                changes = ", ".join(f"{name} = :{name}" for name in values)
                db.execute(
                    f"UPDATE documents SET {changes} WHERE id = :id",  # noqa: S608 - fixed column names
                    {**values, "id": doc_id},
                )
            self._replace_chunks(db, doc_id, chunks)
        return doc_id

    @staticmethod
    def _replace_chunks(db: sqlite3.Connection, doc_id: int, chunks: Sequence[tuple[str, str]]) -> None:
        """Write only the chunks that differ, so appending to a long note doesn't re-index all of it."""
        old = {
            row["chunk_index"]: (row["section_heading"], row["content"])
            for row in db.execute(
                "SELECT chunk_index, section_heading, content FROM chunks WHERE doc_id = ?", (doc_id,)
            )
        }
        db.executemany(
            "INSERT INTO chunks(doc_id, chunk_index, section_heading, content) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(doc_id, chunk_index) DO UPDATE SET "
            "section_heading = excluded.section_heading, content = excluded.content",
            [
                (doc_id, index, heading, content)
                for index, (heading, content) in enumerate(chunks)
                if old.get(index) != (heading, content)
            ],
        )
        db.execute("DELETE FROM chunks WHERE doc_id = ? AND chunk_index >= ?", (doc_id, len(chunks)))

    def update_file_location(self, doc_id: int, file: FileRecord) -> None:
        """Record a move, a rename or a new timestamp. The content, id and tags stay the same."""
        with self._write() as db:
            db.execute(
                "UPDATE documents SET folder_id = ?, file_path = ?, rel_path = ?, size_bytes = ?, "
                "mtime_ns = ?, modified_at = ? WHERE id = ?",
                (
                    file.folder_id,
                    file.file_path,
                    file.rel_path,
                    file.size_bytes,
                    file.mtime_ns,
                    file.modified_at,
                    doc_id,
                ),
            )

    def set_document_title(self, doc_id: int, title: str) -> None:
        with self._write() as db:
            db.execute("UPDATE documents SET title = ? WHERE id = ?", (title, doc_id))

    def set_document_tags(self, doc_id: int, tags: Sequence[str], source: str) -> None:
        with self._write() as db:
            db.execute(
                "UPDATE documents SET tags_json = ?, tags_source = ? WHERE id = ?",
                (json.dumps(list(tags), ensure_ascii=False), source, doc_id),
            )

    def delete_documents(self, doc_ids: Iterable[int]) -> None:
        with self._write() as db:
            db.executemany("DELETE FROM documents WHERE id = ?", [(doc_id,) for doc_id in doc_ids])

    def get_document(self, doc_id: int) -> Document:
        with self._read() as db:
            row = db.execute(
                f"SELECT {_DOCUMENT_COLUMNS} FROM documents d WHERE d.id = ?",  # noqa: S608 - fixed columns
                (doc_id,),
            ).fetchone()
        if row is None:
            raise SecondBrainError(f"There is no document with ID {doc_id}. It may have been removed.")
        return _document(row)

    def get_chunks(self, doc_id: int) -> list[Chunk]:
        with self._read() as db:
            rows = db.execute(
                "SELECT id, doc_id, section_heading, chunk_index, content FROM chunks "
                "WHERE doc_id = ? ORDER BY chunk_index",
                (doc_id,),
            ).fetchall()
        return [Chunk(**dict(row)) for row in rows]

    # --- briefs ----------------------------------------------------------------------------------------------

    def add_brief(
        self,
        *,
        workflow_type: str,
        title: str,
        source_doc_ids: Sequence[int],
        markdown_output: str,
        file_path: str,
        origin: str,
        meta: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> Brief:
        with self._write() as db:
            row = db.execute(
                "INSERT INTO briefs(workflow_type, title, source_doc_ids, markdown_output, created_at, "
                "file_path, origin, meta_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?) RETURNING *",
                (
                    workflow_type,
                    title,
                    json.dumps(list(source_doc_ids)),
                    markdown_output,
                    created_at or utc_now(),
                    file_path,
                    origin,
                    json.dumps(meta or {}, ensure_ascii=False),
                ),
            ).fetchone()
        return _brief(row)

    def list_briefs(self, workflow_type: str | None = None) -> list[Brief]:
        with self._read() as db:
            rows = db.execute(
                "SELECT * FROM briefs WHERE ?1 IS NULL OR workflow_type = ?1 ORDER BY id DESC",
                (workflow_type,),
            ).fetchall()
        return [_brief(row) for row in rows]

    def get_brief(self, brief_id: int) -> Brief:
        with self._read() as db:
            row = db.execute("SELECT * FROM briefs WHERE id = ?", (brief_id,)).fetchone()
        if row is None:
            raise SecondBrainError(f"There is no brief with ID {brief_id}. It may have been deleted.")
        return _brief(row)

    def delete_brief(self, brief_id: int) -> None:
        with self._write() as db:
            db.execute("DELETE FROM briefs WHERE id = ?", (brief_id,))
