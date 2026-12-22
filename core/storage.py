"""SQLite storage. Every SQL statement in the project lives here.

Each operation opens its own connection, so any thread or process can use a `Storage` safely. One idle
connection stays open to stop SQLite from checkpointing the write-ahead log after every small write.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import sqlite3
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from core import SecondBrainError
from core.config import Settings, make_private_dir
from core.parsers import Section
from core.tagging import FUNCTION_WORDS, normalise_tag

BUSY_TIMEOUT_SECONDS = 15
MAX_QUERY_TERMS = 30
SNIPPETS_PER_DOCUMENT = 3
MARK_START, MARK_END = "\x02", "\x03"  # around the matching words in a snippet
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
    status_detail: str | None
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
class Snippet:
    section_heading: str
    text: str  # matching words are between MARK_START and MARK_END


@dataclass(frozen=True)
class SearchHit:
    document: Document
    match: str  # 'all' words, only 'some' of them, or 'partial': the letters inside longer words
    snippets: list[Snippet]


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


_KNOWN_FILE_COLUMNS = (
    "d.id, d.folder_id, d.file_path, d.rel_path, d.sha256_hash, d.size_bytes, d.mtime_ns, d.status, "
    "d.status_detail, d.duplicate_of"
)

# Keeps documents that have every requested tag. Asking for `project` also finds `project/alpha`.
_TAG_FILTER = """NOT EXISTS (
    SELECT 1 FROM json_each(:tags) AS wanted WHERE NOT EXISTS (
        SELECT 1 FROM json_each(d.tags_json) AS own
        WHERE own.value = wanted.value OR substr(own.value, 1, length(wanted.value) + 1) = wanted.value || '/'
    )
)"""

_QUERY_TERM = re.compile(r'"([^"]+)"|(\S+)')
_NUMBER = re.compile(r"\W*(\d{1,3}(?:,\d{3})+|[1-9]\d{3,11})(\.\d+)?\W*")
_NO_WORD_SPACES = re.compile(
    r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]"
)


def _query_terms(query: str) -> list[tuple[str, bool]]:
    """Words and "quoted phrases" with at least one letter or digit, and whether each was quoted."""
    terms = []
    for phrase, word in _QUERY_TERM.findall(query):
        text = re.sub(r'[\x00-\x1f"\ud800-\udfff]+', " ", phrase or word).strip()
        if any(map(str.isalnum, text)):
            terms.append((text, bool(phrase)))
    return terms[:MAX_QUERY_TERMS]


def _spellings(term: str) -> list[str]:
    """`1850` and `1,850` are the same number, but FTS5 sees one word in the first and two in the second."""
    number = _NUMBER.fullmatch(term)
    if not number:
        return [term]
    digits, decimals = number[1].replace(",", ""), number[2] or ""
    return [digits + decimals, f"{int(digits):,}" + decimals]


def build_match_query(query: str, *, any_term: bool = False) -> str | None:
    """Turn what someone typed into a safe FTS5 expression, or None if there is nothing to look for.

    Every term is quoted, so FTS5 operators in the text have no effect. The last word also matches longer
    words that start with it, which makes results appear while typing.
    """
    terms = _query_terms(query)
    if any_term:  # "what is the rent" is a search for "rent"; the other words are in every note
        terms = [term for term in terms if term[0].casefold() not in FUNCTION_WORDS["en"]] or terms
    expressions = []
    for position, (term, quoted) in enumerate(terms, 1):
        prefix = "*" if position == len(terms) and not quoted and len(term) > 1 else ""
        forms = [f'"{form}"{prefix}' for form in _spellings(term)]
        expressions.append(f"({' OR '.join(forms)})")
    return (" OR " if any_term else " AND ").join(expressions) or None


def _tidy_snippet(text: str) -> str:
    """Put a snippet on one line, with table rows separated by dots."""
    text = re.sub(r"\n\|(?: :?-+:? \|)+", "", text)
    text = re.sub(r" *\|\n\| *", " · ", text)
    text = re.sub(r"(?:^|(?<=\n))\| | \|(?=\n|$)", "", text)
    return " ".join(text.split())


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
            rows = db.execute(f"SELECT {_KNOWN_FILE_COLUMNS} FROM documents d ORDER BY d.id")  # noqa: S608
            return {row["file_path"]: KnownFile(**dict(row)) for row in rows}

    def find_original(self, sha256_hash: str) -> int | None:
        """The id of the indexed document with this content, if there is one."""
        with self._read() as db:
            row = db.execute(
                "SELECT id FROM documents WHERE sha256_hash = ? AND status = 'ok' ORDER BY id", (sha256_hash,)
            ).fetchone()
        return row["id"] if row else None

    def orphaned_duplicates(self) -> list[KnownFile]:
        """Copies whose original was removed or changed, so their content is no longer searchable."""
        with self._read() as db:
            rows = db.execute(
                f"SELECT {_KNOWN_FILE_COLUMNS} FROM documents d "  # noqa: S608 - fixed columns
                "WHERE d.status = 'duplicate' AND NOT EXISTS (SELECT 1 FROM documents original "
                "WHERE original.id = d.duplicate_of AND original.status = 'ok' "
                "AND original.sha256_hash = d.sha256_hash) ORDER BY d.id"
            ).fetchall()
        return [KnownFile(**dict(row)) for row in rows]

    def forget_hashes(self) -> None:
        """Make the next scan read every file again. Ids and text stay until then."""
        with self._write() as db:
            db.execute("UPDATE documents SET sha256_hash = ''")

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

    def list_documents(
        self, *, tags: Sequence[str] = (), statuses: Sequence[str] = ("ok",), limit: int = 50, offset: int = 0
    ) -> list[Document]:
        """Documents by last change, newest first."""
        with self._read() as db:
            rows = db.execute(
                f"SELECT {_DOCUMENT_COLUMNS} FROM documents d "  # noqa: S608 - fixed SQL parts
                f"WHERE d.status IN (SELECT value FROM json_each(:statuses)) AND {_TAG_FILTER} "
                "ORDER BY d.modified_at DESC, d.id DESC LIMIT :limit OFFSET :offset",
                {
                    "tags": self._tags_json(tags),
                    "statuses": json.dumps(list(statuses)),
                    "limit": limit,
                    "offset": offset,
                },
            ).fetchall()
        return [_document(row) for row in rows]

    def count_documents(self) -> dict[str, int]:
        """How many documents have each status."""
        with self._read() as db:
            return dict(db.execute("SELECT status, COUNT(*) FROM documents GROUP BY status").fetchall())

    def list_tags(self) -> list[tuple[str, int]]:
        """Every tag in use and how many documents have it, most common first."""
        with self._read() as db:
            rows = db.execute(
                "SELECT tag.value, COUNT(*) AS uses FROM documents d, json_each(d.tags_json) AS tag "
                "WHERE d.status = 'ok' GROUP BY tag.value ORDER BY uses DESC, tag.value"
            ).fetchall()
        return [tuple(row) for row in rows]

    @staticmethod
    def _tags_json(tags: Sequence[str]) -> str:
        return json.dumps([tag for tag in map(normalise_tag, tags) if tag], ensure_ascii=False)

    def get_sections(self, doc_id: int) -> list[Section]:
        """The document's text, with the chunks of each section joined again."""
        groups = itertools.groupby(self.get_chunks(doc_id), key=lambda chunk: chunk.section_heading)
        return [Section(heading, "\n\n".join(chunk.content for chunk in group)) for heading, group in groups]

    def get_chunks(self, doc_id: int) -> list[Chunk]:
        """The document's text in reading order. A copy has none of its own, so it shows its original's."""
        source = self.get_document(doc_id).duplicate_of or doc_id
        with self._read() as db:
            rows = db.execute(
                "SELECT id, doc_id, section_heading, chunk_index, content FROM chunks "
                "WHERE doc_id = ? ORDER BY chunk_index",
                (source,),
            ).fetchall()
        return [Chunk(**dict(row)) for row in rows]

    # --- search ----------------------------------------------------------------------------------------------

    def search(self, query: str, *, tags: Sequence[str] = (), limit: int = 10) -> list[SearchHit]:
        """Find documents by their text, headings, title, path and tags. Each one is returned once.

        Documents with all the words together come first, then the best ones with only some of them.
        If neither exists, look for the typed letters inside longer words.
        """
        terms = [term for term, _ in _query_terms(query)]
        tags_json = self._tags_json(tags)
        if not terms:
            return [
                SearchHit(document, "all", []) for document in self.list_documents(tags=tags, limit=limit)
            ]

        found: dict[int, tuple[str, list[int]]] = {}  # document id: kind of match, best chunks
        snippets: dict[int, Snippet] = {}
        with self._read() as db:
            db.execute("BEGIN")  # one consistent view, even if the indexer writes meanwhile
            for match, any_term in (("all", False), ("some", True)):
                if len(found) >= limit or (any_term and len(terms) == 1):
                    break
                expression = build_match_query(query, any_term=any_term)
                ranked = self._rank(db, expression, tags_json, limit + len(found))
                fresh = {doc_id: chunk_ids for doc_id, chunk_ids in ranked if doc_id not in found}
                fresh = dict(itertools.islice(fresh.items(), limit - len(found)))
                found.update({doc_id: (match, chunk_ids) for doc_id, chunk_ids in fresh.items()})
                snippets.update(self._snippets(db, expression, itertools.chain(*fresh.values())))
            if not found or (len(found) < limit and _NO_WORD_SPACES.search(query)):
                for doc_id, chunk_id, snippet in self._substring_hits(db, terms, tags_json, limit):
                    if doc_id not in found and len(found) < limit:
                        found[doc_id] = ("partial", [chunk_id])
                        snippets[chunk_id] = snippet
            documents = self._documents_by_id(db, found)
            openings = self._openings(db, [doc_id for doc_id, (_, chunks) in found.items() if not chunks])
        return [
            SearchHit(
                documents[doc_id], match, [snippets[chunk] for chunk in chunk_ids] or openings.get(doc_id, [])
            )
            for doc_id, (match, chunk_ids) in found.items()
        ]

    @staticmethod
    def _rank(
        db: sqlite3.Connection, expression: str, tags_json: str, limit: int
    ) -> list[tuple[int, list[int]]]:
        """Rank by text and by title, path and tags, then merge the two lists by position."""
        values = {"match": expression, "tags": tags_json, "limit": 4 * limit + 20}
        by_text = db.execute(
            f"""WITH hits AS MATERIALIZED (
                SELECT rowid AS chunk_id, bm25(chunks_fts, 3.0, 1.0) AS score
                FROM chunks_fts WHERE chunks_fts MATCH :match
            ), numbered AS (
                SELECT c.doc_id, h.chunk_id, h.score,
                    ROW_NUMBER() OVER (PARTITION BY c.doc_id ORDER BY h.score, h.chunk_id) AS place,
                    MIN(h.score) OVER (PARTITION BY c.doc_id) AS best
                FROM hits h JOIN chunks c ON c.id = h.chunk_id JOIN documents d ON d.id = c.doc_id
                WHERE d.status = 'ok' AND {_TAG_FILTER}
            )
            SELECT doc_id, chunk_id FROM numbered WHERE place <= {SNIPPETS_PER_DOCUMENT}
            ORDER BY best, doc_id, place LIMIT :limit * {SNIPPETS_PER_DOCUMENT}""",  # noqa: S608 - fixed SQL parts
            values,
        ).fetchall()
        by_name = db.execute(
            f"""SELECT d.id AS doc_id FROM documents_fts JOIN documents d ON d.id = documents_fts.rowid
            WHERE documents_fts MATCH :match AND d.status = 'ok' AND {_TAG_FILTER}
            ORDER BY bm25(documents_fts, 5.0, 1.0, 3.0), d.id LIMIT :limit""",  # noqa: S608 - fixed SQL parts
            values,
        ).fetchall()
        chunks: dict[int, list[int]] = defaultdict(list)
        scores: dict[int, float] = defaultdict(float)
        for rows in (by_text, by_name):
            for place, doc_id in enumerate(dict.fromkeys(row["doc_id"] for row in rows)):
                scores[doc_id] += 1 / (60 + place)
        for row in by_text:
            chunks[row["doc_id"]].append(row["chunk_id"])
        order = sorted(scores, key=lambda doc_id: -scores[doc_id])
        return [(doc_id, chunks[doc_id]) for doc_id in order]

    @staticmethod
    def _snippets(db: sqlite3.Connection, expression: str, chunk_ids: Iterable[int]) -> dict[int, Snippet]:
        rows = db.execute(
            "SELECT rowid, section_heading, snippet(chunks_fts, 1, ?, ?, ' … ', 48) AS text FROM chunks_fts "
            "WHERE chunks_fts MATCH ? AND rowid IN (SELECT value FROM json_each(?))",
            (MARK_START, MARK_END, expression, json.dumps(list(chunk_ids))),
        )
        return {row["rowid"]: Snippet(row["section_heading"], _tidy_snippet(row["text"])) for row in rows}

    @staticmethod
    def _substring_hits(
        db: sqlite3.Connection, terms: Sequence[str], tags_json: str, limit: int
    ) -> Iterator[tuple[int, int, Snippet]]:
        """Search without word boundaries: half-remembered words, and languages written without spaces."""
        terms = terms[:8]
        values: dict[str, Any] = {"tags": tags_json, "limit": limit * SNIPPETS_PER_DOCUMENT}
        conditions = []
        for number, term in enumerate(terms):
            values[f"term{number}"] = "%" + re.sub(r"([%_\\])", r"\\\1", term) + "%"
            conditions.append(
                f"(c.content LIKE :term{number} ESCAPE '\\' OR c.section_heading LIKE :term{number} ESCAPE '\\' "
                f"OR d.title LIKE :term{number} ESCAPE '\\')"
            )
        rows = db.execute(
            "SELECT c.doc_id, c.id, c.section_heading, c.content "  # noqa: S608 - fixed SQL parts
            "FROM chunks c JOIN documents d ON d.id = c.doc_id "
            f"WHERE d.status = 'ok' AND {_TAG_FILTER} AND {' AND '.join(conditions)} "
            "ORDER BY d.modified_at DESC, c.id LIMIT :limit",
            values,
        )
        pattern = re.compile("|".join(map(re.escape, terms)), re.IGNORECASE)
        for row in rows:
            first = pattern.search(row["content"])
            start = max(0, first.start() - 80) if first else 0
            excerpt = pattern.sub(
                lambda word: MARK_START + word[0] + MARK_END, row["content"][start : start + 300]
            )
            text = ("… " if start else "") + excerpt
            yield row["doc_id"], row["id"], Snippet(row["section_heading"], _tidy_snippet(text))

    @staticmethod
    def _openings(db: sqlite3.Connection, doc_ids: Sequence[int]) -> dict[int, list[Snippet]]:
        """The first lines of documents that were found by their title, path or tags."""
        rows = db.execute(
            "SELECT doc_id, section_heading, substr(content, 1, 300) AS text FROM chunks "
            "WHERE chunk_index = 0 AND doc_id IN (SELECT value FROM json_each(?))",
            (json.dumps(doc_ids),),
        )
        return {row["doc_id"]: [Snippet(row["section_heading"], _tidy_snippet(row["text"]))] for row in rows}

    @staticmethod
    def _documents_by_id(db: sqlite3.Connection, doc_ids: Iterable[int]) -> dict[int, Document]:
        rows = db.execute(
            f"SELECT {_DOCUMENT_COLUMNS} FROM documents d "  # noqa: S608 - fixed columns
            "WHERE d.id IN (SELECT value FROM json_each(?))",
            (json.dumps(list(doc_ids)),),
        )
        return {row["id"]: _document(row) for row in rows}

    # --- briefs ----------------------------------------------------------------------------------------------

    def add_brief(
        self,
        *,
        workflow_type: str,
        title: str,
        source_doc_ids: Sequence[int],
        markdown_output: str,
        origin: str,
        file_path: str = "",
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

    def set_brief_file(self, brief_id: int, file_path: str) -> None:
        with self._write() as db:
            db.execute("UPDATE briefs SET file_path = ? WHERE id = ?", (file_path, brief_id))

    def delete_brief(self, brief_id: int) -> None:
        with self._write() as db:
            db.execute("DELETE FROM briefs WHERE id = ?", (brief_id,))
