from __future__ import annotations

import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from core import SecondBrainError
from core.config import Settings
from core.storage import MIGRATIONS, Storage
from tests.conftest import database_bytes


def matches(storage: Storage, table: str, word: str) -> list[int]:
    with storage._read() as db:
        rows = db.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH ? ORDER BY rowid", (f'"{word}"',))
        return [row[0] for row in rows]


def check_index(storage: Storage) -> None:
    """FTS5's own check that the search index and the content tables agree. Raises if they don't."""
    with storage._read() as db:
        for table in ("chunks_fts", "documents_fts"):
            db.execute(f"INSERT INTO {table}({table}, rank) VALUES ('integrity-check', 1)")


@pytest.fixture
def folder(storage):
    return storage.add_folder(Path("/vault/notes"))


def test_new_database_is_migrated_and_reopening_changes_nothing(storage, paths):
    with storage._read() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS)
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        schema = db.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall()
    again = Storage(paths.database)
    with again._read() as db:
        assert db.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall() == schema
    again.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_database_files_are_private(storage, folder):
    files = list(storage.database.parent.glob("vault.sqlite3*"))
    assert len(files) == 3, "database, write-ahead log and shared memory"
    assert {path.stat().st_mode & 0o777 for path in files} == {0o600}


def test_opening_at_the_same_time_migrates_once(tmp_path):
    database = tmp_path / "shared" / "vault.sqlite3"
    with ThreadPoolExecutor(8) as pool:
        stores = list(pool.map(lambda _: Storage(database), range(8)))
    assert all(store.list_folders() == [] for store in stores)
    for store in stores:
        store.close()


def test_waits_while_another_process_is_creating_the_database(tmp_path):
    """SQLite ignores its busy timeout when switching a new file to WAL, so opening used to fail at once."""
    database = tmp_path / "v.sqlite3"
    other = sqlite3.connect(database, isolation_level=None, check_same_thread=False)
    other.execute("CREATE TABLE unrelated(x)")
    other.execute("BEGIN IMMEDIATE")
    release = threading.Timer(0.2, other.rollback)
    release.start()
    Storage(database).close()
    release.join()
    other.close()


def test_failed_migration_leaves_no_trace(tmp_path, monkeypatch):
    monkeypatch.setattr("core.storage.MIGRATIONS", (("CREATE TABLE half(id)", "NOT SQL"),))
    with pytest.raises(sqlite3.OperationalError):
        Storage(tmp_path / "v.sqlite3")
    with sqlite3.connect(tmp_path / "v.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
    db.close()


def test_refuses_a_database_from_a_newer_version(storage, paths):
    with storage._read() as db:
        db.execute("PRAGMA user_version = 99")
    with pytest.raises(SecondBrainError, match="newer version"):
        Storage(paths.database)


def test_damaged_database_is_explained(tmp_path):
    (tmp_path / "v.sqlite3").write_bytes(b"this is not a database at all" * 100)
    with pytest.raises(SecondBrainError, match="damaged"):
        Storage(tmp_path / "v.sqlite3")


def test_search_index_follows_inserts_updates_and_deletes(storage, folder, make_file):
    doc_id = storage.save_document(
        make_file(folder.id, "plan.md"), title="Plan", tags=["budget"], chunks=[("Rent", "eighteen fifty")]
    )
    assert matches(storage, "documents_fts", "plan") == [doc_id]
    assert matches(storage, "documents_fts", "budget") == [doc_id]
    assert len(matches(storage, "chunks_fts", "eighteen")) == 1

    storage.save_document(
        make_file(folder.id, "plan.md"), title="Plan", chunks=[("Rent", "twenty one hundred")], doc_id=doc_id
    )
    assert matches(storage, "documents_fts", "budget") == []
    assert matches(storage, "chunks_fts", "eighteen") == []
    assert len(matches(storage, "chunks_fts", "twenty")) == 1
    check_index(storage)

    storage.delete_documents([doc_id])
    assert matches(storage, "documents_fts", "plan") == []
    assert matches(storage, "chunks_fts", "twenty") == []
    check_index(storage)


def test_only_changed_chunks_are_rewritten(storage, folder, make_file):
    file = make_file(folder.id, "journal.md")
    doc_id = storage.save_document(file, title="J", chunks=[("", "one"), ("", "two"), ("", "three")])
    before = storage.get_chunks(doc_id)
    storage.save_document(
        file, title="J", chunks=[("", "one"), ("", "TWO"), ("", "three"), ("", "four")], doc_id=doc_id
    )
    after = storage.get_chunks(doc_id)
    assert [chunk.content for chunk in after] == ["one", "TWO", "three", "four"]
    assert [chunk.id for chunk in after[:3]] == [chunk.id for chunk in before]
    storage.save_document(file, title="J", chunks=[("", "one")], doc_id=doc_id)
    assert [chunk.content for chunk in storage.get_chunks(doc_id)] == ["one"]
    check_index(storage)


def test_paths_with_the_user_name_are_not_searchable(storage, folder, make_file):
    storage.save_document(
        make_file(folder.id, "notes/plan.md", file_path="/Users/joanna/notes/plan.md"), title="Plan"
    )
    assert matches(storage, "documents_fts", "joanna") == []
    assert len(matches(storage, "documents_fts", "notes")) == 1


def test_document_ids_are_never_reused(storage, folder, make_file):
    first = storage.save_document(make_file(folder.id, "a.md"), title="A")
    storage.delete_documents([first])
    assert storage.save_document(make_file(folder.id, "b.md"), title="B") > first


def test_moving_a_file_keeps_its_id_and_updates_search(storage, folder, make_file):
    doc_id = storage.save_document(make_file(folder.id, "old/a.md"), title="A", chunks=[("", "text")])
    storage.update_file_location(doc_id, make_file(folder.id, "archive/a.md", mtime_ns=9))
    assert storage.get_document(doc_id).rel_path == "archive/a.md"
    assert matches(storage, "documents_fts", "old") == []
    assert matches(storage, "documents_fts", "archive") == [doc_id]
    assert storage.get_chunks(doc_id)[0].content == "text"


def test_duplicates_are_released_when_the_original_goes(storage, folder, make_file):
    original = storage.save_document(make_file(folder.id, "a.md"), title="A")
    copy = storage.save_document(
        make_file(folder.id, "b.md"), title="B", status="duplicate", duplicate_of=original
    )
    storage.delete_documents([original])
    assert storage.get_document(copy).duplicate_of is None


def test_known_files_are_keyed_by_path(storage, folder, make_file):
    doc_id = storage.save_document(make_file(folder.id, "a.md", size_bytes=7, mtime_ns=8), title="A")
    known = storage.known_files()[f"/vault/{folder.id}/a.md"]
    assert (known.id, known.size_bytes, known.mtime_ns, known.status) == (doc_id, 7, 8, "ok")


def test_same_folder_is_refused_twice(storage, folder):
    with pytest.raises(SecondBrainError, match="already being watched"):
        storage.add_folder(Path(folder.path))


def test_folder_list_counts_documents(storage, folder, make_file):
    storage.save_document(make_file(folder.id, "a.md"), title="A")
    storage.set_folder_status(folder.id, "offline")
    [listed] = storage.list_folders()
    assert (listed.document_count, listed.status, listed.last_scan_at) == (1, "offline", None)
    storage.set_folder_status(folder.id, "ok", scanned=True)
    assert storage.list_folders()[0].last_scan_at.endswith("Z")


def test_removing_a_folder_wipes_its_words_from_disk(storage, folder, make_file):
    other = storage.add_folder(Path("/vault/keep"))
    for number in range(40):
        storage.save_document(
            make_file(folder.id, f"private{number}.md"),
            title=f"Private {number}",
            tags=["medical"],
            chunks=[("Results", f"filler text {number} {chr(97 + number % 26)}hushqjxv")],
        )
    kept = storage.save_document(make_file(other.id, "b.md"), title="B", chunks=[("", "keepsakeqz")])
    assert b"hushqjxv" in database_bytes(storage)

    storage.remove_folder(folder.id)

    remaining = database_bytes(storage)
    for word in (b"hushqjxv", b"medical", b"private1.md", b"/vault/notes"):
        assert word not in remaining, word
    assert b"keepsakeqz" in remaining
    assert len(matches(storage, "chunks_fts", "keepsakeqz")) == 1
    assert storage.get_document(kept).title == "B"
    check_index(storage)
    with pytest.raises(SecondBrainError, match="no longer in the list"):
        storage.remove_folder(folder.id)


def test_erase_all_leaves_an_empty_working_database(storage, folder, make_file):
    storage.save_document(make_file(folder.id, "a.md"), title="Secret title", chunks=[("", "hushqjxv")])
    storage.save_settings(Settings(onboarded=True))
    storage.add_brief(
        workflow_type="active_recall", title="Quiz", source_doc_ids=[1], markdown_output="# zebraqjx",
        file_path="/briefs/quiz.md", origin="api",
    )  # fmt: skip
    storage.erase_all()
    remaining = database_bytes(storage)
    for word in (b"hushqjxv", b"Secret title", b"zebraqjx", b"quiz.md", b"onboarded"):
        assert word not in remaining, word
    assert storage.list_folders() == [] and storage.list_briefs() == []
    assert storage.load_settings() == Settings()
    assert storage.add_folder(Path("/vault/again")).id


def test_settings_round_trip_and_defaults(storage):
    assert storage.load_settings() == Settings()
    storage.save_settings(Settings(synthesis_effort="high", claude_tagging=True))
    loaded = storage.load_settings()
    assert (loaded.synthesis_effort, loaded.claude_tagging) == ("high", True)


def test_unknown_stored_values_fall_back_without_losing_the_rest(storage):
    storage.set_state(
        "settings", {"synthesis_model": "claude-from-the-future", "synthesis_effort": "low", "new_option": 1}
    )
    loaded = storage.load_settings()
    assert loaded.synthesis_model == Settings().synthesis_model
    assert loaded.synthesis_effort == "low"


def test_app_state(storage):
    assert storage.get_state("missing", "default") == "default"
    storage.set_state("progress", {"done": 1})
    storage.set_state("progress", {"done": 2})
    assert storage.get_state("progress") == {"done": 2}
    storage.delete_state("progress")
    assert storage.get_state("progress") is None


def test_briefs(storage):
    brief = storage.add_brief(
        workflow_type="decision_matrix", title="Kiln", source_doc_ids=[3, 1], markdown_output="# Kiln",
        file_path="/briefs/kiln.md", origin="mcp", meta={"unverified_quotes": 1},
    )  # fmt: skip
    assert storage.get_brief(brief.id) == brief
    assert (brief.source_doc_ids, brief.meta) == ([3, 1], {"unverified_quotes": 1})
    assert storage.list_briefs("active_recall") == []
    assert storage.list_briefs("decision_matrix") == [brief]
    storage.delete_brief(brief.id)
    with pytest.raises(SecondBrainError, match="no brief with ID"):
        storage.get_brief(brief.id)


def test_missing_document_is_explained(storage):
    with pytest.raises(SecondBrainError, match="no document with ID 404"):
        storage.get_document(404)


def test_many_threads_can_write_while_others_read(storage, folder, make_file):
    def write(number: int) -> int:
        return storage.save_document(
            make_file(folder.id, f"{number}.md"), title=str(number), chunks=[("", f"word{number}")] * 3
        )

    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(write, range(60)))
        list(pool.map(lambda _: storage.known_files(), range(20)))
    assert len(set(ids)) == 60
    check_index(storage)
