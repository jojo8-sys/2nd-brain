from __future__ import annotations

import itertools
import os
import shutil
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import ingestor as module
from core.config import Settings, configure_logging, log
from core.ingestor import Ingestor, ScanReport
from tests.conftest import database_bytes

clock = itertools.count(1_700_000_000, 60)


def write(path: Path, content: str | bytes, *, seconds: int | None = None) -> Path:
    """Write a file with its own modification time, because two quick writes can share one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    moment = seconds or next(clock)
    os.utime(path, (moment, moment))
    return path


@pytest.fixture
def ingestor(storage, paths) -> Ingestor:
    return Ingestor(storage, paths)


@pytest.fixture
def notes(tmp_path, storage) -> Path:
    folder = tmp_path / "notes"
    folder.mkdir()
    storage.add_folder(folder)
    return folder


def entries(storage) -> dict[str, tuple[int, str]]:
    return {file.rel_path: (file.id, file.status) for file in storage.known_files().values()}


def statuses(storage) -> dict[str, str]:
    return {path: status for path, (_, status) in entries(storage).items()}


def found(storage, words: str) -> list[str]:
    return [hit.document.rel_path for hit in storage.search(words)]


def no_parsing(*_):
    raise AssertionError("this file should not have been parsed")


# --- the fixture vault ---------------------------------------------------------------------------------------


def test_first_scan_of_the_fixture_vault(ingestor, storage, vault):
    storage.add_folder(vault)
    assert ingestor.scan() == ScanReport(added=12)
    assert statuses(storage) == {
        "inbox/locked-statement.pdf": "error",
        "inbox/scanned-receipt.pdf": "no_text",
        "learning/ceramics-firing.pdf": "ok",
        "learning/glaze-recipes.csv": "ok",
        "learning/spaced-repetition.md": "ok",
        "personal/constraints.md": "ok",
        "personal/reading-list.txt": "ok",
        "studio/budget-2027.md": "ok",
        "studio/expenses-2026.csv": "ok",
        "studio/kiln-options.md": "ok",
        "studio/lease-summary.pdf": "ok",
        "studio/meeting-notes-2026-11-12.txt": "ok",
    }
    [lease] = [hit.document for hit in storage.search("tenant landlord") if hit.document.file_type == "pdf"]
    assert lease.title == "Lease Summary: 14 Harbour Street"
    assert "lease" in lease.tags
    [folder] = storage.list_folders()
    assert folder.status == "ok" and folder.last_scan_at
    assert storage.get_state("progress") == {"done": 12, "total": 12}
    assert storage.get_state("attempts") == {}


def test_unchanged_files_are_not_read_again(ingestor, storage, vault, monkeypatch):
    storage.add_folder(vault)
    ingestor.scan()
    monkeypatch.setattr(Path, "open", no_parsing)
    assert ingestor.scan() == ScanReport(unchanged=12)


# --- changes ---------------------------------------------------------------------------------------------------


def test_a_modified_file_is_reindexed_cleanly(ingestor, storage, notes):
    path = write(notes / "plan.md", "# Plan\n\n## Rent\nThe rent is 1850.\n\n## Van\nBook the van.")
    ingestor.scan()
    before = entries(storage)
    write(path, "# Plan\n\n## Rent\nThe rent is 2100.")
    assert ingestor.scan() == ScanReport(updated=1)
    assert entries(storage) == before
    assert (found(storage, "2100"), found(storage, "1850"), found(storage, "van")) == (["plan.md"], [], [])


def test_a_file_saved_without_changes_is_only_hashed(ingestor, storage, notes, monkeypatch):
    path = write(notes / "a.md", "Same words")
    ingestor.scan()
    write(path, "Same words")
    monkeypatch.setattr(module, "parse", no_parsing)
    assert ingestor.scan() == ScanReport(unchanged=1)
    monkeypatch.setattr(Path, "open", no_parsing)
    assert ingestor.scan() == ScanReport(unchanged=1), "the new time was stored"


def test_rehash_finds_changes_that_kept_the_size_and_time(ingestor, storage, notes):
    path = write(notes / "a.md", "price 1850", seconds=1_600_000_000)
    ingestor.scan()
    write(path, "price 2100", seconds=1_600_000_000)
    assert ingestor.scan().unchanged == 1
    assert ingestor.scan(rehash=True).updated == 1
    assert found(storage, "2100") == ["a.md"]


def test_a_deleted_file_leaves_the_index(ingestor, storage, notes):
    write(notes / "keep.md", "keep this")
    gone = write(notes / "gone.md", "zanzibar secret")
    ingestor.scan()
    gone.unlink()
    assert ingestor.scan() == ScanReport(removed=1, unchanged=1)
    assert list(entries(storage)) == ["keep.md"] and storage.get_state("purge_due")
    storage.purge_deleted_text()
    assert b"zanzibar" not in database_bytes(storage)


@pytest.mark.parametrize("target", ["archive/budget.md", "budget-old.md", "archive/2026/old.md"])
def test_a_moved_or_renamed_file_keeps_its_id(ingestor, storage, notes, target):
    path = write(notes / "budget.md", "Rent is due monthly")
    ingestor.scan()
    [(doc_id, _)] = entries(storage).values()
    (notes / target).parent.mkdir(parents=True, exist_ok=True)
    path.rename(notes / target)
    assert ingestor.scan() == ScanReport(moved=1)
    assert entries(storage) == {target: (doc_id, "ok")}
    assert storage.get_document(doc_id).title == Path(target).stem
    assert found(storage, "monthly") == [target]


def test_a_renamed_folder_moves_without_parsing(ingestor, storage, notes, monkeypatch):
    for number in range(5):
        write(notes / "old" / f"{number}.md", f"note number {number}")
    ingestor.scan()
    before = {doc_id for doc_id, _ in entries(storage).values()}
    (notes / "old").rename(notes / "new")
    monkeypatch.setattr(module, "parse", no_parsing)
    assert ingestor.scan() == ScanReport(moved=5)
    assert {doc_id for doc_id, _ in entries(storage).values()} == before


def test_moving_to_another_watched_folder_keeps_the_id(ingestor, storage, notes, tmp_path):
    path = write(notes / "a.md", "Some words")
    other = tmp_path / "other"
    other.mkdir()
    folder = storage.add_folder(other)
    ingestor.scan()
    [(doc_id, _)] = entries(storage).values()
    path.rename(other / "a.md")
    assert ingestor.scan().moved == 1
    assert storage.get_document(doc_id).folder_id == folder.id


def test_a_new_file_type_is_parsed_again(ingestor, storage, notes):
    path = write(notes / "a.txt", "## Rent\nMonthly")
    ingestor.scan()
    path.rename(notes / "a.md")
    ingestor.scan()
    [(doc_id, _)] = entries(storage).values()
    assert storage.get_document(doc_id).file_type == "md"
    assert [section.heading for section in storage.get_sections(doc_id)] == ["Rent"]


def test_swapped_names_follow_the_path(ingestor, storage, notes):
    first, second = write(notes / "1.md", "alpha"), write(notes / "2.md", "beta")
    ingestor.scan()
    before = entries(storage)
    first.rename(notes / "x"), second.rename(first), (notes / "x").rename(second)
    ingestor.scan()
    assert entries(storage) == before
    assert found(storage, "alpha") == ["2.md"]


# --- copies ----------------------------------------------------------------------------------------------------


def copies(ingestor, storage, notes) -> tuple[str, str]:
    """Index a file and a copy of it. Returns the names of the original and the copy."""
    write(notes / "a.md", "zebra stripes")
    ingestor.scan()
    write(notes / "b.md", "zebra stripes")
    assert ingestor.scan() == ScanReport(added=1, unchanged=1)
    assert statuses(storage) == {"a.md": "ok", "b.md": "duplicate"}
    return "a.md", "b.md"


def test_copies_are_listed_but_indexed_once(ingestor, storage, notes):
    copies(ingestor, storage, notes)
    ids = entries(storage)
    copy = storage.get_document(ids["b.md"][0])
    assert copy.duplicate_of == ids["a.md"][0]
    assert found(storage, "zebra") == ["a.md"]
    assert storage.get_sections(copy.id) == storage.get_sections(ids["a.md"][0]), "a copy can still be read"


@pytest.mark.parametrize("change", ["delete", "edit"])
def test_a_copy_takes_over_from_its_original(ingestor, storage, notes, change):
    original, copy = copies(ingestor, storage, notes)
    before = entries(storage)[copy][0]
    if change == "delete":
        (notes / original).unlink()
    else:
        write(notes / original, "something else")
    ingestor.scan()
    assert entries(storage)[copy] == (before, "ok")
    assert found(storage, "zebra") == [copy]


def test_a_copy_takes_over_when_the_other_folder_is_removed(ingestor, storage, notes, tmp_path):
    write(notes / "a.md", "zebra stripes")
    ingestor.scan()
    other = tmp_path / "other"
    write(other / "b.md", "zebra stripes"), write(other / "c.md", "zebra stripes")
    storage.add_folder(other)
    ingestor.scan()
    storage.remove_folder(storage.list_folders()[0].id)
    ingestor.scan()
    assert sorted(statuses(storage).values()) == ["duplicate", "ok"]
    assert len(found(storage, "zebra")) == 1


def test_empty_files_are_not_copies_of_each_other(ingestor, storage, notes):
    write(notes / "a.md", ""), write(notes / "b.md", "")
    ingestor.scan()
    assert statuses(storage) == {"a.md": "no_text", "b.md": "no_text"}


# --- files and folders that can't be read ------------------------------------------------------------------------


def test_an_unplugged_folder_keeps_its_documents(ingestor, storage, notes, tmp_path):
    write(notes / "a.md", "zebra")
    ingestor.scan()
    before = entries(storage)
    notes.rename(tmp_path / "unplugged")
    assert ingestor.scan() == ScanReport()
    assert storage.list_folders()[0].status == "offline"
    assert entries(storage) == before and found(storage, "zebra") == ["a.md"]
    (tmp_path / "unplugged").rename(notes)
    assert ingestor.scan() == ScanReport(unchanged=1)
    assert storage.list_folders()[0].status == "ok"


def test_a_subfolder_without_access_keeps_its_documents(ingestor, storage, notes, monkeypatch):
    write(notes / "a.md", "alpha"), write(notes / "private" / "b.md", "beta")
    write(notes / "private 2" / "c.md", "gamma")
    ingestor.scan()
    real = os.scandir

    def scandir(path):
        if Path(path).name == "private":
            raise PermissionError
        return real(path)

    shutil.rmtree(notes / "private 2")
    monkeypatch.setattr(os, "scandir", scandir)
    assert ingestor.scan() == ScanReport(unchanged=1, removed=1)
    assert sorted(statuses(storage)) == ["a.md", "private/b.md"]


@pytest.fixture
def locked(monkeypatch) -> set[str]:
    """Names in this set can't be opened, like a CSV file that is open in Excel on Windows."""
    names: set[str] = set()
    real = Path.open

    def opener(self, *args, **kwargs):
        if self.name in names:
            raise PermissionError
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opener)
    return names


def test_a_locked_new_file_is_listed_and_read_later(ingestor, storage, notes, locked):
    write(notes / "a.csv", "Item,Cost\nRent,1850\n")
    locked.add("a.csv")
    assert ingestor.scan().waiting == 1
    [(doc_id, status)] = entries(storage).values()
    assert status == "error" and "Another program" in storage.get_document(doc_id).status_detail
    locked.clear()
    assert ingestor.scan() == ScanReport(updated=1)
    assert entries(storage) == {"a.csv": (doc_id, "ok")}


def test_a_locked_known_file_keeps_its_text_until_it_can_be_read(ingestor, storage, notes, locked):
    path = write(notes / "a.csv", "Item,Cost\nRent,1850\n")
    ingestor.scan()
    write(path, "Item,Cost\nRent,2100\n")
    locked.add("a.csv")
    assert ingestor.scan().waiting == 1
    assert found(storage, "1850") == ["a.csv"]
    locked.clear()
    ingestor.scan()
    assert (found(storage, "1850"), found(storage, "2100")) == ([], ["a.csv"])


def test_cloud_only_files_are_listed_but_never_opened(ingestor, storage, notes, locked, monkeypatch):
    write(notes / "a.md", "alpha")
    monkeypatch.setattr(module, "_is_cloud_only", lambda info: True)
    monkeypatch.setattr(Path, "open", no_parsing)
    assert ingestor.scan() == ScanReport()
    [(doc_id, status)] = entries(storage).values()
    assert status == "skipped" and "only in the cloud" in storage.get_document(doc_id).status_detail
    monkeypatch.undo()
    ingestor.scan()
    assert found(storage, "alpha") == ["a.md"], (
        "once downloaded, it is read although size and time are the same"
    )


def test_cloud_and_hidden_flags():
    def info(attributes=0, flags=0, tag=0):
        return SimpleNamespace(st_file_attributes=attributes, st_flags=flags, st_reparse_tag=tag)

    assert module._is_cloud_only(info(attributes=0x400000)) and module._is_cloud_only(info(flags=0x40000000))
    assert not module._is_cloud_only(info(attributes=stat.FILE_ATTRIBUTE_ARCHIVE | 0x80000)), (
        "pinned files are local"
    )
    assert module._is_hidden("a", info(attributes=stat.FILE_ATTRIBUTE_HIDDEN))
    assert module._is_hidden("a", info(flags=stat.UF_HIDDEN))
    assert module._is_hidden("~$plan.md", info()) and not module._is_hidden("plan.md", info())


def test_large_files_are_listed_with_the_reason(ingestor, storage, notes, monkeypatch):
    path = write(notes / "a.txt", "zebra " * 10)
    ingestor.scan()
    monkeypatch.setattr(module, "MAX_FILE_BYTES", 100)
    write(path, "zebra " * 100)
    ingestor.scan()
    [(doc_id, status)] = entries(storage).values()
    assert status == "skipped" and "larger than" in storage.get_document(doc_id).status_detail
    assert found(storage, "zebra") == []
    indexed_at = storage.get_document(doc_id)
    ingestor.scan()
    assert storage.get_document(doc_id) == indexed_at, "nothing is written while nothing changes"


def test_what_is_never_indexed(ingestor, storage, notes, tmp_path):
    write(notes / "good.md", "zebra")
    for name in (".hidden.md", ".git/a.md", "~$a.csv", "node_modules/x/readme.md", "a.docx", "a", "b.md.tmp"):
        write(notes / name, "zebra")
    outside = write(tmp_path / "outside" / "secret.md", "zebra")
    try:
        (notes / "link.md").symlink_to(outside)
        (notes / "linked").symlink_to(outside.parent, target_is_directory=True)
    except OSError:
        pass  # Windows needs a special right to create links
    ingestor.scan()
    assert list(entries(storage)) == ["good.md"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_named_pipe_does_not_block_the_scan(ingestor, storage, notes):
    os.mkfifo(notes / "pipe.txt")
    assert ingestor.scan() == ScanReport()


def test_briefs_are_never_sources(ingestor, storage, notes):
    briefs = notes / "Second Brain" / "Briefs"
    write(briefs / "audit.md", "zebra")
    storage.save_settings(Settings(briefs_dir=str(briefs)))
    write(notes / "copied brief.md", "---\nsecond_brain_brief: 3\n---\nzebra")
    ingestor.scan()
    assert statuses(storage) == {"copied brief.md": "skipped"}
    assert found(storage, "zebra") == []


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux allows such names")
def test_names_that_are_not_text_are_skipped(ingestor, storage, notes):
    write(notes / "good.md", "zebra")
    Path(os.fsdecode(os.fsencode(notes) + b"/bad\xff.md")).write_text("x", encoding="utf-8")
    write(notes / "line\nbreak \u202egnp.md", "tricky name")
    ingestor.scan()
    assert sorted(entries(storage)) == ["good.md", "line break gnp.md"]


# --- when things go wrong -----------------------------------------------------------------------------------------


def test_one_unparsable_file_does_not_stop_the_scan(ingestor, storage, paths, notes, monkeypatch):
    write(notes / "divorce plans.md", "alpha"), write(notes / "good.md", "beta")
    real = module.parse
    configure_logging(paths, "test")

    def parse(data, file_type, stem):
        if b"alpha" in data:
            raise RuntimeError(f"bug while reading {stem}: {data!r}")
        return real(data, file_type, stem)

    monkeypatch.setattr(module, "parse", parse)
    ingestor.scan()
    assert statuses(storage) == {"divorce plans.md": "error", "good.md": "ok"}
    for handler in log.handlers:
        handler.flush()
    written = (paths.logs_dir / "test.log").read_text(encoding="utf-8")
    assert "RuntimeError" in written and "test_ingestor.py" in written
    assert not any(word in written for word in ("divorce", "alpha", str(notes)))

    monkeypatch.setattr(module, "parse", real)
    assert ingestor.scan().unchanged == 2, "a known problem is not retried on every scan"
    assert ingestor.scan(rehash=True) == ScanReport(updated=1, unchanged=1)
    assert statuses(storage)["divorce plans.md"] == "ok"


def test_a_file_that_crashes_the_app_is_set_aside(ingestor, storage, notes, monkeypatch):
    write(notes / "bomb.md", "bomb", seconds=1_900_000_000), write(notes / "good.md", "good")
    real = module.parse

    def parse(data, file_type, stem):
        if data == b"bomb":
            raise SystemExit  # stands in for the process dying
        return real(data, file_type, stem)

    monkeypatch.setattr(module, "parse", parse)
    for _ in range(module.MAX_ATTEMPTS):
        assert entries(storage) == {}
        with pytest.raises(SystemExit):
            ingestor.scan()
    ingestor.scan()
    assert statuses(storage) == {"bomb.md": "error", "good.md": "ok"}
    monkeypatch.setattr(module, "parse", real)
    ingestor.scan(rehash=True)
    assert statuses(storage) == {"bomb.md": "ok", "good.md": "ok"}


def test_a_folder_removed_during_its_scan(ingestor, storage, notes, monkeypatch):
    for number in range(3):
        write(notes / f"{number}.md", f"zebra {number}")
    real = module.parse

    def parse(*args):
        if storage.list_folders():
            storage.remove_folder(storage.list_folders()[0].id)
        return real(*args)

    monkeypatch.setattr(module, "parse", parse)
    ingestor.scan()
    assert entries(storage) == {} and found(storage, "zebra") == []


def test_a_file_removed_during_its_scan(ingestor, storage, notes, monkeypatch):
    path = write(notes / "a.md", "alpha")
    real = Ingestor._list_files

    def list_then_delete(self, *args):
        listing = real(self, *args)
        path.unlink(missing_ok=True)
        return listing

    monkeypatch.setattr(Ingestor, "_list_files", list_then_delete)
    assert ingestor.scan() == ScanReport(waiting=1)


def test_stopping_during_a_scan_removes_nothing(ingestor, storage, notes, monkeypatch):
    for number in range(4):
        write(notes / f"{number}.md", f"zebra {number}")
    ingestor.scan()
    (notes / "0.md").unlink()
    write(notes / "new.md", "new"), write(notes / "newer.md", "newer")
    monkeypatch.setattr(ingestor, "_write_progress", lambda *_, **__: ingestor._stop.set())
    assert not ingestor.scan().complete
    assert "0.md" in entries(storage) and "new.md" not in entries(storage)


def test_an_improved_parser_reads_everything_again(ingestor, storage, notes, monkeypatch):
    copies(ingestor, storage, notes)
    before = entries(storage)
    monkeypatch.setattr(module, "INDEX_VERSION", 2)
    assert ingestor.scan() == ScanReport(updated=2)
    assert entries(storage) == before, "ids and roles stay the same"
    assert ingestor.scan() == ScanReport(unchanged=2)


# --- in the background ----------------------------------------------------------------------------------------------


def eventually(check, seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "this did not happen in time"
        time.sleep(0.02)


@pytest.fixture
def background(storage, paths, monkeypatch):
    monkeypatch.setattr(Ingestor, "tick_seconds", 0.05)
    monkeypatch.setattr(Ingestor, "offline_check_seconds", 0.1)
    monkeypatch.setattr(Ingestor, "purge_after_seconds", 0.2)
    running = []

    def start() -> Ingestor:
        running.append(Ingestor(storage, paths))
        running[-1].start()
        return running[-1]

    yield start
    for worker in running:
        worker.stop()
        assert not worker._thread.is_alive()


def test_changes_are_picked_up_while_running(background, storage, notes, tmp_path):
    path = write(notes / "a.md", "alpha")
    background()
    eventually(lambda: found(storage, "alpha") == ["a.md"])
    write(path, "zanzibar")
    eventually(lambda: found(storage, "zanzibar") == ["a.md"])
    write(notes / "deep" / "er" / "b.md", "beta")
    eventually(lambda: found(storage, "beta") == ["deep/er/b.md"])
    path.unlink()
    eventually(lambda: b"zanzibar" not in database_bytes(storage))

    other = tmp_path / "other"
    write(other / "c.md", "gamma")
    storage.add_folder(other)
    eventually(lambda: found(storage, "gamma") == ["c.md"])
    write(other / "d.md", "delta")
    eventually(lambda: found(storage, "delta") == ["d.md"])


def test_a_drive_is_noticed_when_it_comes_back(background, storage, notes, tmp_path):
    write(notes / "a.md", "alpha")
    notes.rename(tmp_path / "unplugged")
    background()
    eventually(lambda: storage.list_folders()[0].status == "offline")
    (tmp_path / "unplugged").rename(notes)
    eventually(lambda: found(storage, "alpha") == ["a.md"])


def test_a_requested_rescan_reads_everything(background, storage, notes):
    path = write(notes / "a.md", "price 1850", seconds=1_600_000_000)
    worker = background()
    eventually(lambda: found(storage, "1850"))
    write(path, "price 2100", seconds=1_600_000_000)
    worker.request_rescan()
    eventually(lambda: found(storage, "2100"))


def test_only_one_indexer_works_and_another_takes_over(background, storage, notes):
    first = background()
    eventually(lambda: first.active)
    second = background()
    time.sleep(0.5)
    assert not second.active
    first.stop()
    eventually(lambda: second.active)
    write(notes / "a.md", "alpha")
    eventually(lambda: found(storage, "alpha") == ["a.md"])


def test_folders_are_compared_regularly_if_watching_fails(background, storage, notes, monkeypatch):
    def broken(*_, **__):
        raise OSError("OS file watch limit reached")

    monkeypatch.setattr(module.watchfiles, "watch", broken)
    monkeypatch.setattr(Ingestor, "retry_seconds", 0.1)
    write(notes / "a.md", "alpha")
    background()
    eventually(lambda: found(storage, "alpha"))
    write(notes / "b.md", "beta")
    eventually(lambda: found(storage, "beta"))


def test_the_indexer_recovers_from_an_unexpected_error(background, storage, notes, monkeypatch):
    real, calls = Ingestor.scan, []

    def fail_once(self, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError
        return real(self, **kwargs)

    monkeypatch.setattr(Ingestor, "scan", fail_once)
    write(notes / "a.md", "alpha")
    background()
    eventually(lambda: found(storage, "alpha"))


def test_closing_during_a_long_read_is_not_counted_as_a_crash(storage, paths, notes, monkeypatch):
    write(notes / "long.md", "alpha")
    started, finish = module.threading.Event(), module.threading.Event()

    def slow(*_):
        started.set()
        finish.wait(20)
        raise module.UnreadableFile("stopped")

    monkeypatch.setattr(module, "parse", slow)
    monkeypatch.setattr(Ingestor, "tick_seconds", 0.05)
    worker = Ingestor(storage, paths)
    worker.start()
    assert started.wait(20)
    assert list(storage.get_state("attempts").values()) == [1]
    worker.stop(timeout=0.05)
    assert storage.get_state("attempts") == {}
    finish.set()
    worker._thread.join(20)
