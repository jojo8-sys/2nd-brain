from __future__ import annotations

import logging
import os
from pathlib import Path

import platformdirs
import pytest

from core import SecondBrainError, config
from core.config import Settings, check_briefs_folder, check_watch_folder


@pytest.fixture
def check(paths):
    def run(raw, watched=(), briefs_dir=None):
        return check_watch_folder(
            str(raw), watched=watched, paths=paths, briefs_dir=briefs_dir or paths.default_briefs_dir
        )

    return run


def test_override_keeps_everything_in_one_folder(paths, tmp_path):
    assert paths.data_dir == (tmp_path / "data").resolve()
    assert paths.default_briefs_dir.is_relative_to(paths.data_dir)
    assert paths.database.parent == paths.data_dir


def test_default_locations_come_from_the_operating_system(monkeypatch):
    monkeypatch.delenv(config.DATA_DIR_ENV)
    paths = config.app_paths()
    assert paths.data_dir == platformdirs.user_data_path("Second Brain", appauthor=False)
    assert paths.default_briefs_dir == platformdirs.user_documents_path() / "Second Brain" / "Briefs"
    assert not paths.data_dir.exists()


def test_chosen_briefs_folder_wins(paths, tmp_path):
    assert paths.briefs_dir(Settings()) == paths.default_briefs_dir
    assert paths.briefs_dir(Settings(briefs_dir=str(tmp_path))) == tmp_path


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_private_folder_is_closed_to_other_users(tmp_path):
    folder = config.make_private_dir(tmp_path / "a" / "b")
    assert folder.stat().st_mode & 0o777 == 0o700


def test_private_folder_leaves_an_existing_folder_alone(tmp_path):
    before = tmp_path.stat().st_mode
    config.make_private_dir(tmp_path)
    assert tmp_path.stat().st_mode == before


def test_accepts_an_ordinary_folder(check, vault):
    assert check(vault) == vault.resolve()
    assert check(f'  "{vault}"  ') == vault.resolve(), "Windows' Copy as path adds quotes"


def test_expands_the_home_shortcut(check):
    notes = Path.home() / "Notes"
    notes.mkdir()
    assert check("~/Notes") == notes.resolve()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("", "Choose a folder"), ("   ", "Choose a folder"), ("notes", "full path"), ("./notes", "full path")],
)
def test_rejects_unusable_input(check, raw, expected):
    with pytest.raises(SecondBrainError, match=expected):
        check(raw)


def test_rejects_missing_folders_and_files(check, vault):
    with pytest.raises(SecondBrainError, match="doesn't exist"):
        check(vault / "nope")
    with pytest.raises(SecondBrainError, match="That is a file"):
        check(vault / "personal" / "constraints.md")


def test_rejects_whole_drives(check, vault, monkeypatch):
    with pytest.raises(SecondBrainError, match="whole drive"):
        check(vault.anchor)
    monkeypatch.setattr(os.path, "ismount", lambda path: Path(path) == vault.resolve())
    with pytest.raises(SecondBrainError, match="whole drive"):
        check(vault)


def test_rejects_the_home_folder_and_anything_above_it(check):
    for folder in (Path.home(), Path.home().parent):
        with pytest.raises(SecondBrainError, match="everything in your user account"):
            check(folder)


def test_rejects_the_apps_own_folders(check, paths, tmp_path):
    (paths.data_dir / "logs").mkdir(parents=True)
    with pytest.raises(SecondBrainError, match="belongs to this app"):
        check(paths.data_dir / "logs")
    briefs = tmp_path / "briefs"
    (briefs / "decision_matrix").mkdir(parents=True)
    with pytest.raises(SecondBrainError, match="never used as sources"):
        check(briefs / "decision_matrix", briefs_dir=briefs)


def test_allows_a_folder_that_contains_the_briefs_folder(check, vault):
    (vault / "Briefs").mkdir()
    assert check(vault, briefs_dir=vault / "Briefs") == vault.resolve()


def test_rejects_overlapping_folders(check, vault):
    root = vault.resolve()
    with pytest.raises(SecondBrainError, match="already being watched"):
        check(vault, watched=[root])
    with pytest.raises(SecondBrainError, match="already covered by “vault”"):
        check(vault / "studio", watched=[root])
    with pytest.raises(SecondBrainError, match="Remove that one first"):
        check(vault, watched=[root / "studio"])


def test_links_are_resolved_before_checking(check, vault, tmp_path):
    """Otherwise a shortcut into a watched folder would index the same files twice under other paths."""
    link = tmp_path / "shortcut"
    try:
        link.symlink_to(vault / "studio", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need extra rights on this Windows account")
    assert check(link) == (vault / "studio").resolve()
    with pytest.raises(SecondBrainError, match="already covered by “vault”"):
        check(link, watched=[vault.resolve()])


def test_briefs_folder_rules(paths, vault, tmp_path):
    def run(raw):
        return check_briefs_folder(str(raw), watched=[vault.resolve()], paths=paths)

    created = run(tmp_path / "My briefs")
    assert created.is_dir()
    assert run(vault / "Briefs") == (vault / "Briefs").resolve(), "a subfolder of a watched folder is fine"
    with pytest.raises(SecondBrainError, match="holds watched files"):
        run(vault)
    with pytest.raises(SecondBrainError, match="whole drive or your home folder"):
        run(Path.home())
    with pytest.raises(SecondBrainError, match="doesn't exist"):
        run(tmp_path / "missing" / "deeper")
    paths.logs_dir.mkdir(parents=True)
    with pytest.raises(SecondBrainError, match="belongs to this app"):
        run(paths.logs_dir)


def test_logs_record_where_an_error_happened_but_not_its_message(paths):
    config.configure_logging(paths, "app")
    try:
        try:
            Path("divorce-lawyer.md").read_text()
        except FileNotFoundError as cause:
            raise SecondBrainError("query: secret words") from cause
    except SecondBrainError:
        config.log.exception("Could not index document %s", 12)
    for handler in config.log.handlers:
        handler.flush()
    text = (paths.logs_dir / "app.log").read_text(encoding="utf-8")
    assert "Could not index document 12" in text
    assert "SecondBrainError" in text and "FileNotFoundError" in text
    assert "test_config.py:" in text
    assert "divorce" not in text and "secret words" not in text


def test_other_libraries_do_not_write_to_the_log(paths):
    config.configure_logging(paths, "app")
    logging.getLogger("pypdf").error("text from a private document")
    logging.getLogger("uvicorn.access").error("GET /api/search?q=private")
    assert (paths.logs_dir / "app.log").read_text(encoding="utf-8") == ""


def test_an_oversized_log_is_started_again(paths):
    paths.logs_dir.mkdir(parents=True)
    (paths.logs_dir / "app.log").write_text("x" * (config.MAX_LOG_BYTES + 1), encoding="utf-8")
    config.configure_logging(paths, "app")
    config.log.info("fresh start")
    assert (paths.logs_dir / "app.log").stat().st_size < 200


@pytest.fixture(autouse=True)
def close_logs():
    yield
    for handler in config.log.handlers[:]:
        config.log.removeHandler(handler)
        handler.close()
    config.log.propagate = True
