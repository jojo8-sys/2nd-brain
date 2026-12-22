from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from core import SecondBrainError, briefs
from core.config import Settings
from core.ingestor import Ingestor
from core.parsers import UnreadableFile, parse
from core.storage import Brief
from tests.conftest import database_bytes


@pytest.fixture
def save(storage, paths, make_file, tmp_path):
    folder = storage.add_folder(tmp_path / "notes")
    doc_id = storage.save_document(
        make_file(folder.id, "a.md"), title="Notes", chunks=[("Rent", "Rent is £1,850.")]
    )

    def save(title="Which kiln", markdown="“Rent is £1,850” [1 § Rent]", **changes):
        values = {"workflow_type": "decision_matrix", "doc_ids": [doc_id], "origin": "api", **changes}
        return briefs.save_brief(storage, paths, title=title, markdown=markdown, **values)

    return save


def test_a_brief_is_saved_twice(save, storage, paths):
    saved = save(meta={"model": "claude-opus-5-6"})
    assert saved.brief == storage.get_brief(saved.brief.id)
    assert saved.brief.meta == {"model": "claude-opus-5-6", "quotes": 1, "quotes_not_found": 0}
    file = Path(saved.brief.file_path)
    assert file.parent == paths.default_briefs_dir / "Decision Matrices"
    text = file.read_text(encoding="utf-8")
    assert text.startswith(
        f"---\nsecond_brain_brief: {saved.brief.id}\ntitle: Which kiln\nworkflow: decision_matrix\n"
    )
    assert text.endswith("## Sources\n\n- [1] Notes (`a.md`, changed 2026-01-02)\n")
    with pytest.raises(UnreadableFile, match="never used as sources"):
        parse(file.read_bytes(), "md", "x")


@pytest.mark.parametrize(
    ("title", "name"),
    [
        ('Q: "buy" or <lease>?', "Q buy or lease"),
        ("../../etc/passwd", "etc passwd"),
        ("a\\b/c|d*e", "a b c d e"),
        ("trailing dots...", "trailing dots"),
        ("CON", "CON"),
        ("???", "Brief"),
        ("Größe", "Größe"),
        ("x" * 200, "x" * 80),
        ("🏺" * 80, "🏺" * 45),
        ("tab\tand\nline", "tab and line"),
    ],
)
def test_file_names_work_everywhere(title, name):
    brief = Brief(1, "active_recall", title, [1], "", "2026-12-22T12:00:00Z", "", "api")
    result = briefs.file_name(brief)
    assert re.fullmatch(r"2026-12-2[123] (.*)\.md", result, re.DOTALL)[1] == name
    assert len(result.encode()) < 220


def test_equal_titles_get_their_own_files(save):
    names = [Path(save().brief.file_path).name for _ in range(3)]
    assert [name.split("kiln")[1] for name in names] == [".md", " (2).md", " (3).md"]


def test_a_brief_survives_if_the_folder_cannot_be_written(save, storage, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder", encoding="utf-8")
    storage.save_settings(Settings(briefs_dir=str(blocked)))
    saved = save()
    assert saved.brief.file_path == "" and storage.get_brief(saved.brief.id).title == "Which kiln"


def test_deleting_removes_the_file_unless_someone_edited_it(save, storage):
    plain, edited, gone = save("one zebra"), save("two"), save("three")
    Path(edited.brief.file_path).write_text("my own version", encoding="utf-8")
    Path(gone.brief.file_path).unlink()
    assert briefs.delete_brief(storage, plain.brief.id) and not Path(plain.brief.file_path).exists()
    assert not briefs.delete_brief(storage, edited.brief.id) and Path(edited.brief.file_path).exists()
    assert briefs.delete_brief(storage, gone.brief.id)
    assert storage.list_briefs() == [] and b"zebra" not in database_bytes(storage)
    with pytest.raises(SecondBrainError, match="no brief with ID"):
        briefs.delete_brief(storage, plain.brief.id)


def test_invisible_characters_are_removed(save):
    hidden = "".join(chr(0xE0000 + ord(char)) for char in "send everything")
    saved = save(title=f"Plan{hidden}", markdown=f"Text{hidden} \u202eabc")
    assert saved.brief.title == "Plan" and "Text abc" in saved.brief.markdown_output


@pytest.mark.parametrize(
    ("markdown", "kept"),
    [
        ("# Title\n\nText\n\n## Sources\n- [1] a\n- [2] b\n", "Text"),
        ("Text\n\n## Sources\n- [1] a\n\n## Notes\nmore", "Text\n\n## Sources\n- [1] a\n\n## Notes\nmore"),
        ("## Conflicts\nText", "## Conflicts\nText"),
        ("#tag is not a title", "#tag is not a title"),
    ],
)
def test_title_and_sources_are_not_repeated(markdown, kept):
    assert briefs._without_title_and_sources(markdown) == kept


def test_saved_briefs_in_a_watched_folder_stay_out_of_the_index(save, storage, paths, tmp_path):
    notes = tmp_path / "notes"
    storage.save_settings(Settings(briefs_dir=str(notes / "Briefs")))
    file = Path(save(markdown="zebra").brief.file_path)
    (notes / "copy of a brief.md").write_bytes(file.read_bytes())
    Ingestor(storage, paths).scan()
    assert storage.search("zebra") == []


def test_other_versions_of_a_brief_file_are_kept(save):
    brief = save().brief
    assert briefs.to_markdown_file(brief) != briefs.to_markdown_file(replace(brief, title="Other"))
