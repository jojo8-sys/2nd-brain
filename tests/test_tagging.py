from __future__ import annotations

import pytest

from core.parsers import Section
from core.tagging import MAX_TAGS, keywords, local_tags, merge_tags, normalise_tag


@pytest.mark.parametrize(
    ("raw", "tag"),
    [
        ("Studio Move", "studio-move"),
        ("#Work!", "work"),
        ("project/Alpha", "project/alpha"),
        ("  --__ ", ""),
        ("Größe", "größe"),
        ("x" * 60, "x" * 40),
        ("a, b", "a-b"),
        ("<script>", "script"),
        ("\ud800", ""),
    ],
)
def test_normalise(raw, tag):
    assert normalise_tag(raw) == tag


def test_merge_keeps_order_and_drops_repeats_and_colours():
    assert merge_tags(["Work", "f4f1ea", "#fff000"], ["work", "home", "2027", "face"]) == [
        "work",
        "home",
        "2027",
        "face",
    ]
    assert len(merge_tags(f"tag{n}" for n in range(99))) == MAX_TAGS


def test_keywords_prefer_titles_headings_and_repetition():
    sections = [
        Section("Kiln", "The kiln arrived and we fired the kilns twice. A plumber came by once."),
        Section("Costs > Glaze (p. 3)", "Glaze glaze glaze, budget, budget. `glaze`"),
        Section("Page 4", "http://example.test/pottery ```\ncode code code code\n```"),
    ]
    tags = keywords("Studio_plan-2027", sections)
    assert set(tags[:4]) == {"studio", "plan", "kiln", "glaze"}
    assert not {"plumber", "page", "code", "pottery", "kilns", "the"} & set(tags)


def test_common_words_depend_on_the_language():
    english = [Section("", "The war began and the war ended, and after the war they were at home. " * 3)]
    german = [
        Section("", "Es war kalt und der Ofen war aus, aber die Glasur war gut und der Ofen auch. " * 3)
    ]
    assert "war" in keywords("x", english)
    assert "war" not in keywords("x", german) and "ofen" in keywords("x", german)


def test_local_tags_put_the_authors_tags_first():
    assert local_tags("Rent", [Section("", "rent")], ["Finance", "rent"]) == ["finance", "rent"]
    assert local_tags("2027", [Section("", "")], []) == []
