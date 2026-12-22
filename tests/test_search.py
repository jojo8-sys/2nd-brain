from __future__ import annotations

import random

import pytest

from core.ingestor import Ingestor
from core.parsers import Section, find_sections
from core.storage import MARK_END, MARK_START, build_match_query


@pytest.fixture
def indexed(storage, paths, vault):
    storage.add_folder(vault)
    Ingestor(storage, paths).scan()
    return storage


@pytest.fixture
def add(storage, make_file, tmp_path):
    """Store small documents directly: add("a.md", "some text", title=..., tags=...)."""
    folder = storage.add_folder(tmp_path)

    def add(name, *texts, title="Untitled", tags=(), **changes):
        chunks = [text if isinstance(text, tuple) else ("", text) for text in texts]
        return storage.save_document(
            make_file(folder.id, name, **changes), title=title, tags=tags, chunks=chunks
        )

    return add


def names(hits) -> list[str]:
    return [hit.document.rel_path for hit in hits]


def plain(text: str) -> str:
    return text.replace(MARK_START, "[").replace(MARK_END, "]")


# --- queries ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expression"),
    [
        ("kiln", '("kiln"*)'),
        ("kiln budget", '("kiln") AND ("budget"*)'),
        ('"kiln budget" x', '("kiln budget") AND ("x")'),
        ('say "unfinished', '("say") AND ("unfinished"*)'),
        ("£1,850", '("1850"* OR "1,850"*)'),
        ("5195.50 due", '("5195.50" OR "5,195.50") AND ("due"*)'),
        ("007", '("007"*)'),
        ("a OR b* NOT (c)", '("a") AND ("OR") AND ("b*") AND ("NOT") AND ("(c)"*)'),
        ("", None),
        ("  ?! -- \x00 ", None),
    ],
)
def test_match_query(query, expression):
    assert build_match_query(query) == expression


def test_partial_matches_ignore_grammar_words():
    assert build_match_query("what is the rent", any_term=True) == '("rent"*)'
    assert build_match_query("is it on", any_term=True) == '("is") OR ("it") OR ("on"*)'


def test_no_query_can_break_the_search(indexed):
    source = random.Random(5)
    alphabet = "ab \"'*^:()-+{}[]\\%_£é漢字\x00\x01\u200b\ud800😀1,2.3\n\t"
    queries = ["".join(source.choices(alphabet, k=source.randint(0, 25))) for _ in range(300)]
    queries += ["AND", "NEAR(a b)", "title:kiln", 'a" OR "b', "-kiln", "^kiln", "kiln " * 500, "%", "_", "\\"]
    for query in queries:
        indexed.search(query, tags=[query[:5]] if len(query) % 3 == 0 else [], limit=3)


# --- ranking ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "first"),
    [
        ("rent deposit", "studio/lease-summary.pdf"),
        ("how much is the deposit in the lease", "studio/lease-summary.pdf"),
        ("silica celadon", "learning/glaze-recipes.csv"),
        ("Zoë", "personal/reading-list.txt"),
        ("zoe crazing", "personal/reading-list.txt"),
        ("spaced repetition", "learning/spaced-repetition.md"),
        ("bisque cone", "learning/ceramics-firing.pdf"),
        ("summer school tutor", "studio/expenses-2026.csv"),
        ("evening classes until", "studio/meeting-notes-2026-11-12.txt"),
        ("glaze-recipes.csv", "learning/glaze-recipes.csv"),
        ("firing", "learning/ceramics-firing.pdf"),
    ],
)
def test_the_right_document_comes_first(indexed, query, first):
    assert names(indexed.search(query))[0] == first


def test_conflicting_notes_are_all_found(indexed):
    hits = names(indexed.search("students per class"))
    assert {"studio/budget-2027.md", "studio/meeting-notes-2026-11-12.txt"} <= set(hits)


def test_numbers_match_with_and_without_separators(add, storage):
    add("a.md", "The rent is £1,850."), add("b.csv", "| Rent | 1850 |"), add("c.md", "The rent is 850.")
    for query in ("1850", "1,850", "£1,850"):
        assert sorted(names(storage.search(query))) == ["a.md", "b.csv"]


def test_a_heading_counts_more_than_the_text_below_it(add, storage):
    add("text.md", ("Other", "kiln and three more")), add("heading.md", ("Kiln", "words and three more"))
    assert names(storage.search("kiln")) == ["heading.md", "text.md"]


def test_all_words_before_some_words(add, storage):
    add("some.md", "kiln kiln kiln kiln"), add("all.md", "a long note that mentions a kiln and a budget")
    add("neither.md", "nothing to see")
    hits = storage.search("kiln budget")
    assert [(hit.document.rel_path, hit.match) for hit in hits] == [("all.md", "all"), ("some.md", "some")]


def test_letters_inside_words_are_the_last_resort(add, storage):
    add("a.md", ("Rooms", "Our neighbourhood garden")), add("b.md", "100% cotton_shirt")
    [hit] = storage.search("hbourh")
    assert (hit.match, plain(hit.snippets[0].text)) == ("partial", "Our neig[hbourh]ood garden")
    assert names(storage.search("tton_s")) == ["b.md"] and storage.search("tton%s") == []


def test_languages_without_spaces(add, storage):
    add("a.md", "来週の会議の予定を確認する"), add("b.md", "会議"), add("c.md", "無関係")
    assert sorted(names(storage.search("会議"))) == ["a.md", "b.md"]


def test_titles_paths_and_tags_are_searched(add, storage):
    title = add("1.md", "x", title="Harbour lease")
    path = add("taxes/2.md", "y"), add("3.md", "z", tags=["insurance"])
    assert [hit.document.id for hit in storage.search("harbour")] == [title]
    assert [hit.document.id for hit in storage.search("taxes")] == [path[0]]
    [by_tag] = storage.search("insurance")
    assert by_tag.document.id == path[1] and [plain(snippet.text) for snippet in by_tag.snippets] == ["z"]


def test_each_document_appears_once_with_its_best_sections(add, storage):
    add("a.md", *[(f"Part {n}", f"kiln {'filler ' * n}") for n in range(1, 9)])
    [hit] = storage.search("kiln")
    assert [snippet.section_heading for snippet in hit.snippets] == ["Part 1", "Part 2", "Part 3"]


def test_a_long_document_does_not_crowd_out_the_others(add, storage):
    add("long.md", *["kiln"] * 400)
    for number in range(5):
        add(f"{number}.md", "kiln and other words")
    assert len(storage.search("kiln", limit=6)) == 6


def test_limit(add, storage):
    for number in range(8):
        add(f"{number}.md", "kiln", title="kiln")
    assert len(storage.search("kiln", limit=3)) == 3


def test_snippets_mark_words_and_flatten_tables(add, storage):
    add("a.md", "Costs:\n\n| Item | Cost |\n| --- | ---: |\n| Rent | £1,850 |")
    [snippet] = storage.search("rent")[0].snippets
    assert plain(snippet.text) == "Costs: Item | Cost · [Rent] | £1,850"


def test_only_readable_documents_are_found(add, storage):
    doc_id = add("a.md", "kiln", title="kiln")
    for status in ("error", "no_text", "skipped", "duplicate"):
        with storage._write() as db:
            db.execute("UPDATE documents SET status = ?", (status,))
        assert storage.search("kiln") == [] and storage.search("iln") == []
    assert [document.id for document in storage.list_documents(statuses=["duplicate"])] == [doc_id]


# --- tags and lists --------------------------------------------------------------------------------------------------


def test_tag_filters(add, storage):
    (
        add("a.md", "kiln", tags=["studio", "project/alpha"]),
        add("b.md", "kiln", tags=["studio"]),
        add("c.md", "kiln"),
    )
    assert sorted(names(storage.search("kiln", tags=["#Studio"]))) == ["a.md", "b.md"]
    assert names(storage.search("kiln", tags=["studio", "project"])) == ["a.md"]
    assert storage.search("kiln", tags=["proj"]) == [], "a tag only matches whole levels"
    assert names(storage.search("iln", tags=["project/alpha"])) == ["a.md"]
    assert storage.list_tags() == [("studio", 2), ("project/alpha", 1)]


def test_a_tag_without_words_lists_its_newest_documents(add, storage):
    add("old.md", "x", tags=["t"], modified_at="2026-01-01T00:00:00Z")
    add("new.md", "x", tags=["t"], modified_at="2026-02-01T00:00:00Z")
    add("other.md", "x")
    assert names(storage.search("", tags=["t"])) == ["new.md", "old.md"]


def test_list_and_count(indexed):
    assert indexed.count_documents() == {"error": 1, "no_text": 1, "ok": 10}
    everything = indexed.list_documents(limit=100)
    assert [document.modified_at for document in everything] == sorted(
        (document.modified_at for document in everything), reverse=True
    )
    pages = [indexed.list_documents(limit=4, offset=offset) for offset in (0, 4, 8)]
    assert [document for page in pages for document in page] == everything
    problems = indexed.list_documents(statuses=["error", "no_text"])
    assert all(document.status_detail for document in problems) and len(problems) == 2


# --- sections --------------------------------------------------------------------------------------------------------


SECTIONS = [
    Section(heading, heading)
    for heading in (
        "Income",
        "Income > Break-even",
        "Costs",
        "Costs > Income",
        "Costs > Van > Hire",
        "Rent (p. 1)",
        "Rent (p. 7)",
    )
]


@pytest.mark.parametrize(
    ("wanted", "headings"),
    [
        ("income", ["Income", "Income > Break-even"]),
        ("costs > INCOME", ["Costs > Income"]),
        ("Break-even", ["Income > Break-even"]),
        ("van", ["Costs > Van > Hire"]),
        ("Rent", ["Rent (p. 1)", "Rent (p. 7)"]),
        ("rent (p. 7)", ["Rent (p. 7)"]),
        ("hire (p. 2)", ["Costs > Van > Hire"]),
        ("Inc", []),
        ("", []),
    ],
)
def test_find_sections(wanted, headings):
    assert [section.heading for section in find_sections(SECTIONS, wanted)] == headings


def test_sections_are_joined_from_their_chunks(add, storage):
    doc_id = add("a.md", ("A", "one"), ("A", "two"), ("B", "three"))
    assert storage.get_sections(doc_id) == [Section("A", "one\n\ntwo"), Section("B", "three")]
