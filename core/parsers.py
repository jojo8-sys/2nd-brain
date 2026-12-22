"""Turn PDF, Markdown, text and CSV files into sections, and sections into chunks for search.

Words are never dropped silently. Whatever can't be read is named in the document's note.
"""

from __future__ import annotations

import codecs
import csv
import io
import itertools
import locale
import logging
import math
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import yaml
from markdown_it import MarkdownIt
from pypdf import PageObject, PdfReader

MAX_CHUNK_CHARS = 1500
MAX_CHUNKS = 5000
MAX_TEXT_CHARS = 8_000_000
MAX_CSV_ROWS = 20_000
MAX_PDF_SECONDS = 300
MAX_PAGE_SECONDS = 15
MAX_TABLE_LINES = 2000
MAX_TABLE_POSITIONS = 50
HEADING_SEPARATOR = " > "
BRIEF_MARKER = "second_brain_brief"

csv.field_size_limit(MAX_TEXT_CHARS)
logging.getLogger("pypdf").setLevel(logging.CRITICAL)  # its warnings would go to stderr


@dataclass(frozen=True)
class Section:
    heading: str
    text: str


@dataclass(frozen=True)
class ParsedFile:
    title: str
    sections: list[Section]
    tags: list[str] = field(default_factory=list)
    note: str | None = None


class UnreadableFile(Exception):
    """The file can't be indexed. The message is shown next to it in the app."""

    def __init__(self, message: str, status: str = "error") -> None:
        super().__init__(message)
        self.status = status


def parse(data: bytes, file_type: str, stem: str) -> ParsedFile:
    """Read a file's bytes. `stem` is its name without the extension, used when it has no better title."""
    parser = {"pdf": _parse_pdf, "md": _parse_markdown, "txt": _parse_text, "csv": _parse_csv}[file_type]
    parsed = parser(data, stem)
    if not any(re.search(r"\w", section.text) for section in parsed.sections):
        raise UnreadableFile("This file is empty.", "no_text")
    return parsed


# --- text shared by all formats ----------------------------------------------------------------------------

_REPLACEMENTS = str.maketrans(
    {
        **dict.fromkeys("\x0b\x0c\x85\u2028\u2029", "\n"),
        **dict.fromkeys("\u00a0\u2007\u202f", " "),
        **{"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"},
    }
)
# Characters a reader can't see: control codes, zero-width and direction marks, and Unicode tag characters.
# Removing them keeps words searchable and stops a file from hiding instructions to Claude.
_INVISIBLE = re.compile(
    "[\x00-\x08\x0e-\x1f\x7f-\x9f\u00ad\u200b\u2060-\u2064\u202a-\u202e\u2066-\u2069\ufeff\ufff9-\ufffb"
    "\ud800-\udfff\U000e0000-\U000e007f]"
)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(_REPLACEMENTS)
    return unicodedata.normalize("NFC", _INVISIBLE.sub("", text))


def decode(data: bytes) -> str:
    """Decode text of unknown encoding: byte order mark, then UTF-8, then the system's older code page."""
    for mark, encoding in (
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF32_LE, "utf-32"),  # before UTF-16, whose mark is a prefix of this one
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if data.startswith(mark):
            return data.decode(encoding, errors="replace")
    sample = data[:4096]
    if b"\0" in sample:
        zeros = sample[0::2].count(0), sample[1::2].count(0)
        if min(zeros) == 0 and max(zeros) > len(sample) // 5:
            return data.decode("utf-16-be" if zeros[0] else "utf-16-le", errors="replace")
        raise UnreadableFile("This doesn't look like a text file.")
    text = data.decode("utf-8", errors="replace")
    broken = text.count("\ufffd")
    if not broken or sum(char > "\x7f" for char in text) > 2 * broken:
        return text  # UTF-8, perhaps with a few damaged characters
    system = locale.getencoding().lower()
    return data.decode("cp1252" if system in ("utf-8", "utf8", "us-ascii") else system, errors="replace")


def _read_text(data: bytes) -> tuple[str, str | None]:
    text = clean_text(decode(data))
    if len(text) <= MAX_TEXT_CHARS:
        return text, None
    return text[:MAX_TEXT_CHARS], "This file is very large, so only the first part is indexed."


def _tidy_heading(text: str) -> str:
    return " ".join(clean_text(text).split()).replace(HEADING_SEPARATOR, " › ")[:200]


def find_sections(sections: Sequence[Section], wanted: str) -> list[Section]:
    """Return the section called `wanted` and everything below it, or nothing if there is no such section.

    The full path or any part of it works, in any case and without the page number.
    """

    def plain(heading: str) -> str:
        return re.sub(r" \(p\. \d+\)$", "", " ".join(heading.split())).casefold()

    name = plain(wanted)
    exact = [section for section in sections if section.heading.casefold() == wanted.strip().casefold()]
    if exact and sum(plain(section.heading) == name for section in sections) > 1:
        return exact  # only the page number tells sections with the same name apart
    paths = [f"{HEADING_SEPARATOR}{plain(section.heading)}{HEADING_SEPARATOR}" for section in sections]
    part = f"{HEADING_SEPARATOR}{name}{HEADING_SEPARATOR}"
    from_top = [section for section, path in zip(sections, paths, strict=True) if path.startswith(part)]
    return from_top or [section for section, path in zip(sections, paths, strict=True) if part in path]


def _outline(headings: Sequence[tuple[int, str]]) -> tuple[str | None, list[str]]:
    """Return the document's title, if its headings show one, and each heading's full path.

    A single top heading that comes first is the document's title. Repeating it in every path would make
    every section match the title's words, so it only labels the text directly below it.
    """
    is_title = bool(headings) and all(level > headings[0][0] for level, _ in headings[1:])
    paths: list[str] = []
    stack: list[tuple[int, str]] = []
    for position, (level, text) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        if position == 0 and is_title:
            paths.append(text)
            continue
        stack.append((level, text))
        paths.append(HEADING_SEPARATOR.join(part for _, part in stack))
    return (headings[0][1] if is_title else None), paths


def _sections(
    intro: str, headings: Sequence[tuple[int, str]], bodies: Sequence[str], title: str
) -> list[Section]:
    """Pair headings with the text below them. Text without headings is split into numbered parts."""
    if not headings:
        parts = split_text(intro)
        if len(parts) <= 1:
            return [Section("", intro.strip())]
        return [Section(f"Part {number}", part) for number, part in enumerate(parts, 1)]
    top, paths = _outline(headings)
    sections = [Section("Introduction", intro.strip())] if intro.strip() else []
    for position, (path, body) in enumerate(zip(paths, bodies, strict=True)):
        level, text = headings[position]
        is_parent = position + 1 < len(headings) and headings[position + 1][0] > level
        shown_elsewhere = text == title if position == 0 and top else is_parent
        if body.strip():
            sections.append(Section(path, body.strip()))
        elif not shown_elsewhere:  # a heading with nothing directly under it
            sections.append(Section(path, text))
    return sections


# --- Markdown ------------------------------------------------------------------------------------------------

_MARKDOWN = MarkdownIt("commonmark").enable("table")
_FRONT_MATTER = re.compile(r"\A---[ \t]*\n(.*?)\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL)
_HASHTAG = re.compile(r"(?<![\w/#&])#([^\W\d_][\w/-]*)")


def _front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split YAML front matter from the note. Anything that isn't valid stays in the text."""
    match = _FRONT_MATTER.match(text[:65_536])
    if not match:
        return {}, text
    try:
        loaded = yaml.safe_load(match[1])
    except Exception:  # YAML raises many types for odd input, such as ValueError for 2026-13-45
        return {}, text
    if not isinstance(loaded, dict):
        return {}, text
    return {str(key).strip().lower(): value for key, value in loaded.items()}, text[match.end() :]


def _as_list(value: Any) -> list[str]:
    """Flatten one level only, because nested YAML aliases can expand to billions of items."""
    items = (
        value
        if isinstance(value, list)
        else re.split(r"[,\s]+", value)
        if isinstance(value, str)
        else [value]
    )
    return [str(item) for item in items[:50] if isinstance(item, str | int | float) and str(item).strip()]


def _parse_markdown(data: bytes, stem: str) -> ParsedFile:
    text, note = _read_text(data)
    properties, text = _front_matter(text)
    if BRIEF_MARKER in properties:
        raise UnreadableFile("This is a saved brief. Briefs are never used as sources.", "skipped")
    lines = text.split("\n")
    headings: list[tuple[int, str]] = []
    spans: list[tuple[int, int]] = []
    tags = [tag for key in ("tags", "tag", "keywords") for tag in _as_list(properties.get(key) or [])]
    tokens = _MARKDOWN.parse(text)
    for position, token in enumerate(tokens):
        if token.type != "inline":
            continue
        words = "".join(child.content for child in token.children or [] if child.type == "text")
        tags += _HASHTAG.findall(words)
        opener = tokens[position - 1]
        if opener.type == "heading_open" and opener.level == 0 and opener.map:
            shown = "".join(
                child.content for child in token.children or [] if child.type in ("text", "code_inline")
            )
            headings.append((int(opener.tag[1]), _tidy_heading(shown) or "Untitled"))
            spans.append((opener.map[0], opener.map[1]))
    starts = [start for start, _ in spans] + [len(lines)]
    bodies = ["\n".join(lines[end : starts[index + 1]]) for index, (_, end) in enumerate(spans)]
    intro = "\n".join(lines[: starts[0]])
    details = [
        f"{key}: {', '.join(_as_list(value)) if isinstance(value, list) else value}"
        for key, value in properties.items()
        if key not in ("title", "tags", "tag", "keywords") and value and not isinstance(value, dict)
    ]
    heading_title, _ = _outline(headings)
    title = _tidy_heading(str(properties.get("title") or ""))
    if not title and headings and headings[0][0] == 1:
        title = heading_title or ""
    title = title or stem
    sections = [Section("Properties", "\n".join(line[:500] for line in details))] if details else []
    return ParsedFile(title, sections + _sections(intro, headings, bodies, title), tags, note)


# --- plain text ----------------------------------------------------------------------------------------------

_RULE = re.compile(r"(=|-|~|\*|#)\1{2,}")


def _parse_text(data: bytes, stem: str) -> ParsedFile:
    """Find headings that are underlined, or in capitals on a line of their own."""
    text, note = _read_text(data)
    lines = text.split("\n")
    headings: list[tuple[int, str]] = []
    spans: list[tuple[int, int]] = []
    for index, line in enumerate(lines):
        title = line.strip()
        if not title or len(title) > 100 or _RULE.fullmatch(title) or re.search(r"\||\S\s{2,}\S", title):
            continue
        below = lines[index + 1].strip() if index + 1 < len(lines) else ""
        stands_alone = not below and (index == 0 or not lines[index - 1].strip())
        if _RULE.fullmatch(below):
            headings.append((1 if below[0] == "=" else 2, _tidy_heading(title)))
            spans.append((index, index + 2))
        elif (
            stands_alone
            and title.isupper()
            and sum(map(str.isalpha, title)) >= 4
            and title[-1] not in ".,;!?"
        ):
            headings.append((2, _tidy_heading(title.rstrip(":"))))
            spans.append((index, index + 1))
    starts = [start for start, _ in spans] + [len(lines)]
    bodies = ["\n".join(lines[end : starts[index + 1]]) for index, (_, end) in enumerate(spans)]
    return ParsedFile(stem, _sections("\n".join(lines[: starts[0]]), headings, bodies, stem), note=note)


# --- CSV -----------------------------------------------------------------------------------------------------


def _delimiter(text: str) -> str:
    """Pick the separator that splits the first rows most evenly. `csv.Sniffer` guesses wrong too often."""
    sample = "\n".join(text[:50_000].split("\n")[:50])

    def score(delimiter: str) -> tuple[float, int]:
        widths = Counter(len(row) for row in csv.reader(io.StringIO(sample), delimiter=delimiter) if row)
        width, rows = widths.most_common(1)[0] if widths else (1, 0)
        return (rows / widths.total(), width) if width > 1 else (0.0, 0)

    return max(",;\t|", key=score)


def _is_number(cell: str) -> bool:
    return bool(re.fullmatch(r"[^\w\s]{0,3}\d[\d.,\s]*[^\w\s]{0,2}", cell.strip()))


def _parse_csv(data: bytes, stem: str) -> ParsedFile:
    text, note = _read_text(data)
    declared = re.match(r"sep=(.)\n", text)  # written by Excel in some countries
    delimiter = declared[1] if declared else _delimiter(text)
    text = text[declared.end() :] if declared else text
    rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))
    if any(cell.count("\n") > 50 for row in rows for cell in row):  # a stray quote swallowed the rest
        rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quoting=csv.QUOTE_NONE))
    # Row numbers match what a spreadsheet shows, where the header is row 1.
    numbered = [(number, row) for number, row in enumerate(rows, 1) if any(cell.strip() for cell in row)]
    if not numbered:
        return ParsedFile(stem, [])
    width = max(index for _, row in numbered for index, cell in enumerate(row, 1) if cell.strip())
    header = numbered[0][1]
    if all(_is_number(cell) for cell in header if cell.strip()):
        header = [f"Column {number}" for number in range(1, width + 1)]
    else:
        numbered = numbered[1:] or numbered
    if len(numbered) > MAX_CSV_ROWS:
        note = f"Only the first {MAX_CSV_ROWS:,} of {len(numbered):,} rows are indexed."
        numbered = numbered[:MAX_CSV_ROWS]
    sections: list[Section] = []
    batch: list[tuple[int, list[str]]] = []
    size = base = len(markdown_table([header], width))
    for number, row in [*numbered, (0, [])]:
        length = len(_table_line(row, width)) + 1
        if batch and (not row or size + length > MAX_CHUNK_CHARS):
            span = f"Rows {batch[0][0]}–{batch[-1][0]}" if len(batch) > 1 else f"Row {batch[0][0]}"
            sections.append(Section(span, markdown_table([header, *(cells for _, cells in batch)], width)))
            batch, size = [], base
        batch.append((number, row))
        size += length
    return ParsedFile(stem, sections, note=note)


def markdown_table(rows: Sequence[Sequence[str]], width: int | None = None) -> str:
    """Format rows as a Markdown table, using the first one as the header."""
    width = width or max(map(len, rows))
    lines = [_table_line(row, width) for row in rows]
    return "\n".join([lines[0], "|" + " --- |" * width, *lines[1:]])


def _table_line(cells: Sequence[str], width: int) -> str:
    shown = [" ".join(cell.split()).replace("|", "\\|") for cell in cells[:width]]
    return "| " + " | ".join(shown + [""] * (width - len(shown))) + " |"


# --- PDF -----------------------------------------------------------------------------------------------------

_BOLD = re.compile(r"bold|black|heavy|(?:cm|sf|lm)bx", re.IGNORECASE)
_LIST_ITEM = re.compile(r"(?:[-–•‣◦▪●○*]|\(?(?:\d{1,3}|[a-zA-Z]|[ivxIVX]{1,5})[.)])(?:\s|$)")
_CELL = re.compile(r"\S+(?: \S+)*")


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    y: float


@dataclass
class _Table:
    rows: list[list[str]]
    first_line: int
    last_line: int


def _parse_pdf(data: bytes, stem: str) -> ParsedFile:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnreadableFile("This PDF is locked with a password.")
        total = len(reader.pages)
    except UnreadableFile:
        raise
    except Exception:
        raise UnreadableFile("This PDF is damaged and can't be read.") from None
    deadline = time.monotonic() + MAX_PDF_SECONDS
    pages: list[list[_Line]] = []
    layouts: list[str] = []
    unreadable = cut_short = 0
    for number in range(total):
        if time.monotonic() > deadline:
            break
        lines: list[_Line] = []
        layout = ""
        try:
            page = reader.pages[number]
            _read_lines(page, lines)
            if len(lines) <= MAX_TABLE_LINES:
                layout = page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False)
        except _TooSlow:
            cut_short += 1
        except Exception:  # one broken page must not hide the others
            unreadable += not lines
        pages.append(lines)
        layouts.append(layout)

    notes = []
    empty = sum(not lines for lines in pages)
    fields = _form_fields(reader)
    if empty == len(pages) and not fields:
        if unreadable or cut_short:
            raise UnreadableFile("This PDF is damaged or too complex to read.")
        raise UnreadableFile("This PDF has no text. It may be a scan.", "no_text")
    if empty:
        notes.append(f"{empty} of {total} pages have no text. They may be scans or images.")
    if cut_short:
        notes.append(f"{cut_short} of {total} pages are too complex to read completely.")
    if len(pages) < total:
        notes.append(f"Reading took too long, so only the first {len(pages)} of {total} pages are indexed.")

    title = _pdf_title(reader) or stem
    sections = _pdf_sections(pages, layouts, title)
    if fields:
        sections.append(Section("Form fields", fields))
    return ParsedFile(title, sections, note=" ".join(notes) or None)


def _pdf_title(reader: PdfReader) -> str:
    """The title from the file's properties, unless it is a leftover such as `Microsoft Word - draft3.doc`."""
    try:
        title = _tidy_heading(str((reader.metadata and reader.metadata.title) or ""))
    except Exception:
        return ""
    leftover = re.search(
        r"^(microsoft |untitled|document\d*$|slide |powerpoint|\(|<)|\.\w{2,5}$", title, re.I
    )
    return "" if leftover or len(title) < 4 or not re.search(r"[^\W\d_]{3}", title) else title


def _form_fields(reader: PdfReader) -> str:
    """Filled-in form values, which are not part of the page text."""
    try:
        values = reader.get_form_text_fields() or {}
    except Exception:
        return ""
    return clean_text(
        "\n".join(f"{name}: {value}" for name, value in values.items() if str(value or "").strip())
    )


class _TooSlow(Exception):
    pass


def _read_lines(page: PageObject, lines: list[_Line]) -> None:
    """Add the page's plain text in reading order, with each line's font size, weight and height."""
    parts: list[tuple[str, float, bool, float]] = []
    deadline = time.monotonic() + MAX_PAGE_SECONDS

    def check_time(*_: Any) -> None:
        if time.monotonic() > deadline:
            raise _TooSlow

    def end_line() -> None:
        visible = [part for part in parts if part[0].strip()]
        if visible:
            sizes: Counter[float] = Counter()
            for text, size, _, _ in visible:
                sizes[size] += len(text)
            text = "".join(part[0] for part in parts).strip()
            bold = all(part[2] for part in visible)
            lines.append(_Line(text, sizes.most_common(1)[0][0], bold, visible[0][3]))
        parts.clear()

    def visit(text: str, cm: list[float], tm: list[float], font: Any, size: float) -> None:
        scale = math.hypot(tm[2], tm[3]) * math.hypot(cm[2], cm[3])
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        bold = bool(_BOLD.search(str((font or {}).get("/BaseFont", ""))))
        for index, piece in enumerate(text.split("\n")):
            if index:
                end_line()
            if piece:
                parts.append((piece, round(abs(size or 0) * scale * 2) / 2, bold, y))

    page.extract_text(visitor_text=visit, visitor_operand_before=check_time)
    end_line()


def _pdf_sections(pages: Sequence[list[_Line]], layouts: Sequence[str], title: str) -> list[Section]:
    levels = _heading_levels(pages)
    join = _Joiner(pages)
    headings: list[tuple[int, str]] = []
    heading_pages: list[int] = []
    pieces: list[tuple[int, int, str]] = []  # heading number (0 before the first), page, text
    for number, (lines, layout) in enumerate(zip(pages, layouts, strict=True), 1):
        large = {
            " ".join(line.text.split()) for line in lines if levels.get(line.text, 99) < 99 and not line.bold
        }
        large |= {
            " ".join(line.text.split()) for line in lines if line.text in levels and line.size > join.body
        }
        tables = {table.first_line: table for table in _find_tables(lines, layout, large)}
        paragraph: list[_Line] = []

        def flush(page: int = number, paragraph: list[_Line] = paragraph) -> None:
            if paragraph:
                pieces.append((len(headings), page, join(paragraph)))
                paragraph.clear()

        index = 0
        previous: _Line | None = None
        while index < len(lines):
            line = lines[index]
            if index in tables:
                flush()
                pieces.append((len(headings), number, markdown_table(tables[index].rows)))
                index = tables[index].last_line + 1
                previous = None
                continue
            if line.text in levels:
                flush()
                level, text = levels[line.text], line.text
                after = lines[index + 1] if index + 1 < len(lines) else None
                while (  # a long heading may wrap onto the next line
                    after
                    and index + 1 not in tables
                    and levels.get(after.text) == level
                    and after.size == line.size
                    and 0 < line.y - after.y < 1.35 * line.size
                ):
                    text = f"{text} {after.text}"
                    index += 1
                    line = after
                    after = lines[index + 1] if index + 1 < len(lines) else None
                headings.append((level, _tidy_heading(text)))
                heading_pages.append(number)
                previous = None
            else:
                if previous and join.is_new_paragraph(previous, line):
                    flush()
                paragraph.append(line)
                previous = line
            index += 1
        flush()

    top, paths = _outline(headings)
    used = {number for number, _, _ in pieces}
    for number, (level, text) in enumerate(headings, 1):
        is_parent = number < len(headings) and headings[number][0] > level
        shown_elsewhere = text == title if number == 1 and top else is_parent
        if number not in used and not shown_elsewhere:  # a heading with nothing directly under it
            pieces.append((number, heading_pages[number - 1], text))
    pieces.sort(key=lambda piece: piece[0])

    sections: list[Section] = []
    for number, page, text in pieces:
        name = paths[number - 1] if number else "Introduction" if headings else ""
        label = f"{name} (p. {page})" if name else f"Page {page}"
        if sections and sections[-1].heading == label:
            sections[-1] = Section(label, f"{sections[-1].text}\n\n{text}")
        else:
            sections.append(Section(label, text))
    return sections


def _heading_levels(pages: Sequence[list[_Line]]) -> dict[str, int]:
    """Map each heading's text to its level, judged by font size and weight against the body text."""
    lines = [line for page in pages for line in page]
    sizes: Counter[float] = Counter()
    bold_chars = 0
    for line in lines:
        sizes[line.size] += len(line.text)
        bold_chars += len(line.text) if line.bold else 0
    if not lines:
        return {}
    body = sizes.most_common(1)[0][0]
    bold_stands_out = bold_chars < 0.3 * sizes.total()

    def is_heading(line: _Line) -> bool:
        if len(line.text) > 120 or len(re.findall(r"[^\W\d_]", line.text)) < 2 or _is_list_only(line.text):
            return False
        if line.size >= max(1.15 * body, body + 1):
            return True
        return line.bold and bold_stands_out and line.size >= body and line.text[-1] not in ".,;:"

    found = [(number, line) for number, page in enumerate(pages) for line in page if is_heading(line)]
    pages_with: dict[str, set[int]] = {}
    for number, line in found:
        pages_with.setdefault(re.sub(r"\d+", "#", line.text), set()).add(number)
    limit = max(2, 0.3 * len(pages))  # more often than this, it is a running page header
    found = [item for item in found if len(pages_with[re.sub(r"\d+", "#", item[1].text)]) <= limit]
    if len(found) > max(8, 0.35 * len(lines)):
        return {}  # scanned text gets random font sizes, which would turn every other line into a heading
    ranks = {
        size: rank for rank, size in enumerate(sorted({line.size for _, line in found}, reverse=True), 1)
    }
    return {line.text: ranks[line.size] + (line.size <= body) for _, line in found}


def _is_list_only(text: str) -> bool:
    return bool(_LIST_ITEM.fullmatch(text + " "))


class _Joiner:
    """Turns the lines of a paragraph back into running text."""

    def __init__(self, pages: Sequence[list[_Line]]) -> None:
        lines = [line for page in pages for line in page]
        sizes: Counter[float] = Counter()
        for line in lines:
            sizes[line.size] += len(line.text)
        self.body = sizes.most_common(1)[0][0] if sizes else 0.0
        lengths = sorted(len(line.text) for line in lines)
        self.full = 0.6 * lengths[int(0.9 * (len(lengths) - 1))] if lengths else 0
        self.words = {word.lower() for line in lines for word in re.findall(r"[^\W\d_]+", line.text)}
        ends = sum(bool(re.search(r"[^\W\d_][-\u00ad]$", line.text)) for line in lines)
        self.hyphenates = ends > 0.02 * len(lines)

    def is_new_paragraph(self, above: _Line, line: _Line) -> bool:
        gap = above.y - line.y
        return gap < -1 or gap > 1.65 * max(line.size, above.size) or _LIST_ITEM.match(line.text) is not None

    def __call__(self, lines: Sequence[_Line]) -> str:
        text = lines[0].text
        for above, line in itertools.pairwise(lines):
            split = re.search(r"([^\W\d_]+)([-\u00ad])$", text)
            rest = re.match(r"[^\W\d_]+", line.text)
            if split and rest and rest[0][0].islower():
                whole = (split[1] + rest[0]).lower()
                if split[2] == "\u00ad" or whole in self.words or self.hyphenates:
                    text = text[:-1]  # the hyphen only marks a line break
                text += line.text
            else:
                text += (" " if len(above.text) >= self.full else "\n") + line.text
        return clean_text(text)


def _find_tables(lines: Sequence[_Line], layout: str, headings: set[str]) -> list[_Table]:
    """Find tables in the page's layout, then locate the same words in the plain text.

    The plain text decides. Cells must appear there row by row and use up whole lines, so replacing those
    lines with a table can't lose or repeat a word. Two columns of prose fail this test, because plain text
    reads one column after the other.
    """
    stream = ""
    starts: dict[int, int] = {}
    ends: dict[int, int] = {}
    for index, line in enumerate(lines):
        starts[len(stream)] = index
        stream += _squash(line.text)
        ends[len(stream)] = index
    tables: list[_Table] = []
    after = 0
    for rows in _table_candidates(layout, headings):
        found = _locate(rows, stream, starts, ends, after)
        if found:
            tables.append(found)
            after = max(position for position, index in ends.items() if index == found.last_line)
    return tables


def _squash(text: str) -> str:
    return "".join(clean_text(text).split())


def _merge_spans(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Join column extents that touch. Columns must be at least two characters apart."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start - merged[-1][1] < 2:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _table_candidates(layout: str, headings: set[str]) -> Iterator[list[list[str]]]:
    """Runs of layout lines whose text falls into the same two or more columns."""
    run: list[list[tuple[int, int, str]]] = []
    columns: list[tuple[int, int]] = []
    for line in [*layout.split("\n"), ""]:
        cells = [(match.start(), match.end(), match.group()) for match in _CELL.finditer(line)]
        spans = [(start, end) for start, end, _ in cells]
        merged = _merge_spans([*columns, *spans])
        # A line that would squeeze columns together belongs to other text, not to this table. Once a table is
        # established, a cell may contain wide gaps of its own.
        fits = len(merged) >= max(2, len(columns), len(cells) if len(run) < 3 else 0)
        if cells and fits and (run or len(cells) > 1) and " ".join(line.split()) not in headings:
            run.append(cells)
            columns = merged
            continue
        if len(run) > 1:
            rows = [_to_row(cells, columns) for cells in run]
            if _looks_like_table(rows):
                yield rows
        starts_new = len(cells) > 1 and " ".join(line.split()) not in headings
        run, columns = ([cells], _merge_spans(spans)) if starts_new else ([], [])


def _to_row(cells: Sequence[tuple[int, int, str]], columns: Sequence[tuple[int, int]]) -> list[str]:
    row = [""] * len(columns)
    for start, _, text in cells:
        column = next(index for index, (_, end) in enumerate(columns) if start < end)
        row[column] = f"{row[column]} {text}".strip()
    return row


def _looks_like_table(rows: Sequence[Sequence[str]]) -> bool:
    lengths = sorted(len(cell) for row in rows for cell in row if cell)
    first_column = [row[0] for row in rows if row[0]]
    return (
        sum(sum(map(bool, row)) > 1 for row in rows) >= 2
        and lengths[len(lengths) // 2] <= 40
        and not all(_is_list_only(cell) for cell in first_column)
    )


def _locate(
    rows: Sequence[list[str]], stream: str, starts: dict[int, int], ends: dict[int, int], after: int
) -> _Table | None:
    squashed = [[_squash(cell) for cell in row] for row in rows]
    first_cells = tuple(filter(None, squashed[0]))
    possible = (start for start in sorted(starts) if start >= after and stream.startswith(first_cells, start))
    for start in itertools.islice(possible, MAX_TABLE_POSITIONS):
        matched = _follow(rows, squashed, stream, start)
        while matched and (matched[-1][1] not in ends or _is_trailing_label(matched[-1])):
            matched.pop()
        table = _join_wrapped([row for row, _, _ in matched])
        if _is_regular(table):
            return _Table(table, starts[start], ends[matched[-1][1]])
    return None


def _is_regular(rows: Sequence[Sequence[str]]) -> bool:
    """Accept only a full header row, apart from the corner, with values below every column.

    Gaps there mean the columns drifted, as they do in formulas and tables of contents. A table with values
    under the wrong heading is worse than plain text.
    """
    return len(rows) > 2 and all(rows[0][1:]) and all(any(column) for column in zip(*rows[1:], strict=True))


def _follow(
    rows: Sequence[list[str]], squashed: Sequence[list[str]], stream: str, position: int
) -> list[tuple[list[str], int, bool]]:
    """Match rows one after another. Returns each row, where it ends, and whether it spans several lines."""
    matched = []
    index = 0
    while index < len(rows):
        row, solid = rows[index], squashed[index]
        for last in range(index, min(index + 8, len(rows))):
            if last > index:
                row = [f"{a} {b}".strip() for a, b in zip(row, rows[last], strict=True)]
                solid = [a + b for a, b in zip(solid, squashed[last], strict=True)]
            length = sum(map(len, solid))
            window = stream[position : position + length]
            for cell in sorted(filter(None, solid), key=len, reverse=True):
                window = window.replace(cell, "", 1) if cell in window else window + "\0"
            if not window:
                break
        else:
            break
        position += length
        matched.append((row, position, last > index))
        index = last + 1
    return matched


def _is_trailing_label(match: tuple[list[str], int, bool]) -> bool:
    """True for a lone first cell at the end, which is usually the next heading or paragraph."""
    row, _, wrapped = match
    return not wrapped and bool(row[0]) and not any(row[1:])


def _join_wrapped(rows: Sequence[list[str]]) -> list[list[str]]:
    """Fold a line that only continues the cells above it into the row above."""
    joined: list[list[str]] = []
    for row in rows:
        filled = [index for index, cell in enumerate(row) if cell]
        continues = (
            joined
            and 0 not in filled
            and all(joined[-1][index] and not _is_number(row[index]) for index in filled)
        )
        if continues:
            joined[-1] = [f"{a} {b}".strip() for a, b in zip(joined[-1], row, strict=True)]
        else:
            joined.append(row)
    return joined


# --- chunks --------------------------------------------------------------------------------------------------


def chunk_sections(sections: Iterable[Section]) -> tuple[list[tuple[str, str]], bool]:
    """Split sections into (heading, content) pairs for storage, and say whether some had to be left out."""
    chunks = [(section.heading, part) for section in sections for part in split_text(section.text)]
    return chunks[:MAX_CHUNKS], len(chunks) > MAX_CHUNKS


def split_text(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split at blank lines first, then at lines, sentences and words. Tables repeat their header row."""
    pieces: list[str] = []
    for block in _blocks(text):
        pieces += [block] if len(block) <= limit else _split_block(block, limit)
    return _pack(pieces, "\n\n", limit)


def _blocks(text: str) -> Iterator[str]:
    """Paragraphs, tables and fenced code blocks, which may contain blank lines."""
    block: list[str] = []
    fence = ""
    for line in text.split("\n"):
        mark = re.match(r" {0,3}(`{3,}|~{3,})", line)
        if fence:
            if mark and mark[1].startswith(fence) and not line.strip().strip(fence[0]):
                fence = ""
        elif mark:
            fence = mark[1]
        elif not line.strip():
            if block:
                yield "\n".join(block)
            block = []
            continue
        block.append(line.rstrip())
    if block:
        yield "\n".join(block)


def _split_block(block: str, limit: int) -> list[str]:
    lines = block.split("\n")
    if len(lines) > 2 and re.fullmatch(r"\s*\|?[\s:|-]*-[\s:|-]*", lines[1]) and "|" in lines[1]:
        head = "\n".join(lines[:2])
        if len(head) < limit // 2:
            room = limit - len(head) - 1
            rows = [
                part
                for line in lines[2:]
                for part in ([line] if len(line) <= 4 * limit else _split_line(line, limit))
            ]
            return [f"{head}\n{part}" for part in _pack(rows, "\n", room)]
    fence = re.match(r" {0,3}(`{3,}|~{3,}).*", lines[0])
    if fence and len(lines[0]) < limit // 4:
        close = fence[1]
        inner = lines[1:-1] if lines[-1].strip() == close else lines[1:]
        room = limit - len(lines[0]) - len(close) - 2
        parts = _pack([part for line in inner for part in _split_line(line, room)], "\n", room)
        return [f"{lines[0]}\n{part}\n{close}" for part in parts]
    return _pack([part for line in lines for part in _split_line(line, limit)], "\n", limit)


def _split_line(line: str, limit: int) -> list[str]:
    if len(line) <= limit:
        return [line]
    sentences = re.split(r"(?<=[.!?…])\s+|(?<=[。！？])", line)
    if len(sentences) == 1:
        sentences = line.split(" ")
        if len(sentences) == 1:
            return [line[start : start + limit] for start in range(0, len(line), limit)]
    parts = [part for sentence in sentences if sentence for part in _split_line(sentence, limit)]
    return _pack(parts, " ", limit)


def _pack(pieces: Iterable[str], joiner: str, limit: int) -> list[str]:
    """Join neighbouring pieces while they fit within the limit."""
    packed: list[str] = []
    current: list[str] = []
    size = 0
    for piece in pieces:
        if current and size + len(joiner) + len(piece) > limit:
            packed.append(joiner.join(current))
            current, size = [], 0
        size += len(piece) + (len(joiner) if current else 0)
        current.append(piece)
    if current:
        packed.append(joiner.join(current))
    return packed
