"""Saves finished briefs in the database, and as Markdown files that open in any editor."""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from core import SecondBrainError
from core.config import AppPaths, log
from core.parsers import BRIEF_MARKER, clean_text
from core.storage import Brief, Storage
from core.workflows import QuoteCheck, check_quotes, list_sources, load_sources

MAX_BRIEF_CHARS = 400_000
FOLDERS = {
    "contradiction_audit": "Contradiction Audits",
    "decision_matrix": "Decision Matrices",
    "active_recall": "Active Recall",
}


@dataclass(frozen=True)
class SavedBrief:
    brief: Brief
    check: QuoteCheck


def save_brief(
    storage: Storage,
    paths: AppPaths,
    *,
    workflow_type: str,
    title: str,
    doc_ids: Sequence[int],
    markdown: str,
    origin: str,
    meta: dict[str, Any] | None = None,
) -> SavedBrief:
    """Check the quotes, add the title and sources, and save. The file is a copy; the database comes first."""
    title = " ".join(clean_text(title).split())[:200]
    body = _without_title_and_sources(clean_text(markdown))
    if workflow_type not in FOLDERS:
        raise SecondBrainError(f"The workflow type must be one of: {', '.join(FOLDERS)}.")
    if not title:
        raise SecondBrainError("Give the brief a title.")
    if not body:
        raise SecondBrainError("The brief is empty.")
    if len(body) > MAX_BRIEF_CHARS:
        raise SecondBrainError(f"The brief is longer than {MAX_BRIEF_CHARS:,} characters. Shorten it.")
    if not doc_ids:
        raise SecondBrainError("Name at least one source document.")

    sources = load_sources(storage, [*doc_ids, *_other_cited_documents(storage, body, doc_ids)])
    check = check_quotes(body, sources)
    documents = [source.document for source in sources]
    brief = storage.add_brief(
        workflow_type=workflow_type,
        title=title,
        source_doc_ids=[document.id for document in documents],
        markdown_output=f"# {title}\n\n{check.markdown.strip()}\n{list_sources(documents)}",
        origin=origin,
        meta={**(meta or {}), "quotes": check.quotes, "quotes_not_found": len(check.not_found)},
    )
    file = _write_file(paths.briefs_dir(storage.load_settings()) / FOLDERS[workflow_type], brief)
    if file:
        storage.set_brief_file(brief.id, str(file))
        brief = replace(brief, file_path=str(file))
    return SavedBrief(brief, check)


def delete_brief(storage: Storage, brief_id: int) -> bool:
    """Delete a brief and its file. Returns False if the file was kept because someone has edited it."""
    brief = storage.get_brief(brief_id)
    file = Path(brief.file_path) if brief.file_path else None
    storage.delete_brief(brief_id)
    storage.purge_deleted_text()
    if file is None or not file.is_file():
        return True
    try:
        if file.read_text(encoding="utf-8") != to_markdown_file(brief):
            return False
        file.unlink()
    except (OSError, UnicodeDecodeError):
        return False
    return True


def to_markdown_file(brief: Brief) -> str:
    """The brief with front matter. The marker in it keeps briefs from being indexed as sources."""
    properties = {
        BRIEF_MARKER: brief.id,
        "title": brief.title,
        "workflow": brief.workflow_type,
        "created": brief.created_at,
    }
    front_matter = yaml.safe_dump(properties, allow_unicode=True, sort_keys=False, width=1000)
    return f"---\n{front_matter}---\n\n{brief.markdown_output}"


def file_name(brief: Brief) -> str:
    """`2026-12-22 Which kiln.md`, with a title that Windows, macOS and Linux all accept."""
    date = datetime.fromisoformat(brief.created_at).astimezone().date()
    title = unicodedata.normalize("NFC", re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]+', " ", brief.title))
    title = " ".join(title.split())[:80]
    while len(title.encode()) > 180:  # file systems limit names to 255 bytes
        title = title[:-1]
    return f"{date} {title.strip(' .') or 'Brief'}.md"


def _write_file(folder: Path, brief: Brief) -> Path | None:
    name = Path(file_name(brief))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for number in itertools.count(1):
            file = folder / (name.name if number == 1 else f"{name.stem} ({number}).md")
            try:
                with file.open("x", encoding="utf-8", newline="\n") as target:
                    target.write(to_markdown_file(brief))
            except FileExistsError:
                continue
            return file
    except OSError:
        log.exception("The Markdown copy of a brief could not be written")
    return None


def _without_title_and_sources(markdown: str) -> str:
    """Drop what is added on saving, in case Claude wrote it as well."""
    body = re.sub(r"\A\s*#[ \t][^\n]*\n", "", markdown + "\n")
    return re.sub(r"\n##[ \t]+Sources[ \t]*\n(?:(?!\n#).)*\Z", "\n", body, flags=re.DOTALL).strip()


def _other_cited_documents(storage: Storage, markdown: str, doc_ids: Sequence[int]) -> list[int]:
    """Documents that are cited in the text but missing from the list of sources."""
    cited = dict.fromkeys(int(number) for number in re.findall(r"\[(\d{1,15})\s*§", markdown))
    others = []
    for doc_id in cited:
        if doc_id in doc_ids:
            continue
        try:
            load_sources(storage, [doc_id])
        except SecondBrainError:
            continue  # its quotes will be marked as not found
        others.append(doc_id)
    return others
