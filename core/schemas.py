"""What each workflow must return. The API enforces these shapes, and the checks below catch the rest.

Field descriptions are part of the prompt. Structured outputs can't express number ranges, dictionaries or
recursion, so small ranges are `Literal` and names are matched after parsing.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Rating = Literal[1, 2, 3, 4, 5]
Level = Literal["low", "medium", "high"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Citation(_Model):
    doc_id: int = Field(description="The id of the source document.")
    section: str = Field(description="The section's heading, exactly as given in the source.")
    quote: str = Field(description="3 to 40 words copied exactly from that section, without changes or gaps.")


# --- Contradiction & Synthesis Audit ---------------------------------------------------------------------------


class Claim(_Model):
    position: str = Field(description="What this source says, in one short sentence.")
    citation: Citation


class Conflict(_Model):
    title: str = Field(description="What the sources disagree about, in a few words.")
    kind: Literal["number", "date", "rule", "assumption"]
    severity: Level = Field(description="How much goes wrong if the wrong version is used.")
    claims: list[Claim] = Field(description="Every version found, at least two.")
    why_it_matters: str = Field(description="Why these can't all be true, and what depends on it.")
    more_likely: str = Field(
        description="Which version to trust and why, or that the sources can't settle it."
    )
    next_step: str = Field(description="The smallest step that would settle it.")


class Agreement(_Model):
    statement: str
    citations: list[Citation] = Field(description="At least one, from different documents where possible.")


class ContradictionAudit(_Model):
    title: str = Field(description="At most 10 words.")
    summary: str = Field(description="The result in 2 to 4 sentences, most serious conflict first.")
    conflicts: list[Conflict] = Field(description="Most serious first. Empty if there are none.")
    agreements: list[Agreement] = Field(description="What the sources establish together.")
    open_questions: list[str] = Field(description="Important points that no source answers.")

    @model_validator(mode="after")
    def _check(self) -> ContradictionAudit:
        for conflict in self.conflicts:
            if len(conflict.claims) < 2:
                raise ValueError(f"The conflict '{conflict.title}' needs at least two claims.")
        return self


# --- Decision Matrix & Stress-Tester ------------------------------------------------------------------------------


class HardLimit(_Model):
    name: str = Field(description="The limit in a few words, such as 'At most £4,500 in total'.")
    citations: list[Citation]


class Criterion(_Model):
    name: str = Field(description="One or two words.")
    weight: Rating = Field(description="5 matters most.")
    why: str = Field(description="Why it has this weight for this person.")
    citations: list[Citation] = Field(description="Empty only if the sources don't mention it.")


class Score(_Model):
    criterion: str = Field(description="The name of the criterion, exactly as given above.")
    score: Rating = Field(description="5 is best for the person deciding, also for costs and risks.")
    reason: str = Field(description="One sentence. Say so if this is an estimate.")
    citations: list[Citation]


class LimitCheck(_Model):
    limit: str = Field(description="The name of the hard limit, exactly as given above.")
    verdict: Literal["met", "broken", "unclear"]
    reason: str


class FailureMode(_Model):
    title: str
    how_it_happens: str = Field(description="The chain of events, specific to this option and this person.")
    likelihood: Level
    impact: Level
    early_warning: str = Field(description="The first sign that would show it is happening.")
    prevention: str
    citations: list[Citation] = Field(description="Empty if this is general knowledge.")


class Option(_Model):
    name: str
    summary: str
    limits: list[LimitCheck] = Field(description="One check for every hard limit.")
    scores: list[Score] = Field(description="One score for every criterion.")
    failure_modes: list[FailureMode] = Field(description="2 to 4 hidden ways it could go wrong, worst first.")


class DecisionMatrix(_Model):
    title: str = Field(description="At most 10 words.")
    question: str = Field(description="The decision, as one question.")
    hard_limits: list[HardLimit] = Field(description="Limits in the sources that an option must not break.")
    criteria: list[Criterion] = Field(description="4 to 7, most important first.")
    options: list[Option] = Field(description="At least two.")
    recommended_option: str = Field(
        description="The option's name, exactly as given above. Empty if every option breaks a hard limit."
    )
    recommendation: str = Field(description="Why, in 2 to 4 sentences, including the main trade-off.")
    would_change_it: list[str] = Field(description="Facts that would lead to a different choice.")
    missing_information: list[str] = Field(description="What to find out before deciding.")

    @model_validator(mode="after")
    def _check(self) -> DecisionMatrix:
        if len(self.options) < 2 or not self.criteria:
            raise ValueError("A decision needs at least two options and one criterion.")
        if self.recommended_option:
            _same_names("recommended_option", [self.recommended_option], self.options, subset=True)
        for option in self.options:
            where = f"option '{option.name}'"
            _same_names(f"scores of {where}", [score.criterion for score in option.scores], self.criteria)
            _same_names(f"limits of {where}", [check.limit for check in option.limits], self.hard_limits)
            recommended = name_key(option.name) == name_key(self.recommended_option)
            if recommended and any(check.verdict == "broken" for check in option.limits):
                raise ValueError(f"The recommended {where} breaks a hard limit, so it can't be recommended.")
        return self


def _same_names(
    where: str,
    used: Iterable[str],
    defined: Iterable[HardLimit | Criterion | Option],
    *,
    subset: bool = False,
) -> None:
    expected = [name_key(item.name) for item in defined]
    found = [name_key(name) for name in used]
    if (set(found) - set(expected)) if subset else (sorted(found) != sorted(expected)):
        names = ", ".join(f"'{item.name}'" for item in defined)
        raise ValueError(f"The {where} must use each of these names exactly once: {names or 'none'}.")


def name_key(name: str) -> str:
    return " ".join(name.split()).casefold()


# --- Active Recall & Diagnostic Builder -----------------------------------------------------------------------------


class Question(_Model):
    kind: Literal["conceptual", "applied"]
    level: Literal["basic", "intermediate", "advanced"]
    question: str = Field(description="Can be answered without seeing the sources or the other questions.")
    answer: str = Field(description="The complete answer in 1 to 3 sentences.")
    explanation: str = Field(description="How to get there, step by step.")
    trap: str = Field(description="The most tempting wrong answer, and the misconception behind it.")
    citations: list[Citation] = Field(description="At least one passage that supports the answer.")


class WeakSpot(_Model):
    topic: str
    questions: list[int] = Field(description="The numbers of the questions that test it, counting from 1.")
    advice: str = Field(description="What a wrong answer reveals and what to study again.")


class ActiveRecall(_Model):
    title: str = Field(description="At most 10 words.")
    summary: str = Field(
        description="What the questions cover, in 1 or 2 sentences, without giving answers away."
    )
    questions: list[Question] = Field(description="From basic to advanced.")
    weak_spots: list[WeakSpot] = Field(description="Groups of questions that test the same idea.")

    @model_validator(mode="after")
    def _check(self) -> ActiveRecall:
        if not self.questions:
            raise ValueError("There must be at least one question.")
        for spot in self.weak_spots:
            if not spot.questions or not all(1 <= number <= len(self.questions) for number in spot.questions):
                raise ValueError(f"The weak spot '{spot.topic}' must list existing question numbers.")
        return self


WorkflowResult = ContradictionAudit | DecisionMatrix | ActiveRecall


class DocumentTags(_Model):
    tags: list[str] = Field(description="3 to 6 lowercase tags, each one or two words, most useful first.")


def citations_in(value: object) -> Iterator[Citation]:
    """Every citation in a result, however deep it is."""
    if isinstance(value, Citation):
        yield value
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            yield from citations_in(getattr(value, name))
    elif isinstance(value, list):
        for item in value:
            yield from citations_in(item)
