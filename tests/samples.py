"""Complete workflow results about the fixture vault. File names stand in for document ids until `resolve`."""

from __future__ import annotations

from typing import Any


def cite(file: str, section: str, quote: str) -> dict:
    return {"doc_id": file, "section": section, "quote": quote}


RENT_BUDGET = cite("budget-2027.md", "Assumptions", "Rent at Harbour Street is £1,850 per month.")
RENT_LEASE = cite("lease-summary.pdf", "Rent and deposit (p. 1)", "The rent is £2,100 per month")
QUIET = cite("lease-summary.pdf", "Use of the premises (p. 1)", "must be switched off by 21:00 every day")
EVENING = cite("meeting-notes-2026-11-12.txt", "Evening classes", "classes will run from 19:00 to 21:30")
LIMIT = cite(
    "constraints.md", "Hard limits", "Spend no more than £4,500 on the kiln, including installation."
)
SUPPLY = cite("lease-summary.pdf", "Electricity supply (p. 1)", "single-phase supply rated at 12 kW")
RELIABLE = cite("constraints.md", "What matters most", "A failed firing in March would cost us students.")
DELIVERY = cite("constraints.md", "What I tend to get wrong", "I underestimate delivery times")
INSTALL = cite("kiln-options.md", "Tarn & Holt TH200", "charges £450 for installation")

AUDIT = {
    "title": "Studio move: conflicts",
    "summary": "The lease and the budget disagree on rent. Evening classes would break the lease.",
    "conflicts": [
        {
            "title": "Monthly rent",
            "kind": "number",
            "severity": "high",
            "claims": [
                {"position": "The budget uses £1,850.", "citation": RENT_BUDGET},
                {"position": "The lease says £2,100.", "citation": RENT_LEASE},
            ],
            "why_it_matters": "The budget is £250 a month too low.",
            "more_likely": "The lease, because it is the later and binding document.",
            "next_step": "Update the budget.",
        },
        {
            "title": "Evening classes and quiet hours",
            "kind": "rule",
            "severity": "high",
            "claims": [
                {"position": "Classes run until 21:30.", "citation": EVENING},
                {"position": "Machines must be off by 21:00.", "citation": QUIET},
            ],
            "why_it_matters": "The wheels would run half an hour too long.",
            "more_likely": "Both are meant as written, so the plan has to change.",
            "next_step": "Start evening classes at 18:30.",
        },
    ],
    "agreements": [{"statement": "The supply is limited to 12 kW.", "citations": [SUPPLY]}],
    "open_questions": ["Is the deposit protected in the tenant's name?"],
}


def _score(criterion: str, score: int, *citations: dict) -> dict:
    return {
        "criterion": criterion,
        "score": score,
        "reason": "Based on the notes.",
        "citations": list(citations),
    }


MATRIX = {
    "title": "Which kiln to buy",
    "question": "Which kiln should the studio buy?",
    "hard_limits": [
        {"name": "At most £4,500 for the kiln", "citations": [LIMIT]},
        {"name": "Single-phase supply of 12 kW", "citations": [SUPPLY]},
    ],
    "criteria": [
        {
            "name": "Reliability",
            "weight": 5,
            "why": "A failed firing costs students.",
            "citations": [RELIABLE],
        },
        {"name": "Cost", "weight": 4, "why": "The reserve must stay untouched.", "citations": [LIMIT]},
        {"name": "Capacity", "weight": 2, "why": "It limits growth, but not yet.", "citations": []},
    ],
    "options": [
        {
            "name": "Norfield 120",
            "summary": "New, with a warranty, and within every limit.",
            "limits": [
                {"limit": "At most £4,500 for the kiln", "verdict": "met", "reason": "It costs £3,950."},
                {"limit": "Single-phase supply of 12 kW", "verdict": "met", "reason": "It needs 9 kW."},
            ],
            "scores": [_score("Reliability", 4), _score("Cost", 4), _score("Capacity", 3)],
            "failure_modes": [
                {
                    "title": "Two firings a week",
                    "how_it_happens": "With eight classes, one missed firing delays every group.",
                    "likelihood": "medium",
                    "impact": "medium",
                    "early_warning": "Pieces wait more than a week.",
                    "prevention": "Plan a spare firing slot.",
                    "citations": [],
                },
                {
                    "title": "Late delivery",
                    "how_it_happens": "Three weeks become six, and the first term starts without a kiln.",
                    "likelihood": "medium",
                    "impact": "high",
                    "early_warning": "No delivery date in writing by 1 February.",
                    "prevention": "Order in January.",
                    "citations": [DELIVERY],
                },
            ],
        },
        {
            "name": "Tarn & Holt TH200",
            "summary": "The largest, but over budget and on the wrong supply.",
            "limits": [
                {
                    "limit": "At most £4,500 for the kiln",
                    "verdict": "broken",
                    "reason": "£5,850 with installation.",
                },
                {
                    "limit": "Single-phase supply of 12 kW",
                    "verdict": "broken",
                    "reason": "It needs three-phase.",
                },
            ],
            "scores": [_score("Reliability", 5), _score("Cost", 2, INSTALL), _score("Capacity", 5)],
            "failure_modes": [],
        },
    ],
    "recommended_option": "Norfield 120",
    "recommendation": "It is the only new kiln within the limits. The price is a second firing each week.",
    "would_change_it": ["The landlord pays for three-phase power."],
    "missing_information": ["A written delivery date."],
}

RECALL = {
    "title": "Spacing and firing",
    "summary": "How spacing works, and what cones measure.",
    "questions": [
        {
            "kind": "conceptual",
            "level": "basic",
            "question": "Why does re-reading a chapter feel useful but help so little?",
            "answer": "It builds familiarity, not recall.",
            "explanation": "Recognising a text needs no retrieval. Memory gets stronger when you retrieve.",
            "trap": "“I know this page, so I know the topic.” Knowing the page is recognition.",
            "citations": [
                cite(
                    "spaced-repetition.md",
                    "Why spacing works",
                    "Re-reading feels productive but mostly builds familiarity",
                )
            ],
        },
        {
            "kind": "applied",
            "level": "intermediate",
            "question": "A cone 6 glaze runs although the kiln never passed 1222 °C. What could explain it?",
            "answer": "The heat lasted longer, so the heat work was higher.",
            "explanation": "Cones respond to temperature and time together.",
            "trap": "“The thermometer is wrong.” That treats a cone as a thermometer.",
            "citations": [
                cite(
                    "ceramics-firing.pdf",
                    "Cones and temperature (p. 2)",
                    "the combined effect of temperature and time",
                )
            ],
        },
    ],
    "weak_spots": [
        {"topic": "What is really measured", "questions": [1, 2], "advice": "Study both notes again."}
    ],
}


def resolve(sample: Any, ids: dict[str, int]) -> Any:
    """Replace the file names in citations with real document ids."""
    if isinstance(sample, dict):
        return {
            key: ids[value] if key == "doc_id" and isinstance(value, str) else resolve(value, ids)
            for key, value in sample.items()
        }
    if isinstance(sample, list):
        return [resolve(item, ids) for item in sample]
    return sample
