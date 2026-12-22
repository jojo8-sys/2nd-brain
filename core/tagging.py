"""Tags for documents: the author's own tags first, then keywords found locally without any network use."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence

from core.parsers import Section

MAX_KEYWORDS = 5
MAX_TAGS = 20
SAMPLE_CHARS = 40_000
_HEX_COLOUR = re.compile(r"(?=.*\d)(?:[0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})")
_WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|['’-](?=[^\W\d_]))+")

# Words that carry grammar rather than meaning, for the languages most likely in a family's notes.
_FUNCTION_WORDS = {
    "en": """
        a about above after again against all also am among an and any are aren't as at be because been before being
        below between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during
        each either else ever every few for from further get gets getting got had hadn't has hasn't have haven't having
        he her here hers herself him himself his how however i i'd i'll i'm i've if in into is isn't it it's its itself
        just let let's may me might mine more most much must my myself neither no nor not now of off on only onto or
        other our ours ourselves out over own per please quite rather really same shall she should shouldn't so some
        still such than that that's the their theirs them themselves then there there's these they they're this those
        though through to too toward under until up upon us very via was wasn't we we'll we're we've were weren't what
        what's when where whether which while who whom whose why will with within without won't would wouldn't yes yet
        you you'd you'll you're you've your yours yourself
    """,
    "de": """
        aber alle als am an auch auf aus bei beim bin bis bist da damit das dass dein dem den der des die dies diese
        dieser doch du durch ein eine einem einen einer eines er es für gegen haben hat hatte heißt ich ihr ihre im in
        ist ja jede jeder kann kein keine können man mehr mein mit muss nach nicht noch nur oder ohne sehr sei sein
        seine seien sich sie sind so über um und uns unter vom von vor war was wenn werden wie wir wird wurde zu zum
        zur zwischen
    """,
    "fr": """
        au aux avec ce ces cette comme dans de des du elle elles en est et être fait il ils je la le les leur lui mais
        même mes mon ne nos notre nous on ont ou où par pas plus pour qu que qui sa sans se ses son sont sur te tu un
        une vos votre vous
    """,
    "es": """
        al algo como con cuando de del desde donde el ella ellos en entre era es esa ese eso esta está este esto estos
        fue ha hay la las lo los más me mi muy nada ni no nos nosotros o para pero por porque puede que quien se sea
        ser si sin sobre son su sus también tiene todo todos un una uno unos y ya yo
    """,
}
FUNCTION_WORDS = {language: frozenset(words.split()) for language, words in _FUNCTION_WORDS.items()}

# These say little about a document, though they can matter in a search.
_WEAK_WORDS = frozenset(
    """
    almost although always another anyone anything around ask asked away back became become best better call called
    came case come day days different done end enough even everyone everything example far find first five form found
    four full gave general give given go goes going gone good great hard held high hold important include included
    including instead item items keep kept kind know known large last later least left less like likely little long
    look looking low made main make makes making many maybe mean means mostly name near need needed needs never new
    next nobody non none note notes nothing number often old once one ones open others page part perhaps place point
    possible put right run said say says second section see seem seems seen set several short show shown side similar
    since small someone something sometimes soon sure take taken takes tell ten thing things think three time times
    today together took try turn two type unless use used useful user uses using usual usually various want wanted
    wants way ways week weeks well went whatever whole word words work working works year years
    january february march april june july august september october november december jan feb mar apr jun jul aug
    sep sept oct nov dec monday tuesday wednesday thursday friday saturday sunday mon tue wed thu fri sat sun
    http https www com org html pdf tbd todo etc eg ie vs nan null true false column row rows
    """.split()  # noqa: SIM905
)


def normalise_tag(tag: str) -> str:
    """`#Studio Move ` becomes `studio-move`. Returns an empty string if nothing usable is left."""
    slug = re.sub(r"[^\w/]+", "-", tag.strip().lower()).strip("-/_")
    return slug[:40].rstrip("-/_")


def merge_tags(*groups: Iterable[str]) -> list[str]:
    """Combine tag lists without repeats, keeping the order. Colours such as #f4f1ea are not tags."""
    tags = dict.fromkeys(
        tag for group in groups for tag in map(normalise_tag, group) if tag and not _HEX_COLOUR.fullmatch(tag)
    )
    return list(tags)[:MAX_TAGS]


def _stem(word: str) -> str:
    """Treat `budget`, `budgets` and `budget's` as one word. Good enough for counting."""
    word = re.sub(r"['’]s$", "", word)
    for ending, replacement in (("ies", "y"), ("sses", "ss"), ("s", "")):
        if len(word) > 4 and word.endswith(ending) and not word.endswith(("ss", "us", "is")):
            return word[: -len(ending)] + replacement
    return word


def keywords(title: str, sections: Sequence[Section], limit: int = MAX_KEYWORDS) -> list[str]:
    """The words a document is most about: frequent ones, with extra weight for the title and headings."""
    names = [re.sub(r"[_\W\d]+", " ", title)]
    for heading in dict.fromkeys(section.heading for section in sections):
        name = re.sub(r"\(p\. \d+\)$|^(Page|Part|Rows?|Introduction|Properties|Form fields)\b.*", "", heading)
        names.append(name.rsplit(" > ", 1)[-1])
    text = "\n".join(section.text for section in sections)[:SAMPLE_CHARS]
    text = re.sub(r"```.*?```|https?://\S+|<[^>]{1,200}>", " ", text, flags=re.DOTALL)

    *headings, body = [Counter(_WORD.findall(part.lower())) for part in (*names, text)]
    everything = sum(headings, body)
    language = max(FUNCTION_WORDS.values(), key=lambda common: sum(everything[word] for word in common))
    ignored = _WEAK_WORDS | language

    scores: Counter[str] = Counter()
    spellings: dict[str, Counter[str]] = {}
    in_heading: set[str] = set()
    for position, counts in enumerate((*headings, body)):
        weight = 4 if position == 0 else 2 if position < len(headings) else 1
        for word, count in counts.items():
            stem = _stem(word)
            if not 3 <= len(word) <= 30 or word in ignored or stem in ignored:
                continue
            scores[stem] += weight * count
            spellings.setdefault(stem, Counter())[word] += count
            if counts is not body:
                in_heading.add(stem)

    # One mention in passing says little, so a word needs a heading or some repetition.
    ranked = [stem for stem, _ in scores.most_common() if stem in in_heading or scores[stem] >= 3]
    return [normalise_tag(spellings[stem].most_common(1)[0][0]) for stem in ranked[:limit]]


def local_tags(title: str, sections: Sequence[Section], own_tags: Iterable[str]) -> list[str]:
    return merge_tags(own_tags, keywords(title, sections))
