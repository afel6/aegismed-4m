"""AtlasKV-inspired knowledge context: the few graph triples that bear on a question, as prompt text.

Entities named in the question are linked to the graph, the triples within a few hops are collected and the
best ones kept (a HiKVP-inspired pruning), and the clinic's own readmission-risk triple is added. The triples
go into the prompt as text; no key-value cache is trained or injected.
"""

import heapq
import re
import unicodedata
from collections.abc import Iterable, Sequence

from src.core.constants import SHARED, TENANTS
from src.core.errors import CrossTenantAccessError
from src.core.schemas import RDLPrognosis, TenantContext, Triple

HEADING = "AtlasKV-inspired knowledge graph facts:"
RISK_PREDICATE = "has_readmission_risk"
OTHER_CLINIC = "This patient belongs to another clinic."
_WORD = re.compile(r"\w+")
_DOTLESS_I = str.maketrans("ı", "i")

Key = tuple[str, ...]


class KnowledgeContext:
    """Picks the triples for a question out of the SHARED ones and those of the caller's clinic."""

    def __init__(self, triples: Sequence[Triple]) -> None:
        self._graphs = {
            tenant: _Graph(t for t in triples if t.tenant_scope in (SHARED, tenant)) for tenant in TENANTS
        }

    def for_question(
        self, ctx: TenantContext, question: str, risk: RDLPrognosis | None, hops: int = 2, top_k: int = 12
    ) -> tuple[list[Triple], str]:
        """The triples for the question and the same as text, one line each; no triple gives no text.

        At most `top_k` graph triples within `hops` of an entity the question names, best first; the triple of
        `risk` comes on top of them. A risk of another clinic raises CrossTenantAccessError.
        """
        if hops < 0 or top_k < 0:
            raise ValueError("hops and top_k must not be negative.")
        if risk is not None and risk.tenant_id != ctx.tenant_id:
            raise CrossTenantAccessError(OTHER_CLINIC)
        triples = self._graphs[ctx.tenant_id].around(question, hops, top_k)
        if risk is not None:
            triples = [*triples, _risk_triple(risk)]
        return triples, _text(triples)


class _Graph:
    """The triples one clinic may see, linked by the entities they name."""

    def __init__(self, triples: Iterable[Triple]) -> None:
        self._triples = list(dict.fromkeys(triples))
        self._ends = [(_key(t.subject), _key(t.object)) for t in self._triples]
        self._links: dict[Key, list[int]] = {}
        self._names: dict[Key, set[Key]] = {}
        for position, (triple, ends) in enumerate(zip(self._triples, self._ends, strict=True)):
            for name, key in zip((triple.subject, triple.object), ends, strict=True):
                self._names.setdefault(key, set()).add(tuple(_words(name)))
            for key in dict.fromkeys(ends):
                self._links.setdefault(key, []).append(position)
        self._longest_name = max(map(len, self._names), default=0)

    def around(self, question: str, hops: int, top_k: int) -> list[Triple]:
        """The best triples within `hops` of the entities the question names."""
        words = _words(question)
        distance = self._distances(self._named_in(words), hops)
        asked = {word.casefold() for word in words}
        nearby = {position for key in distance for position in self._links[key]}
        best = heapq.nsmallest(top_k, nearby, key=lambda position: self._rank(position, distance, asked))
        return [self._triples[position] for position in best]

    def _named_in(self, words: list[str]) -> list[Key]:
        """The entities named in the words, the longest name first at each place."""
        found, start = [], 0
        while start < len(words):
            ends = range(min(start + self._longest_name, len(words)), start, -1)
            end = next((end for end in ends if self._is_name(words[start:end])), None)
            if end is not None:
                found.append(_folded(words[start:end]))
            start = end or start + 1
        return found

    def _is_name(self, words: list[str]) -> bool:
        """A one-word name in capitals, such as the gene WAS, is named only as written."""
        names = self._names.get(_folded(words), ())
        return any(len(name) > 1 or not name[0].isupper() or name == tuple(words) for name in names)

    def _distances(self, start: list[Key], hops: int) -> dict[Key, int]:
        """Hops from the named entities to each entity whose triples lie within `hops`."""
        distance: dict[Key, int] = {}
        frontier = list(dict.fromkeys(start))
        for hop in range(hops):
            distance.update(dict.fromkeys(frontier, hop))
            ends = (end for key in frontier for position in self._links[key] for end in self._ends[position])
            frontier = [end for end in dict.fromkeys(ends) if end not in distance]
            if not frontier:
                break
        return distance

    def _rank(self, position: int, distance: dict[Key, int], asked: set[str]) -> tuple[int, ...]:
        """Nearest first, then more named ends, more words of the relation, rarer entities, file order."""
        ends = self._ends[position]
        hops = [distance[end] for end in ends if end in distance]
        relation = {word.casefold() for word in _words(_readable(self._triples[position].predicate))}
        common = max(len(self._links[end]) for end in ends)
        return min(hops), -hops.count(0), -len(relation & asked), common, position


def _words(text: str) -> list[str]:
    """The words of a text without accents; I, İ, ı and i count as one letter once the case is folded."""
    plain = unicodedata.normalize("NFKD", text).translate(_DOTLESS_I)
    return _WORD.findall("".join(char for char in plain if not unicodedata.combining(char)))


def _folded(words: Iterable[str]) -> Key:
    return tuple(word.casefold() for word in words)


def _key(name: str) -> Key:
    """What identifies an entity: its words in any letter case, or the name itself when it holds none."""
    return _folded(_words(name)) or (name,)


def _risk_triple(risk: RDLPrognosis) -> Triple:
    return Triple(
        subject=risk.patient_id,
        predicate=RISK_PREDICATE,
        object=f"{risk.label} ({risk.readmission_risk:.3f})",
        tenant_scope=risk.tenant_id,
        source=f"rdl:{risk.model}",
    )


def _text(triples: list[Triple]) -> str:
    lines = [f"- {t.subject} {_readable(t.predicate)} {t.object} [{t.source}]" for t in triples]
    return "\n".join([HEADING, *(" ".join(line.split()) for line in lines)]) if lines else ""


def _readable(predicate: str) -> str:
    return predicate.replace("_", " ")
