"""The learner seam (ADR 0006): one small interface every behaviour-learning adapter satisfies
(learned profile, reranker, weight-level), keyed by Owner.

`observe` feeds an Owner's new Evidence (Records and dated feedback). `guidance` returns what
goes into the reply prompt for one Grant (None means the Owner's own audience) as of a date.
Scope is carried on the Evidence and enforced in `visible`, the one scope rule every adapter
uses: the Vault never reaches a Grant, and a Grant sees only Evidence in one of its Facets
(CONTEXT.md; access/design.md: the Vault is no Facet, so no Grant can name it).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

OwnerId = str
EvidenceKind = Literal["record", "rewrite", "decision_pair", "thumb"]


@dataclass(frozen=True)
class Scope:
    facets: frozenset[str] = frozenset()
    vault: bool = False


@dataclass(frozen=True)
class Grant:
    grant_id: str
    facets: frozenset[str]


@dataclass(frozen=True)
class Evidence:
    """One dated thing a learner may rest on. `ts` is timezone-aware (event time, not ingest)."""

    id: str
    ts: datetime
    kind: EvidenceKind
    text: str
    scope: Scope


@dataclass(frozen=True)
class Guidance:
    text: str  # goes into the prompt; "" when there is nothing to say
    cited: tuple[str, ...]  # Evidence ids the text rests on (for the transcript)


def visible(scope: Scope, grant: Grant | None) -> bool:
    """Owner audience (grant None) sees everything; a Grant never sees the Vault and sees
    only Evidence sharing a Facet with it."""
    if grant is None:
        return True
    return not scope.vault and bool(scope.facets & grant.facets)


@runtime_checkable
class Learner(Protocol):
    def observe(self, owner: OwnerId, items: Sequence[Evidence]) -> None:
        """Take in new Evidence for this Owner. Order within `items` does not matter."""

    def guidance(self, owner: OwnerId, as_of: datetime, grant: Grant | None, context: str) -> Guidance:
        """Guidance for a reply as of `as_of`. Uses nothing dated after it; an Owner with no
        usable state gets Guidance("", ()), never an error."""
