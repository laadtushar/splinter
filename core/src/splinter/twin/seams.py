"""The multi-Owner seams (spec §3.1): small interfaces, one lookup key (`owner_id`).

Code names no Owner. Whatever differs between Owners comes through one of these, keyed by
`owner_id`. S0 implements `OwnerConfig` (config.py) and the write side of `RecordStore`
(store/postgres.py); S1 adds `RecordStore.retrieve` and a bundled `PromptTemplates`
(prompts.py). The rest are interfaces for the slices that need them: S3 the `StylePool`, S4 the
notice in `PromptTemplates`, S5 `Budget`.

Behaviour guidance is not redefined here: it is the learner seam of ADR 0006
(`splinter.learners.Learner`), re-exported as `BehaviourGuidance`, with a no-op adapter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from ..learners import Evidence, Grant, Guidance, Learner, OwnerId
from ..privacy.process import RecordOut
from ..privacy.sensitive import WordLists
from ..store.retrieval import Line, RetrievedUnit, StyleCandidate
from .caller import Caller, GrantCaller

BehaviourGuidance = Learner


@dataclass(frozen=True)
class GranteeLabel:
    """What the core is told about a Grantee: the Pseudonym and display name on the Grant row
    (#40), never a real name map."""

    pseudonym: str
    display_name: str


@dataclass(frozen=True)
class Reader:
    """Who besides the Owner will read a replayed reply (`AskService.ask(..., replay=True, reader=)`), which is then written
    under a friend's rules: `label` is the friend whose own conversation the item is from, None means anybody."""

    label: GranteeLabel | None = None


@dataclass(frozen=True)
class GrantRecord:
    grant_id: str
    owner_id: OwnerId
    facet_ids: frozenset[str]
    status: str  # 'invited' | 'active' | 'revoked'
    label: GranteeLabel


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    text: str
    sha256: str  # recorded on every twin_turn
    language: str = "en"  # what the text is written in (the consent record of a notice states it)


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    step_down: bool  # generate with the cheaper model
    reason: str  # "" when allowed and not stepped down


@runtime_checkable
class PseudonymSource(Protocol):
    """Pseudonym key and real-name map stay in the private store (ADR 0002 / spec §3)."""

    def grantee_label(self, owner_id: OwnerId, grant_id: str) -> GranteeLabel: ...


@runtime_checkable
class RecordStore(Protocol):
    """One Owner's Records in Postgres."""

    def retrieve(self, caller: Caller, query: str, as_of: datetime, k: int) -> list[RetrievedUnit]:
        """Hybrid search as `caller` (an `OwnerCaller` now; a Grantee later) over exchanges dated
        before `as_of`, returned in time order with the speaker named."""

    def load_records(self, caller: Caller, record_ids: Sequence[bytes], as_of: datetime) -> list[Line]:
        """The cited Records the caller may see, dated before `as_of` and not blocked by the frozen
        set (the claim checker's input, S2)."""

    def style_threads(self, caller: Caller, as_of: datetime, pseudonyms: Sequence[str]) -> list[str]:
        """The Owner's one-to-one threads with these people, as `caller` (S3)."""

    def style_candidates(self, caller: Caller, as_of: datetime, *, kinds: Sequence[str], limit: int,
                         threads: Sequence[str] | None = None, exclude_threads: Sequence[str] = ()) -> list[StyleCandidate]:
        """The Owner's own messages nearest before `as_of`, as `caller`, frozen set excluded (S3)."""

    def write_records(self, records: Sequence[RecordOut], *, facet_id: str = ...) -> int:
        """Store Records, idempotent on `content_hash`. Returns how many were new."""

    def build_index(self, embedder, *, frozen=None, mode: str = ...) -> object:
        """Embed what is not yet embedded, leaving out everything the frozen test set blocks."""


@runtime_checkable
class GrantStore(Protocol):
    def get(self, caller: GrantCaller) -> GrantRecord | None:
        """The caller's own Grant, read as the caller, whatever its status; None when none is visible."""


@runtime_checkable
class StylePool(Protocol):
    def choose(self, caller: Caller, as_of: datetime, *, grantee: GranteeLabel | None = None,
               relationship: str | None = None):
        """A `stylepool.StyleChoice`: the examples, the pool id and whether the prompt carries the
        language-following line. `grantee` is the Grantee's label from the Grant row (`GrantStore.get`);
        `relationship` is an Owner's chosen relationship class."""


@runtime_checkable
class PromptTemplates(Protocol):
    words: WordLists  # the word lists of the same language, read by the leak check and the import
    pack_sha256: str | None  # of the Owner's language pack; None for the shipped texts

    def get(self, owner_id: OwnerId, name: str) -> PromptTemplate: ...


@runtime_checkable
class Budget(Protocol):
    def decide(self, owner_id: OwnerId, grant_id: str | None, now: datetime) -> BudgetDecision: ...


class NoOpLearner:
    """The one BehaviourGuidance adapter v0 ships: no guidance, never an error (ADR 0006)."""

    def observe(self, owner: OwnerId, items: Sequence[Evidence]) -> None:
        return None

    def guidance(self, owner: OwnerId, as_of: datetime, grant: Grant | None, context: str) -> Guidance:
        return Guidance("", ())
