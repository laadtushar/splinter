"""What the exporter reads, as plain data. No database driver is imported here or in `build.py`: the
Postgres reader (`splinter.store.feedback_export`) produces an `ExportSource` and everything after that
is pure, so the rules are testable without a database.

Every field is copied from a `twin.*` / `access.*` row (spec §4.2 to §4.4); nothing here is derived.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class TurnRow:
    """One `twin.twin_turn`. `erased` is `erased_at is not null`; an erased turn's text columns are empty."""

    id: str
    owner_id: str
    conversation_id: str
    turn_index: int
    grant_id: str | None  # None for the Owner's own conversation
    user_message: str
    reply_text: str
    guard_outcome: str
    as_of: datetime
    created_at: datetime
    evidence_ids: Sequence[bytes] = ()
    claim_check: Sequence[Mapping] = ()  # [{index, passed, reason}]
    candidate_ids: Sequence[str] = ()
    sampling_probability: float = 1.0
    erased: bool = False
    replay: bool = False  # S9: an eval replay of a frozen-set item, never exported


@dataclass(frozen=True)
class EventRow:
    """One `twin.feedback_event`."""

    id: str
    owner_id: str
    twin_turn_id: str
    kind: str  # rewrite | thumb | pick | decision
    rater_role: str  # owner | grantee
    rater_grant_id: str | None
    created_at: datetime
    revoked_at: datetime | None = None
    exclude_from_training: bool = False
    thumb: str | None = None
    pick_position: int | None = None
    chosen_candidate_id: str | None = None
    rewrite_text: str | None = None
    rewrite_tag: str | None = None


@dataclass(frozen=True)
class GrantState:
    """`access.grant`: status 'invited' | 'active' | 'revoked'."""

    id: str
    status: str


@dataclass(frozen=True)
class ExportSource:
    """Everything the export needs, read as the Owner. Consent and revocation are NOT applied here: the
    reader returns every row it can see, and `build.build_export` decides (spec S8: applied at export time)."""

    owner_id: str
    turns: Sequence[TurnRow]
    events: Sequence[EventRow]
    grants: Mapping[str, GrantState] = field(default_factory=dict)
    # Grants with a `withdrawn` `twin_chat` consent record, and conversations with an `agreed` one.
    withdrawn_grants: frozenset[str] = frozenset()
    agreed_conversations: frozenset[str] = frozenset()
    # Text of every frozen test item and of its exchange neighbours (Owner's own Records), for the text check.
    frozen_texts: Sequence[str] = ()
    # Candidate id -> text, for picks (`candidate_ids` on a turn). Ids with no text here cannot be exported.
    candidate_texts: Mapping[str, str] = field(default_factory=dict)
