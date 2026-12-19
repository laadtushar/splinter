"""The style pool (spec S3, §6 step 4): which of the Owner's own messages show the Twin how to write
to this person.

One policy, one id format, both defined here.

  * A Grantee: the Owner's own messages in their one-to-one thread with that Grantee, the
    `POOL_SIZE` nearest before the As-of date. Pool id `own_thread`.
  * Fewer than `POOL_SIZE` of those: the thread's messages plus the nearest of the Owner's messages
    to other people on the same channel type (casual chat vs professional) to fill the pool. Pool id
    `own_thread+casual_chat` or `own_thread+professional`.
  * No such message (a new friend): the plain casual-chat pool, the Owner's nearest casual messages to
    anyone. Pool id `casual_chat`.
  * A Grantee with fewer than `POOL_SIZE` own messages also gets the language-following line.
  * An Owner chat: `casual_chat`, unless the Owner names a relationship class from their config; then
    the pool is built as for a Grantee over every thread with someone of that class, ids
    `class:<role>` and `class:<role>+<channel type>`.

Everything is read as the caller (RLS), strictly before the As-of date, and never contains a Record
the frozen test set blocks (a test item or its exchange neighbours). For one (caller, As-of date,
Records) the choice is the same every time: candidates are ordered by date then id.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from ..store.retrieval import Line, StyleCandidate
from .caller import Caller
from .config import OwnerConfig
from .seams import GranteeLabel, RecordStore

POOL_SIZE = 50  # also the "about 50" below which a friend counts as thin (spec S3)
CASUAL = "casual_chat"
PROFESSIONAL = "professional"
OWN = "own_thread"
CLASS_PREFIX = "class:"
# source_kind (ingestion) -> channel type. Anything not listed (documents, other LinkedIn kinds) is
# not a conversation with a person and never enters a pool.
CHANNEL_KINDS: dict[str, tuple[str, ...]] = {
    CASUAL: ("whatsapp", "instagram"),
    PROFESSIONAL: ("gmail_message", "linkedin_message"),
}
_TYPE_OF_KIND = {k: t for t, kinds in CHANNEL_KINDS.items() for k in kinds}
_TYPES = tuple(CHANNEL_KINDS)


@dataclass(frozen=True)
class StyleChoice:
    pool_id: str
    examples: tuple[Line, ...]  # oldest first
    follow_language: bool  # the prompt carries the language-following line
    own_count: int  # the Owner's messages in the person's own thread that were found (at most POOL_SIZE)


def relationship_of(pool_id: str) -> str | None:
    """The relationship class a pool id was built for, else None."""
    if not pool_id.startswith(CLASS_PREFIX):
        return None
    rest = pool_id[len(CLASS_PREFIX):]
    for t in _TYPES:
        if rest.endswith("+" + t):
            return rest[: -len(t) - 1]
    return rest


class RecordStylePool:
    def __init__(self, records: RecordStore, config: OwnerConfig):
        self.records, self.config = records, config

    def choose(self, caller: Caller, as_of: datetime, *, grantee: GranteeLabel | None = None,
               relationship: str | None = None) -> StyleChoice:
        if caller.grant_id is not None and grantee is None:
            raise ValueError("a Grantee caller needs the Grantee's label from the Grant row")
        if grantee is not None and relationship is not None:
            raise ValueError("a relationship class is for Owner chats; a Grantee's pool comes from their own thread")
        if relationship is not None and relationship not in set(self.config.relationship_classes.values()):
            raise ValueError("unknown relationship class")
        if grantee is not None:
            pseudonyms, prefix = [grantee.pseudonym], OWN
        elif relationship is not None:
            pseudonyms = sorted(p for p, r in self.config.relationship_classes.items() if r == relationship)
            prefix = CLASS_PREFIX + relationship
        else:
            return self._casual(caller, as_of, follow_language=False)

        threads = self.records.style_threads(caller, as_of, pseudonyms)
        own = self.records.style_candidates(caller, as_of, kinds=sorted(_TYPE_OF_KIND), limit=POOL_SIZE, threads=threads)
        if not own:
            return self._casual(caller, as_of, follow_language=grantee is not None)
        if len(own) >= POOL_SIZE:
            return self._build(prefix, own, (), len(own), follow_language=False)
        counts = Counter(_TYPE_OF_KIND[c.source_kind] for c in own)
        ctype = max(_TYPES, key=lambda t: (counts[t], t == CASUAL))  # most messages; a tie goes to casual chat
        top_up = self.records.style_candidates(caller, as_of, kinds=CHANNEL_KINDS[ctype], limit=POOL_SIZE - len(own),
                                               exclude_threads=threads)
        return self._build(f"{prefix}+{ctype}", own, top_up, len(own), follow_language=grantee is not None)

    def _casual(self, caller: Caller, as_of: datetime, *, follow_language: bool) -> StyleChoice:
        found = self.records.style_candidates(caller, as_of, kinds=CHANNEL_KINDS[CASUAL], limit=POOL_SIZE)
        return self._build(CASUAL, found, (), 0, follow_language=follow_language)

    @staticmethod
    def _build(pool_id: str, first: Sequence[StyleCandidate], more: Sequence[StyleCandidate], own_count: int,
               *, follow_language: bool) -> StyleChoice:
        lines = sorted((c.line for c in (*first, *more)), key=lambda ln: (ln.event_date, ln.record_id))
        return StyleChoice(pool_id, tuple(lines), follow_language, own_count)
