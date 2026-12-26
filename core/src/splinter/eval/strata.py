"""The freeze builder's strata rules that are not in the Owner's config: own writing, and the style pool (Amendment 1f).

Two fixed rules, stated here so `freeze_input`, the freeze builder (`testset`) and the freeze addendum cite one place:

* **Own writing** (Amendment 1f, decision 2). A Record is the Owner's own writing when its author is the Owner and its
  `source_kind` is one of `OWN_WRITING_KINDS`: documents, LinkedIn posts and LinkedIn comments, the Owner-only kinds the
  ingestion parsers write (`ingestion.parsers.documents`, `.linkedin`). Its relationship class is `OWN_WRITING`, so it
  forms the registered class "the Owner's own writing" (§3, D7's required classes) and is never pooled with a
  conversation class. The config cannot name this class: own writing has no Counterpart, so no Pseudonym maps to it.
  A kind not listed (a future parser) is not guessed: its Records fall to the config's map, usually `unclassified`,
  which `freeze_input` counts and prints.
* **Style pool** (Amendment 1f, decision 3). A Record's style-pool stratum is the channel type the live Twin's style
  pool groups its channel into (`twin.stylepool.CHANNEL_KINDS`, imported, not copied, so the test set and the live
  Twin share one rule): `casual_chat` for WhatsApp and Instagram, `professional` for Gmail and LinkedIn messages, and
  `NO_POOL` for every channel that never enters a pool (documents, posts, comments: not a conversation with a person).

Limits of the pool rule, written down because it approximates a choice the live Twin makes per conversation: the live
pool (`RecordStylePool.choose`) is `own_thread` when the Grantee's own thread holds `POOL_SIZE` Owner messages before
the As-of date, `own_thread+<channel type>` when it holds fewer, plain `casual_chat` for a new friend, and `class:<role>`
in an Owner chat that names a class. Which of those a test item would get depends on the thread's volume before the
item, the caller and the conversation, none of which a stored Record carries. The rule keeps only the channel-type
component, the part the top-up and the new-friend pool share. And because it is a function of the channel, the third
stratum splits nothing the channel stratum does not already split: it labels each cell with its pool type, and the
first upward pooling step (style pool to "*") only relabels a cell.

Imports no database driver.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ..twin.stylepool import CASUAL, CHANNEL_KINDS, PROFESSIONAL

OWNER = "owner"  # the author the ingestion parsers write for the Owner's own Records
OWN_WRITING = "own_writing"
OWN_WRITING_KINDS: tuple[str, ...] = ("document", "linkedin_post", "linkedin_comment")
NO_POOL = "no_pool"
POOL_GROUPS: tuple[str, ...] = (CASUAL, PROFESSIONAL, NO_POOL)
_POOL_OF_KIND = {kind: group for group, kinds in CHANNEL_KINDS.items() for kind in kinds}


def style_pool_of(channel: str) -> str:
    """The style-pool stratum of a channel (`source_kind`): its live pool's channel type, or `NO_POOL`."""
    return _POOL_OF_KIND.get(channel, NO_POOL)


def is_own_writing(source_kind: str, author: str | None) -> bool:
    """The Owner's own writing: Owner-authored and of an Owner-only kind (a post, a comment, a document)."""
    return author == OWNER and source_kind in OWN_WRITING_KINDS


def utc_month(d: datetime) -> str:
    """`YYYY-MM` in UTC. T is the first instant of its month in UTC, everywhere: the freeze, the training export, the brief and
    the bio. Counted in each message's own zone, the first hours after T would be test period to one and training text to another."""
    d = d if d.tzinfo is None else d.astimezone(timezone.utc)
    return f"{d.year:04d}-{d.month:02d}"
