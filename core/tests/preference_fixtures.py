"""Synthetic feedback for the preference export tests (S8): invented text, invented ids, no database.

One Owner with a dated run of conversations (the Owner's own, and several Grantees' in different consent
states), every kind of event the export has to include or leave out. The text is invented chat about invented
plans; `FROZEN_TEXT` is a frozen test item's text.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from splinter.eval.testset import FrozenTestSet
from splinter.feedback.model import EventRow, ExportSource, GrantState, TurnRow

OWNER = "00000000-0000-4000-8000-0000000000a1"
OTHER_OWNER = "00000000-0000-4000-8000-0000000000b2"
G_OK, G_REVOKED, G_WITHDRAWN, G_NO_AGREE = (str(uuid.UUID(int=0x100 + i)) for i in range(4))
FROZEN_ID = bytes.fromhex("11" * 32)
FROZEN_NEIGHBOUR = bytes.fromhex("22" * 32)
OK_ID = bytes.fromhex("33" * 32)
FROZEN_TEXT = "the orchard gate is painted green and nobody remembers why"
BASE = datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)
VAL_START = datetime(2026, 3, 1, tzinfo=timezone.utc)
VAL_END = datetime(2026, 4, 1, tzinfo=timezone.utc)


def uid(n: int) -> str:
    return str(uuid.UUID(int=n))


def frozen() -> FrozenTestSet:
    return FrozenTestSet([FROZEN_ID], sha256="f" * 64, context_ids=[FROZEN_NEIGHBOUR])


def day(n: int) -> datetime:
    return BASE + timedelta(days=n)


def turn(n: int, *, conv: str, idx: int = 0, grant: str | None = None, user: str | None = None, reply: str | None = None,
         when: datetime | None = None, guard: str = "ok", evidence=(), claim_check=(), candidates=(), prob: float = 1.0,
         erased: bool = False, owner: str = OWNER) -> TurnRow:
    when = when or day(n)
    return TurnRow(uid(1000 + n), owner, conv, idx, grant, user if user is not None else f"user message {n}",
                   reply if reply is not None else f"twin reply {n}", guard, when, when, tuple(evidence), tuple(claim_check),
                   tuple(candidates), prob, erased)


def event(n: int, t: TurnRow, kind: str, **kw) -> EventRow:
    base = dict(id=uid(5000 + n), owner_id=t.owner_id, twin_turn_id=t.id, kind=kind, rater_role="owner", rater_grant_id=None,
                created_at=t.created_at + timedelta(hours=1))
    return EventRow(**(base | kw))


def rewrite(n: int, t: TurnRow, tag: str | None = "style", text: str | None = None, **kw) -> EventRow:
    return event(n, t, "rewrite", rewrite_tag=tag, rewrite_text=text if text is not None else f"owner rewrite {n}", **kw)


def thumb(n: int, t: TurnRow, value: str = "up", **kw) -> EventRow:
    role = {"rater_role": "grantee", "rater_grant_id": t.grant_id} if t.grant_id else {}
    return event(n, t, "thumb", thumb=value, **(role | kw))


def pick(n: int, t: TurnRow, position: int = 0, **kw) -> EventRow:
    return event(n, t, "pick", pick_position=position, chosen_candidate_id=t.candidate_ids[position] if t.candidate_ids else None, **kw)


def source(turns, events, *, grants=None, withdrawn=(), agreed=None, frozen_texts=(FROZEN_TEXT,), candidate_texts=None) -> ExportSource:
    grants = grants if grants is not None else {g: GrantState(g, "active") for g in (G_OK, G_NO_AGREE)} | {
        G_REVOKED: GrantState(G_REVOKED, "revoked"), G_WITHDRAWN: GrantState(G_WITHDRAWN, "revoked")}
    if agreed is None:
        agreed = {t.conversation_id for t in turns if t.grant_id and t.grant_id != G_NO_AGREE}
    return ExportSource(OWNER, list(turns), list(events), grants, frozenset(withdrawn), frozenset(agreed), tuple(frozen_texts),
                        candidate_texts or {})


def mixed_source() -> ExportSource:
    """Every kind of event the export meets, over Jan to May 2026: some included, each exclusion reason once or more."""
    c_own, c_ok, c_rev, c_wd, c_na = (uid(900 + i) for i in range(5))
    cand = (uid(7001), uid(7002))
    a = turn(1, conv=c_own, idx=0, user="what are you doing on saturday?", reply="nothing much, maybe the market")
    a2 = turn(2, conv=c_own, idx=1, user="which market?", reply="the one by the old bridge")
    b = turn(40, conv=c_own, idx=2, user="and sunday?", reply="lazy day", candidates=cand, prob=0.2)
    c = turn(70, conv=c_own, idx=3, user="see you then", reply="see you")  # in the validation window
    d = turn(100, conv=c_own, idx=4, user="after the window", reply="post window")  # after it: no row
    g1 = turn(10, conv=c_ok, grant=G_OK, user="did the trip go well?", reply="yes, the weather held")
    g1b = turn(11, conv=c_ok, idx=1, grant=G_OK, user="any photos?", reply="a few, I will send them")
    g2 = turn(12, conv=c_rev, grant=G_REVOKED, user="hello", reply="hi there")
    g3 = turn(13, conv=c_wd, grant=G_WITHDRAWN, user="hello again", reply="hi again")
    g4 = turn(14, conv=c_na, grant=G_NO_AGREE, user="hey", reply="hey you")
    paused = turn(15, conv=uid(901), idx=9, grant=None, reply="I am out of battery, tomorrow", guard="paused")
    dodged = turn(16, conv=uid(902), reply="let us not go there", guard="dodged")
    failed = turn(17, conv=uid(903), reply="a claim that failed", claim_check=({"index": 0, "passed": False, "reason": "x"},))
    blocked = turn(18, conv=uid(904), reply="reply from frozen evidence", evidence=(FROZEN_ID,))
    near = turn(19, conv=uid(905), reply="reply from a neighbour of a frozen item", evidence=(OK_ID, FROZEN_NEIGHBOUR))
    quoted = turn(20, conv=uid(906), reply="a plain reply")
    gone = turn(21, conv=uid(907), grant=G_OK, user="", reply="", erased=True)
    foreign = turn(22, conv=uid(908), owner=OTHER_OWNER, reply="another owner's reply")
    turns = [a, a2, b, c, d, g1, g1b, g2, g3, g4, paused, dodged, failed, blocked, near, quoted, gone, foreign]
    events = [
        rewrite(1, a, "style"), rewrite(2, a2, "judgement"), rewrite(3, a2, "fact"), rewrite(4, c, "style"),
        rewrite(5, a, None), rewrite(6, d, "style"), pick(7, b, 1), thumb(8, g1, "up"), thumb(9, g1b, "down"),
        thumb(10, g1, "down", rater_role="owner", rater_grant_id=None),
        thumb(11, g2, "up"), thumb(12, g3, "up"), thumb(13, g4, "up"), thumb(14, a, "up", revoked_at=day(120)),
        thumb(15, a2, "up", exclude_from_training=True), thumb(16, paused, "up"), thumb(17, dodged, "down"),
        thumb(18, failed, "up"), thumb(19, failed, "down", exclude_from_training=True), rewrite(20, blocked, "style"),
        thumb(21, blocked, "up"), rewrite(22, near, "style"),
        rewrite(23, quoted, "style", text="honestly " + FROZEN_TEXT.upper() + " is what I told them"),
        thumb(24, gone, "up", rater_role="grantee", rater_grant_id=G_OK), thumb(25, foreign, "up"),
        event(26, a, "decision"), rewrite(27, a, "style", text="nothing much, maybe the market"),
        rewrite(28, a, "style", text="nothing much, maybe the market!"), rewrite(29, a, "style", text="nothing much, maybe the market!"),
    ]
    return source(turns, events, withdrawn={G_WITHDRAWN}, candidate_texts={cand[0]: "lazy day, maybe a walk", cand[1]: "lazy day"})
