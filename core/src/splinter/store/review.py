"""The Owner's review queue in Postgres (spec #65 S7): recent turns, leak entries, the two candidates of a pair,
and the Owner's feedback (pick, rewrite, decision), all as the Owner's own JWT through `as_caller`.

There is no `security definer` here: every table it touches has the Owner-only `owner_all` policy, so a Grantee's
token reads and writes none of it even if a caller forgot to check the role (`twin.candidate` is new in
`20261219001100_review_queue.sql`). The service (`twin/review.py`) checks the role first anyway.

A `fact` rewrite writes the event, the Owner-correction Record, its one-Record exchange unit and the unit's
embedding in ONE transaction, so a failure leaves none of them. The unit is what retrieval searches
(`records.unit`); its id and text are what `PostgresRecordStore._rebuild_units` would build for the same one-Record
thread, so a later rebuild keeps it. Numbers, ids and the Owner's own text only; nothing is logged here.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from psycopg import errors
from psycopg.types.json import Jsonb

from ..ingestion.model import content_hash
from ..twin.caller import Caller
from ..twin.errors import TurnNotFound
from ..twin.seams import GranteeLabel
from .embedding import _literal
from .postgres import unit_id
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection

CORRECTION_KIND = "owner_correction"
STALE_CLAIM_SECONDS = 600  # a pending alternative older than this was abandoned (a crash): it may be claimed again


@dataclass(frozen=True)
class TurnRow:
    id: str
    conversation_id: str
    grant_id: str | None
    created_at: datetime
    as_of: datetime
    user_message: str
    reply_text: str
    guard_outcome: str
    evidence_ids: tuple[bytes, ...]
    candidate_ids: tuple[str, ...]
    sampling_probability: float
    model_id: str
    rendered_prompt: Any = None  # only `get_turn` reads it (a list view must not drag every prompt along)


@dataclass(frozen=True)
class CandidateRow:
    id: str
    turn_id: str
    source: str  # 'shown' | 'alternative'
    status: str
    text: str | None
    model_id: str | None


@dataclass(frozen=True)
class LeakRow:
    turn_id: str
    index: int
    kind: str
    record_ids: tuple[str, ...]  # hex
    outcome: str
    created_at: datetime
    evidence_ids: tuple[bytes, ...]


@dataclass(frozen=True)
class Correction:
    """The Owner-correction Record a `fact` rewrite writes (spec §4.5)."""

    text: str
    event_date: datetime  # the date the fix applies from: retrieval returns it strictly after this
    facet_id: str


@dataclass(frozen=True)
class RewriteResult:
    event_id: str
    record_id: bytes | None


_TURN_COLS = ("t.id, t.conversation_id, t.grant_id, t.created_at, t.as_of, t.user_message, t.reply_text, t.guard_outcome, "
              "t.evidence_ids, coalesce(t.candidate_ids, '{}'), t.sampling_probability, t.model_id")


def _turn(row, prompt=None) -> TurnRow:
    return TurnRow(str(row[0]), str(row[1]), str(row[2]) if row[2] else None, row[3], row[4], row[5], row[6], row[7],
                   tuple(bytes(i) for i in row[8]), tuple(str(i) for i in row[9]), float(row[10]), row[11], prompt)


@contextmanager
def _writing_about(conn: Connection, caller: Caller, turn_id: str) -> Iterator[None]:
    """`as_caller` for a write about one turn. When its Grantee withdrew after the turn was read, the database refuses the write
    (`access.refuse_after_withdrawal`) and the turn is not found, as an erased turn is everywhere else."""
    try:
        with as_caller(conn, caller):
            yield
    except errors.InsufficientPrivilege:
        raise TurnNotFound(turn_id) from None


class PostgresReviewStore:
    def __init__(self, conn: Connection, owner_id: str):
        self.conn, self.owner_id = conn, owner_id

    # --- reads -----------------------------------------------------------------------------------------------

    def recent_turns(self, caller: Caller, scan: int) -> list[TurnRow]:
        """The newest un-erased turns that carry a reply (not the pause line), newest first. S9 replays (eval turns
        on frozen-set items) are never in the queue, here, in `get_turn` or in `leak_entries`."""
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                f"select {_TURN_COLS} from twin.twin_turn t where t.owner_id = %s and t.erased_at is null "
                "and t.guard_outcome <> 'paused' and not t.replay order by t.created_at desc, t.id desc limit %s", [self.owner_id, scan]).fetchall()
        return [_turn(r) for r in rows]

    def get_turn(self, caller: Caller, turn_id: str) -> TurnRow | None:
        """One un-erased turn with the prompt it was generated from; None when unknown, erased or another Owner's."""
        with as_caller(self.conn, caller):
            row = self.conn.execute(
                f"select {_TURN_COLS}, t.rendered_prompt from twin.twin_turn t where t.id = %s and t.owner_id = %s "
                "and t.erased_at is null and not t.replay", [turn_id, self.owner_id]).fetchone()
        return _turn(row, row[12]) if row else None

    def leak_entries(self, caller: Caller, scan: int) -> list[LeakRow]:
        """One row per flag in `twin_turn.leak_flags` of an un-erased turn, newest turn first. Kind, Record ids and
        outcome only: those are all a flag holds, so no text can come back."""
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                "select t.id, f.ord, f.elem ->> 'kind', f.elem -> 'record_ids', f.elem ->> 'outcome', t.created_at, t.evidence_ids "
                "from twin.twin_turn t, jsonb_array_elements(t.leak_flags) with ordinality as f(elem, ord) "
                "where t.owner_id = %s and t.erased_at is null and not t.replay order by t.created_at desc, t.id desc, f.ord limit %s",
                [self.owner_id, scan]).fetchall()
        return [LeakRow(str(r[0]), int(r[1]) - 1, r[2], tuple(r[3] or ()), r[4], r[5], tuple(bytes(i) for i in r[6])) for r in rows]

    def candidates(self, caller: Caller, turn_ids: Sequence[str]) -> dict[str, dict[str, CandidateRow]]:
        """{turn_id: {source: row}} for these turns."""
        if not turn_ids:
            return {}
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                "select id, twin_turn_id, source, status, text, model_id from twin.candidate "
                "where owner_id = %s and twin_turn_id = any(%s)", [self.owner_id, list(turn_ids)]).fetchall()
        out: dict[str, dict[str, CandidateRow]] = {}
        for r in rows:
            out.setdefault(str(r[1]), {})[r[2]] = CandidateRow(str(r[0]), str(r[1]), r[2], r[3], r[4], r[5])
        return out

    def reviews(self, caller: Caller, turn_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """{turn_id: {'rewrite': tag, 'pick': position}} for the turns the Owner has already reviewed."""
        if not turn_ids:
            return {}
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                "select twin_turn_id, kind, rewrite_tag, pick_position from twin.feedback_event where owner_id = %s "
                "and twin_turn_id = any(%s) and kind in ('rewrite', 'pick') and revoked_at is null",
                [self.owner_id, list(turn_ids)]).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for tid, kind, tag, pos in rows:
            out.setdefault(str(tid), {})[kind] = tag if kind == "rewrite" else pos
        return out

    def grant_label(self, caller: Caller, grant_id: str) -> GranteeLabel | None:
        """The Pseudonym and display name on a Grant row (the Owner may read its own Grants)."""
        with as_caller(self.conn, caller):
            row = self.conn.execute("select grantee_pseudonym, grantee_display_name from access.grant where id = %s and owner_id = %s",
                                    [grant_id, self.owner_id]).fetchone()
        return GranteeLabel(row[0], row[1]) if row else None

    def answered_vignettes(self, caller: Caller) -> set[str]:
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                "select decision_prompt_id from twin.feedback_event where owner_id = %s and kind = 'decision' and revoked_at is null",
                [self.owner_id]).fetchall()
        return {r[0] for r in rows}

    # --- the pair --------------------------------------------------------------------------------------------

    def claim_alternative(self, caller: Caller, turn_id: str) -> str | None:
        """Claim the right to generate this turn's alternative: the id of the pending row this call inserted, or None
        when another request holds a live claim or the alternative already exists. A claim older than
        `STALE_CLAIM_SECONDS` is taken over."""
        with _writing_about(self.conn, caller, turn_id):
            row = self.conn.execute(
                "insert into twin.candidate as c (twin_turn_id, owner_id, source, status) values (%s, %s, 'alternative', 'pending') "
                "on conflict (twin_turn_id, source) do update set created_at = now() "
                "where c.status = 'pending' and c.created_at < now() - make_interval(secs => %s) returning id",
                [turn_id, self.owner_id, STALE_CLAIM_SECONDS]).fetchone()
        return str(row[0]) if row else None

    def release_claim(self, caller: Caller, claim_id: str) -> None:
        with as_caller(self.conn, caller):
            self.conn.execute("delete from twin.candidate where id = %s and owner_id = %s and status = 'pending'", [claim_id, self.owner_id])

    def finish_alternative(self, caller: Caller, turn_id: str, claim_id: str, *, status: str, text: str | None, model_id: str,
                           usage: dict, meta: dict, shown_position: int, probability: float) -> tuple[str, ...]:
        """Store the generated alternative. 'ready': also copy the reply that was shown as the other candidate and set
        the turn's `candidate_ids` (presentation order: the shown reply at `shown_position`) and
        `sampling_probability`, in one transaction. 'discarded': keep the row and its cost, no pair. Returns the ids."""
        with _writing_about(self.conn, caller, turn_id):
            self.conn.execute(
                "update twin.candidate set status = %s, text = %s, model_id = %s, usage = %s, meta = %s, created_at = now() "
                "where id = %s and owner_id = %s and status = 'pending'",
                [status, text, model_id, Jsonb(usage), Jsonb(meta), claim_id, self.owner_id])
            if status != "ready":
                return ()
            (shown,) = self.conn.execute(
                "insert into twin.candidate (twin_turn_id, owner_id, source, status, text, model_id) "
                "select id, owner_id, 'shown', 'ready', reply_text, model_id from twin.twin_turn where id = %s and owner_id = %s "
                "returning id", [turn_id, self.owner_id]).fetchone()
            ids = [str(shown), claim_id] if shown_position == 0 else [claim_id, str(shown)]
            self.conn.execute("update twin.twin_turn set candidate_ids = %s::uuid[], sampling_probability = %s where id = %s and owner_id = %s",
                              [ids, probability, turn_id, self.owner_id])
        return tuple(ids)

    # --- the Owner's feedback --------------------------------------------------------------------------------

    def record_pick(self, caller: Caller, turn_id: str, position: int, *, scope_version: str, notice_version: str) -> str:
        """'recorded', 'no_pair' (the turn has no ready pair) or 'already' (a pick is on file)."""
        with _writing_about(self.conn, caller, turn_id):
            row = self.conn.execute("select candidate_ids from twin.twin_turn where id = %s and owner_id = %s and erased_at is null",
                                    [turn_id, self.owner_id]).fetchone()
            ids = list(row[0] or ()) if row else []
            if len(ids) != 2:
                return "no_pair"
            won = self.conn.execute(
                "insert into twin.feedback_event (twin_turn_id, owner_id, kind, rater_role, consent_scope_version, notice_version, "
                "pick_position, chosen_candidate_id) values (%s, %s, 'pick', 'owner', %s, %s, %s, %s) "
                "on conflict (twin_turn_id) where kind = 'pick' and revoked_at is null do nothing returning id",
                [turn_id, self.owner_id, scope_version, notice_version, position, ids[position]]).fetchone()
        return "recorded" if won else "already"

    def record_rewrite(self, caller: Caller, turn_id: str, *, text: str, tag: str, distance: int, edit_class: str,
                       scope_version: str, notice_version: str, correction: Correction | None = None, embedder=None,
                       embed_targets: Sequence[str] = ("unit",), frozen=None) -> RewriteResult | None:
        """One rewrite event; for `fact`, also the Owner-correction Record, its unit and the unit's embedding, all in one
        transaction. None when the turn already has a rewrite (nothing is written)."""
        with _writing_about(self.conn, caller, turn_id):
            ev = self.conn.execute(
                "insert into twin.feedback_event (twin_turn_id, owner_id, kind, rater_role, consent_scope_version, notice_version, "
                "rewrite_text, rewrite_tag, edit_distance, edit_class) values (%s, %s, 'rewrite', 'owner', %s, %s, %s, %s, %s, %s) "
                "on conflict (twin_turn_id) where kind = 'rewrite' and revoked_at is null do nothing returning id",
                [turn_id, self.owner_id, scope_version, notice_version, text, tag, distance, edit_class]).fetchone()
            if ev is None:
                return None
            event_id, rid = str(ev[0]), None
            if correction is not None:
                rid = self._write_correction(event_id, correction, embedder, embed_targets, frozen)
                self.conn.execute("update twin.feedback_event set correction_record_id = %s where id = %s", [rid, event_id])
        return RewriteResult(event_id, rid)

    def _write_correction(self, event_id: str, c: Correction, embedder, embed_targets: Sequence[str], frozen) -> bytes:
        thread = f"owner-correction-{event_id}"  # one thread per correction: its exchange is only itself
        rid = content_hash(CORRECTION_KIND, thread, "owner", c.event_date, c.text)
        self.conn.execute(
            "insert into records.record (id, owner_id, event_date, author, thread, text, source_kind, facet_id, quotable, trainable, "
            "owner_correction) values (%s, %s, %s, 'owner', %s, %s, %s, %s, false, false, true)",
            [rid, self.owner_id, c.event_date, thread, c.text, CORRECTION_KIND, c.facet_id])
        uid = unit_id([rid])
        self.conn.execute("insert into records.unit (id, owner_id, record_ids, start_date, thread, text) values (%s, %s, %s, %s, %s, %s)",
                          [uid, self.owner_id, [rid], c.event_date, thread, c.text])
        if embedder is not None and not (frozen is not None and frozen.blocks(rid)):
            vec = _literal(embedder.embed([c.text], query=False)[0])
            for target, table, key in (("unit", "records.unit", uid), ("record", "records.record", rid)):
                if target in embed_targets:
                    self.conn.execute(f"update {table} set embedding = %s, embed_model = %s where owner_id = %s and id = %s",
                                      [vec, embedder.name, self.owner_id, key])
        return rid

    def record_decision(self, caller: Caller, vignette_id: str, answer: dict, *, scope_version: str, notice_version: str) -> bool:
        """False when the vignette already has a decision on file."""
        with as_caller(self.conn, caller):
            won = self.conn.execute(
                "insert into twin.feedback_event (owner_id, kind, rater_role, consent_scope_version, notice_version, "
                "decision_prompt_id, decision_answer) values (%s, 'decision', 'owner', %s, %s, %s, %s) "
                "on conflict (owner_id, decision_prompt_id) where kind = 'decision' and revoked_at is null do nothing returning id",
                [self.owner_id, scope_version, notice_version, vignette_id, Jsonb(answer)]).fetchone()
        return won is not None
