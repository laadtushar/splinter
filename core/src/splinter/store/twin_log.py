"""Conversations and `twin_turn` rows (spec §4.3), written as the caller so RLS applies.

This is the only place the core touches `twin.*`; like Records, nothing outside `splinter/store`
opens a database connection (S1 acceptance 5).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from psycopg.types.json import Jsonb

from ..twin.caller import Caller
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection


@dataclass(frozen=True)
class ConversationRow:
    id: str
    as_of: datetime
    notice_version: str
    style_pool_id: str | None = None  # None only for a Grantee's conversation not yet agreed to
    agreed_at: datetime | None = None
    language: str = "en"


@dataclass(frozen=True)
class PriorTurn:
    user_message: str
    reply_text: str


@dataclass(frozen=True)
class FailureRow:
    """One `twin.failure_log` row (§4.6). Kind, Record ids and outcome only: no text field exists,
    by design, so none can be written."""

    kind: str
    outcome: str
    record_ids: Sequence[bytes] = ()


@dataclass(frozen=True)
class TurnRecord:
    """Everything §4.3 marks required through S3. `style_pool_id` is never empty: it names the pool
    the turn's style examples came from (the examples' text is in `rendered_prompt`, nowhere else)."""

    conversation_id: str
    user_message: str
    as_of: datetime
    rendered_prompt: Any  # JSON-able: the system blocks and messages as sent
    template_sha: str
    evidence_ids: Sequence[bytes]
    expanded_query: str
    reply_text: str
    model_id: str
    params: dict
    usage: dict
    style_pool_id: str
    guard_outcome: str = "ok"
    regenerations: int = 0
    claims: Sequence[dict] = ()  # [{text, record_ids (hex), source}]
    commitments: Sequence[str] = ()
    claim_check: Sequence[dict] = ()  # [{index, passed, reason}]
    failures: Sequence[FailureRow] = ()
    sampling_probability: float = 1.0
    step_down: bool = False
    leak_flags: Sequence[dict] = ()  # [{kind, record_ids (hex), outcome}]: never text
    replay: bool = False  # S9: written by the eval replay runner (Owner caller only); kept out of S7, S8 and the caps


@dataclass(frozen=True)
class ReplayedTurn:
    """What the S9 replay runner keeps of a turn it wrote (read back as the Owner)."""

    id: str
    model_id: str
    step_down: bool
    guard_outcome: str
    cost_usd: float
    replay: bool


class PostgresTwinStore:
    def __init__(self, conn: Connection, owner_id: str):
        self.conn, self.owner_id = conn, owner_id

    def get_conversation(self, caller: Caller, conversation_id: str) -> ConversationRow | None:
        """None when the id is unknown or belongs to another Owner (RLS hides it, and the query
        names the Owner as well), so both are the same 404."""
        with as_caller(self.conn, caller):
            row = self.conn.execute(
                "select id, as_of, notice_version, style_pool_id, agreed_at, language from twin.conversation "
                "where id = %s and owner_id = %s", [conversation_id, self.owner_id]).fetchone()
        return ConversationRow(str(row[0]), row[1], row[2], row[3], row[4], row[5]) if row else None

    def create_conversation(self, caller: Caller, *, as_of: datetime, notice_version: str, style_pool_id: str | None,
                            language: str = "en") -> str:
        """An Owner's conversation carries its style pool from the start. A Grantee's is created when the
        notice is shown, before anything is read, so its pool is None until the first reply sets it
        (`set_style_pool`)."""
        if not style_pool_id and (style_pool_id is not None or caller.grant_id is None):
            raise ValueError("a conversation records the id of its style pool")
        with as_caller(self.conn, caller):
            (cid,) = self.conn.execute(
                "insert into twin.conversation (owner_id, grant_id, notice_version, language, as_of, style_pool_id) "
                "values (%s, %s, %s, %s, %s, %s) returning id",
                [self.owner_id, caller.grant_id, notice_version, language, as_of, style_pool_id]).fetchone()
        return str(cid)

    def set_style_pool(self, caller: Caller, conversation_id: str, style_pool_id: str) -> None:
        if not style_pool_id:
            raise ValueError("a conversation records the id of its style pool")
        with as_caller(self.conn, caller):
            self.conn.execute("update twin.conversation set style_pool_id = %s where id = %s and owner_id = %s",
                              [style_pool_id, conversation_id, self.owner_id])

    def prior_turns(self, caller: Caller, conversation_id: str, limit: int = 10) -> list[PriorTurn]:
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                "select user_message, reply_text from twin.twin_turn where conversation_id = %s and owner_id = %s "
                "and erased_at is null and guard_outcome <> 'paused' order by turn_index desc limit %s", [conversation_id, self.owner_id, limit]).fetchall()
        return [PriorTurn(u, r) for u, r in reversed(rows)]

    def write_turn(self, caller: Caller, turn: TurnRecord) -> tuple[str, int]:
        """One row, with the next turn_index of the conversation. Returns (turn id, turn_index)."""
        if not turn.style_pool_id:
            raise ValueError("a twin_turn records the id of its style pool")
        with as_caller(self.conn, caller):
            # two requests of one conversation would pick the same turn_index; the second waits here until the first commits
            self.conn.execute("select pg_advisory_xact_lock(hashtextextended(%s, 0))", [turn.conversation_id])
            row = self.conn.execute(
                """insert into twin.twin_turn
                     (conversation_id, owner_id, grant_id, turn_index, user_message, as_of, rendered_prompt, template_sha,
                      evidence_ids, expanded_query, claims, commitments, claim_check, regenerations, guard_outcome, reply_text, model_id, step_down, params,
                      sampling_probability, usage, style_pool_id, leak_flags, replay)
                   select %(conv)s, %(owner)s, %(grant)s, coalesce(max(turn_index) + 1, 0), %(msg)s, %(as_of)s, %(prompt)s, %(sha)s,
                          %(evidence)s, %(expanded)s, %(claims)s, %(commitments)s, %(check)s, %(regen)s, %(guard)s, %(reply)s, %(model)s, %(step)s, %(params)s,
                          %(prob)s, %(usage)s, %(pool)s, %(leaks)s, %(replay)s
                   from twin.twin_turn where conversation_id = %(conv)s and owner_id = %(owner)s
                   returning id, turn_index""",
                {"conv": turn.conversation_id, "owner": self.owner_id, "grant": caller.grant_id, "leaks": Jsonb(list(turn.leak_flags)), "msg": turn.user_message, "as_of": turn.as_of,
                 "prompt": Jsonb(turn.rendered_prompt), "sha": turn.template_sha,
                 "evidence": [bytes(i) for i in turn.evidence_ids], "expanded": turn.expanded_query,
                 "claims": Jsonb(list(turn.claims)), "commitments": Jsonb(list(turn.commitments)),
                 "check": Jsonb(list(turn.claim_check)), "regen": turn.regenerations, "guard": turn.guard_outcome, "reply": turn.reply_text,
                 "model": turn.model_id, "step": turn.step_down, "params": Jsonb(turn.params),
                 "prob": turn.sampling_probability, "usage": Jsonb(turn.usage), "pool": turn.style_pool_id,
                 "replay": turn.replay}).fetchone()
            for f in turn.failures:
                self.conn.execute(
                    "insert into twin.failure_log (twin_turn_id, owner_id, kind, record_ids, outcome) values (%s, %s, %s, %s, %s)",
                    [row[0], self.owner_id, f.kind, [bytes(i) for i in f.record_ids], f.outcome])
        return str(row[0]), row[1]

    def replayed_turn(self, caller: Caller, turn_id: str) -> ReplayedTurn | None:
        """The model, step-down flag, outcome and cost of one turn, as the caller (RLS applies); None if unknown."""
        with as_caller(self.conn, caller):
            row = self.conn.execute(
                "select id, model_id, step_down, guard_outcome, coalesce((usage ->> 'cost_usd')::float8, 0), replay "
                "from twin.twin_turn where id = %s and owner_id = %s", [turn_id, self.owner_id]).fetchone()
        return ReplayedTurn(str(row[0]), row[1], row[2], row[3], float(row[4]), row[5]) if row else None

    def claims_for_grading(self, caller: Caller) -> list[list[dict]]:
        """The claim list of every un-erased turn of this Owner whose generated reply was shown, one
        list per turn (the untagged-fact grader's input, S2). A dodged or deferred turn showed a
        fixed line with no claims, so its stored (failed) claims are not claims the user saw. An S9 eval replay
        is not live traffic and is graded from its own results file (`splinter.eval.s9_grader`). Claim
        text comes back with it; the grader only counts."""
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                "select claims from twin.twin_turn where owner_id = %s and erased_at is null and claims is not null "
                "and guard_outcome in ('ok', 'regenerated') and not replay "
                "order by created_at, id", [self.owner_id]).fetchall()
        return [list(r[0]) for r in rows]


    def record_thumb(self, caller: Caller, turn_id: str, thumb: str, reason: str | None, *, scope_version: str,
                     notice_version: str) -> str:
        """`twin.record_thumb`: one thumb per rater and turn (a second replaces the first). Returns
        'recorded', 'grant_inactive', 'not_found' or 'not_ratable'; the function derives the rater, the
        Grantee's notice version and `exclude_from_training` from the JWT and the turn row."""
        with as_caller(self.conn, caller):
            (status,) = self.conn.execute("select twin.record_thumb(%s, %s, %s, %s, %s)",
                                          [turn_id, thumb, reason, scope_version, notice_version]).fetchone()
        return status
