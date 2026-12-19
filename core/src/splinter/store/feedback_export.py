"""Read-only source for the preference export (spec #65, S8): the Owner's turns, feedback events, Grants and
consent records, read as the Owner so row-level security applies, and filtered by `owner_id` as well.

Nothing is filtered by consent or revocation here: the reader returns every row, and
`splinter.feedback.build.build_export` applies consent, revocation and the frozen set at export time.
It is in `store/` because only this package opens database connections.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from ..eval.testset import FrozenTestSet
from ..feedback.model import EventRow, ExportSource, GrantState, TurnRow
from ..twin.caller import Caller
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection


def _s(v) -> str | None:
    return None if v is None else str(v)


class PostgresFeedbackExportReader:
    def __init__(self, conn: Connection, owner_id: str):
        self.conn, self.owner_id = conn, owner_id

    def read(self, caller: Caller, frozen: FrozenTestSet) -> ExportSource:
        if caller.owner_id != self.owner_id or caller.grant_id is not None:
            raise PermissionError("the export is read as the Owner")
        o = self.owner_id
        with as_caller(self.conn, caller):
            ex = self.conn.execute
            events = [EventRow(str(r[0]), str(r[1]), str(r[2]), r[3], r[4], _s(r[5]), r[6], r[7], r[8], r[9], r[10], _s(r[11]),
                               r[12], r[13])
                      for r in ex("select id, owner_id, twin_turn_id, kind, rater_role, rater_grant_id, created_at, revoked_at, "
                                  "exclude_from_training, thumb, pick_position, chosen_candidate_id, rewrite_text, rewrite_tag "
                                  "from twin.feedback_event where owner_id = %s order by created_at, id", [o]).fetchall()]
            # every turn of a conversation that has feedback: the earlier turns are the prompt
            turns = [TurnRow(str(r[0]), str(r[1]), str(r[2]), r[3], _s(r[4]), r[5], r[6], r[7], r[8], r[9],
                             [bytes(i) for i in r[10] or ()], list(r[11] or ()), [str(c) for c in r[12] or ()], float(r[13]), r[14], r[15])
                     for r in ex("select t.id, t.owner_id, t.conversation_id, t.turn_index, t.grant_id, t.user_message, t.reply_text, "
                                 "t.guard_outcome, t.as_of, t.created_at, t.evidence_ids, t.claim_check, t.candidate_ids, "
                                 "t.sampling_probability, t.erased_at is not null, t.replay from twin.twin_turn t "
                                 "where t.owner_id = %s and t.conversation_id in "
                                 "(select tt.conversation_id from twin.twin_turn tt join twin.feedback_event f "
                                 " on f.twin_turn_id = tt.id and f.owner_id = tt.owner_id where tt.owner_id = %s) "
                                 "order by t.conversation_id, t.turn_index", [o, o]).fetchall()]
            grants = {str(r[0]): GrantState(str(r[0]), r[1])
                      for r in ex("select id, status from access.grant where owner_id = %s", [o]).fetchall()}
            consent = ex("select grant_id, conversation_id, event from access.consent_record "
                         "where owner_id = %s and kind = 'twin_chat'", [o]).fetchall()
            withdrawn = frozenset(str(r[0]) for r in consent if r[2] == "withdrawn" and r[0] is not None)
            agreed = frozenset(str(r[1]) for r in consent if r[2] == "agreed" and r[1] is not None)
            frozen_texts = self._record_texts(frozen.ids | frozen.context_ids)
            cand_ids = sorted({c for t in turns for c in t.candidate_ids})
            cands = {str(r[0]): r[1] for r in ex("select id, text from twin.candidate where owner_id = %s and id = any(%s::uuid[]) "
                                                 "and status = 'ready' and erased_at is null", [o, cand_ids]).fetchall()} if cand_ids else {}
        return ExportSource(o, turns, events, grants, withdrawn, agreed, frozen_texts, cands)

    def _record_texts(self, hex_ids: Iterable[str]) -> list[str]:
        ids = [bytes.fromhex(h) for h in sorted(hex_ids)]
        out: list[str] = []
        for i in range(0, len(ids), 500):
            out += [r[0] for r in self.conn.execute("select text from records.record where owner_id = %s and id = any(%s)",
                                                    [self.owner_id, ids[i:i + 500]]).fetchall()]
        return out
