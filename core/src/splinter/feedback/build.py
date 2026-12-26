"""The export rules: from an `ExportSource` to TRL DPO and KTO rows (spec #65, S8). Pure: no database, no files.

What a row is
  DPO (TRL "preference", conversational, explicit prompt)
      {"prompt": [msgs], "chosen": [assistant msg], "rejected": [assistant msg]}
      rewrite (tag style or judgement): chosen = the Owner's rewrite, rejected = the Twin's reply
      pick: chosen = the picked candidate, rejected = the other candidate
  KTO (TRL "unpaired preference", conversational)
      {"prompt": [msgs], "completion": [assistant msg], "label": bool}   thumb up = true, down = false
  The prompt is rebuilt from `twin_turn` rows only: the conversation's earlier un-erased turns as
  user/assistant pairs (at most `max_prior_turns`, the same window the live Twin is given) and this turn's
  user message. The system prompt, retrieved evidence and style examples are not in it: they are Records,
  stored as ids, and exporting their text would put the corpus into a training file.

What never gets a row (each event is counted once, under the first reason that applies, in `REASONS` order)
  another Owner's rows; `revoked_at` events; `exclude_from_training`; kind `decision` (it has no Twin turn; the exemplar
  bank's pairs enter through `exemplars.py`); fact rewrites and
  untagged rewrites; erased turns; a Grant that is withdrawn or not active, or a Grantee conversation with
  no `agreed` record (rater's Grant and the turn's Grant both); a thumb on a turn whose claim check failed
  (recomputed from the turn, so a stale flag cannot let one through); paused turns and canned replies
  (dodged, refused); S9 eval replays of frozen-set items (`twin_turn.replay`, the turn or an earlier turn in
  its prompt); a turn, or an earlier turn in its prompt, whose evidence the frozen set blocks;
  turns dated outside the train and validation windows; rows whose prompt, chosen or rejected text
  contains the text of a frozen item or of its exchange neighbours.

Consent and revocation are read from the source as it is *now*, so a second export after a revocation
omits what the first one wrote. The function fails closed: no loaded `FrozenTestSet`, no export.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..eval.testset import FrozenTestSet
from .model import EventRow, ExportSource, TurnRow

REASONS = (
    "other_owner", "revoked_event", "exclude_from_training", "unsupported_kind", "not_owner_rater",
    "fact_rewrite", "rewrite_untagged", "no_turn", "erased_turn", "consent_withdrawn", "grant_not_active",
    "no_agreement", "failed_claim_check", "paused_turn", "canned_reply", "replay_turn", "frozen_evidence",
    "outside_windows", "empty_text", "identical_pair", "pick_not_pair", "pick_inconsistent",
    "candidate_unresolved", "frozen_text", "duplicate",
)
DATE_BASES = ("as_of", "created_at")
TRAIN, VALIDATION = "train", "validation"
CANNED = frozenset({"dodged", "refused"})  # the reply is a fixed line, not a model reply
MIN_FROZEN_TEXT_CHARS = 12  # shorter frozen texts ("ok") match everything and are covered by the id check only


class FrozenSetNotLoaded(RuntimeError):
    """The export needs the frozen test set and refuses to run without it."""


@dataclass(frozen=True)
class Row:
    fmt: str  # dpo | kto
    split: str  # train | validation
    body: dict  # exactly the TRL fields
    meta: dict  # source, date, ids, sampling probability: for audits and weighting, never given to the trainer


@dataclass
class Built:
    rows: list[Row] = field(default_factory=list)
    excluded: Counter = field(default_factory=Counter)
    events_seen: int = 0


def require_frozen(frozen: FrozenTestSet | None) -> FrozenTestSet:
    if not isinstance(frozen, FrozenTestSet) or not frozen.ids or not frozen.sha256:
        raise FrozenSetNotLoaded("the preference export needs a loaded frozen test set (a manifest with items and its sha256)")
    return frozen


def _norm(s: str) -> str:
    return " ".join(s.casefold().split())


def frozen_needles(texts: Sequence[str]) -> list[str]:
    """The frozen texts long enough to be looked for, normalised as `holds_frozen_text` compares them."""
    return sorted({n for n in map(_norm, texts) if len(n) >= MIN_FROZEN_TEXT_CHARS})


def holds_frozen_text(body: dict, needles: Sequence[str]) -> bool:
    """Whether any message of a row's `body` contains one of `needles` (`frozen_needles`)."""
    texts = [_norm(m["content"]) for k in ("prompt", "chosen", "rejected", "completion") for m in body.get(k, ())]
    return any(f in x for x in texts for f in needles)


def _msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def _date(turn: TurnRow, basis: str) -> datetime:
    if turn.grant_id is not None:  # a friend's words are dated no earlier than they were typed, whatever As-of the turn holds
        return max(turn.as_of, turn.created_at)
    return turn.as_of if basis == "as_of" else turn.created_at


def _failed_claim_check(turn: TurnRow) -> bool:
    return any(c.get("passed") is False for c in turn.claim_check or ())


def build_export(source: ExportSource, frozen: FrozenTestSet | None, *, validation_start: datetime,
                 validation_end: datetime, date_basis: str = "as_of", max_prior_turns: int = 10) -> Built:
    """Train rows are dated before `validation_start`; validation rows from `validation_start` up to (not
    including) `validation_end`; later turns (the test period) get no row. Dates are the turn's `as_of`
    (the corpus timeline the splits are defined on) or its `created_at`; a Grantee's turn is dated by the later of the two."""
    frozen = require_frozen(frozen)
    if date_basis not in DATE_BASES:
        raise ValueError(f"date_basis must be one of {DATE_BASES}")
    for name, d in (("validation_start", validation_start), ("validation_end", validation_end)):
        if d.tzinfo is None:
            raise ValueError(f"{name} must be timezone-aware")
    if not validation_start < validation_end:
        raise ValueError("validation_start must be before validation_end")
    frozen_texts = frozen_needles(source.frozen_texts)

    turns = {t.id: t for t in source.turns}
    by_conv: dict[str, list[TurnRow]] = {}
    for t in sorted(source.turns, key=lambda t: (t.conversation_id, t.turn_index)):
        by_conv.setdefault(t.conversation_id, []).append(t)
    out = Built()
    seen: set[str] = set()

    def consent_reason(grant_id: str | None) -> str | None:
        if grant_id is None:
            return None  # the Owner's own words
        if grant_id in source.withdrawn_grants:
            return "consent_withdrawn"
        g = source.grants.get(grant_id)
        if g is None or g.status != "active":
            return "grant_not_active"
        return None

    def blocked(t: TurnRow) -> bool:
        return any(frozen.blocks(e) for e in t.evidence_ids)

    def prompt_for(t: TurnRow) -> tuple[list[dict], list[TurnRow]]:
        prior = [p for p in by_conv.get(t.conversation_id, ())
                 if p.turn_index < t.turn_index and not p.erased and p.guard_outcome != "paused"]  # a paused turn keeps no message
        prior = prior[-max_prior_turns:] if max_prior_turns > 0 else []
        msgs: list[dict] = []
        for p in prior:
            msgs += [_msg("user", p.user_message), _msg("assistant", p.reply_text)]
        return msgs + [_msg("user", t.user_message)], prior

    def decide(e: EventRow) -> tuple[str | None, list[Row]]:
        """(reason it is excluded, rows) for one event."""
        if e.owner_id != source.owner_id:
            return "other_owner", []
        if e.revoked_at is not None:
            return "revoked_event", []
        if e.exclude_from_training:
            return "exclude_from_training", []
        if e.kind not in ("rewrite", "pick", "thumb"):
            return "unsupported_kind", []
        if e.kind in ("rewrite", "pick") and e.rater_role != "owner":
            return "not_owner_rater", []
        if e.kind == "rewrite":
            if e.rewrite_tag == "fact":
                return "fact_rewrite", []
            if e.rewrite_tag not in ("style", "judgement"):
                return "rewrite_untagged", []
        t = turns.get(e.twin_turn_id)
        if t is None or t.owner_id != source.owner_id:
            return "no_turn" if t is None else "other_owner", []
        if t.erased:
            return "erased_turn", []
        for gid in (t.grant_id, e.rater_grant_id):
            r = consent_reason(gid)
            if r:
                return r, []
        if t.grant_id is not None and t.conversation_id not in source.agreed_conversations:
            return "no_agreement", []
        if e.kind == "thumb" and _failed_claim_check(t):
            return "failed_claim_check", []
        if t.guard_outcome == "paused":
            return "paused_turn", []
        if t.guard_outcome in CANNED:
            return "canned_reply", []
        prompt, prior = prompt_for(t)
        if t.replay or any(p.replay for p in prior):
            return "replay_turn", []
        if blocked(t) or any(blocked(p) for p in prior):
            return "frozen_evidence", []
        when = _date(t, date_basis)
        if when >= validation_end:
            return "outside_windows", []
        split = TRAIN if when < validation_start else VALIDATION
        meta = {"event_id": e.id, "turn_id": t.id, "date": when.astimezone(timezone.utc).isoformat(timespec="microseconds"), "rater_role": e.rater_role,
                "sampling_probability": t.sampling_probability}
        if e.kind == "thumb":
            body = {"prompt": prompt, "completion": [_msg("assistant", t.reply_text)], "label": e.thumb == "up"}
            if e.thumb not in ("up", "down") or not t.reply_text.strip():
                return "empty_text", []
            row = Row("kto", split, body, meta | {"source": f"thumb_{e.thumb}"})
        else:
            if e.kind == "rewrite":
                chosen, rejected = (e.rewrite_text or ""), t.reply_text
                source_name = f"rewrite_{e.rewrite_tag}"
            else:
                ids = list(t.candidate_ids)
                if len(ids) != 2:
                    return "pick_not_pair", []
                by_pos = ids[e.pick_position] if e.pick_position is not None and 0 <= e.pick_position < 2 else None
                if e.chosen_candidate_id and by_pos and e.chosen_candidate_id != by_pos:
                    return "pick_inconsistent", []
                pick = e.chosen_candidate_id or by_pos
                if pick not in ids:
                    return "pick_not_pair", []
                other = ids[1 - ids.index(pick)]
                chosen, rejected = source.candidate_texts.get(pick), source.candidate_texts.get(other)
                if chosen is None or rejected is None:
                    return "candidate_unresolved", []
                source_name = "pick"
            if not chosen.strip() or not rejected.strip():
                return "empty_text", []
            if _norm(chosen) == _norm(rejected):
                return "identical_pair", []
            body = {"prompt": prompt, "chosen": [_msg("assistant", chosen)], "rejected": [_msg("assistant", rejected)]}
            row = Row("dpo", split, body, meta | {"source": source_name})
        if holds_frozen_text(row.body, frozen_texts):
            return "frozen_text", []
        key = repr((row.fmt, row.split, row.body))
        if key in seen:
            return "duplicate", []
        seen.add(key)
        return None, [row]

    for e in sorted(source.events, key=lambda e: (e.created_at, e.id)):
        out.events_seen += 1
        reason, rows = decide(e)
        if reason:
            out.excluded[reason] += 1
        out.rows += rows
    out.rows.sort(key=lambda r: (r.meta["date"], r.meta["event_id"]))
    return out


def counts(rows: Sequence[Row]) -> dict[str, dict[str, int]]:
    """Row counts per format and split, zero included."""
    c = {f: {TRAIN: 0, VALIDATION: 0} for f in ("dpo", "kto")}
    for r in rows:
        c[r.fmt][r.split] += 1
    return c
