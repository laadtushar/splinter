"""The Owner's review queue (spec #65 S7, §5, §6 step 13): what the Owner sees, and what the Owner does with it.

Owner-only. Every method starts with `_owner` (a Grantee's token is `OwnerOnly`, HTTP 403) and `_open` (no frozen
test set loaded: `ReviewClosed`, spec §12 item 3: the queue stays locked until the freeze). The store applies the
caller's own JWT besides, and every table it reads has an Owner-only policy.

The queue:
  * `turns`: the newest turns that carry a reply, with the Owner's own review status; a turn whose evidence touches
    the frozen test set is left out (as is any leak entry whose Records do);
  * `leak_flags`: one entry per flag in `twin_turn.leak_flags`: kind, Record ids and outcome, never text (§7);
  * `pairs`: the turns picked for a second candidate (see below), pending, generating or ready.

Sampled pairs. A turn is *sampled* when the hash of its id falls under the Owner's `pair_sampling_rate`
(`sampling.is_sampled`: stable, no stored state). Its second candidate is generated when the Owner asks for it
(`pair`), not after the Grantee's reply: Cloud Run may throttle a container's CPU once a response is sent, so
background work after the response can be starved or lost, while a request the Owner makes has its CPU. The
Grantee's reply never waits for it, and nothing about a pair is in any Grantee-facing response. The alternative is
generated from the turn's stored prompt by the *other model arm* (Claude 5.x has no temperature or seed, so a second
call to the same model is the only other way to a different sample; the other arm gives a larger, and confounded,
contrast): the Opus turn gets a Sonnet alternative and the reverse. From the step-down level (spend at 80% of the
monthly ceiling) the cheaper model is always used, and at the ceiling no alternative is generated (`budget_paused`).
Its cost is stored with it and `twin.month_spend` counts it, so it is in the ceiling and the alerts like every call.

The alternative is name-swapped like the reply (the Grantee's Pseudonym becomes their display name, other
Pseudonyms become roles) and discarded, with its cost kept, if a Pseudonym survives, it repeats Vault wording or it
carries a Commitment. It is not claim-checked (that costs more Haiku calls per pair): its row says so
(`meta.claims_checked` false), and the export (S8) decides what to do with that.

Rewrites never touch `twin_turn.reply_text`: the Transcript a Grantee sees is the original reply.
"""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import datetime

from ..eval.testset import FrozenTestSet
from ..store.postgres import DEFAULT_FACET
from ..store.review import Correction, TurnRow
from .budget import Budget
from .caller import Caller, OwnerCaller
from .ask import AskService, usage_summary
from .editstats import edit_stats
from .errors import OwnerOnly, ReviewClosed, ReviewConflict, ReviewInvalid, TurnNotFound, TurnNotRatable, VignettesUnavailable
from .guard import CallRecord
from .leak import contains_pseudonym, swap_names
from .sampling import is_sampled, shown_position
from .telemetry import log_event
from .vignettes import CHOICES, VignetteBank

PAIRABLE = ("ok", "regenerated")  # a dodge, refusal or deferral is a fixed line: there is nothing to compare
TAGS = ("style", "fact", "judgement")
QUEUE_SCAN = 300  # newest turns read to fill a queue page (frozen-touching ones are dropped after the read)
LEAK_SCAN = 300
DEFAULT_LIMIT, MAX_LIMIT = 50, 100
MAX_TEXT_CHARS = 4000
MAX_REASON_CHARS = 1000
_FACET = re.compile(r"[a-z0-9_-]{1,40}")


class ReviewService:
    def __init__(self, ask: AskService, *, vignettes: VignetteBank | None = None, pair_rate: float | None = None):
        """`ask` supplies the Owner's config, database, embedder, generator, frozen set, clock, vault index, mailer and
        budget settings, so the review shares the chat's spend accounting. `pair_rate` overrides the config's
        `pair_sampling_rate` (tests)."""
        self.ask, self.cfg = ask, ask.config
        self.vignettes = vignettes
        self.rate = self.cfg.pair_sampling_rate if pair_rate is None else pair_rate
        if vignettes is not None:
            vignettes.check_disjoint(ask.frozen)  # a vignette must never be a test item (S7 acceptance 5); held-out vignettes are refused in bank_from_env

    # --- guards ----------------------------------------------------------------------------------------------

    def _owner(self, caller: Caller) -> None:
        if not isinstance(caller, OwnerCaller):
            raise OwnerOnly("the review queue is the Owner's")
        if self.ask.frozen is None:
            raise ReviewClosed("no frozen test set is loaded")

    def _frozen(self, ids) -> bool:
        f: FrozenTestSet | None = self.ask.frozen
        return f is not None and any(f.blocks(i) for i in ids)

    def _turn(self, st, caller: Caller, turn_id: str) -> TurnRow:
        """The reviewable turn, or `TurnNotFound` (unknown, erased, another Owner's, or touching the frozen set)
        or `TurnNotRatable` (the pause line holds no reply)."""
        turn = st.get_turn(caller, turn_id)
        if turn is None or self._frozen(turn.evidence_ids):
            raise TurnNotFound(turn_id)
        if turn.guard_outcome == "paused":
            raise TurnNotRatable(turn_id)
        return turn

    def _sampled(self, turn: TurnRow) -> bool:
        return turn.guard_outcome in PAIRABLE and is_sampled(self.cfg.owner_id, turn.id, self.rate)

    # --- the queue -------------------------------------------------------------------------------------------

    def queue(self, caller: Caller, limit: int = DEFAULT_LIMIT) -> dict:
        self._owner(caller)
        limit = max(1, min(limit, MAX_LIMIT))
        with self.ask.database.session() as conn:
            st = self.ask.database.review_store(conn, self.cfg.owner_id)
            turns = [t for t in st.recent_turns(caller, QUEUE_SCAN) if not self._frozen(t.evidence_ids)][:limit]
            ids = [t.id for t in turns]
            cands, reviews = st.candidates(caller, ids), st.reviews(caller, ids)
            leaks = [e for e in st.leak_entries(caller, LEAK_SCAN)
                     if not self._frozen(e.evidence_ids) and not self._frozen(bytes.fromhex(r) for r in e.record_ids)][:MAX_LIMIT]
        items, pairs = [], []
        for t in turns:
            alt = cands.get(t.id, {}).get("alternative")
            if t.candidate_ids:
                state = "ready"
            elif alt is not None:
                state = {"pending": "generating", "discarded": "unavailable"}.get(alt.status, "generating")
            else:
                state = "pending" if self._sampled(t) else None
            review = reviews.get(t.id, {})
            items.append({"turn_id": t.id, "conversation_id": t.conversation_id, "created_at": t.created_at.isoformat(),
                          "caller": "grantee" if t.grant_id else "owner", "user_message": t.user_message, "reply": t.reply_text,
                          "guard_outcome": t.guard_outcome, "pair": state, "done": bool(review),
                          "rewrite_tag": review.get("rewrite"), "picked": review.get("pick")})
            if state in ("pending", "generating", "ready"):
                pairs.append(self._pair_view(t, cands.get(t.id, {}), state, review.get("pick")))
        flags = [{"turn_id": e.turn_id, "index": e.index, "kind": e.kind, "record_ids": list(e.record_ids), "outcome": e.outcome,
                  "created_at": e.created_at.isoformat()} for e in leaks]
        return {"turns": items, "leak_flags": flags, "pairs": pairs}

    def _pair_view(self, t: TurnRow, cands: dict, state: str, picked: int | None) -> dict:
        view: dict = {"turn_id": t.id, "status": state, "sampling_probability": self.rate if state != "ready" else t.sampling_probability,
                      "picked": picked, "candidates": []}
        if state == "ready":
            by_id = {c.id: c for c in cands.values()}
            view["candidates"] = [{"id": i, "position": n, "text": by_id[i].text} for n, i in enumerate(t.candidate_ids) if i in by_id]
        return view

    # --- the pair --------------------------------------------------------------------------------------------

    def pair(self, caller: Caller, turn_id: str) -> dict:
        """The pair for a sampled turn, generating the alternative if it does not exist yet. `TurnNotFound`,
        `TurnNotRatable`, `ReviewInvalid('not_sampled')` for a turn the sampling did not pick or whose reply is a fixed
        line, and `ReviewConflict` (`budget_paused`, `pair_pending` while another request generates it,
        `pair_unavailable` when the alternative had to be discarded). `UpstreamError` if the model call fails
        (only its cost is kept, so a retry is clean)."""
        self._owner(caller)
        cfg, ask = self.cfg, self.ask
        with ask.paid(caller) as paid, ask.database.session() as conn:
            st = ask.database.review_store(conn, cfg.owner_id)
            turn = self._turn(st, caller, turn_id)
            if turn.candidate_ids:
                return self._pair_view(turn, st.candidates(caller, [turn.id])[turn.id], "ready", st.reviews(caller, [turn.id]).get(turn.id, {}).get("pick"))
            if not self._sampled(turn):
                raise ReviewInvalid("not_sampled")
            alt = st.candidates(caller, [turn.id]).get(turn.id, {}).get("alternative")
            if alt is not None and alt.status == "discarded":
                raise ReviewConflict("pair_unavailable")
            prompt = turn.rendered_prompt if isinstance(turn.rendered_prompt, dict) else {}
            if not prompt.get("system") or not prompt.get("messages"):
                raise TurnNotFound(turn_id)
            bs, now = ask._budget_settings(), ask.clock()
            budget = Budget(ask.database.budget_store(conn, cfg.owner_id), ask.mailer)
            state = budget.state(caller, now, bs)
            if state.paused:
                raise ReviewConflict("budget_paused")
            model = self._alternative_model(turn.model_id, bs, state.step_down)
            claim = st.claim_alternative(caller, turn.id)
            if claim is None:
                raise ReviewConflict("pair_pending")
            paid.conversation_id = turn.conversation_id
            try:
                gen = ask.generator.generate(prompt["system"], prompt["messages"], model=model)
                label = st.grant_label(caller, turn.grant_id) if turn.grant_id else None
                swap = swap_names(gen.reply, label, cfg)
                vault = bool(turn.grant_id and ask.vault is not None and ask.vault.find(gen.reply))
                unusable = vault or bool(gen.contract.commitments) or swap.survivors > 0 or contains_pseudonym(swap.text)
                usage = usage_summary([CallRecord("pair_alternative", gen.model, gen.usage)])
                meta = {"claims_checked": False, "n_claims": len(gen.contract.claims), "n_commitments": len(gen.contract.commitments),
                        "discarded_for": [k for k, hit in (("vault", vault), ("commitment", bool(gen.contract.commitments)),
                                                           ("name", swap.survivors > 0 or contains_pseudonym(swap.text))) if hit]}
                ids = st.finish_alternative(caller, turn.id, claim, status="discarded" if unusable else "ready",
                                            text=None if unusable else swap.text, model_id=gen.model, usage=usage, meta=meta,
                                            shown_position=shown_position(cfg.owner_id, turn.id), probability=self.rate)
            except BaseException:
                st.release_claim(caller, claim)  # a failed call keeps nothing but its cost: retry cleanly
                raise
            paid.conversation_id = None  # the candidate holds its cost now
            alerts = budget.alert(caller, ask.clock(), bs)  # the alternative's cost is in the ledger now
            log_event("review_pair", turn_id=turn.id, model=gen.model, cost_usd=usage["total_cost_usd"], discarded=unusable,
                      alerts_sent=alerts)
            if unusable:
                raise ReviewConflict("pair_unavailable")
            cands = st.candidates(caller, [turn.id])[turn.id]
            return self._pair_view(replace(turn, candidate_ids=ids, sampling_probability=self.rate), cands, "ready", None)

    @staticmethod
    def _alternative_model(turn_model: str, bs, step_down: bool) -> str:
        """The other arm: Sonnet for an Opus turn, Opus for a Sonnet one; the cheaper model whenever spend is at the
        step-down level, and for a model that is neither arm (the config changed since)."""
        if step_down or turn_model not in (bs.generation_model, bs.step_down_model):
            return bs.step_down_model
        return bs.step_down_model if turn_model == bs.generation_model else bs.generation_model

    def pick(self, caller: Caller, turn_id: str, position: int) -> None:
        """Pick one of the two candidates of a ready pair. `ReviewConflict`: `pair_not_ready`, `already_reviewed`."""
        self._owner(caller)
        if position not in (0, 1):
            raise ReviewInvalid("position")
        with self.ask.database.session() as conn:
            st = self.ask.database.review_store(conn, self.cfg.owner_id)
            self._turn(st, caller, turn_id)
            status = st.record_pick(caller, turn_id, position, scope_version=self.cfg.consent_scope_version,
                                    notice_version=self.cfg.notice_version)
        if status == "no_pair":
            raise ReviewConflict("pair_not_ready")
        if status == "already":
            raise ReviewConflict("already_reviewed")
        log_event("review_pick", turn_id=turn_id, position=position)

    # --- rewrite ---------------------------------------------------------------------------------------------

    def rewrite(self, caller: Caller, turn_id: str, text: str, tag: str, *, event_date: datetime | None = None,
                facet_id: str | None = None) -> dict:
        """Rewrite the reply of a turn. The edit distance and class are computed here, against the reply as the
        Grantee saw it. A `fact` rewrite also writes one dated Owner-correction Record (spec §4.5), embedded and
        indexed. The turn's own `reply_text` is never changed. `ReviewInvalid`: `no_change`, `contains_name` (a
        `fact` text that holds a name from the Owner's name list: Records are pseudonymised and a real name must
        not enter them); `ReviewConflict('already_reviewed')`."""
        self._owner(caller)
        text = text.strip()
        if tag not in TAGS or not text or len(text) > MAX_TEXT_CHARS:
            raise ReviewInvalid("invalid")
        facet = facet_id or DEFAULT_FACET
        if tag == "fact" and (not _FACET.fullmatch(facet) or (event_date is not None and event_date.tzinfo is None)):
            raise ReviewInvalid("invalid")
        if tag == "fact" and _names_in(text, self.cfg.name_list):
            raise ReviewInvalid("contains_name")
        cfg, ask = self.cfg, self.ask
        with ask.database.session() as conn:
            st = ask.database.review_store(conn, cfg.owner_id)
            turn = self._turn(st, caller, turn_id)
            try:
                distance, klass = edit_stats(turn.reply_text, text)
            except ValueError:
                raise ReviewInvalid("no_change") from None
            correction = Correction(text, event_date or ask.clock(), facet) if tag == "fact" else None
            out = st.record_rewrite(caller, turn.id, text=text, tag=tag, distance=distance, edit_class=klass,
                                    scope_version=cfg.consent_scope_version, notice_version=cfg.notice_version,
                                    correction=correction, embedder=ask.embedder, embed_targets=cfg.embed_targets, frozen=ask.frozen)
        if out is None:
            raise ReviewConflict("already_reviewed")
        log_event("review_rewrite", turn_id=turn_id, tag=tag, edit_distance=distance, edit_class=klass, record_written=out.record_id is not None)
        return {"edit_distance": distance, "edit_class": klass, "record_id": out.record_id.hex() if out.record_id else None}

    # --- decisions -------------------------------------------------------------------------------------------

    def next_vignette(self, caller: Caller) -> dict:
        """The next "what would you do" vignette the Owner has not answered, or `vignette` null when none is left."""
        self._owner(caller)
        bank = self._bank()
        with self.ask.database.session() as conn:
            answered = self.ask.database.review_store(conn, self.cfg.owner_id).answered_vignettes(caller)
        v = bank.next_unanswered(answered)
        return {"vignette": {"id": v.id, "scenario": v.scenario, "options": dict(v.options)} if v else None,
                "remaining": bank.remaining(answered)}

    def decide(self, caller: Caller, vignette_id: str, choice: str, reason: str | None = None) -> dict:
        """Store the Owner's answer to a vignette as a `decision` event, dated by the service clock. The event keeps the
        vignette id and which option was chosen and rejected, not the bank's text (the bank stays in its own private
        file); the export joins them."""
        self._owner(caller)
        bank = self._bank()
        if choice not in CHOICES or (reason is not None and (not isinstance(reason, str) or len(reason) > MAX_REASON_CHARS)):
            raise ReviewInvalid("invalid")
        if bank.get(vignette_id) is None:
            raise ReviewInvalid("unknown_vignette")
        answer = {"chosen": choice, "rejected": "b" if choice == "a" else "a", "vignette_version": bank.version,
                  "answered_at": self.ask.clock().isoformat()} | ({"reason": reason.strip()} if reason and reason.strip() else {})
        with self.ask.database.session() as conn:
            won = self.ask.database.review_store(conn, self.cfg.owner_id).record_decision(
                caller, vignette_id, answer, scope_version=self.cfg.consent_scope_version, notice_version=self.cfg.notice_version)
        if not won:
            raise ReviewConflict("already_reviewed")
        log_event("review_decision", vignette_id=vignette_id)
        return {"answered_at": answer["answered_at"]}

    def _bank(self) -> VignetteBank:
        if self.vignettes is None:
            raise VignettesUnavailable("no vignette bank is configured")
        return self.vignettes


def _names_in(text: str, names) -> bool:
    low = text.casefold()
    return any(n.casefold() in low for n in names if n.strip())
