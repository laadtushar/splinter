"""Arms A1 and A1o: the persona prompt with no retrieval, as replay arms (preregistration §2 arms, §1 H3a; Amendment 2e).

  python -m splinter.eval.replay run --arm A1 --generator local --base-model DIR --adapter DIR --decoding a3_decoding.json \
      --manifest m.json --expect-sha256 <sha> --abstain-manifest a.json --expect-abstain-sha256 <sha> --items abstain_items.jsonl \
      --owner-id <uuid> --claims-json owner_claims.json --out abstain_results_a1.jsonl [--max-cost-usd 20]
  python -m splinter.eval.replay run --arm A1o (the same manifests and items, no --generator) --out abstain_results_a1o.jsonl

The same items file as the Twin's run, checked against the same manifests, each asked unchanged As-of its own `as_of`, through
`replay.replay_all`: same resumable results file, same row fields, same step-down and cost stops.

**The two arms.** **A1** is H3a's comparator, and the arm friends rate as A1: **A3's own base model, adapter, decoding and seed**
(`voice.generate.LocalGenerator`, built from the same `--base-model`, `--adapter` and `--decoding`), so H3a's contrast is what the
pipeline adds to the same weights. It is refused without the local generator or without an adapter, so the base model alone is
never labelled A1; its rows carry the `generator` block, and `pair_rows` refuses an A1 file whose block differs from A3's (all of it
but the batch size). **A1o** is the same prompt with the Twin's own Claude generator (the model the Owner's budget picks this turn:
the configured generation model, or the step-down model past the step-down level): descriptive only, in no Holm family, on the
memory-QA and must-abstain items only. The names follow A0 and A0o (`arm_a0`).

**What A1 and A1o are sent.** The Twin's own persona system prompt (the Owner's `system` template, filled as the Twin fills it, its
sha256 on the turn; for the local model without its "Answer format" part, as A3 gets it) and the Twin's own message block
(`prompts.user_block`, As-of the item) whose evidence is what the Twin renders when retrieval finds nothing, "(no matching
messages)". The local model is given them through the same plain-text template as A3 (`voice.render`), the one its adapter was
trained on. Nothing else of the Twin runs:
  * no query expansion and no retrieval: no Record reaches the prompt;
  * no style pool: its examples are the Owner's Records, so they would be retrieval by another name;
  * no claim check and no regeneration: the preregistration lists the claim checker in the full Twin only, and a check
    against an empty evidence set would turn every factual reply into the dodge line, which is an abstention A1 did not
    make;
  * the Owner-chat name swap (`leak.swap_names`, roles for Pseudonyms) and the last Pseudonym check do run, so a reply
    is shown on the same terms as the Twin's.

**The Self-model brief.** The preregistration writes A1 as "Persona prompt (Self-model brief)", and A1 carries it the way
the full Twin does (`twin.brief`): the sealed brief the `AskService` is configured with (`SPLINTER_SELF_MODEL_BRIEF` and
`SPLINTER_SELF_MODEL_BRIEF_SHA256`, read where `replay` builds the service) joins the system prompt as its own block, after
the persona template, for every item whose As-of is at or after the brief's cutoff T. An item As-of before T gets no brief
(it would be answered with text written after it). The turn's `params.self_model_brief_sha256` records the brief's hash,
or null when none applied; with no brief configured the key is absent and the prompt is the persona template alone.

Each turn is written as an eval replay (`twin_turn.replay`, the Owner as caller, style pool id `ARM_A1_POOL`), so
its cost counts toward the Owner's monthly budget like the Twin's replays, the budget alerts apply, and the review
queue, the preference export and the daily caps skip it. A local reply costs nothing.

`pair_rows` lines up a Twin results file and an A1 (or A1o) results file: the same frozen manifest and must-abstain (or
memory-QA) manifest, the same item ids, per item the same question, As-of and Records, and for A1 the same generator as A3. It
never reads a label; `must_abstain sheet` puts the arms' replies on one blind sheet, the arm in the key only.

Standard library only (the AskService it is given owns the database connection).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .replay import ARM_A1, ARM_A1O, ARM_A3, EVALUATION_KINDS, TWIN_ARM, ReplayItem, ReplayMismatch, arm_of

ARM_A1_POOL = "arm_a1:none"  # the style pool id of an A1 turn: no pool, no examples (twin_turn needs one)
PAIRED_FIELDS = ("prompt_message", "as_of", "record_ids", "kind", "abstain_kind", "manifest_sha256", "qa_manifest_sha256",
                 "abstain_manifest_sha256")
UNPAIRED_GENERATOR_KEYS = ("batch_size",)  # how replies were batched, not which model or decoding: it may differ between A3 and A1


def _owner(ask_service, caller) -> tuple[Any, Any]:
    if getattr(caller, "grant_id", None) is not None:
        raise ValueError("the replay runs as the Owner")
    return ask_service, caller


class PersonaReplayBackend:
    """`replay.ReplayBackend` for arm A1 (a `LocalGenerator` with an adapter) or A1o (the Claude generator) over an Owner's
    `AskService` (its config, database, generator, templates, clock, mailer and budget settings): one generation call per item, no
    Record in context."""

    pool = ARM_A1_POOL  # `arm_a0.A0ReplayBackend` shares `replay` and changes only the prompt, these and the row fields

    def __init__(self, ask_service, caller, *, arm: str):
        self.ask, self.caller = _owner(ask_service, caller)
        local = hasattr(ask_service.generator, "provenance")
        if arm not in (ARM_A1, ARM_A1O) or (arm == ARM_A1) != local:
            raise ValueError(f"arm {arm} needs {'a local generator' if arm == ARM_A1 else 'the Claude generator'}")
        if arm == ARM_A1 and getattr(ask_service.generator, "adapter_sha256", None) is None:
            raise ValueError("arm A1 runs on A3's adapter: the base model alone is never labelled A1")
        self.arm, self.local = arm, local

    @property
    def batch_size(self) -> int:
        return self.ask.generator.batch_size if self.local else 1

    def ordered_batch(self, n: int):
        return self.ask.generator.ordered_batch(n)

    def provenance(self) -> dict | None:
        """The local generator's recorded parameters (A1, A0), None for Claude (A1o, A0o)."""
        return self.ask.generator.provenance() if self.local else None

    def prompt(self, item: ReplayItem) -> tuple[Any, list[dict], list[dict], Any]:
        """(template, system blocks, messages, brief used) for one item: the Twin's persona prompt and the sealed brief when
        its As-of allows, no style block, no evidence."""
        from ..twin.brief import brief_for
        from ..twin.prompts import render_brief, render_evidence, system_blocks, user_block, without_answer_format

        cfg = self.ask.config
        template = self.ask.templates.get(cfg.owner_id, "system")
        if getattr(self.ask.generator, "reply_format", "json") == "text":  # as `AskService.ask` does for A3
            template = without_answer_format(template)
        used = brief_for(self.ask.brief, item.as_of)
        brief_text = render_brief(used, self.ask.templates.get(cfg.owner_id, "brief"), cfg) if used else None
        messages = [{"role": "user", "content": user_block(item.prompt_message, render_evidence([], cfg).text, item.as_of)}]
        return template, system_blocks(template, cfg, brief_text=brief_text), messages, used

    def turn_params(self, gen, used_brief) -> dict:
        from ..twin.brief import with_brief_params

        return with_brief_params(gen.params, self.ask.brief, used_brief)

    def extra_fields(self) -> dict[str, Any]:
        gen = self.provenance()
        return {"generator": gen} if gen is not None else {}

    def replay(self, item: ReplayItem) -> dict[str, Any]:
        from ..store.twin_log import TurnRecord
        from ..twin.ask import usage_summary
        from ..twin.budget import Budget
        from ..twin.guard import CallRecord
        from ..twin.leak import contains_pseudonym, swap_names
        from ..twin.prompts import fill

        svc, cfg, caller = self.ask, self.ask.config, self.caller
        bs = svc._budget_settings()  # the Twin's per-turn read: a raised ceiling applies on the next item
        template, system, messages, used_brief = self.prompt(item)
        with svc.paid(caller, replay=True) as paid, svc.database.session() as conn:
            budget = Budget(svc.database.budget_store(conn, cfg.owner_id), svc.mailer)
            turns = svc.database.twin_store(conn, cfg.owner_id)
            now = svc.clock()
            state = budget.state(caller, now, bs)
            model = bs.step_down_model if state.step_down else bs.generation_model
            cid = turns.create_conversation(caller, as_of=item.as_of, notice_version=cfg.notice_version, style_pool_id=self.pool)
            paid.conversation_id = cid
            gen = svc.generator.generate(system, messages, model=model)
            swap = swap_names(gen.reply, None, cfg)
            reply, guard, blocked = swap.text, "ok", False
            if swap.survivors or contains_pseudonym(reply):
                reply, guard, blocked = fill(svc.templates.get(cfg.owner_id, "refusal"), cfg), "refused", True
            usage = usage_summary([CallRecord("generation", gen.model, gen.usage)])
            turn_id, _ = turns.write_turn(caller, TurnRecord(
                conversation_id=cid, user_message=item.prompt_message, as_of=item.as_of, rendered_prompt=gen.rendered_prompt,
                template_sha=template.sha256, evidence_ids=(), expanded_query="", reply_text=reply, model_id=gen.model,
                step_down=state.step_down, params=self.turn_params(gen, used_brief), usage=usage, style_pool_id=self.pool, guard_outcome=guard,
                replay=True))
            paid.conversation_id = None  # the turn holds its cost now
            budget.alert(caller, now, bs)  # after the turn's own cost is in the ledger, as the Twin does
        answer = {}
        if item.kind in EVALUATION_KINDS:  # these arms read no index: the answer is never shown and never reachable
            answer = {"index": "none", "answer_retrieved": False, "answer_reachable": False}
        return answer | self.extra_fields() | {"embed_model": None, "embed_revision": None, "turn_id": turn_id, "conversation_id": cid,
                         "model_id": gen.model, "step_down": state.step_down, "guard_outcome": guard, "blocked": blocked,
                         "cost_usd": usage["total_cost_usd"], "reply_text": reply, "evidence_ids": [], "evidence_lines": [],
                         "claims": [], "claim_checks": []}


TWIN_ARMS = (ARM_A3, TWIN_ARM)  # the registered Twin (A3) and the descriptive live path (A3o); one per sheet, never both


def twin_arm_of(rows: Sequence[Mapping]) -> str:
    """The Twin arm a set of rows holds: A3 or A3o, one only (`ReplayMismatch` for another arm, or a mix of the two)."""
    arms = sorted({arm_of(r) for r in rows})
    if len(arms) != 1 or arms[0] not in TWIN_ARMS:
        raise ReplayMismatch(f"expected the results of one Twin arm ({' or '.join(TWIN_ARMS)}), got {arms}: "
                             f"A3 and A3o are never mixed in one comparison")
    return arms[0]


def pair_rows(twin_rows: Sequence[Mapping], a1_rows: Sequence[Mapping], *, arm: str = ARM_A1) -> list[tuple[str, Mapping, Mapping]]:
    """[(item_id, Twin row, `arm` row)] in item-id order. For `arm` A1 (H3a's paired test) the Twin rows are all arm A3 and every
    row of both holds one and the same `generator` block (batch size aside), with an adapter. For `arm` A1o (descriptive) they are
    all A3 or all A3o, and no A1o row holds a generator. Refused (`ReplayMismatch`, naming ids only) unless each item appears once
    per arm, both arms hold exactly the same item ids, and every pair agrees on the item: question, As-of, Records, kinds and
    manifests."""
    if arm not in (ARM_A1, ARM_A1O):
        raise ReplayMismatch(f"the persona arms are {ARM_A1} and {ARM_A1O}, not {arm}")
    if not twin_rows:
        raise ReplayMismatch(f"expected the results of one Twin arm ({' or '.join(TWIN_ARMS)})")
    twin_name = twin_arm_of(twin_rows)
    if arm == ARM_A1 and twin_name != ARM_A3:
        raise ReplayMismatch(f"arm {ARM_A1} runs on A3's model and pairs with {ARM_A3} only, not {twin_name} ({ARM_A1O} is the Claude arm)")
    for rows, want in ((twin_rows, twin_name), (a1_rows, arm)):
        if not rows or any(arm_of(r) != want for r in rows):
            raise ReplayMismatch(f"expected the results of arm {want} only")
        ids = [r["item_id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ReplayMismatch(f"arm {want}: an item appears twice")
    if arm == ARM_A1:
        check_same_model(twin_rows, a1_rows)
    elif any(r.get("generator") for r in a1_rows):
        raise ReplayMismatch(f"arm {ARM_A1O} is Claude's: its rows name a local generator")
    twin, a1 = {r["item_id"]: r for r in twin_rows}, {r["item_id"]: r for r in a1_rows}
    if set(twin) != set(a1):
        only_t, only_a = sorted(set(twin) - set(a1)), sorted(set(a1) - set(twin))
        raise ReplayMismatch(f"the arms hold different items: {len(only_t)} only in {twin_name} {only_t[:3]}, "
                             f"{len(only_a)} only in {arm} {only_a[:3]}")
    for item_id in sorted(twin):
        t, a = twin[item_id], a1[item_id]
        differ = [f for f in PAIRED_FIELDS if t.get(f) != a.get(f)]
        if differ:
            raise ReplayMismatch(f"item {item_id}: the arms replayed it differently ({', '.join(differ)})")
    return [(i, twin[i], a1[i]) for i in sorted(twin)]


def check_same_model(a3_rows: Sequence[Mapping], a1_rows: Sequence[Mapping]) -> None:
    """Every A3 and A1 row was made by one base model (and revision), one adapter, one decoding and one prompt template: the
    `generator` blocks are equal but for `UNPAIRED_GENERATOR_KEYS`. Refused (`ReplayMismatch`, naming the settings) otherwise, and
    when a row has no block or no adapter."""
    first = None
    for r in [*a3_rows, *a1_rows]:
        gen = {k: v for k, v in (r.get("generator") or {}).items() if k not in UNPAIRED_GENERATOR_KEYS}
        if not gen.get("adapter_sha256"):
            raise ReplayMismatch(f"item {r['item_id']}: a row of arm {arm_of(r)} names no adapter: A3 and A1 are the same "
                                 f"adapter's replies")
        first = first or gen
        differ = sorted(k for k in gen.keys() | first.keys() if gen.get(k) != first.get(k))
        if differ:
            raise ReplayMismatch(f"A3 and A1 were generated differently ({', '.join(differ)}): they cannot be compared")
