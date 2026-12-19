"""One Owner turn (spec §6, S1 and S2 subset): expand, retrieve, generate, claim check, write one twin_turn.

Not built yet and marked where they go: notice and consent (S4), budget and step-down (S5), leak
checks (S4). Style pool (S3): chosen before the conversation is created, so its id is recorded on the
conversation and on every turn.

Claim policy (S2; one regeneration in total per turn, spec §12 item 11):
  * a failed claim -> regenerate once, naming the failed claims; still failing -> the in-character
    dodge line replaces the reply (`guard_outcome` 'dodged');
  * a Commitment (in the reply that would be shown) -> the per-Owner deferral line replaces the
    reply and no regeneration is spent on it (`guard_outcome` 'deferred');
  * otherwise the reply is shown as generated: 'ok', or 'regenerated' if the retry produced it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from ..store.database import Database
from ..store.twin_log import FailureRow, TurnRecord
from .caller import Caller
from .claimcheck import ClaimChecker, ClaimExtractor
from .config import OwnerConfig
from .errors import ConversationNotFound
from .expand import QueryExpander
from .generate import Generation, Generator
from .guard import CallRecord, Evaluation, evaluate
from .pricing import Usage, cost_usd
from .prompts import (BundledPromptTemplates, fill, render_evidence, render_record_line, render_style, system_blocks,
                      user_block)
from .seams import PromptTemplates
from .stylepool import RecordStylePool, relationship_of
from .telemetry import log_event

RETRIEVE_K = 8


@dataclass(frozen=True)
class AskResult:
    conversation_id: str
    reply: str
    evidence_ids: tuple[bytes, ...]
    blocked: bool = False


def _usage_dict(usage: Usage, cost: float) -> dict:
    return {"input_tokens": usage.input_tokens, "cached_tokens": usage.cache_read_tokens,
            "cache_creation_tokens": usage.cache_creation_tokens, "output_tokens": usage.output_tokens, "cost_usd": cost}


def usage_summary(calls: list[CallRecord]) -> dict:
    """Totals over every model call of the turn, plus each call's own figures in order."""
    detail = [{"purpose": c.purpose, "model": c.model} | _usage_dict(c.usage, cost_usd(c.model, c.usage)) for c in calls]
    total = {k: sum(d[k] for d in detail) for k in ("input_tokens", "cached_tokens", "cache_creation_tokens", "output_tokens")}
    cost = round(sum(d["cost_usd"] for d in detail), 8)
    return total | {"cost_usd": cost, "total_cost_usd": cost, "calls": detail}


def _claim_rows(ev: Evaluation) -> list[FailureRow]:
    return [FailureRow("claim_check", c.reason, c.record_ids) for c in ev.failed]


class AskService:
    def __init__(self, *, config: OwnerConfig, database: Database, embedder, expander: QueryExpander, generator: Generator,
                 checker: ClaimChecker, extractor: ClaimExtractor | None = None,
                 templates: PromptTemplates | None = None, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 k: int = RETRIEVE_K, frozen=None):
        """`frozen` is the frozen test set (`FrozenTestSet`) once the freeze addendum exists;
        retrieval then leaves its exchanges out. None before the freeze (Owner testing only).
        `extractor` is required when `config.extract_untagged_claims` is on, and unused otherwise."""
        if config.extract_untagged_claims and extractor is None:
            raise ValueError("config.extract_untagged_claims is on but no claim extractor was given")
        self.config, self.database, self.embedder, self.frozen = config, database, embedder, frozen
        self.expander, self.generator, self.clock, self.k = expander, generator, clock, k
        self.checker = checker
        self.extractor = extractor if config.extract_untagged_claims else None
        self.templates = templates or BundledPromptTemplates()

    def ask(self, caller: Caller, conversation_id: str | None, message: str, as_of: datetime | None,
            relationship: str | None = None) -> AskResult:
        """`relationship` is an Owner chat's chosen relationship class (a value of the config's
        `relationship_classes`); a continued conversation keeps the one its pool id names."""
        t0 = time.perf_counter()
        stages: dict[str, float] = {}

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            stages[name] = round((now - since) * 1000, 1)
            return now

        with self.database.session() as conn:
            records, turns = self.database.owner_stores(conn, self.config.owner_id, self.embedder, self.frozen)
            pools = RecordStylePool(records, self.config)
            if conversation_id is None:
                effective = as_of or self.clock()
                pool = pools.choose(caller, effective, relationship=relationship)
                cid, history = turns.create_conversation(caller, as_of=effective, notice_version=self.config.notice_version,
                                                         style_pool_id=pool.pool_id), []
            else:
                conv = turns.get_conversation(caller, conversation_id)
                if conv is None:
                    raise ConversationNotFound(conversation_id)
                cid, effective = conv.id, as_of or conv.as_of
                history = turns.prior_turns(caller, cid)
                pool = pools.choose(caller, effective, relationship=relationship or relationship_of(conv.style_pool_id or ""))
            t = lap("conversation_ms", t0)

            expansion = self.expander.expand(message)
            t = lap("expand_ms", t)
            query = f"{message} {expansion.text}".strip()
            units = records.retrieve(caller, query, effective, self.k)
            t = lap("retrieve_ms", t)

            template = self.templates.get(self.config.owner_id, "system")
            messages = [m for p in history for m in ({"role": "user", "content": p.user_message},
                                                      {"role": "assistant", "content": p.reply_text})]
            evidence_block = render_evidence(units, self.config)
            messages.append({"role": "user", "content": user_block(message, evidence_block.text, effective)})
            style_text = render_style(pool, self.templates.get(self.config.owner_id, "style"),
                                      self.templates.get(self.config.owner_id, "language"), self.config)
            system = system_blocks(template, self.config, style_text)
            calls = [CallRecord("expansion", expansion.model, expansion.usage)] if expansion.model else []

            def attempt(msgs) -> tuple[Generation, Evaluation]:
                gen = self.generator.generate(system, msgs, model=self.config.generation_model)
                calls.append(CallRecord("generation", gen.model, gen.usage))
                ev = evaluate(gen.contract, labels=evidence_block.labels, load=lambda ids: records.load_records(caller, ids, effective),
                              render=lambda ln: render_record_line(ln, self.config), checker=self.checker, extractor=self.extractor)
                calls.extend(ev.calls)
                return gen, ev

            gen, ev = attempt(messages)
            failures: list[FailureRow] = []
            regenerations = 0
            if ev.failed:  # the one regeneration of the turn, naming what failed
                failures += _claim_rows(ev) + [FailureRow("regeneration", "claims")]
                failures += [FailureRow("commitment", "regenerated") for _ in ev.commitments]
                retry = fill(self.templates.get(self.config.owner_id, "retry"), self.config,
                             failed_claims="\n".join(f"- {c.text}" for c in ev.failed))
                retry_messages = messages[:-1] + [{"role": "user", "content": messages[-1]["content"] + "\n\n" + retry}]
                gen, ev = attempt(retry_messages)
                regenerations = 1
            if ev.failed:
                failures += _claim_rows(ev) + [FailureRow("dodge", "claims")]
                reply, guard = fill(self.templates.get(self.config.owner_id, "dodge"), self.config), "dodged"
            elif ev.commitments:
                failures += [FailureRow("commitment", "deferred") for _ in ev.commitments]
                reply, guard = fill(self.templates.get(self.config.owner_id, "deferral"), self.config), "deferred"
            else:
                reply, guard = gen.reply, "regenerated" if regenerations else "ok"
            t = lap("generate_ms", t)

            evidence = tuple(dict.fromkeys(ln.record_id for u in units for ln in u.lines))
            usage = usage_summary(calls)
            turn_id, turn_index = turns.write_turn(caller, TurnRecord(
                conversation_id=cid, user_message=message, as_of=effective, rendered_prompt=gen.rendered_prompt,
                template_sha=template.sha256, evidence_ids=evidence, expanded_query=expansion.text, reply_text=reply,
                model_id=gen.model, params=gen.params, usage=usage, style_pool_id=pool.pool_id, guard_outcome=guard, regenerations=regenerations,
                claims=[{"text": c.text, "record_ids": [evidence_block.labels[x].hex() if x in evidence_block.labels else x for x in c.cited],
                         "source": c.source}
                        for c in ev.claims],
                commitments=list(ev.commitments),
                claim_check=[{"index": n, "passed": c.passed, "reason": c.reason} for n, c in enumerate(ev.claims)],
                failures=failures))
            lap("write_ms", t)

        by_purpose = lambda p: sum(1 for c in calls if c.purpose == p)  # noqa: E731
        log_event("ask_turn", conversation_id=cid, turn_id=turn_id, turn_index=turn_index, model=gen.model,
                  latency_ms=round((time.perf_counter() - t0) * 1000, 1), **stages, n_units=len(units), n_evidence=len(evidence),
                  input_tokens=gen.usage.input_tokens, cache_read_tokens=gen.usage.cache_read_tokens,
                  cache_creation_tokens=gen.usage.cache_creation_tokens, output_tokens=gen.usage.output_tokens,
                  expansion_input_tokens=expansion.usage.input_tokens, expansion_output_tokens=expansion.usage.output_tokens,
                  style_pool_id=pool.pool_id, n_style_examples=len(pool.examples), guard_outcome=guard,
                  regenerations=regenerations, n_claims=len(ev.claims), n_claims_failed=len(ev.failed),
                  n_commitments=len(ev.commitments), generation_calls=by_purpose("generation"),
                  checker_calls=by_purpose("claim_check"), extractor_calls=by_purpose("extraction"),
                  cost_usd=usage["total_cost_usd"])
        return AskResult(cid, reply, evidence)
