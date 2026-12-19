"""One Owner turn (spec §6, S1 subset): expand, retrieve, generate, write one twin_turn.

Not built yet and marked where they go: notice and consent (S4), budget and step-down (S5), style
pool (S3), claim check and leak checks (S2). `guard_outcome` is always 'ok' here.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from ..store.database import Database
from ..store.twin_log import TurnRecord
from .caller import Caller
from .config import OwnerConfig
from .errors import ConversationNotFound
from .expand import QueryExpander
from .generate import Generator
from .pricing import Usage, cost_usd
from .prompts import BundledPromptTemplates, render_evidence, system_blocks, user_block
from .seams import PromptTemplates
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


class AskService:
    def __init__(self, *, config: OwnerConfig, database: Database, embedder, expander: QueryExpander, generator: Generator,
                 templates: PromptTemplates | None = None, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 k: int = RETRIEVE_K, frozen=None):
        """`frozen` is the frozen test set (`FrozenTestSet`) once the freeze addendum exists;
        retrieval then leaves its exchanges out. None before the freeze (Owner testing only)."""
        self.config, self.database, self.embedder, self.frozen = config, database, embedder, frozen
        self.expander, self.generator, self.clock, self.k = expander, generator, clock, k
        self.templates = templates or BundledPromptTemplates()

    def ask(self, caller: Caller, conversation_id: str | None, message: str, as_of: datetime | None) -> AskResult:
        t0 = time.perf_counter()
        stages: dict[str, float] = {}

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            stages[name] = round((now - since) * 1000, 1)
            return now

        with self.database.session() as conn:
            records, turns = self.database.owner_stores(conn, self.config.owner_id, self.embedder, self.frozen)
            if conversation_id is None:
                effective = as_of or self.clock()
                cid, history = turns.create_conversation(caller, as_of=effective, notice_version=self.config.notice_version), []
            else:
                conv = turns.get_conversation(caller, conversation_id)
                if conv is None:
                    raise ConversationNotFound(conversation_id)
                cid, effective = conv.id, as_of or conv.as_of
                history = turns.prior_turns(caller, cid)
            t = lap("conversation_ms", t0)

            expansion = self.expander.expand(message)
            t = lap("expand_ms", t)
            query = f"{message} {expansion.text}".strip()
            units = records.retrieve(caller, query, effective, self.k)
            t = lap("retrieve_ms", t)

            template = self.templates.get(self.config.owner_id, "system")
            messages = [m for p in history for m in ({"role": "user", "content": p.user_message},
                                                      {"role": "assistant", "content": p.reply_text})]
            messages.append({"role": "user", "content": user_block(message, render_evidence(units, self.config), effective)})
            gen = self.generator.generate(system_blocks(template, self.config), messages, model=self.config.generation_model)
            t = lap("generate_ms", t)

            evidence = tuple(dict.fromkeys(ln.record_id for u in units for ln in u.lines))
            gen_cost, exp_cost = cost_usd(gen.model, gen.usage), (cost_usd(expansion.model, expansion.usage) if expansion.model else 0.0)
            usage = _usage_dict(gen.usage, gen_cost) | {
                "expansion": _usage_dict(expansion.usage, exp_cost) | {"model": expansion.model},
                "total_cost_usd": round(gen_cost + exp_cost, 8)}
            turn_id, turn_index = turns.write_turn(caller, TurnRecord(
                conversation_id=cid, user_message=message, as_of=effective, rendered_prompt=gen.rendered_prompt,
                template_sha=template.sha256, evidence_ids=evidence, expanded_query=expansion.text, reply_text=gen.reply,
                model_id=gen.model, params=gen.params, usage=usage))
            lap("write_ms", t)

        log_event("ask_turn", conversation_id=cid, turn_id=turn_id, turn_index=turn_index, model=gen.model,
                  latency_ms=round((time.perf_counter() - t0) * 1000, 1), **stages, n_units=len(units), n_evidence=len(evidence),
                  input_tokens=gen.usage.input_tokens, cache_read_tokens=gen.usage.cache_read_tokens,
                  cache_creation_tokens=gen.usage.cache_creation_tokens, output_tokens=gen.usage.output_tokens,
                  expansion_input_tokens=expansion.usage.input_tokens, expansion_output_tokens=expansion.usage.output_tokens,
                  cost_usd=usage["total_cost_usd"])
        return AskResult(cid, gen.reply, evidence)
