"""Token usage and cost, with every price in one table (spec §9).

Per-MTok prices in USD from Anthropic's pricing page
(https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-19; re-read in S5 and
unchanged) [Certain]. Opus 5.5 $4 in / $20 out / $5 cache write / $0.20 cache read; Sonnet 5.5 $2 / $10 /
$2.50 / $0.10 (cache read is 0.05x input for both); Haiku 5.5 $0.10 / $0.50 / $0.125 / $0.01. The cache
read price differs by model (0.025x to 0.1x input; Opus 5.5 is 0.05x, Haiku 5.5 0.1x), so each
model carries its own cache prices rather than one shared multiplier. Cache writes are the default
5-minute cache (`cache_control {"type": "ephemeral"}`), 1.25x input. Fable 5.2 (the judge panel's second reader,
`privacy/judge.py`) is $8 / $40 / $10 / $0.20, from the same page, read 2026-12-22. Haiku 5.5 charges more for
prompts over 100,000 tokens; query expansion never comes near that, so only the lower tier is
here. Nothing else in the code holds a price.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float
    cache_write_5m_per_mtok: float
    cache_read_per_mtok: float


PRICES_USD_PER_MTOK: dict[str, ModelPrice] = {
    "claude-opus-5-5": ModelPrice(4.00, 20.00, 5.00, 0.20),
    "claude-fable-5-2": ModelPrice(8.00, 40.00, 10.00, 0.20),
    "claude-sonnet-5-5": ModelPrice(2.00, 10.00, 2.50, 0.10),  # the step-down model (S5)
    "claude-haiku-5-5": ModelPrice(0.10, 0.50, 0.125, 0.01),  # prompts up to 100,000 tokens
}


class UnknownModelPrice(KeyError):
    pass


LOCAL_MODEL_PREFIX = "local:"  # a model run on the Owner's own hardware (`voice.generate`): it bills nothing


@dataclass(frozen=True)
class Usage:
    """Billable tokens of one model call. `input_tokens` excludes cached tokens (the API reports
    cache reads and cache writes in their own fields)."""

    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0

    @classmethod
    def from_api(cls, usage) -> Usage:
        """From an Anthropic `Usage` object (or anything with the same attributes)."""
        return cls(
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            cache_read_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            cache_creation_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        )


@dataclass(frozen=True)
class CallRecord:
    purpose: str  # generation | claim_check | extraction | sensitive_check
    model: str
    usage: Usage


def worst_case_usage(max_tokens: int, *texts: str) -> Usage:
    """An upper bound on one call's tokens: a token is at least one byte, plus room for the schema and framing, and every
    output token the cap allows (thinking counts toward it)."""
    return Usage(input_tokens=sum(len(t.encode("utf-8")) for t in texts) + 2000, output_tokens=max_tokens)


def cost_usd(model: str, usage: Usage) -> float:
    if model.startswith(LOCAL_MODEL_PREFIX):
        return 0.0
    try:
        p = PRICES_USD_PER_MTOK[model]
    except KeyError:
        raise UnknownModelPrice(model) from None
    total = (
        usage.input_tokens * p.input_per_mtok
        + usage.cache_read_tokens * p.cache_read_per_mtok
        + usage.cache_creation_tokens * p.cache_write_5m_per_mtok
        + usage.output_tokens * p.output_per_mtok
    ) / 1_000_000
    return round(total, 8)
