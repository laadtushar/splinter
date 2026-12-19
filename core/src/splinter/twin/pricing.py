"""Token usage and cost, with every price in one table (spec §9).

Per-MTok prices in USD. Cached reads and cache writes are multiples of the model's input price,
per Anthropic's prompt-caching documentation: a cache read costs 0.1x input and a 5-minute cache
write 1.25x input [Likely: from the documented multipliers, not re-fetched when this was written;
change the two constants here if the docs differ]. Nothing else in the code holds a price.
"""

from __future__ import annotations

from dataclasses import dataclass

CACHE_READ_MULTIPLIER = 0.10
CACHE_WRITE_MULTIPLIER = 1.25  # the default 5-minute cache; cache_control {"type": "ephemeral"}


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float


PRICES_USD_PER_MTOK: dict[str, ModelPrice] = {
    "claude-opus-5-5": ModelPrice(4.00, 20.00),
    "claude-haiku-5-5": ModelPrice(0.10, 0.50),
}


class UnknownModelPrice(KeyError):
    pass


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


def cost_usd(model: str, usage: Usage) -> float:
    try:
        p = PRICES_USD_PER_MTOK[model]
    except KeyError:
        raise UnknownModelPrice(model) from None
    per_token_in = p.input_per_mtok / 1_000_000
    total = (
        usage.input_tokens * per_token_in
        + usage.cache_read_tokens * per_token_in * CACHE_READ_MULTIPLIER
        + usage.cache_creation_tokens * per_token_in * CACHE_WRITE_MULTIPLIER
        + usage.output_tokens * p.output_per_mtok / 1_000_000
    )
    return round(total, 8)
