"""S1: the pure retrieval rules (recency, empty media, fusion) and pricing; no database needed."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from splinter.store.retrieval import (RECENCY_FLOOR, RECENCY_HALF_LIFE_DAYS, is_empty_media, query_tokens, rank_candidates,
                                      recency_weight)
from splinter.twin.expand import clean_expansion
from splinter.twin.pricing import ModelPrice, PRICES_USD_PER_MTOK, UnknownModelPrice, Usage, cost_usd

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_recency_weight_formula():
    assert recency_weight(0) == 1.0
    assert recency_weight(RECENCY_HALF_LIFE_DAYS) == pytest.approx((1 + RECENCY_FLOOR) / 2)
    assert recency_weight(10_000) == pytest.approx(RECENCY_FLOOR, abs=1e-6)
    assert recency_weight(-5) == 1.0  # clamped: nothing is newer than As-of
    ages = [0, 1, 30, 180, 365, 3650]
    weights = [recency_weight(a) for a in ages]
    assert weights == sorted(weights, reverse=True) and all(RECENCY_FLOOR <= w <= 1 for w in weights)
    assert recency_weight(100, half_life_days=50, floor=0.0) == pytest.approx(0.25)
    for bad in ({"half_life_days": 0}, {"floor": 1.5}, {"floor": -0.1}):
        with pytest.raises(ValueError):
            recency_weight(1, **bad)


def test_rank_candidates_fuses_then_weights_by_recency():
    old, new = NOW - timedelta(days=900), NOW - timedelta(days=1)
    # two candidates tied by fusion (each first in one leg): the newer one wins on recency
    assert [i for i, _ in rank_candidates([[0, 1], [1, 0]], [old, new], NOW)] == [1, 0]
    # a clearly better match beats a newer one: recency can erase at most half of a fused score
    ranking = list(range(80))
    dates = [old] * 79 + [new]
    assert rank_candidates([ranking], dates, NOW)[0][0] == 0
    assert rank_candidates([], [], NOW) == []


def test_empty_media_detection():
    for empty in ("", "   ", "\u200e", "<Media omitted>", "<attached: IMG-0001.jpg>", "image omitted"):
        assert is_empty_media(empty), empty
    for real in ("ok", "attached the file", "haan bhai", "👍"):
        assert not is_empty_media(real), real


def test_query_tokens_are_distinct_ordered_words():
    assert query_tokens("Kal call karna, kal!  a 7 pm") == ["kal", "call", "karna", "7", "pm"]
    assert query_tokens("") == []
    assert len(query_tokens(" ".join(f"w{i}" for i in range(200)))) == 48


def test_clean_expansion_never_returns_devanagari():
    assert clean_expansion("dentist दाँत का डॉक्टर appointment") == "dentist appointment"
    assert clean_expansion("  plain   words \n") == "plain words"
    assert clean_expansion("कुछ भी") == ""


def test_cost_uses_the_one_price_table_with_per_model_cache_prices():
    # Anthropic's pricing page, 2026-12-19: Opus 5.5 cache hits are 0.05x input, Haiku 5.5 0.1x
    assert PRICES_USD_PER_MTOK["claude-opus-5-5"] == ModelPrice(4.0, 20.0, 5.0, 0.20)
    assert PRICES_USD_PER_MTOK["claude-fable-5-2"] == ModelPrice(8.0, 40.0, 10.0, 0.20)
    assert PRICES_USD_PER_MTOK["claude-haiku-5-5"] == ModelPrice(0.10, 0.50, 0.125, 0.01)
    assert cost_usd("claude-opus-5-5", Usage(input_tokens=1_000_000)) == pytest.approx(4.0)
    assert cost_usd("claude-opus-5-5", Usage(output_tokens=1_000_000)) == pytest.approx(20.0)
    assert cost_usd("claude-opus-5-5", Usage(cache_read_tokens=1_000_000)) == pytest.approx(0.2)
    assert cost_usd("claude-opus-5-5", Usage(cache_creation_tokens=1_000_000)) == pytest.approx(5.0)
    assert cost_usd("claude-haiku-5-5", Usage(cache_read_tokens=1_000_000)) == pytest.approx(0.01)
    assert cost_usd("claude-haiku-5-5", Usage(100, 0, 0, 20)) == pytest.approx(100 * 0.1e-6 + 20 * 0.5e-6)
    with pytest.raises(UnknownModelPrice):
        cost_usd("claude-unknown", Usage())
