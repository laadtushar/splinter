"""S9 acceptance 4: API-hosted embeddings are used only if the self-hosted models lose and the terms question (spec
Open question 7) is settled. Config validation refuses `hosting = "api"` without both, and no API client exists to
build even with both. No database, no model."""

from __future__ import annotations

import tomllib

import pytest

from splinter.store.embedding import ApiEmbeddingsRefused, embedder_for, run_embedding_job
from splinter.twin.config import OwnerConfig, OwnerConfigError

from twin_fixtures import CONFIG_DIR, OWNER_A

SHA = "ab" * 32


def config_with(**embedding):
    raw = tomllib.loads((CONFIG_DIR / f"{OWNER_A}.toml").read_text(encoding="utf-8"))
    raw["embedding"] = {**raw.get("embedding", {}), **embedding}
    return OwnerConfig._from_dict(OWNER_A, raw, "test.toml")


def test_self_hosted_is_the_default_and_builds_the_configured_model():
    cfg = OwnerConfig.load(OWNER_A, config_dir=CONFIG_DIR)
    assert cfg.embed_hosting == "self_hosted"
    assert embedder_for(cfg, factory=lambda m: ("built", m)) == ("built", cfg.embed_model)


@pytest.mark.parametrize("extra, missing", [
    ({}, "api_terms_settled"),
    ({"api_terms_settled": "decision 2027-01-02"}, "api_selection_report_sha256"),
    ({"api_selection_report_sha256": SHA}, "api_terms_settled"),
    ({"api_terms_settled": "   ", "api_selection_report_sha256": SHA}, "api_terms_settled"),
    ({"api_terms_settled": "decision 2027-01-02", "api_selection_report_sha256": "not-a-sha"}, "api_selection_report_sha256"),
])
def test_api_hosting_is_refused_unless_both_conditions_are_on_file(extra, missing):
    with pytest.raises(OwnerConfigError, match=missing):
        config_with(hosting="api", **extra)


def test_an_unknown_hosting_value_is_refused():
    with pytest.raises(OwnerConfigError, match="hosting"):
        config_with(hosting="cloud")


def test_even_a_settled_api_config_builds_no_api_client():
    cfg = config_with(hosting="api", api_terms_settled="decision 2027-01-02", api_selection_report_sha256=SHA)
    built = []
    with pytest.raises(ApiEmbeddingsRefused):
        embedder_for(cfg, factory=lambda m: built.append(m))
    with pytest.raises(ApiEmbeddingsRefused):
        run_embedding_job(None, cfg, embedder_factory=lambda m: built.append(m))  # refused before any database work
    assert built == []


def test_the_selection_bench_has_no_api_candidate():
    from splinter.eval.retrieval_bench import MODEL_PREFIXES
    from splinter.eval.retrieval_select import S9_MODELS

    assert set(S9_MODELS) <= set(MODEL_PREFIXES)  # local sentence-transformers models only
