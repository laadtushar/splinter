"""OwnerConfig.load and the seam interfaces (spec §3.1). No database needed."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from splinter.learners import Learner
from splinter.twin.config import DEFAULT_EMBED_MODEL, ENV_DIR, OwnerConfig, OwnerConfigError, long_date
from splinter.twin.prompts import BundledPromptTemplates
from splinter.twin.seams import BehaviourGuidance, NoOpLearner

# This file tests the loader against the two named synthetic files, so it uses their fixed ids, not the
# swappable OWNER_A/OWNER_B of the Owner under test.
from twin_fixtures import CONFIG_DIR, SYNTHETIC_A as OWNER_A, SYNTHETIC_B as OWNER_B


def test_two_synthetic_owners_load_with_their_own_values():
    a, b = OwnerConfig.load(OWNER_A, config_dir=CONFIG_DIR), OwnerConfig.load(OWNER_B, config_dir=CONFIG_DIR)
    assert (a.owner_id, b.owner_id) == (OWNER_A, OWNER_B)
    assert a.contact_email != b.contact_email and a.name_list != b.name_list
    assert (a.monthly_ceiling_usd, b.monthly_ceiling_usd) == (75.0, 40.0)
    assert a.embed_targets == ("unit",) and b.embed_targets == ("unit", "record")
    assert a.embed_model == DEFAULT_EMBED_MODEL  # bge-m3 until S9


def test_the_last_day_is_written_out_without_the_machines_locale():
    assert long_date("2028-12-31") == "31 December 2028" and long_date("2029-03-01") == "1 March 2029"


def test_directory_from_environment(monkeypatch):
    monkeypatch.setenv(ENV_DIR, str(CONFIG_DIR))
    assert OwnerConfig.load(OWNER_A).owner_id == OWNER_A


def test_unknown_owner_and_missing_directory_are_clear_errors(monkeypatch):
    monkeypatch.delenv(ENV_DIR, raising=False)
    with pytest.raises(OwnerConfigError, match="no config for owner"):
        OwnerConfig.load("00000000-0000-4000-8000-0000000000ff", config_dir=CONFIG_DIR)
    with pytest.raises(OwnerConfigError, match=ENV_DIR):
        OwnerConfig.load(OWNER_A)
    with pytest.raises(OwnerConfigError, match="UUID"):
        OwnerConfig.load("not-a-uuid", config_dir=CONFIG_DIR)


def test_file_for_another_owner_is_refused(tmp_path):
    (tmp_path / f"{OWNER_A}.toml").write_text((CONFIG_DIR / f"{OWNER_B}.toml").read_text())
    with pytest.raises(OwnerConfigError, match="does not match"):
        OwnerConfig.load(OWNER_A, config_dir=tmp_path)


@pytest.mark.parametrize("edit, message", [
    (("monthly_ceiling_usd = 75.0", "monthly_ceiling_usd = 0"), "positive"),
    (("step_down_at = 0.8", "step_down_at = 1.5"), "fractions"),
    (("grantee_daily_turns = 40", "grantee_daily_turns = 0"), "at least 1"),
    (('targets = ["unit"]', 'targets = ["chunk"]'), "targets"),
    (("1111111111111111111111111111111111111111111111111111111111111111", "xyz"), "sha256"),
    (("[budget]", "[nothing]"), "missing"),
    (('study_ends = "2028-12-31"', ""), "missing \\[notice\\] study_ends"),
    (('study_ends = "2028-12-31"', 'study_ends = "31 December 2028"'), "ISO date"),
    (('study_ends = "2028-12-31"', 'study_ends = "20281231"'), "ISO date"),
    (('study_ends = "2028-12-31"', 'study_ends = "2028-02-30"'), "ISO date"),
    (('study_ends = "2028-12-31"', "study_ends = 2028-12-31"), "ISO date"),
])
def test_invalid_config_is_rejected(tmp_path, edit, message):
    text = (CONFIG_DIR / f"{OWNER_A}.toml").read_text()
    assert edit[0] in text
    (tmp_path / f"{OWNER_A}.toml").write_text(text.replace(*edit))
    with pytest.raises(OwnerConfigError, match=message):
        OwnerConfig.load(OWNER_A, config_dir=tmp_path)


def test_behaviour_guidance_is_the_learner_seam_with_a_noop_adapter():
    assert BehaviourGuidance is Learner
    adapter = NoOpLearner()
    assert isinstance(adapter, Learner)
    adapter.observe(OWNER_A, [])
    g = adapter.guidance(OWNER_A, datetime(2024, 1, 1, tzinfo=timezone.utc), None, "hello")
    assert (g.text, g.cited) == ("", ())


def test_every_notice_names_the_companies_that_hold_or_read_the_data():
    """The accounts a stack needs, plus GitHub for the backups. The rating page calls no model, so its notice leaves Anthropic out."""
    guide = (Path(__file__).parents[2] / "deploy" / "README.md").read_text(encoding="utf-8")
    accounts = re.sub(r" \([^)]*\)", "", re.search(r"^- Accounts: (.*)\.$", guide, re.M)[1]).split(", ")
    companies = {*accounts, "GitHub"}
    assert {"Supabase", "Anthropic"} < companies
    rating = BundledPromptTemplates().get(OWNER_A, "rating_notice").text
    assert {c for c in companies if c not in rating} == {"Anthropic"}
    for owner in (OWNER_A, OWNER_B):
        template = OwnerConfig.load(owner, config_dir=CONFIG_DIR).notice_template
        assert not {c for c in companies if c not in template}, owner
