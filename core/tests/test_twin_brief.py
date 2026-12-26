"""The Self-model brief in the Twin and its loader (`twin.brief`, `prompts.system_blocks`): the sealed text joins the system
prompt behind the same function A1 calls, and its hash is recorded on every turn. Synthetic data; no network."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pytest

from splinter.twin import brief as tb
from splinter.twin.prompts import BundledPromptTemplates, render_brief, system_blocks
from twin_ask_fixtures import config
from twin_fixtures import OWNER_NAME

TEXT = "Values: they are plain-spoken.\nManner: short and dry."
T = "2025-06"


def seal(tmp_path, text=TEXT, t=T, mode=0o600):
    path = tmp_path / "brief.txt"
    path.write_text(text, encoding="utf-8")
    sha = tb.text_sha256(text)
    tb.meta_path(path).write_text(json.dumps({"format": tb.FORMAT, "brief_sha256": sha, "t": t}), encoding="utf-8")
    os.chmod(path, mode)
    return path, sha


def when(y, m=1, d=1):
    return datetime(y, m, d, tzinfo=timezone.utc)


def test_the_loader_returns_the_sealed_text_and_cutoff_and_refuses_what_is_not_sealed(tmp_path):
    path, sha = seal(tmp_path)
    b = tb.load_brief(path, sha)
    assert (b.text, b.sha256, b.t, b.cutoff) == (TEXT, sha, T, when(2025, 6))
    for bad in ("", "x" * 63, "G" * 64, "0" * 64):
        with pytest.raises(tb.BriefError):
            tb.load_brief(path, bad)
    with pytest.raises(tb.BriefError, match="cannot be read"):
        tb.load_brief(tmp_path / "missing.txt", sha)
    os.chmod(path, 0o644)
    with pytest.raises(tb.BriefError, match="mode 600"):
        tb.load_brief(path, sha)


def test_the_brief_applies_only_as_of_its_cutoff_and_a_turn_before_it_gets_none(tmp_path):
    path, sha = seal(tmp_path)
    b = tb.load_brief(path, sha)
    assert not b.applies_to(when(2025, 5, 31)) and b.applies_to(when(2025, 6, 1)) and b.applies_to(when(2026))
    assert b.applies_to(datetime(2026, 1, 1))  # a naive time is read as UTC
    assert tb.brief_for(b, when(2026)) is b and tb.brief_for(b, when(2025, 1)) is None and tb.brief_for(None, when(2026)) is None


def test_a_service_is_configured_from_two_variables_and_does_not_start_on_a_wrong_one(tmp_path):
    path, sha = seal(tmp_path)
    assert tb.brief_from_env({}) is None
    assert tb.brief_from_env({tb.ENV_PATH: str(path), tb.ENV_SHA: sha}).sha256 == sha
    for env in ({tb.ENV_PATH: str(path)}, {tb.ENV_PATH: str(path), tb.ENV_SHA: "0" * 64}):
        with pytest.raises(tb.BriefError):
            tb.brief_from_env(env)


def test_params_carry_the_hash_when_a_brief_is_configured_and_are_untouched_when_not(tmp_path):
    path, sha = seal(tmp_path)
    b = tb.load_brief(path, sha)
    base = {"max_tokens": 1}
    assert tb.with_brief_params(base, None, None) == base
    assert tb.with_brief_params(base, b, b) == {"max_tokens": 1, tb.PARAM_KEY: sha}
    assert tb.with_brief_params(base, b, None) == {"max_tokens": 1, tb.PARAM_KEY: None} and base == {"max_tokens": 1}


def test_the_brief_block_sits_between_the_persona_and_the_style_blocks_and_says_it_is_no_source_of_facts(tmp_path):
    path, sha = seal(tmp_path)
    b, cfg, templates = tb.load_brief(path, sha), config(), BundledPromptTemplates()
    text = render_brief(b, templates.get(cfg.owner_id, "brief"), cfg)
    assert TEXT in text and OWNER_NAME in text and T in text and "{owner_name}" not in text and "{cutoff}" not in text and "{brief}" not in text
    assert "never state anything in it as a fact" in text.lower() and "Records in the evidence are the only support" in text
    persona = templates.get(cfg.owner_id, "system")
    blocks = system_blocks(persona, cfg, "STYLE", text)
    assert [x["text"] for x in blocks][1:] == [text, "STYLE"] and len(blocks) == 3
    assert all(x["cache_control"] == {"type": "ephemeral"} for x in blocks)
    assert system_blocks(persona, cfg, "STYLE") == [blocks[0], blocks[2]]  # no brief: exactly the blocks as before
    assert system_blocks(persona, cfg) == [blocks[0]]


# --- through the service (Postgres) ------------------------------------------------------------------------------

psycopg = pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="needs the `serve` extra")
pytest.importorskip("jwt", reason="needs the `serve` extra")
from pg_harness import claims as jwt_claims  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from splinter.twin.claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker  # noqa: E402
from splinter.twin.expand import HaikuQueryExpander  # noqa: E402
from splinter.twin.generate import ClaudeGenerator  # noqa: E402
from twin_ask_fixtures import FakeAnthropic  # noqa: E402
from twin_fixtures import OWNER_A, FakeEmbedder, synthetic_records  # noqa: E402

CALLER_A = OwnerCaller(OWNER_A, jwt_claims(OWNER_A))


def service(db_url, client, brief):
    return AskService(config=config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)), embedder=FakeEmbedder(),
                      expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client), checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client),
                      extractor=HaikuClaimExtractor(client), brief=brief)


@pytest.fixture()
def seeded(db_url):
    embedder = FakeEmbedder()
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=embedder)
        store.write_records(synthetic_records(1))
        store.build_index(embedder)
    return db_url


def params(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        return [r[0] for r in c.execute("select params from twin.twin_turn order by turn_index").fetchall()]


@pytest.mark.needs_pgvector_08
def test_every_turn_carries_the_brief_and_records_its_hash(seeded, tmp_path):
    path, sha = seal(tmp_path)
    client = FakeAnthropic()
    svc = service(seeded, client, tb.load_brief(path, sha))
    first = svc.ask(CALLER_A, None, "kal ka plan kya hai?", when(2026))
    svc.ask(CALLER_A, first.conversation_id, "doosra sawal", None)
    gens = client.of("generation")
    assert len(gens) == 2
    for g in gens:  # the sealed text, in its own cached block after the persona and before the style block
        assert [b["text"] for b in g["system"] if TEXT in b["text"]] and sum(TEXT in b["text"] for b in g["system"]) == 1
        assert g["system"][1]["text"].startswith("Below is a description of how") and len(g["system"]) == 3
    assert json.dumps(gens[0]["system"]) == json.dumps(gens[1]["system"])  # byte-stable across the conversation's turns
    assert [p[tb.PARAM_KEY] for p in params(seeded)] == [sha, sha]


@pytest.mark.needs_pgvector_08
def test_a_turn_as_of_before_the_cutoff_gets_no_brief_and_a_null_hash(seeded, tmp_path):
    path, sha = seal(tmp_path)
    client = FakeAnthropic()
    svc = service(seeded, client, tb.load_brief(path, sha))
    svc.ask(CALLER_A, None, "hi", when(2025, 1))
    assert not any(TEXT in b["text"] for b in client.of("generation")[0]["system"])
    assert [p[tb.PARAM_KEY] for p in params(seeded)] == [None]


@pytest.mark.needs_pgvector_08
def test_without_a_brief_the_prompt_and_params_are_what_they_always_were(seeded):
    client = FakeAnthropic()
    service(seeded, client, None).ask(CALLER_A, None, "hi", when(2026))
    assert len(client.of("generation")[0]["system"]) == 2 and all(tb.PARAM_KEY not in p for p in params(seeded))


def test_the_live_service_and_the_replay_service_read_the_brief_from_the_same_two_variables():
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "splinter"
    for rel in ("twin/serve.py", "eval/replay.py"):
        assert "brief=brief_from_env(os.environ)" in (src / rel).read_text(encoding="utf-8"), rel
