"""The Hub revision the model selection pinned is the one that loads, and the one every output records.

`[embedding] revision` is passed to the loader; a strict service (`SPLINTER_REQUIRE_EMBEDDING_PIN=1`, set by the Cloud Run deploy)
refuses an unpinned model; `--check-pin` / `--selection-report` refuse a config that is not the report's winner at the report's
revision. Fake factories only: no model is downloaded and no network is used."""

from __future__ import annotations

import json
import re
import tomllib

import pytest

from splinter.store import embedding as emb
from splinter.store.embedding import (PinMismatch, UnpinnedEmbeddingModel, check_pin, embedder_for, served_pair)
from splinter.twin.config import OwnerConfig, OwnerConfigError

from twin_fixtures import CONFIG_DIR, OWNER_A, FakeEmbedder

REV = "a1" * 20
OTHER = "b2" * 20
WINNER = "BAAI/bge-m3"


def config_with(**embedding):
    raw = tomllib.loads((CONFIG_DIR / f"{OWNER_A}.toml").read_text(encoding="utf-8"))
    raw["embedding"] = {**raw.get("embedding", {}), "model": WINNER, **embedding}
    return OwnerConfig._from_dict(OWNER_A, raw, "test.toml")


def report(revision=REV, winner=WINNER):
    return {"decision": {"embed_model": winner}, "models": [{"name": "other/model", "revision": OTHER}, {"name": winner, "revision": revision}]}


@pytest.fixture(autouse=True)
def _not_strict(monkeypatch):
    monkeypatch.delenv(emb.ENV_REQUIRE_PIN, raising=False)


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, model, **kw):
        self.calls.append((model, kw))
        return FakeEmbedder(model)


def test_the_pin_is_read_from_the_config_and_must_be_a_commit():
    assert config_with().embed_revision == ""
    assert config_with(revision=REV).embed_revision == REV
    for bad in ("main", "v1.0", REV.upper(), REV[:12]):
        with pytest.raises(OwnerConfigError, match="revision"):
            config_with(revision=bad)


def test_with_a_pin_the_loader_is_called_with_exactly_that_revision():
    rec = Recorder()
    embedder_for(config_with(revision=REV), factory=rec)
    assert rec.calls == [(WINNER, {"revision": REV})]


def test_without_a_pin_the_loader_is_called_as_before_so_dev_configs_and_old_factories_still_work():
    rec = Recorder()
    embedder_for(config_with(), factory=rec)
    assert rec.calls == [(WINNER, {})]
    assert embedder_for(config_with(), factory=lambda m: ("built", m)) == ("built", WINNER)


def test_the_real_loader_passes_the_revision_to_sentence_transformers(monkeypatch):
    seen = {}

    class Spy:
        def __init__(self, name, **kw):
            seen.update(name=name, **kw)

    monkeypatch.setattr("splinter.eval.retrieval_bench.SentenceTransformerEmbedder", Spy)
    emb.default_embedder(WINNER, revision=REV)
    assert seen == {"name": WINNER, "revision": REV}


@pytest.mark.parametrize("how", ["flag", "env"])
def test_a_strict_service_refuses_an_unpinned_model_and_builds_nothing(monkeypatch, how):
    rec = Recorder()
    if how == "env":
        monkeypatch.setenv(emb.ENV_REQUIRE_PIN, "1")
    with pytest.raises(UnpinnedEmbeddingModel, match="revision"):
        embedder_for(config_with(), factory=rec, **({"strict": True} if how == "flag" else {}))
    assert rec.calls == []


def test_a_strict_service_starts_with_a_pin(monkeypatch):
    monkeypatch.setenv(emb.ENV_REQUIRE_PIN, "1")
    rec = Recorder()
    embedder_for(config_with(revision=REV), factory=rec)
    assert rec.calls == [(WINNER, {"revision": REV})]


def test_the_deploy_turns_the_strict_flag_on_and_the_readme_names_it():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    assert "SPLINTER_REQUIRE_EMBEDDING_PIN=1" in (root / "scripts" / "deploy_owner.sh").read_text(encoding="utf-8")
    assert "`SPLINTER_REQUIRE_EMBEDDING_PIN`" in (root / "deploy" / "README.md").read_text(encoding="utf-8")


def test_check_pin_accepts_the_winner_at_the_selected_revision():
    assert check_pin(config_with(revision=REV), report()) == (WINNER, REV)


@pytest.mark.parametrize("cfg, rep, words", [
    (dict(revision=OTHER), report(), "not the selection's"),
    (dict(), report(), "revision is not set"),
    (dict(revision=REV), report(winner="intfloat/other"), "winner"),
    (dict(revision=REV), report(revision="unpinned"), "did not pin"),
    (dict(revision=REV), {"decision": None, "models": []}, "no winner"),
])
def test_check_pin_refuses_a_config_that_is_not_the_selection(cfg, rep, words):
    with pytest.raises(PinMismatch, match=words):
        check_pin(config_with(**cfg), rep)


def test_served_pair_prefers_what_the_embedder_loaded_then_the_pin_then_unpinned():
    e = FakeEmbedder(WINNER)
    assert served_pair(config_with(), e) == (WINNER, "unpinned")
    assert served_pair(config_with(revision=REV), e) == (WINNER, REV)
    e.revision = OTHER
    assert served_pair(config_with(revision=REV), e) == (WINNER, OTHER)


def test_the_job_refuses_an_embedder_loaded_at_another_revision():
    class Loaded(FakeEmbedder):
        revision = OTHER

    with pytest.raises(PinMismatch, match="pins"):
        emb.run_embedding_job(None, config_with(revision=REV), embedder_factory=lambda m, revision=None: Loaded(m))


# --- the CLI: --check-pin needs no database ---------------------------------------------------------------------

def _cli(monkeypatch, tmp_path, capsys, config_text_revision, rep, extra=()):
    d = tmp_path / "owners"
    d.mkdir()
    text = (CONFIG_DIR / f"{OWNER_A}.toml").read_text(encoding="utf-8")
    import re

    text = re.sub(r'(?m)^model\s*=\s*"[^"]*"', f'model = "{WINNER}"' + (f'\nrevision = "{config_text_revision}"' if config_text_revision else ""), text, count=1)
    (d / f"{OWNER_A}.toml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("SPLINTER_OWNER_CONFIG_DIR", str(d))
    path = tmp_path / "retrieval_selection.json"
    path.write_text(json.dumps(rep), encoding="utf-8")
    built = []
    rc = emb.main(["--owner-id", OWNER_A, "--check-pin", "--selection-report", str(path), *extra],
                  embedder_factory=lambda *a, **k: built.append(a))
    out = capsys.readouterr()
    assert built == []  # a check loads no model
    return rc, out.out, out.err


def test_check_pin_cli_matches(monkeypatch, tmp_path, capsys):
    rc, out, _ = _cli(monkeypatch, tmp_path, capsys, REV, report())
    assert rc == 0 and json.loads(out) == {"model": WINNER, "pin": "matches", "revision": REV}


def test_check_pin_cli_refuses_a_different_revision(monkeypatch, tmp_path, capsys):
    rc, out, err = _cli(monkeypatch, tmp_path, capsys, OTHER, report())
    assert rc == 2 and out == "" and "not the selection's" in err


def test_check_pin_cli_refuses_an_unset_revision(monkeypatch, tmp_path, capsys):
    rc, _, err = _cli(monkeypatch, tmp_path, capsys, "", report())
    assert rc == 2 and "revision is not set" in err


@pytest.mark.parametrize("flags", [[], ["--swap"], ["--before-freeze", "--frozen", "m.json"]])
def test_the_job_must_be_told_the_frozen_set_or_that_there_is_none(monkeypatch, capsys, flags):
    """After the freeze a run that forgot the manifest would put the held-out units back in the index."""
    monkeypatch.setenv("SPLINTER_OWNER_CONFIG_DIR", str(CONFIG_DIR))
    monkeypatch.delenv("DATABASE_URL", raising=False)  # refused before the database or a model is reached
    assert emb.main(["--owner-id", OWNER_A, *flags], embedder_factory=lambda *a, **k: pytest.fail("a model was loaded")) == 2
    assert "--before-freeze if no test set is frozen yet" in capsys.readouterr().err


def test_every_embedding_command_in_the_docs_names_the_freeze_state():
    root = CONFIG_DIR.parents[2]
    found = 0
    for p in [root / "deploy" / "README.md", *(root / "docs" / "runbooks").glob("*.md")]:
        for cmd in re.findall(r"python -m splinter\.store\.embedding (--[^`\n]*)", p.read_text(encoding="utf-8")):
            found += 1
            assert any(f in cmd for f in ("--frozen ", "--before-freeze", "--check-pin")), f"{p.name}: {cmd[:80]}"
    assert found >= 5


def test_check_pin_needs_a_report(monkeypatch, capsys):
    monkeypatch.setenv("SPLINTER_OWNER_CONFIG_DIR", str(CONFIG_DIR))
    assert emb.main(["--owner-id", OWNER_A, "--check-pin"]) == 2
    assert "needs --selection-report" in capsys.readouterr().err


def test_the_real_embedder_runs_one_encode_at_a_time():
    """Replay workers and the served app share one embedder; a fast tokenizer raises "Already borrowed" under concurrent use."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from splinter.eval.retrieval_bench import SentenceTransformerEmbedder

    class _Model:
        def __init__(self):
            self.inside, self.most = 0, 0
            self._count = threading.Lock()

        def encode(self, texts, **_):
            with self._count:
                self.inside += 1
                self.most = max(self.most, self.inside)
            time.sleep(0.02)
            with self._count:
                self.inside -= 1
            return [[0.0] for _ in texts]

    embedder = object.__new__(SentenceTransformerEmbedder)  # skips loading torch and a real model
    embedder.model, embedder.batch_size, embedder.qp, embedder.pp = _Model(), 16, "", ""
    embedder._lock = threading.Lock()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: embedder.embed([f"t{i}"], query=True), range(16)))
    assert embedder.model.most == 1
