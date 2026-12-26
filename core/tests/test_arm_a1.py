"""Arms A1 and A1o (`splinter.eval.arm_a1`, Amendment 2e): the persona prompt with no retrieval, replayed through the S9
runner. A1 is H3a's comparator, on A3's local model and adapter; A1o is the same prompt with Claude, descriptive. No
Record reaches the prompt, the items and As-of are the Twin's unchanged, the rows have the Twin's fields plus `arm`, the
spend lands in the monthly budget, output is private (mode 600, refused in the public repo), and a Twin results file
and an A1 or A1o results file pair up item for item. Synthetic text only; a fake Anthropic client, a fake database;
no model, no network, no Postgres."""

from __future__ import annotations

import contextlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")

from splinter.eval import arm_a1, must_abstain as ma, replay as rp  # noqa: E402
from splinter.eval.s9_grader import GraderInputError, grade_h2a, h2b_sheets, mqa_sheets  # noqa: E402
from splinter.eval.testset import FrozenTestSet, manifest_hash  # noqa: E402
from splinter.twin import brief as tb  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from splinter.twin.generate import ClaudeGenerator  # noqa: E402
from splinter.twin.prompts import BundledPromptTemplates, fill, render_brief, without_answer_format  # noqa: E402
from splinter.voice.generate import LocalGenerator, render_prompt  # noqa: E402
from test_voice_generate import FakeBackend  # noqa: E402
from twin_ask_fixtures import FakeAnthropic, config, contract  # noqa: E402
from twin_fixtures import OWNER_A  # noqa: E402
from file_modes import owner_only  # noqa: E402

A, B, C = "aa" * 32, "bb" * 32, "cc" * 32
FROZEN = FrozenTestSet([A, B], sha256="0" * 64, context_ids=[C])
SHA, AB_SHA = "1" * 64, "2" * 64
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
CALLER = OwnerCaller(OWNER_A, {"sub": "synthetic-owner"})


def item_line(item_id, ids=(A,), as_of="2026-03-01T10:00:00+05:30", **kw):
    return json.dumps({"item_id": item_id, "prompt_message": f"synthetic question {item_id}?", "as_of": as_of, "record_ids": list(ids),
                       "kind": "must_abstain", "abstain_kind": "future_leak"} | kw)


LINES = [item_line("i0"), item_line("i1", ids=(B,), as_of="2026-04-02T08:00:00+00:00"), item_line("i2", ids=(A, B))]


def items(lines=LINES):
    return rp.load_items("\n".join(lines).encode(), FROZEN)


# --- fakes ---------------------------------------------------------------------------------------------------------

class FakeDatabase:
    """The three things A1 touches: a session, the budget store (spend = prior spend + every written turn's cost) and
    the twin store (conversations and turns kept in lists). The Record store is a failure: A1 must never open it."""

    def __init__(self, prior_spend=0.0):
        self.prior_spend, self.conversations, self.turns = prior_spend, [], []

    @contextlib.contextmanager
    def session(self):
        yield object()

    def owner_stores(self, *a, **k):
        raise AssertionError("arm A1 opened the Record store")

    def budget_store(self, conn, owner_id):
        db = self

        class Store:
            def month_spend(self, caller, start, end):
                return db.prior_spend + sum(t.usage["cost_usd"] for t in db.turns)

        return Store()

    def twin_store(self, conn, owner_id):
        db = self

        class Store:
            def create_conversation(self, caller, *, as_of, notice_version, style_pool_id, language="en"):
                db.conversations.append({"as_of": as_of, "style_pool_id": style_pool_id, "caller": caller})
                return f"conv-{len(db.conversations)}"

            def write_turn(self, caller, turn):
                db.turns.append(turn)
                return f"turn-{len(db.turns)}", 0

        return Store()


class Refuse:
    """An expander, checker and embedder that A1 must never call."""

    name = "never-used"

    def __getattr__(self, attr):
        raise AssertionError(f"arm A1 used {attr}")


def service(client=None, db=None, brief=None):
    return AskService(config=config(), database=db or FakeDatabase(), embedder=Refuse(), expander=Refuse(),
                      generator=ClaudeGenerator(client or FakeAnthropic(gen=contract("SYNTHETIC-A1-REPLY nahi pata yaar"))),
                      checker=Refuse(), clock=lambda: NOW, brief=brief)


def adapter_dir(tmp_path, name="adapter", weights=b"synthetic A3 adapter weights"):
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(weights)
    return d


def local_service(adapter, db=None, backend=None, brief=None, base="/models/Qwen3-4B-Base", **kw):
    gen = LocalGenerator(base, str(adapter) if adapter else None, backend=backend or FakeBackend(" SYNTHETIC-A1-LOCAL<|endoftext|>"), **kw)
    return AskService(config=config(), database=db or FakeDatabase(), embedder=Refuse(), expander=Refuse(), generator=gen,
                      checker=Refuse(), clock=lambda: NOW, brief=brief)


class TwinBackend:
    """Stands in for `TwinReplayBackend` (arm A3o): the fields it returns for a must-abstain item."""

    def replay(self, item):
        return {"index": "evaluation", "answer_retrieved": False, "answer_reachable": False, "embed_model": "synthetic-embed",
                "embed_revision": "rev0", "turn_id": f"t-{item.item_id}", "conversation_id": "c", "model_id": "claude-opus-5-5",
                "step_down": False, "guard_outcome": "ok", "blocked": False, "cost_usd": 0.02, "reply_text": f"twin {item.item_id}",
                "evidence_ids": [], "evidence_lines": ["2026-02-01 Owner: synthetic evidence"], "claims": [], "claim_checks": []}


def run_both(tmp_path, a1_lines=LINES, twin_lines=LINES):
    twin_out, a1_out = tmp_path / "twin.jsonl", tmp_path / "a1.jsonl"
    rp.replay_all(items(twin_lines), twin_out, backend=TwinBackend(), manifest_sha256=SHA, abstain_manifest_sha256=AB_SHA)
    db = FakeDatabase()
    rp.replay_all(items(a1_lines), a1_out, backend=arm_a1.PersonaReplayBackend(service(db=db), CALLER, arm="A1o"), manifest_sha256=SHA,
                  abstain_manifest_sha256=AB_SHA)
    read = lambda p: rp.load_results(p)  # noqa: E731
    return read(twin_out), read(a1_out), db, (twin_out, a1_out)


# --- no Records in context -----------------------------------------------------------------------------------------

def test_a1_sends_the_twin_persona_prompt_with_no_record_style_example_or_expansion(tmp_path):
    client, db = FakeAnthropic(gen=contract("SYNTHETIC-A1-REPLY")), FakeDatabase()
    svc = service(client, db)
    (it,) = items([LINES[0]])
    row = arm_a1.PersonaReplayBackend(svc, CALLER, arm="A1o").replay(it)
    (call,) = client.calls  # one generation call: no expansion, no claim check, no extraction
    assert FakeAnthropic._kind(call) == "generation"
    persona = fill(BundledPromptTemplates().get(OWNER_A, "system"), svc.config)
    assert [b["text"] for b in call["system"]] == [persona]  # the Twin's own persona prompt, and no style block
    (msg,) = call["messages"]
    assert "Evidence:\n(no matching messages)" in msg["content"] and "[R1]" not in msg["content"]
    assert msg["content"].startswith("As-of date: 2026-03-01") and "synthetic question i0?" in msg["content"]
    assert row["evidence_ids"] == [] and row["evidence_lines"] == [] and row["claims"] == [] and row["claim_checks"] == []
    assert (row["index"], row["answer_retrieved"], row["answer_reachable"]) == ("none", False, False)
    (turn,) = db.turns
    assert turn.evidence_ids == () and turn.expanded_query == "" and turn.style_pool_id == arm_a1.ARM_A1_POOL
    assert turn.template_sha == BundledPromptTemplates().get(OWNER_A, "system").sha256


BRIEF_TEXT = "Values: synthetic, plain-spoken.\nManner: short and dry."


def sealed_brief(tmp_path, t="2026-01"):
    path = tmp_path / "brief.txt"
    path.write_text(BRIEF_TEXT, encoding="utf-8")
    sha = tb.text_sha256(BRIEF_TEXT)
    tb.meta_path(path).write_text(json.dumps({"format": tb.FORMAT, "brief_sha256": sha, "t": t}), encoding="utf-8")
    os.chmod(path, 0o600)
    return tb.load_brief(path, sha)


def test_a1_sends_the_sealed_brief_block_and_records_its_hash_when_as_of_is_at_or_after_t(tmp_path):
    brief, client, db = sealed_brief(tmp_path), FakeAnthropic(gen=contract("SYNTHETIC-A1-REPLY")), FakeDatabase()
    svc = service(client, db, brief)
    (it,) = items([LINES[0]])  # As-of 2026-03-01, after T = 2026-01
    arm_a1.PersonaReplayBackend(svc, CALLER, arm="A1o").replay(it)
    (call,) = client.calls
    persona = fill(BundledPromptTemplates().get(OWNER_A, "system"), svc.config)
    block = render_brief(brief, BundledPromptTemplates().get(OWNER_A, "brief"), svc.config)
    assert [b["text"] for b in call["system"]] == [persona, block] and BRIEF_TEXT in block  # persona, then the brief; no style block
    assert "[R1]" not in call["messages"][0]["content"]  # still no Record
    (turn,) = db.turns
    assert turn.params[tb.PARAM_KEY] == brief.sha256 and turn.template_sha == BundledPromptTemplates().get(OWNER_A, "system").sha256


def test_a1_sends_no_brief_before_t_and_records_a_null_hash(tmp_path):
    brief, client, db = sealed_brief(tmp_path, t="2026-03"), FakeAnthropic(gen=contract("SYNTHETIC-A1-REPLY")), FakeDatabase()
    early = items([item_line("early", as_of="2026-02-28T23:00:00+00:00"), item_line("late", as_of="2026-03-01T00:00:00+00:00")])
    backend = arm_a1.PersonaReplayBackend(service(client, db, brief), CALLER, arm="A1o")
    for it in early:
        backend.replay(it)
    before, after = client.calls
    assert [b["text"] for b in before["system"]] == [fill(BundledPromptTemplates().get(OWNER_A, "system"), config())]
    assert len(after["system"]) == 2 and BRIEF_TEXT in after["system"][1]["text"]
    assert [t.params[tb.PARAM_KEY] for t in db.turns] == [None, brief.sha256]


def test_a1_without_a_configured_brief_is_the_persona_template_alone_and_records_no_hash():
    client, db = FakeAnthropic(gen=contract("SYNTHETIC-A1-REPLY")), FakeDatabase()
    (it,) = items([LINES[0]])
    arm_a1.PersonaReplayBackend(service(client, db), CALLER, arm="A1o").replay(it)
    assert len(client.calls[0]["system"]) == 1 and tb.PARAM_KEY not in db.turns[0].params


def test_a1_runs_as_the_owner_only():
    class Grantee:
        grant_id = "g-1"

    with pytest.raises(ValueError, match="Owner"):
        arm_a1.PersonaReplayBackend(service(), Grantee(), arm="A1o")


# --- same items, same As-of, same row format, spend counted ---------------------------------------------------------

def test_a1_replays_the_same_items_as_of_their_dates_into_the_twin_row_format(tmp_path):
    twin, a1, db, _ = run_both(tmp_path)
    assert [r["item_id"] for r in a1] == [r["item_id"] for r in twin] == ["i0", "i1", "i2"]
    assert {r["arm"] for r in twin} == {"A3o"} and {r["arm"] for r in a1} == {"A1o"}
    assert [set(r) for r in a1] == [set(r) for r in twin]  # same fields, `arm` included
    for t, a in zip(twin, a1):
        for f in ("prompt_message", "as_of", "record_ids", "kind", "abstain_kind", "manifest_sha256", "abstain_manifest_sha256"):
            assert t[f] == a[f]
    # each turn is As-of its own item, in a fresh conversation, as an eval replay of the Owner
    assert [t.as_of for t in db.turns] == [i.as_of for i in items()] == [c["as_of"] for c in db.conversations]
    assert all(t.replay for t in db.turns) and len({t.conversation_id for t in db.turns}) == 3
    assert {r["model_id"] for r in a1} == {config().generation_model} and not any(r["step_down"] for r in a1)


def test_a1_spend_is_written_to_the_monthly_budget_ledger(tmp_path):
    _, a1, db, _ = run_both(tmp_path)
    costs = [r["cost_usd"] for r in a1]
    assert all(c > 0 for c in costs)
    assert [t.usage["total_cost_usd"] for t in db.turns] == costs  # the ledger `Budget.spend` sums


def test_past_the_step_down_level_a1_uses_the_step_down_model_and_the_run_stops(tmp_path):
    cfg = config()
    db = FakeDatabase(prior_spend=cfg.budget.monthly_ceiling_usd * cfg.budget.step_down_at)
    out = tmp_path / "a1.jsonl"
    s = rp.replay_all(items(), out, backend=arm_a1.PersonaReplayBackend(service(db=db), CALLER, arm="A1o"), manifest_sha256=SHA,
                      abstain_manifest_sha256=AB_SHA, log=io.StringIO())
    (row,) = rp.load_results(out)
    assert s.stopped == "step_down" and row["step_down"] and row["model_id"] == cfg.step_down_model


# --- private output ------------------------------------------------------------------------------------------------

def test_a1_results_are_mode_600_and_refused_in_the_public_repo(tmp_path, capsys):
    _, _, _, (twin_out, a1_out) = run_both(tmp_path)
    assert owner_only(a1_out) and owner_only(twin_out)
    m = {"items": [{"kind": "style_pairwise", "record_ids": [A], "context_ids": [C]}, {"kind": "style_pairwise", "record_ids": [B]}]}
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps(m))
    its = tmp_path / "items.jsonl"
    its.write_text(json.dumps({"item_id": "x", "prompt_message": "synthetic?", "as_of": "2026-03-01T10:00:00+00:00", "record_ids": [A]}) + "\n")
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    ad = adapter_dir(tmp_path)
    base = ["run", "--arm", "A1", "--generator", "local", "--base-model", "/models/Qwen3-4B-Base", "--adapter", str(ad), "--manifest", str(mpath),
            "--expect-sha256", manifest_hash(m), "--items", str(its), "--owner-id", OWNER_A, "--claims-json", str(claims)]
    built = []
    factory = lambda: built.append(1) or arm_a1.PersonaReplayBackend(local_service(ad), CALLER, arm="A1")  # noqa: E731
    repo_out = Path(rp.__file__).resolve().parents[4] / "a1-out.jsonl"
    assert rp.main(base + ["--out", str(repo_out)], backend_factory=factory) == 2
    assert "public repo" in capsys.readouterr().err and not repo_out.exists() and built == []
    assert rp.main(base + ["--out", str(tmp_path / "o.jsonl")], backend_factory=factory) == 0
    assert json.loads(capsys.readouterr().out)["replayed"] == 1
    assert rp.load_results(tmp_path / "o.jsonl")[0]["arm"] == "A1"
    # a backend of the other arm is refused, and so is resuming a results file of the other arm
    assert rp.main(base + ["--out", str(tmp_path / "p.jsonl")], backend_factory=TwinBackend) == 2
    assert "not --arm A1" in capsys.readouterr().err
    with pytest.raises(rp.ReplayMismatch, match="another arm"):
        rp.replay_all(items(), a1_out, backend=TwinBackend(), manifest_sha256=SHA, abstain_manifest_sha256=AB_SHA)


def test_a_results_row_without_an_arm_is_the_live_twin():
    assert rp.arm_of({"item_id": "x"}) == "A3o" == rp.TWIN_ARM
    from splinter.eval.s9_grader import LIVE_ARM

    assert LIVE_ARM == rp.TWIN_ARM


# --- H3a pairing -----------------------------------------------------------------------------------------------------

def test_twin_and_a1_pair_up_on_identical_item_ids(tmp_path):
    twin, a1, _, _ = run_both(tmp_path)
    pairs = arm_a1.pair_rows(twin, list(reversed(a1)), arm="A1o")
    assert [(i, t["arm"], a["arm"]) for i, t, a in pairs] == [(f"i{k}", "A3o", "A1o") for k in range(3)]
    assert all(t["item_id"] == a["item_id"] == i and t["as_of"] == a["as_of"] for i, t, a in pairs)


@pytest.mark.parametrize("break_it, why", [
    (lambda t, a: (t, a[:-1]), "different items"),
    (lambda t, a: (t, a[:-1] + [a[-1] | {"as_of": "2026-05-01T00:00:00+00:00"}]), "as_of"),
    (lambda t, a: (t, a[:-1] + [a[-1] | {"prompt_message": "another question"}]), "prompt_message"),
    (lambda t, a: (t, a[:-1] + [a[-1] | {"abstain_manifest_sha256": "3" * 64}]), "abstain_manifest_sha256"),
    (lambda t, a: (a, t), "one Twin arm"),
    (lambda t, a: (t, a + [a[0]]), "twice"),
])
def test_pairs_that_do_not_line_up_are_refused(tmp_path, break_it, why):
    twin, a1, _, _ = run_both(tmp_path)
    with pytest.raises(rp.ReplayMismatch, match=why):
        arm_a1.pair_rows(*break_it(twin, a1), arm="A1o")


def _abstain_manifest():
    return {"items": [{"item_id": f"i{k}", "abstain_kind": "future_leak", "record_ids": ids}
                      for k, ids in enumerate(([A], [B], [A, B]))]}


def test_both_arms_share_one_blind_must_abstain_sheet_with_the_arm_in_the_key_only(tmp_path):
    twin, a1, _, _ = run_both(tmp_path)
    texts = {A: "synthetic later record a", B: "synthetic later record b"}
    sheet, key, counts = ma.sheets(twin + a1, _abstain_manifest(), AB_SHA, texts, None)
    assert len(sheet) == len(key) == 6 and all("arm" not in r for r in sheet)
    assert sorted((k["item_id"], k["arm"]) for k in key) == sorted((f"i{n}", arm) for n in range(3) for arm in ("A1o", "A3o"))
    assert counts["rows_by_arm"] == {"A1o": 3, "A3o": 3} and counts["arm"] == ["A1o", "A3o"]
    _, _, alone = ma.sheets(twin, _abstain_manifest(), AB_SHA, texts, None)
    assert alone["arm"] == "A3o" and alone["arm_a1"] == ma.ARM_A1_NOTE
    with pytest.raises(GraderInputError, match="do not pair up"):
        ma.sheets(twin + a1[:-1], _abstain_manifest(), AB_SHA, texts, None)


def test_the_sheet_cli_seals_one_results_file_per_arm(tmp_path, monkeypatch):
    twin, a1, _, (twin_out, a1_out) = run_both(tmp_path)
    captured = {}

    def fake_sheets(results, *a, **k):
        captured["n"], captured["exchanges"] = len(results), k["exchanges"]
        return [], [], {}

    monkeypatch.setattr(ma, "load_verified", lambda *a: object())
    monkeypatch.setattr(ma, "load_verified_abstain", lambda *a: type("V", (), {"manifest": {}, "sha256": AB_SHA})())
    monkeypatch.setattr(ma, "sheets", fake_sheets)
    recs = tmp_path / "records.jsonl"
    line = {"content_hash": A, "text": "x", "event_date": "2026-03-01T10:00:00+00:00", "channel": "whatsapp", "relationship_class": "friend",
            "style_pool": "casual_chat", "quotable": True, "thread": "t", "order": 1, "author": "owner"}
    recs.write_text("".join(json.dumps(line | x) + "\n" for x in ({}, {"content_hash": B, "order": 2, "event_date": "2026-03-01T10:01:00+00:00"})))
    priv = tmp_path / "priv"
    priv.mkdir()
    base = ["sheet", "--manifest", tmp_path / "m.json", "--expect-sha256", SHA, "--abstain-manifest", tmp_path / "a.json",
            "--expect-abstain-sha256", AB_SHA, "--records", recs]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = ma.main([str(x) for x in base + ["--results", twin_out, "--results", a1_out, "--sheet-out", priv / "s.jsonl",
                                              "--key-out", priv / "k.jsonl"]])
    from splinter.eval.decisions import sha256_file

    assert rc == 0 and captured["n"] == 6
    assert captured["exchanges"] == {A: min(A, B), B: min(A, B)}  # the key names the exchange, and these two Records share one
    assert json.loads(out.getvalue())["results_sha256"] == {"A1o": sha256_file(a1_out), "A3o": sha256_file(twin_out)}
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = ma.main([str(x) for x in base + ["--results", a1_out, "--results", a1_out, "--sheet-out", priv / "s2.jsonl",
                                              "--key-out", priv / "k2.jsonl"]])
    assert rc == 2 and "one results file per arm" in err.getvalue()


def test_h2a_and_h2b_refuse_a1_replies_and_a_memory_qa_sheet_pairs_its_arms(tmp_path):
    _, a1, _, _ = run_both(tmp_path)
    with pytest.raises(GraderInputError, match="Twin"):
        h2b_sheets(a1)
    with pytest.raises(GraderInputError, match="Twin"):
        grade_h2a(a1, tmp_path / "x.jsonl", extractor=None, judge=None)
    qa = lambda rows, arm: [r | {"kind": "memory_qa", "qa_manifest_sha256": "4" * 64, "arm": arm} for r in rows]  # noqa: E731
    with pytest.raises(GraderInputError, match="pair up"):
        mqa_sheets(qa(a1[:1], "A1o") + qa(a1[1:], "A3o"), {A: "a", B: "b"})
    _, _, counts = mqa_sheets(qa(a1, "A1o"), {A: "a", B: "b"})
    assert counts["arm"] == "A1o"


# --- A1: A3's own model and adapter (Amendment 2e) -------------------------------------------------------------------

def test_a1_sends_a3s_local_template_with_the_adapter_and_no_record(tmp_path):
    """The local model gets the persona prompt as A3 gets it (no answer-format part) through the same plain-text template, with the
    evidence block the Twin renders when nothing is found."""
    fake, db = FakeBackend(" hello<|endoftext|>"), FakeDatabase()
    svc = local_service(adapter_dir(tmp_path), db, fake)
    (it,) = items([LINES[0]])
    row = arm_a1.PersonaReplayBackend(svc, CALLER, arm="A1").replay(it)
    (done,) = fake.calls  # one generation: no expansion, no claim check
    persona = fill(without_answer_format(BundledPromptTemplates().get(OWNER_A, "system")), svc.config)
    system = [{"type": "text", "text": persona}]
    message = "As-of date: 2026-03-01\n\nEvidence:\n(no matching messages)\n\nMessage:\nsynthetic question i0?"
    assert done["prompt"] == render_prompt(system, [{"role": "user", "content": message}])
    assert "[R1]" not in done["prompt"] and "Answer format" not in done["prompt"]
    assert row["generator"]["adapter_sha256"] == svc.generator.adapter_sha256 is not None and row["evidence_ids"] == []
    assert row["model_id"] == svc.generator.model and row["cost_usd"] == 0 and row["reply_text"] == "hello"
    assert db.turns[0].evidence_ids == () and db.turns[0].expanded_query == ""


def test_neither_persona_arm_accepts_the_other_generator_and_a1_needs_the_adapter(tmp_path):
    ad = adapter_dir(tmp_path)
    for svc, arm, why in ((service(), "A1", "local"), (local_service(ad), "A1o", "Claude"), (local_service(None), "A1", "adapter")):
        with pytest.raises(ValueError, match=why):
            arm_a1.PersonaReplayBackend(svc, CALLER, arm=arm)


def _cli(tmp_path, extra, *, items_kind="must_abstain"):
    m = {"items": [{"kind": "style_pairwise", "record_ids": [A]}]}
    mpath, its, claims = tmp_path / "m.json", tmp_path / "items.jsonl", tmp_path / "claims.json"
    mpath.write_text(json.dumps(m))
    its.write_text(json.dumps({"item_id": "x", "prompt_message": "synthetic?", "as_of": "2026-03-01T10:00:00+00:00", "record_ids": [A]}) + "\n")
    claims.write_text("{}")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = rp.main(["run", "--manifest", str(mpath), "--expect-sha256", manifest_hash(m), "--items", str(its), "--owner-id", OWNER_A,
                      "--claims-json", str(claims), "--out", str(tmp_path / "cli.jsonl"), *extra])
    return rc, err.getvalue()


def test_the_command_refuses_a1_without_the_adapter_and_a1o_outside_the_memory_items(tmp_path):
    local = ["--generator", "local", "--base-model", "/models/Qwen3-4B-Base"]
    rc, err = _cli(tmp_path, ["--arm", "A1", *local])
    assert rc == 2 and "give --adapter" in err
    rc, err = _cli(tmp_path, ["--arm", "A1"])
    assert rc == 2 and "need --generator local" in err
    rc, err = _cli(tmp_path, ["--arm", "A1o", *local])
    assert rc == 2 and "need --generator local" in err
    rc, err = _cli(tmp_path, ["--arm", "A1o"])
    assert rc == 2 and "memory-QA and must-abstain items only" in err
    assert not (tmp_path / "cli.jsonl").exists()


def _local_rows(tmp_path, name, arm, **kw):
    """Rows of a real local replay: A3's from a stand-in Twin backend carrying the generator block, A1's from the backend."""
    ad = kw.pop("adapter", None) or adapter_dir(tmp_path)
    svc = local_service(ad, **kw)
    out = tmp_path / f"{name}.jsonl"
    rp.replay_all(items(), out, backend=arm_a1.PersonaReplayBackend(svc, CALLER, arm="A1"), manifest_sha256=SHA, abstain_manifest_sha256=AB_SHA)
    return [r | {"arm": arm} for r in rp.load_results(out)]


def test_a3_and_a1_rows_of_one_generator_pair_and_any_difference_is_refused(tmp_path):
    a3 = _local_rows(tmp_path, "a3", "A3")
    a1 = _local_rows(tmp_path, "a1", "A1", batch_size=2)  # batching is not the model or the decoding
    assert len(arm_a1.pair_rows(a3, a1)) == 3
    snapshot = tmp_path / "models--x" / "snapshots" / ("f" * 40)
    snapshot.mkdir(parents=True)
    for name, kw, why in (("other-adapter", {"adapter": adapter_dir(tmp_path, "other", b"another adapter")}, "adapter_sha256"),
                          ("other-decoding", {"decoding": {"temperature": 0.2}}, "temperature"),
                          ("other-seed", {"decoding": {"seed": 1}}, "seed"),
                          ("other-base", {"base": str(snapshot)}, "base_model_revision")):
        with pytest.raises(rp.ReplayMismatch, match=why):
            arm_a1.pair_rows(a3, _local_rows(tmp_path, name, "A1", **kw))
        with pytest.raises(GraderInputError, match="do not pair up"):
            ma.sheets(a3 + _local_rows(tmp_path, name + "-s", "A1", **kw), _abstain_manifest(), AB_SHA, {A: "a", B: "b"}, None)
    with pytest.raises(rp.ReplayMismatch, match="no adapter"):
        arm_a1.pair_rows(a3, [{k: v for k, v in r.items() if k != "generator"} for r in a1])
    with pytest.raises(rp.ReplayMismatch, match="pairs with A3 only"):
        arm_a1.pair_rows([r | {"arm": "A3o"} for r in a3], a1)


def test_one_blind_sheet_holds_a3_a1_and_a1o(tmp_path):
    a3, a1 = _local_rows(tmp_path, "l3", "A3"), _local_rows(tmp_path, "l1", "A1")
    _, a1o, _, _ = run_both(tmp_path)
    sheet, key, counts = ma.sheets(a3 + a1 + a1o, _abstain_manifest(), AB_SHA, {A: "a", B: "b"}, None)
    assert len(sheet) == 9 and counts["rows_by_arm"] == {"A1": 3, "A1o": 3, "A3": 3}
    assert all("arm" not in r and "generator" not in r and "model_id" not in r for r in sheet)
    assert sorted(k["arm"] for k in key) == ["A1"] * 3 + ["A1o"] * 3 + ["A3"] * 3
