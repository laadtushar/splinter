"""Arms A0 and A0o (Amendment 1q, `splinter.eval.arm_a0`): the bio prompt and nothing else, the sealed bio and its limits and redraws,
the refusals, the rows and the resume check. Synthetic text only; a fake Anthropic client, a fake text backend, a fake database;
no model, no network, no Postgres."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")

from splinter.eval import arm_a0, replay as rp  # noqa: E402
from splinter.eval.questions import MODEL, CostCapReached  # noqa: E402
from splinter.eval.testset import manifest_hash  # noqa: E402
from splinter.twin import brief as tb  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.generate import ClaudeGenerator  # noqa: E402
from splinter.voice.generate import LocalGenerator  # noqa: E402
from test_arm_a1 import A, B, BRIEF_TEXT, C, CALLER, FakeDatabase, LINES, NOW, Refuse, SHA, item_line, items, sealed_brief  # noqa: E402
from test_voice_generate import FakeBackend  # noqa: E402
from twin_ask_fixtures import FakeAnthropic, config, contract  # noqa: E402

GOOD_BIO = "They are plain-spoken and a bit dry, and they keep replies short."
FOREIGN = "They are plain-spoken, and they once lived with Zorbo near the coast."


def sealed_bio(tmp_path, text=GOOD_BIO, t="2026-01", name="bio.txt"):
    brief = sealed_brief(tmp_path, t=t)
    out = tmp_path / name
    meta = arm_a0.seal(out, arm_a0.Drawn(text, ["ok"]), brief, model=MODEL, max_cost_usd=1.0, now=NOW, code_version="v")
    return arm_a0.load_bio(out, meta["bio_sha256"]), out


def local_service(db=None, text=" hello there<|endoftext|>\nUser: more", adapter=None, brief=None):
    gen = LocalGenerator("/models/Qwen3-4B-Base", adapter, backend=FakeBackend(text))
    return AskService(config=config(), database=db or FakeDatabase(), embedder=Refuse(), expander=Refuse(), generator=gen,
                      checker=Refuse(), clock=lambda: NOW, brief=brief)


def claude_service(client=None, db=None, brief=None):
    client = client or FakeAnthropic(gen=contract("SYNTHETIC-A0O-REPLY"))
    return AskService(config=config(), database=db or FakeDatabase(), embedder=Refuse(), expander=Refuse(),
                      generator=ClaudeGenerator(client), checker=Refuse(), clock=lambda: NOW, brief=brief)


class FakeBio:
    """`client.messages.create(**kw)` for the bio draw: answers the bios in order (the last repeats); records every call."""

    def __init__(self, *bios, usage=(500, 100)):
        self.calls, self.bios, self.usage = [], list(bios), usage
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        bio = self.bios[min(len(self.calls), len(self.bios)) - 1]
        u = SimpleNamespace(input_tokens=self.usage[0], cache_read_input_tokens=0, cache_creation_input_tokens=0, output_tokens=self.usage[1])
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps({"bio": bio}))], stop_reason="end_turn", usage=u, model=kw["model"])


# --- the prompt ----------------------------------------------------------------------------------------------------

def test_the_prompt_is_one_system_block_of_instruction_as_of_and_bio_then_the_message_as_it_is(tmp_path):
    bio, _ = sealed_bio(tmp_path)
    (it,) = items([LINES[0]])  # As-of 2026-03-01 10:00 +05:30
    system, messages = arm_a0.prompt(bio, it)
    assert system == [{"type": "text", "text": arm_a0.INSTRUCTION + "\n\nAs-of date: 2026-03-01\n\nDescription:\n" + GOOD_BIO}]
    assert messages == [{"role": "user", "content": "synthetic question i0?"}]
    assert arm_a0.INSTRUCTION_SHA256 == tb.text_sha256(arm_a0.INSTRUCTION) and len(arm_a0.INSTRUCTION_SHA256) == 64


def test_no_evidence_brief_style_persona_or_claim_check_reaches_the_prompt(tmp_path):
    brief = sealed_brief(tmp_path)
    bio, _ = sealed_bio(tmp_path)
    client, db = FakeAnthropic(gen=contract("SYNTHETIC-A0O-REPLY")), FakeDatabase()
    svc = claude_service(client, db, brief)  # the service holds a sealed brief; A0o must not send it
    (it,) = items([LINES[0]])
    arm_a0.A0ReplayBackend(svc, CALLER, bio, arm="A0o").replay(it)
    (call,) = client.calls  # one generation call: no expansion, no claim check, no extraction
    assert FakeAnthropic._kind(call) == "generation"
    (block,) = call["system"]
    assert block["text"] == arm_a0.system_text(bio, it.as_of) and BRIEF_TEXT not in block["text"]
    assert call["messages"] == [{"role": "user", "content": "synthetic question i0?"}]
    sent = json.dumps(call["system"] + call["messages"])
    for absent in ("Evidence", "(no matching messages)", "[R1]", "stand-in", "Answer format"):
        assert absent not in sent
    (turn,) = db.turns
    assert turn.evidence_ids == () and turn.style_pool_id == arm_a0.ARM_A0_POOL and turn.template_sha == arm_a0.INSTRUCTION_SHA256
    assert tb.PARAM_KEY not in turn.params and turn.params["bio_sha256"] == bio.sha256


def test_a0_and_a0o_send_identical_system_text_for_the_same_item(tmp_path):
    bio, _ = sealed_bio(tmp_path)
    client, fake = FakeAnthropic(gen=contract("SYNTHETIC-A0O-REPLY")), FakeBackend()
    gen = LocalGenerator("/models/Qwen3-4B-Base", backend=fake)
    local = AskService(config=config(), database=FakeDatabase(), embedder=Refuse(), expander=Refuse(), generator=gen, checker=Refuse(),
                       clock=lambda: NOW)
    for it in items():
        arm_a0.A0ReplayBackend(claude_service(client), CALLER, bio, arm="A0o").replay(it)
        arm_a0.A0ReplayBackend(local, CALLER, bio, arm="A0").replay(it)
    assert len(client.calls) == len(fake.calls) == 3
    for call, done in zip(client.calls, fake.calls):
        text = call["system"][0]["text"]
        assert done["prompt"].startswith(text + "\n\nUser: " + call["messages"][0]["content"])
        assert text.startswith(arm_a0.INSTRUCTION)


# --- rows, refusals ------------------------------------------------------------------------------------------------

def test_a0_rows_carry_the_arm_the_bio_and_instruction_hashes_and_a_null_adapter(tmp_path):
    bio, _ = sealed_bio(tmp_path)
    out = tmp_path / "a0.jsonl"
    rp.replay_all(items(), out, backend=arm_a0.A0ReplayBackend(local_service(), CALLER, bio, arm="A0"), manifest_sha256=SHA)
    rows = rp.load_results(out.read_text().splitlines())
    assert [r["arm"] for r in rows] == ["A0"] * 3 and {r["reply_text"] for r in rows} == {"hello there"}
    assert {(r["bio_sha256"], r["instruction_sha256"]) for r in rows} == {(bio.sha256, arm_a0.INSTRUCTION_SHA256)}
    assert {r["generator"]["adapter_sha256"] for r in rows} == {None} and rows[0]["generator"]["model_id"] == "local:Qwen3-4B-Base"
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o600


def test_a0o_rows_carry_the_arm_and_both_hashes_and_no_generator_block(tmp_path):
    bio, _ = sealed_bio(tmp_path)
    out = tmp_path / "a0o.jsonl"
    rp.replay_all(items(), out, backend=arm_a0.A0ReplayBackend(claude_service(), CALLER, bio, arm="A0o"), manifest_sha256=SHA)
    rows = rp.load_results(out.read_text().splitlines())
    assert {r["arm"] for r in rows} == {"A0o"} and {r["bio_sha256"] for r in rows} == {bio.sha256}
    assert {r["instruction_sha256"] for r in rows} == {arm_a0.INSTRUCTION_SHA256} and not any("generator" in r for r in rows)
    assert {r["model_id"] for r in rows} == {config().generation_model}


def test_the_backend_refuses_the_wrong_generator_for_its_arm_and_an_adapter(tmp_path):
    bio, _ = sealed_bio(tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"synthetic adapter weights")
    with pytest.raises(ValueError, match="no adapter"):
        arm_a0.A0ReplayBackend(local_service(adapter=str(adapter)), CALLER, bio, arm="A0")
    with pytest.raises(ValueError, match="local generator"):
        arm_a0.A0ReplayBackend(claude_service(), CALLER, bio, arm="A0")
    with pytest.raises(ValueError, match="Claude generator"):
        arm_a0.A0ReplayBackend(local_service(), CALLER, bio, arm="A0o")
    with pytest.raises(ValueError, match="Owner"):
        arm_a0.A0ReplayBackend(claude_service(), SimpleNamespace(grant_id="g-1"), bio, arm="A0o")


def style_line(item_id, ids=(A,), as_of="2026-03-01T10:00:00+00:00"):
    return json.dumps({"item_id": item_id, "prompt_message": f"synthetic prompt {item_id}", "as_of": as_of, "record_ids": list(ids)})


def cli(tmp_path, *extra, factory=None):
    m = {"items": [{"kind": "style_pairwise", "record_ids": [A], "context_ids": [C]}, {"kind": "style_pairwise", "record_ids": [B]}]}
    mpath, its, claims = tmp_path / "m.json", tmp_path / "items.jsonl", tmp_path / "claims.json"
    mpath.write_text(json.dumps(m))
    if not its.exists():
        its.write_text(style_line("x", ids=(A,)) + "\n")
    claims.write_text("{}")
    argv = ["run", "--manifest", str(mpath), "--expect-sha256", manifest_hash(m), "--items", str(its), "--owner-id", config().owner_id,
            "--claims-json", str(claims), "--out", str(tmp_path / "o.jsonl"), *extra]
    return rp.main(argv, backend_factory=factory)


def test_the_cli_refuses_a0_without_local_a0_with_an_adapter_a0o_with_local_and_a_missing_or_stray_bio(tmp_path, capsys):
    bio, path = sealed_bio(tmp_path)
    given = ["--bio", str(path), "--expect-bio-sha256", bio.sha256]
    built = []
    factory = lambda: built.append(1)  # noqa: E731
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "w.safetensors").write_bytes(b"x")
    for extra, why in ((["--arm", "A0", *given], "need --generator local"),
                       (["--arm", "A0", "--generator", "local", "--base-model", "x", "--adapter", str(adapter), *given], "--adapter is refused"),
                       (["--arm", "A0o", "--generator", "local", "--base-model", "x", *given], "need --generator local"),
                       (["--arm", "A0o"], "need both"), (["--arm", "A0", "--generator", "local", "--base-model", "x"], "need both"),
                       (["--arm", "A1", "--generator", "local", "--base-model", "x", "--adapter", str(adapter), *given], "go with arms A0 and A0o"), (["--arm", "A3o", *given], "go with arms A0 and A0o"),
                       (["--arm", "A0o", "--bio", str(path), "--expect-bio-sha256", "2" * 64], "does not hash")):
        assert cli(tmp_path, *extra, factory=factory) == 2, extra
        assert why in capsys.readouterr().err, extra
    assert built == [] and not (tmp_path / "o.jsonl").exists()


def test_the_cli_refuses_an_item_as_of_before_the_bios_cutoff_before_any_reply(tmp_path, capsys):
    bio, path = sealed_bio(tmp_path, t="2026-03")
    its = tmp_path / "items.jsonl"
    its.write_text(style_line("late", as_of="2026-03-01T00:00:00+00:00") + "\n" + style_line("early", (B,), "2026-02-28T23:00:00+00:00") + "\n")
    built = []
    factory = lambda: built.append(1) or arm_a0.A0ReplayBackend(claude_service(), CALLER, bio, arm="A0o")  # noqa: E731
    assert cli(tmp_path, "--arm", "A0o", "--bio", str(path), "--expect-bio-sha256", bio.sha256, factory=factory) == 2
    err = capsys.readouterr().err
    assert "before the bio's cutoff" in err and "early" in err and "late" not in err and built == [] and not (tmp_path / "o.jsonl").exists()
    with pytest.raises(arm_a0.BioError, match="cutoff"):  # and the backend refuses it again
        arm_a0.A0ReplayBackend(claude_service(), CALLER, bio, arm="A0o").replay(items([item_line("early", as_of="2026-02-28T23:00:00+00:00")])[0])


def test_the_cli_refuses_memory_qa_and_must_abstain_manifests_and_runs_a0o_on_style_items(tmp_path, capsys):
    bio, path = sealed_bio(tmp_path)
    given = ["--arm", "A0o", "--bio", str(path), "--expect-bio-sha256", bio.sha256]
    factory = lambda: arm_a0.A0ReplayBackend(claude_service(), CALLER, bio, arm="A0o")  # noqa: E731
    assert cli(tmp_path, *given, "--abstain-manifest", str(tmp_path / "nope.json"), "--expect-abstain-sha256", "3" * 64, factory=factory) == 2
    capsys.readouterr()
    assert cli(tmp_path, *given, factory=factory) == 0
    assert json.loads(capsys.readouterr().out)["replayed"] == 1
    (row,) = rp.load_results((tmp_path / "o.jsonl").read_text().splitlines())
    assert row["arm"] == "A0o" and row["bio_sha256"] == bio.sha256


# --- resume ----------------------------------------------------------------------------------------------------------

def test_a_resumed_file_with_another_bio_or_instruction_is_refused(tmp_path, monkeypatch):
    bio, _ = sealed_bio(tmp_path)
    other = arm_a0.Bio(GOOD_BIO + " Another sentence.", tb.text_sha256(GOOD_BIO + " Another sentence."), "2026-01", bio.brief_sha256)
    out = tmp_path / "a0o.jsonl"
    backend = lambda b: arm_a0.A0ReplayBackend(claude_service(), CALLER, b, arm="A0o")  # noqa: E731
    first = items()[:1]
    rp.replay_all(first, out, backend=backend(bio), manifest_sha256=SHA)
    with pytest.raises(rp.ReplayMismatch, match="another bio or instruction"):
        rp.replay_all(items(), out, backend=backend(other), manifest_sha256=SHA)
    monkeypatch.setattr(arm_a0, "INSTRUCTION_SHA256", "4" * 64)
    with pytest.raises(rp.ReplayMismatch, match="another bio or instruction"):
        rp.replay_all(items(), out, backend=backend(bio), manifest_sha256=SHA)
    monkeypatch.undo()
    s = rp.replay_all(items(), out, backend=backend(bio), manifest_sha256=SHA)  # the same bio and instruction resume
    assert (s.skipped, s.replayed) == (1, 2)
    with pytest.raises(rp.ReplayMismatch, match="another arm"):  # and an A0 file is never resumed as A0o
        rp.replay_all(items(), out, backend=arm_a0.A0ReplayBackend(local_service(), CALLER, bio, arm="A0"), manifest_sha256=SHA)


# --- the Pseudonym checks --------------------------------------------------------------------------------------------

def test_a_reply_that_still_names_a_pseudonym_is_replaced_by_the_refusal_line(tmp_path):
    bio, _ = sealed_bio(tmp_path)
    db = FakeDatabase()
    (it,) = items([LINES[0]])
    row = arm_a0.A0ReplayBackend(local_service(db, text="ok, ask Person-zzzzzzzz about it<|endoftext|>"), CALLER, bio, arm="A0").replay(it)
    assert row["blocked"] and row["guard_outcome"] == "refused" and "Person-" not in row["reply_text"]
    assert db.turns[0].guard_outcome == "refused" and "Person-" not in db.turns[0].reply_text


# --- the sealed bio -------------------------------------------------------------------------------------------------

def test_load_bio_refuses_a_wrong_hash_loose_mode_missing_or_foreign_meta_and_another_instruction(tmp_path):
    bio, path = sealed_bio(tmp_path)
    assert bio.sha256 == tb.text_sha256(GOOD_BIO) and bio.t == "2026-01" and bio.brief_sha256 == sealed_brief(tmp_path).sha256
    for bad in ("", "nothex", "5" * 63):
        with pytest.raises(arm_a0.BioError, match="required"):
            arm_a0.load_bio(path, bad)
    with pytest.raises(arm_a0.BioError, match="does not hash"):
        arm_a0.load_bio(path, "6" * 64)
    path.write_text(GOOD_BIO + " Edited.", encoding="utf-8")
    with pytest.raises(arm_a0.BioError, match="does not hash"):
        arm_a0.load_bio(path, bio.sha256)
    path.write_text(GOOD_BIO, encoding="utf-8")
    os.chmod(path, 0o644)
    with pytest.raises(arm_a0.BioError, match="mode 600"):
        arm_a0.load_bio(path, bio.sha256)
    os.chmod(path, 0o600)
    meta = tb.meta_path(path)
    good = json.loads(meta.read_text())
    for patch, why in (({"bio_sha256": "7" * 64}, "does not describe"), ({"instruction_sha256": "8" * 64}, "another replay instruction"),
                       ({"t": "2026-13"}, "cutoff"), ({"brief_sha256": "x"}, "does not describe")):
        meta.write_text(json.dumps(good | patch))
        with pytest.raises(arm_a0.BioError, match=why):
            arm_a0.load_bio(path, bio.sha256)
    meta.unlink()
    with pytest.raises(arm_a0.BioError, match="cannot be read"):
        arm_a0.load_bio(path, bio.sha256)


def test_the_bio_applies_from_the_first_instant_of_its_cutoff_month(tmp_path):
    bio, _ = sealed_bio(tmp_path, t="2026-03")
    arm_a0.check_items(items([item_line("on", as_of="2026-03-01T00:00:00+00:00")]), bio)
    with pytest.raises(arm_a0.BioError, match="1 item"):
        arm_a0.check_items(items([item_line("on", as_of="2026-03-01T00:00:00+00:00"), item_line("off", ids=(B,), as_of="2026-02-28T23:59:59+00:00")]), bio)


# --- building: limits, counted redraws, the record ------------------------------------------------------------------

def test_a_draw_that_breaks_a_limit_is_drawn_again_and_every_draw_is_counted(tmp_path):
    over = " ".join(["plain"] * (arm_a0.BIO_MAX_WORDS + 1))
    at_limit = " ".join(["plain"] * arm_a0.BIO_MAX_WORDS)
    assert arm_a0.check_bio(over, BRIEF_TEXT) == "over_limit" and arm_a0.check_bio(at_limit, BRIEF_TEXT) is None
    bad = [over, "   ", FOREIGN, "They said hello to Person-abcdefgh.", "Write to them at a@b.example.com please", "They are dry."]
    assert [arm_a0.check_bio(t, BRIEF_TEXT) for t in bad] == ["over_limit", "empty", "name_not_in_brief", "pseudonym", "contact", None]
    assert arm_a0.check_bio("They know Zorbo well.", BRIEF_TEXT, ["zorbo"]) == "denylisted"
    assert arm_a0.check_bio("They are Dry and short.", BRIEF_TEXT) is None  # a capitalised word the brief holds is not a name
    client = FakeBio(over, "", FOREIGN, GOOD_BIO)
    brief = sealed_brief(tmp_path)
    drawn = arm_a0.draw_bio(client, brief, max_cost_usd=1.0)
    assert drawn.text == GOOD_BIO and drawn.outcomes == ["over_limit", "empty", "name_not_in_brief", "ok"] and len(client.calls) == 4
    assert all(c == client.calls[0] for c in client.calls) and BRIEF_TEXT in client.calls[0]["messages"][0]["content"]  # the same request every draw
    assert drawn.spent_usd > 0 and drawn.usage.input_tokens == 4 * 500


def test_after_the_draw_cap_the_build_fails_and_writes_nothing(tmp_path, capsys):
    brief = sealed_brief(tmp_path)
    client = FakeBio(FOREIGN)
    with pytest.raises(arm_a0.BioError, match="all 5 draws"):
        arm_a0.draw_bio(client, brief, max_cost_usd=1.0)
    assert len(client.calls) == arm_a0.MAX_DRAWS == 5
    out = tmp_path / "out" / "bio.txt"
    client = FakeBio(FOREIGN)
    rc = arm_a0.main(["build-bio", "--brief", str(tmp_path / "brief.txt"), "--expect-brief-sha256", brief.sha256, "--max-cost-usd", "1",
                      "--out", str(out)], client=client, now=NOW)
    assert rc == 2 and "all 5 draws" in capsys.readouterr().err and not out.exists() and not tb.meta_path(out).exists()
    with pytest.raises(arm_a0.BioError, match="--max-draws"):
        arm_a0.draw_bio(FakeBio(GOOD_BIO), brief, max_cost_usd=1.0, max_draws=6)


def test_the_spend_cap_stops_before_a_call_that_could_pass_it(tmp_path):
    brief = sealed_brief(tmp_path)
    client = FakeBio(GOOD_BIO)
    with pytest.raises(CostCapReached):
        arm_a0.draw_bio(client, brief, max_cost_usd=0.0001)
    assert client.calls == []


def test_build_bio_seals_the_bio_with_its_record_and_never_overwrites(tmp_path, capsys):
    brief = sealed_brief(tmp_path)
    out = tmp_path / "priv" / "bio.txt"
    argv = ["build-bio", "--brief", str(tmp_path / "brief.txt"), "--expect-brief-sha256", brief.sha256, "--max-cost-usd", "1", "--out", str(out)]
    client = FakeBio(FOREIGN, GOOD_BIO)
    assert arm_a0.main(argv, client=client, now=NOW) == 0
    printed = json.loads(capsys.readouterr().out)
    sha = tb.text_sha256(GOOD_BIO)
    assert printed["bio_sha256"] == sha and printed["draws"] == 2 and printed["draw_outcomes"] == ["name_not_in_brief", "ok"]
    meta = json.loads(tb.meta_path(out).read_text())
    assert meta["bio_sha256"] == sha and meta["brief_sha256"] == brief.sha256 and meta["t"] == brief.t and meta["model"] == MODEL
    assert meta["instruction_sha256"] == arm_a0.INSTRUCTION_SHA256 and meta["build_prompt_sha256"] == arm_a0.BUILD_PROMPT_SHA256
    assert meta["draws"] == 2 and meta["words"] == len(GOOD_BIO.split()) and GOOD_BIO not in tb.meta_path(out).read_text()
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o600 and stat.S_IMODE(os.stat(tb.meta_path(out)).st_mode) == 0o600
    assert arm_a0.main(["verify-bio", "--bio", str(out), "--expect-sha256", sha]) == 0
    assert json.loads(capsys.readouterr().out)["brief_sha256"] == brief.sha256
    assert arm_a0.main(argv, client=FakeBio(GOOD_BIO), now=NOW) == 2 and "never overwritten" in capsys.readouterr().err


def test_build_bio_refuses_a_wrong_brief_hash_a_loose_brief_and_the_public_repo(tmp_path, capsys):
    brief = sealed_brief(tmp_path)
    base = ["build-bio", "--brief", str(tmp_path / "brief.txt"), "--max-cost-usd", "1"]
    client = FakeBio(GOOD_BIO)
    assert arm_a0.main([*base, "--expect-brief-sha256", "9" * 64, "--out", str(tmp_path / "b1.txt")], client=client) == 2
    assert "does not hash" in capsys.readouterr().err
    os.chmod(tmp_path / "brief.txt", 0o644)
    assert arm_a0.main([*base, "--expect-brief-sha256", brief.sha256, "--out", str(tmp_path / "b2.txt")], client=client) == 2
    assert "mode 600" in capsys.readouterr().err
    os.chmod(tmp_path / "brief.txt", 0o600)
    repo_out = Path(rp.__file__).resolve().parents[4] / "bio-out.txt"
    assert arm_a0.main([*base, "--expect-brief-sha256", brief.sha256, "--out", str(repo_out)], client=client) == 2
    assert "public repo" in capsys.readouterr().err and not repo_out.exists() and client.calls == []
