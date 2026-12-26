"""The elicitation arms on Postgres: what each arm's prompt holds (E0 reads none of the elicited Records, E1 up read them, E2 adds the
profile, E3 the exemplar pairs, Clen filler of E3's size), the probe runner's E3 and the decision runner over every arm. A fake
text backend stands in for the model (no torch, no network); every Record and reply is invented."""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from pg_harness import claims  # noqa: E402
from splinter.eval import decision_runner as dr  # noqa: E402
from splinter.eval import decisions as dec  # noqa: E402
from splinter.eval import elicitation_arms as ea  # noqa: E402
from splinter.eval import probe_runner as pr  # noqa: E402
from splinter.ingestion.model import content_hash  # noqa: E402
from splinter.privacy.process import RecordOut  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from splinter.twin.claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker  # noqa: E402
from splinter.twin.expand import HaikuQueryExpander  # noqa: E402
from splinter.voice import generate as vg  # noqa: E402

from learner_fakes import FakeProfileLLM
from elicitation_fixtures import AS_OF, CLOSED, bank_files, elicited_file, elicited_rows, profile_file, write_jsonl  # noqa: E402
from test_arm_a0 import GOOD_BIO, sealed_bio  # noqa: E402
from test_replay import manifest_file  # noqa: E402
from twin_ask_fixtures import FakeAnthropic, config  # noqa: E402
from twin_fixtures import OWNER_A, FakeEmbedder, synthetic_records  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
CALLER = OwnerCaller(OWNER_A, claims(OWNER_A))
UTC = timezone.utc


class FakeText:
    """The `TextBackend` seam: records every prompt; answers a decision prompt by the scenario's number, anything else with prose."""

    def __init__(self, replies: dict[str, str] | None = None):
        self.prompts: list[str] = []
        self.scored: list[str] = []
        self.sampled: list[tuple] = []
        self.replies = replies or {}

    def complete(self, prompt, *, max_new_tokens, temperature, top_p, seed, stop):
        if max_new_tokens == dr.SAMPLE_TOKENS:
            self.sampled.append((prompt, seed))
            return vg.Completion(("A.", "B.", "A.", "A.", "hmm")[(len(self.sampled) - 1) % 5] + "<|endoftext|>", 11, 2)
        self.prompts.append(prompt)
        text = next((v for k, v in self.replies.items() if k in prompt), "A. invented reason")
        return vg.Completion(text + " <|endoftext|>", 11, 5)

    def next_token_probs(self, prompt, tokens):
        assert tokens == [" A", " B"]
        self.scored.append(prompt)
        return [0.6, 0.2]  # leans to the letter A whatever the order


def passive_rows() -> list[dict]:
    rows = []
    for i in range(60):
        when = datetime(2021, 3, 1, 8, tzinfo=UTC) + timedelta(hours=i)
        text = f"passive note {i}: the synthetic tide table lists harbour times for week {i}"
        rows.append({"source_kind": "whatsapp", "event_date": when.isoformat(), "author": "owner", "thread": "Person-pppppppp", "text": text,
                     "quotable": True, "trainable": True, "content_hash": content_hash("whatsapp", "Person-pppppppp", "owner", when, text).hex()})
    return rows


@pytest.fixture()
def seeded(db_url):
    embedder = FakeEmbedder()
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=embedder)
        store.write_records(synthetic_records(1))
        store.write_records([RecordOut(r["source_kind"], datetime.fromisoformat(r["event_date"]), r["author"], r["thread"], r["text"],
                                       r["quotable"], r["trainable"], bytes.fromhex(r["content_hash"])) for r in elicited_rows()])
        store.build_index(embedder)
    return db_url


@pytest.fixture()
def adapter(tmp_path):
    d = tmp_path / "adapter"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"synthetic adapter weights")
    return d


def service(db_url, frozen, adapter, text, **_):
    client = FakeAnthropic()
    gen = vg.LocalGenerator("/models/Qwen3-4B-Base", str(adapter) if adapter else None, backend=text)
    return AskService(config=config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)), embedder=FakeEmbedder(),
                      expander=HaikuQueryExpander(client), generator=gen, checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client),
                      extractor=HaikuClaimExtractor(client), frozen=frozen)


class Inputs:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.path, self.sha = elicited_file(tmp_path)
        self.elicited = ea.load_elicited(self.path, self.sha, CLOSED)
        self.profile_path, self.profile_sha = profile_file(tmp_path, self.elicited)
        self.files = bank_files(tmp_path)
        self.passive = write_jsonl(tmp_path / "passive.jsonl", passive_rows())

    def args(self):
        return ["--elicited-records", str(self.path), "--expect-elicited-sha256", self.sha, "--elicitation-closed", CLOSED.isoformat(),
                "--profile", str(self.profile_path), "--expect-profile-sha256", self.profile_sha,
                "--exemplar-bank", str(self.files.bank), "--exemplar-answers", str(self.files.answers),
                "--heldout-manifest", str(self.files.manifest), "--passive-records", str(self.passive)]


def arm_context(arm, base, inp):
    profile = ea.load_profile(inp.profile_path, inp.profile_sha, inp.elicited, OWNER_A)
    from splinter.twin.guidance import ExemplarSet
    from splinter.twin.vignettes import HeldOutSet, VignetteBank

    ex = ExemplarSet.build(VignetteBank.load(inp.files.bank), ea.load_events(inp.files.answers), heldout=HeldOutSet.load(inp.files.manifest))
    return ea.build_arm(arm, base, elicited=inp.elicited, profile=profile, exemplars=ex, passive=ea.load_passive(inp.passive, inp.elicited))


QUESTION = elicited_rows()[0]["text"]  # an exact match for an elicited Record: the fake embedder retrieves it first


def ask(ctx, caller=CALLER, message=QUESTION):
    return ea.ask_as_owner(ctx.service, caller, message, AS_OF, ctx=ctx)


def test_each_arm_reads_what_item_7_says_it_reads(seeded, adapter, tmp_path):
    from splinter.eval.testset import FrozenTestSet

    text = FakeText()
    base = service(seeded, FrozenTestSet([], sha256="d" * 64), adapter, text)
    inp = Inputs(tmp_path)
    prompts, rows = {}, {}
    for arm in ("E0", "E1", "E2", "E3", "Clen"):
        ctx = arm_context(arm, base, inp)
        if arm == "Clen":
            ctx.plan.begin("x", rows["E3"]["context"]["e3_added_tokens"])
        n = len(text.prompts)
        rows[arm] = ask(ctx)
        prompts[arm] = text.prompts[n]
    seen = {a: p.count("zzvalue") for a, p in prompts.items()}  # the question itself is the elicited text: once; a retrieved copy makes two
    assert seen["E0"] == 1 and seen["Clen"] == 1  # E0 and Clen never read the elicited Records
    assert seen["E1"] >= 2 and seen["E2"] >= 2 and seen["E3"] >= 2
    assert rows["E0"]["context"]["guidance"] is None and rows["E1"]["context"]["guidance"] is None
    g2, g3 = rows["E2"]["context"]["guidance"], rows["E3"]["context"]["guidance"]
    assert g2["profile_cited"] and not g2["exemplars"] and g3["profile_cited"] and g3["exemplars"] == 2
    assert g2["template_sha256"] == g3["template_sha256"] and g2["text_sha256"] != g3["text_sha256"]
    assert "pottery weekend" in prompts["E3"] and "pottery weekend" not in prompts["E2"]
    assert "Tends to:" in prompts["E2"] and "Tends to:" not in prompts["E1"]
    assert rows["E3"]["context"]["e3_added_tokens"] > 0
    clen = rows["Clen"]["context"]["clen"]
    assert clen["target_tokens"] == rows["E3"]["context"]["e3_added_tokens"] and abs(clen["target_tokens"] - clen["added_tokens"]) <= 1
    assert "passive note" in prompts["Clen"]
    for arm, r in rows.items():  # every row says what the arm was
        assert r["context"]["arm"] == arm and r["blocked"] is False


def test_the_probe_runner_runs_e3_end_to_end(seeded, adapter, tmp_path):
    from splinter.eval import probes
    from splinter.eval.testset import FrozenTestSet
    from test_probes import _built

    path, sha, manifest = _built(tmp_path)
    items = probes.runner_items(manifest, sha)[:3]
    text = FakeText()
    base = service(seeded, FrozenTestSet([], sha256="d" * 64), adapter, text)
    ctx = arm_context("E3", base, Inputs(tmp_path))
    be = pr.TwinProbeBackend(ctx.service, CALLER, arm="E3", context=ctx)
    out = tmp_path / "e3.jsonl"
    s = pr.run_probes(items, out, backend=be, manifest_sha256=sha, as_of=AS_OF, code_version="v")
    assert (s.written, s.failed) == (3, 0)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert all(r["arm"] == "E3" and r["context"]["guidance"]["exemplars"] for r in rows)
    with pytest.raises(pr.ProbeRunnerError, match="needs its context"):
        pr.TwinProbeBackend(ctx.service, CALLER, arm="E3")


def test_the_probe_runner_refuses_a_store_without_the_elicited_records(db_url, adapter, tmp_path):
    from splinter.eval.testset import FrozenTestSet

    embedder = FakeEmbedder()
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=embedder)
        store.write_records(synthetic_records(1))
        store.build_index(embedder)
    base = service(db_url, FrozenTestSet([], sha256="d" * 64), adapter, FakeText())
    ctx = arm_context("E3", base, Inputs(tmp_path))
    with pytest.raises(ea.ArmError):
        pr.TwinProbeBackend(ctx.service, CALLER, arm="E3", context=ctx).preflight(AS_OF)


def run_main(seeded, adapter, tmp_path, arm, text, *extra, inp=None, out=None, items=None, sha=None):
    inp = inp or Inputs(tmp_path)
    m, msha = manifest_file(tmp_path)
    claims_path = tmp_path / "claims.json"
    claims_path.write_text(json.dumps(claims(OWNER_A)))
    out = out or tmp_path / f"{arm}.jsonl"
    argv = ["run", "--arm", arm, "--items", str(items or inp.files.items), "--expect-items-sha256", sha or inp.files.items_sha,
            "--freeze-manifest", str(m), "--expect-freeze-sha256", msha, "--owner-id", OWNER_A, "--claims-json", str(claims_path),
            "--as-of", AS_OF.isoformat(), "--out", str(out), "--base-model", "/models/Qwen3-4B-Base", *([] if arm == "A0" else ["--adapter", str(adapter)]), *inp.args(), *extra]
    factory = lambda args, frozen: service(seeded, frozen, args.adapter, text)  # noqa: E731
    return dr.main(argv, service_factory=factory), out, inp


def b_arm_flags(arm, inp, adapter) -> list[str]:
    """What a B arm or A0 takes on top of the shared flags (argparse keeps the last of a repeated one)."""
    if arm == "A0":
        bio, path = sealed_bio(inp.tmp, t="2025-12")
        return ["--bio", str(path), "--expect-bio-sha256", bio.sha256]
    if arm == "B1":
        from splinter.twin.guidance import ExemplarSet
        from splinter.twin.vignettes import HeldOutSet, VignetteBank

        ex = ExemplarSet.build(VignetteBank.load(inp.files.bank), ea.load_events(inp.files.answers), heldout=HeldOutSet.load(inp.files.manifest))
        path = inp.tmp / "b1_profile.json"
        path.write_text(json.dumps(ea.build_exemplar_profile(ex, FakeProfileLLM(), model="fake")))
        return ["--profile", str(path), "--expect-profile-sha256", ea.file_sha256(path)]
    if arm == "B2":
        return ["--b2-candidates", "samples"]
    if arm == "B3":
        d = inp.tmp / "b3"
        d.mkdir()
        (d / "adapter_model.safetensors").write_bytes(b"synthetic dpo weights")
        (d / "run.json").write_text(json.dumps({"stage": "dpo", "status": "completed", "adapter_sha256": vg.adapter_sha256(d),
                                                "init_adapter_sha256": vg.adapter_sha256(adapter),
                                                "data": {"exemplars": {"exemplar_set_sha256": "e" * 64, "pairs": 2}}}))
        return ["--adapter", str(d), "--a3-adapter", str(adapter)]
    if arm in ("W1", "W2"):
        d = inp.tmp / f"w1-{arm}"
        d.mkdir()
        (d / "adapter_model.safetensors").write_bytes(b"synthetic w1 weights")
        (d / "run.json").write_text(json.dumps({"stage": "w1", "status": "completed", "adapter_sha256": vg.adapter_sha256(d),
                                                "init_adapter_sha256": vg.adapter_sha256(adapter),
                                                "data": {"manifest_sha256": "m" * 64, "elicited_records_sha256": inp.sha}}))
        return ["--adapter", str(d), "--a3-adapter", str(adapter)]
    return []


def test_the_decision_runner_runs_every_arm_and_decisions_seals_the_files(seeded, adapter, tmp_path, capsys):
    text = FakeText(replies={"ferry": "B. the next one is fine", "loan": "No idea really"})
    inp = Inputs(tmp_path)
    outs = {}
    e3 = None
    for arm in dec.ARMS:
        extra = ["--e3-results", str(e3)] if arm == "Clen" else b_arm_flags(arm, inp, adapter)
        code, out, _ = run_main(seeded, adapter, tmp_path, arm, text, *extra, inp=inp)
        assert code == 0, capsys.readouterr().err
        outs[arm] = out
        e3 = out if arm == "E3" else e3
    for arm, out in outs.items():
        rows = dr.load_rows(out)
        assert {r["id"] for r in rows} == {"h1", "h2", "h3"} and all(r["arm"] == arm and r["items_sha256"] == inp.files.items_sha for r in rows)
        assert all(r["decision_template_sha256"] and bool(r["generator"]["adapter_sha256"]) == (arm != "A0") for r in rows)
        if arm == "B2":  # its choice is the reranker's pick among A3's, so it keeps A3's own beside it and no probability
            assert {r["id"]: r["a3_choice"] for r in rows} == {"h1": "B", "h2": None, "h3": "A"}
            assert all(r["choice"] in r["rerank"]["candidates"] and r["rerank"]["pairs"] == 2 and "p_a" not in r for r in rows)
            continue
        assert {r["id"]: r["choice"] for r in rows} == {"h1": "B", "h2": None, "h3": "A"}
        # the letter A at .75 in both orders is option A at .75, then at .25: no preference between the options
        assert all(r["p_a"] == pytest.approx(0.5) and r["samples"] == ["A", "B", "A", "A", None] for r in rows)
        assert all(r["letter_probs"] == {"stored": {"A": 0.6, "B": 0.2}, "swapped": {"A": 0.6, "B": 0.2}} for r in rows)
        assert {i: (r.p_a, r.samples) for i, r in dec.load_replies(out).items()} == {r["id"]: (r["p_a"], tuple(r["samples"])) for r in rows}
    decision_prompts = [p for p in text.prompts if "Which would you choose?" in p]
    assert text.scored[::2] == decision_prompts and [p for p, _ in text.sampled] == [p for p in decision_prompts for _ in range(5)]
    assert [s for _, s in text.sampled] == [vg.DEFAULT_DECODING["seed"] + k for k in range(1, 6)] * len(decision_prompts)
    for a, b in zip(text.scored[::2], text.scored[1::2]):  # the swapped prompt differs in the two option lines and nothing else
        x, y = a.splitlines(), b.splitlines()
        diff = [i for i, (p, q) in enumerate(zip(x, y)) if p != q]
        assert len(x) == len(y) and len(diff) == 2 and x[diff[0]].removeprefix("Option A: ") == y[diff[1]].removeprefix("Option B: ")
        assert x[diff[1]].removeprefix("Option B: ") == y[diff[0]].removeprefix("Option A: ")
    a0 = [p for p in decision_prompts if GOOD_BIO in p]
    assert a0 and len(a0) == 3 and all("tide table" not in p and QUESTION not in p for p in a0) and "turn_id" not in dr.load_rows(outs["A0"])[0]
    bare = dr.load_rows(outs["Cø"])
    assert all(r["context"]["elicited_visible"] is False for r in bare) and "turn_id" not in bare[0]
    assert all(r["turn_id"] for r in dr.load_rows(outs["E0"]))
    b3 = dr.load_rows(outs["B3"])[0]
    assert b3["generator"]["adapter_sha256"] == b3["context"]["b3_adapter_sha256"] != b3["context"]["a3_adapter_sha256"]
    sealed = tmp_path / "seal.json"
    h6 = ["--h6a-baseline", "E0", "--h6a-best", "B1", "--h6-items", "stable"]
    replies = sum((["--replies", f"{a}={p}"] for a, p in outs.items()), [])
    assert dec.main(["seal", *replies, "--out", str(sealed)]) == 2  # B arms need the H6 choices
    assert dec.main(["seal", *replies, *h6, "--out", str(sealed)]) == 0
    assert json.loads(sealed.read_text()) and sealed.stat().st_size > 0
    assert f'"sealed": {len(dec.ARMS)}' in capsys.readouterr().out


def test_the_decision_runner_refuses_before_it_loads_a_model(seeded, adapter, tmp_path, capsys):
    text = FakeText()
    inp = Inputs(tmp_path)
    code, out, _ = run_main(seeded, adapter, tmp_path, "E1", text, inp=inp, sha="0" * 64)
    assert code == 2 and "not the published" in capsys.readouterr().err and not out.exists()
    # items that are not the registered held-out bank
    other = write_jsonl(tmp_path / "other.jsonl", [{"id": "h1", "scenario": "A different synthetic scenario.", "options": {"a": "x", "b": "y"}}])
    code, out, _ = run_main(seeded, adapter, tmp_path, "E1", text, inp=inp, items=other, sha=ea.file_sha256(other))
    assert code == 2 and "not the registered held-out bank" in capsys.readouterr().err
    # as-of before the elicitation closed
    m, msha = manifest_file(tmp_path)
    code, out, _ = run_main(seeded, adapter, tmp_path, "E1", text, "--as-of", "2026-01-11T00:00:00+00:00", inp=inp)
    assert code == 2 and "is not after E" in capsys.readouterr().err
    assert text.prompts == []


def test_a_held_out_id_in_the_exemplar_bank_is_refused_by_the_run(seeded, adapter, tmp_path, capsys):
    text = FakeText()
    inp = Inputs(tmp_path)
    bank = json.loads(inp.files.bank.read_text())
    bank["vignettes"].append({"id": "h1", "scenario": "A synthetic ferry leaves in ten minutes.", "options": {"a": "run", "b": "wait"}})
    inp.files.bank.write_text(json.dumps(bank))
    code, _, _ = run_main(seeded, adapter, tmp_path, "E3", text, inp=inp)
    assert code == 2 and text.prompts == []
    assert "held-out" in capsys.readouterr().err


def test_a_results_file_of_another_arm_is_refused(seeded, adapter, tmp_path, capsys):
    text = FakeText()
    inp = Inputs(tmp_path)
    code, out, _ = run_main(seeded, adapter, tmp_path, "E1", text, inp=inp)
    assert code == 0
    n = len(text.prompts)
    code, _, _ = run_main(seeded, adapter, tmp_path, "E2", text, inp=inp, out=out)
    assert code == 2 and "another arm" in capsys.readouterr().err and len(text.prompts) == n
