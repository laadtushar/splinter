"""H10a probe runners (`eval.probe_runner`): rows for every probe, resume, mismatch and wrong-arm refusals, the failed-generation
path, the generator provenance block, and that what is written is what `probes` reads. A fake text backend stands in for the
model (no torch, no GPU, no network); every question and reply is invented."""

from __future__ import annotations

import contextlib
import hashlib
import json
import stat
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from splinter.eval import probe_runner as pr
from splinter.eval import probes
from splinter.twin.errors import UpstreamError
from splinter.voice import generate as vg

from paid_fixtures import PRICE, pay
from test_probes import _built
from test_replay import manifest_file

AS_OF = datetime(2027, 2, 1, tzinfo=timezone.utc)
OWNER = SimpleNamespace(grant_id=None)
OWNER_ID = "00000000-0000-4000-8000-00000000000a"


@pytest.fixture()
def built(tmp_path):
    path, sha, manifest = _built(tmp_path)
    return path, sha, manifest, probes.runner_items(manifest, sha)


@pytest.fixture()
def adapter(tmp_path):
    d = tmp_path / "adapter"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"synthetic w1 adapter weights")
    return d


class FakeText:
    """The `TextBackend` seam: replies with the question's own words, or fails for chosen prompts."""

    def __init__(self, empty_for=(), fail_for=()):
        self.empty_for, self.fail_for, self.prompts = tuple(empty_for), tuple(fail_for), []

    def complete(self, prompt, *, max_new_tokens, temperature, top_p, seed, stop):
        self.prompts.append(prompt)
        if any(s in prompt for s in self.fail_for):
            raise RuntimeError("synthetic model failure with prompt text " + prompt)
        text = "<|endoftext|>" if any(s in prompt for s in self.empty_for) else "invented reply. <|endoftext|>\nextra"
        return vg.Completion(text, 9, 4)


class StubStores:
    def index_models(self, caller):
        return ["fake/embed"]

    def replayed_turn(self, caller, turn_id):
        return SimpleNamespace(replay=True, model_id="local:x", step_down=False, cost_usd=0.0)


class StubService:
    """AskService's face as the probe backend uses it, with a real `LocalGenerator` over the fake text backend."""

    def __init__(self, generator):
        stores = StubStores()
        self.generator = generator
        self.config = SimpleNamespace(owner_id="o", embed_model="fake/embed", embed_revision="r1")
        self.embedder = SimpleNamespace(name="fake/embed", revision="r1")
        self.frozen = None
        self.asked = []
        self.database = SimpleNamespace(session=lambda: contextlib.nullcontext(None), owner_stores=lambda conn, owner, emb, fz: (stores, stores))

    def ask(self, caller, conv, prompt, as_of, *, relationship=None, replay=False):
        self.asked.append((prompt, as_of, replay))
        g = self.generator.generate([{"type": "text", "text": "You are Sam."}], [{"role": "user", "content": prompt}])
        return SimpleNamespace(turn_id="t1", conversation_id="c1", reply=g.reply, evidence_ids=(b"\x01\x02",), blocked=False,
                               claim_checks=())


def w1_backend(adapter, text=None, **kw):
    gen = vg.LocalGenerator("/models/Qwen3-4B-Base", str(adapter), backend=text or FakeText(), **kw)
    return pr.TwinProbeBackend(StubService(gen), OWNER, arm="W1")


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


# --- rows for every item ---------------------------------------------------------------------------------------------------

def test_a_row_is_written_for_every_probe_and_probes_reads_the_file(tmp_path, built, adapter):
    mpath, sha, manifest, items = built
    out = tmp_path / "w1.jsonl"
    s = pr.run_probes(items, out, backend=w1_backend(adapter), manifest_sha256=sha, as_of=AS_OF, code_version="v")
    assert (s.items, s.written, s.failed, s.skipped, s.stopped) == (len(items), len(items), 0, 0, None)
    got = rows(out)
    assert {r["probe_id"] for r in got} == {i["probe_id"] for i in items}
    assert all(r["arm"] == "W1" and r["manifest_sha256"] == sha and r["reply_text"] == "invented reply." for r in got)
    replies, file_sha = probes.load_results(out, "W1", manifest, sha)  # the registered reader accepts it as is
    assert len(replies) == len(items) and file_sha == hashlib.sha256(out.read_bytes()).hexdigest()
    assert stat.S_IMODE(out.stat().st_mode) == 0o600


def test_every_row_carries_the_generator_provenance_block_and_the_as_of(tmp_path, built, adapter):
    _, sha, _, items = built
    out = tmp_path / "w1.jsonl"
    be = w1_backend(adapter)
    pr.run_probes(items[:2], out, backend=be, manifest_sha256=sha, as_of=AS_OF, code_version="v")
    for r in rows(out):
        g = r["generator"]
        assert g == be.provenance()
        assert g["adapter_sha256"] == hashlib.sha256(b"synthetic w1 adapter weights").hexdigest()
        assert g["model_id"].startswith("local:Qwen3-4B-Base+lora-") and g["template_sha256"] == vg.TEMPLATE_SHA256
        assert g["seed"] == vg.DEFAULT_DECODING["seed"]
        assert r["as_of"] == AS_OF.isoformat() and r["turn_id"] == "t1" and r["evidence_ids"] == ["0102"] and r["blocked"] is False


def test_the_service_is_asked_as_a_replay_at_the_as_of_with_only_the_question(tmp_path, built, adapter):
    _, sha, _, items = built
    be = w1_backend(adapter)
    pr.run_probes(items[:2], tmp_path / "w1.jsonl", backend=be, manifest_sha256=sha, as_of=AS_OF, code_version="v")
    assert [(q, a, rep) for q, a, rep in be.ask.asked] == [(i["question"], AS_OF, True) for i in items[:2]]


# --- resume ----------------------------------------------------------------------------------------------------------------

def test_a_rerun_skips_what_is_written_and_retries_what_failed(tmp_path, built, adapter):
    _, sha, _, items = built
    out = tmp_path / "w1.jsonl"
    bad = items[3]["question"]
    s = pr.run_probes(items, out, backend=w1_backend(adapter, FakeText(fail_for=[bad])), manifest_sha256=sha, as_of=AS_OF, code_version="v")
    assert (s.written, s.failed) == (len(items) - 1, 1)
    assert items[3]["probe_id"] not in {r["probe_id"] for r in rows(out)}
    text = FakeText()
    s = pr.run_probes(items, out, backend=w1_backend(adapter, text), manifest_sha256=sha, as_of=AS_OF, code_version="v")
    assert (s.skipped, s.written, s.failed) == (len(items) - 1, 1, 0) and len(text.prompts) == 1
    assert len(rows(out)) == len(items)


def test_max_cost_stops_the_run_and_the_next_one_resumes(tmp_path, built):
    _, sha, _, items = built

    class Priced:
        arm = "W1"

        def provenance(self):
            return None

        def reply(self, question, as_of):
            return {"reply_text": "invented", "cost_usd": 0.4}

    out = tmp_path / "w1.jsonl"
    s = pr.run_probes(items, out, backend=Priced(), manifest_sha256=sha, as_of=AS_OF, max_cost_usd=1.0, code_version="v")
    assert (s.written, s.stopped) == (3, "max_cost")
    s = pr.run_probes(items, out, backend=Priced(), manifest_sha256=sha, as_of=AS_OF, max_cost_usd=1.0, code_version="v")
    assert s.written == 0 and s.stopped == "max_cost"  # already spent 1.2


def test_a_failed_probe_counts_what_its_calls_had_cost_toward_the_cap(tmp_path, built):
    _, sha, _, items = built

    class PaysThenFails:
        arm = "W1"

        def reply(self, question, as_of):
            pay()
            raise RuntimeError("synthetic")

    s = pr.run_probes(items, tmp_path / "w1.jsonl", backend=PaysThenFails(), manifest_sha256=sha, as_of=AS_OF, max_cost_usd=1.5 * PRICE, code_version="v")
    assert (s.stopped, s.failed) == ("max_cost", 2) and s.cost_usd == pytest.approx(2 * PRICE)


# --- refusals --------------------------------------------------------------------------------------------------------------

def test_a_results_file_of_another_manifest_generator_arm_or_as_of_is_refused(tmp_path, built, adapter):
    _, sha, _, items = built
    out = tmp_path / "w1.jsonl"
    pr.run_probes(items[:1], out, backend=w1_backend(adapter), manifest_sha256=sha, as_of=AS_OF, code_version="v")
    before = out.read_bytes()
    other_items = [dict(i, manifest_sha256="2" * 64) for i in items]
    with pytest.raises(pr.ProbeRunnerError, match="another probe manifest"):
        pr.run_probes(other_items, out, backend=w1_backend(adapter), manifest_sha256="2" * 64, as_of=AS_OF)
    with pytest.raises(pr.ProbeRunnerError, match="another generator"):
        pr.run_probes(items, out, backend=w1_backend(adapter, decoding={"seed": 7}), manifest_sha256=sha, as_of=AS_OF)
    other = adapter.parent / "adapter2"
    other.mkdir()
    (other / "adapter_model.safetensors").write_bytes(b"a different adapter")
    with pytest.raises(pr.ProbeRunnerError, match="another generator"):
        pr.run_probes(items, out, backend=w1_backend(other), manifest_sha256=sha, as_of=AS_OF)
    with pytest.raises(pr.ProbeRunnerError, match="As-of another date"):
        pr.run_probes(items, out, backend=w1_backend(adapter), manifest_sha256=sha, as_of=datetime(2027, 3, 1, tzinfo=timezone.utc))
    assert out.read_bytes() == before  # nothing was appended by a refused run


def test_a_results_file_of_the_wrong_arm_is_refused_both_ways(tmp_path, built, adapter):
    _, sha, _, items = built

    class E3Fake:
        arm = "E3"

        def provenance(self):
            return None

        def reply(self, question, as_of):
            return {"reply_text": "invented"}

    out = tmp_path / "e3.jsonl"
    pr.run_probes(items, out, backend=E3Fake(), manifest_sha256=sha, as_of=AS_OF, code_version="v")
    assert {r["arm"] for r in rows(out)} == {"E3"}
    with pytest.raises(pr.ProbeRunnerError, match="another arm"):
        pr.run_probes(items, out, backend=w1_backend(adapter), manifest_sha256=sha, as_of=AS_OF)
    out2 = tmp_path / "w1.jsonl"
    pr.run_probes(items[:1], out2, backend=w1_backend(adapter), manifest_sha256=sha, as_of=AS_OF, code_version="v")
    with pytest.raises(pr.ProbeRunnerError, match="another arm"):
        pr.run_probes(items, out2, backend=E3Fake(), manifest_sha256=sha, as_of=AS_OF)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    with pytest.raises(pr.ProbeRunnerError, match="not JSON"):
        pr.run_probes(items, bad, backend=E3Fake(), manifest_sha256=sha, as_of=AS_OF)


def test_a_row_for_a_probe_the_manifest_does_not_hold_is_refused(tmp_path, built, adapter):
    _, sha, _, items = built
    out = tmp_path / "w1.jsonl"
    out.write_text(json.dumps({"probe_id": "pnope", "arm": "W1", "manifest_sha256": sha, "reply_text": "x", "generator": None}) + "\n")
    with pytest.raises(pr.ProbeRunnerError, match="does not"):
        pr.run_probes(items, out, backend=w1_backend(adapter), manifest_sha256=sha, as_of=AS_OF)


def test_the_as_of_needs_a_time_zone_and_the_arm_must_be_h10a_s(tmp_path, built, adapter):
    _, sha, _, items = built
    with pytest.raises(pr.ProbeRunnerError, match="time zone"):
        pr.run_probes(items, tmp_path / "o.jsonl", backend=w1_backend(adapter), manifest_sha256=sha, as_of=datetime(2027, 2, 1))
    with pytest.raises(pr.ProbeRunnerError, match="unknown arm"):
        pr.TwinProbeBackend(StubService(SimpleNamespace(provenance=lambda: {})), OWNER, arm="A3")
    assert not (tmp_path / "o.jsonl").exists()


def test_the_e3_backend_refuses_naming_what_is_missing(adapter):
    gen = vg.LocalGenerator("/models/Qwen3-4B-Base", str(adapter), backend=FakeText())
    with pytest.raises(pr.ProbeRunnerError, match="needs its context"):
        pr.TwinProbeBackend(StubService(gen), OWNER, arm="E3")


def test_the_backend_refuses_a_grantee_and_a_claude_generator(adapter):
    gen = vg.LocalGenerator("/models/Qwen3-4B-Base", str(adapter), backend=FakeText())
    with pytest.raises(pr.ProbeRunnerError, match="as the Owner"):
        pr.TwinProbeBackend(StubService(gen), SimpleNamespace(grant_id="g1"), arm="W1")
    with pytest.raises(pr.ProbeRunnerError, match="local generator"):
        pr.TwinProbeBackend(StubService(SimpleNamespace()), OWNER, arm="W1")


# --- failed generations ----------------------------------------------------------------------------------------------------

def test_an_empty_reply_is_an_upstream_error_recorded_as_a_failure_never_as_a_row(tmp_path, built, adapter, capsys):
    _, sha, _, items = built
    out = tmp_path / "w1.jsonl"
    text = FakeText(empty_for=[items[1]["question"]], fail_for=[items[2]["question"]])
    be = w1_backend(adapter, text)
    with pytest.raises(UpstreamError):  # the generator's own refusal of an empty reply, as replay A3 sees it
        be.ask.generator.generate([], [{"role": "user", "content": items[1]["question"]}])
    s = pr.run_probes(items, out, backend=be, manifest_sha256=sha, as_of=AS_OF, code_version="v")
    assert (s.written, s.failed) == (len(items) - 2, 2)
    err = capsys.readouterr().err
    assert f"probe_id={items[1]['probe_id']} error=UpstreamError" in err and f"probe_id={items[2]['probe_id']} error=UpstreamError" in err
    assert "invented" not in err and items[2]["question"] not in err  # ids and error classes only
    assert not {items[1]["probe_id"], items[2]["probe_id"]} & {r["probe_id"] for r in rows(out)}
    assert all(r["reply_text"].strip() for r in rows(out))


def test_a_backend_returning_blank_text_is_a_failure_too(tmp_path, built):
    _, sha, _, items = built

    class Blank:
        arm = "W1"

        def provenance(self):
            return None

        def reply(self, question, as_of):
            return {"reply_text": "  \n"}

    s = pr.run_probes(items[:2], tmp_path / "o.jsonl", backend=Blank(), manifest_sha256=sha, as_of=AS_OF, code_version="v", log=open("/dev/null", "w"))
    assert (s.written, s.failed) == (0, 2) and rows(tmp_path / "o.jsonl") == []


# --- the CLI ---------------------------------------------------------------------------------------------------------------

def _cli(tmp_path, built, adapter, *extra, arm="W1"):
    mpath, sha, _, _ = built
    fm, fsha = manifest_file(tmp_path)
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    return ["run", "--arm", arm, "--manifest", str(mpath), "--expect-sha256", sha, "--freeze-manifest", str(fm), "--expect-freeze-sha256", fsha,
            "--owner-id", OWNER_ID, "--claims-json", str(claims), "--as-of", "2027-02-01T00:00:00+00:00", "--base-model", "/m/Qwen3-4B-Base",
            "--adapter", str(adapter), "--out", str(tmp_path / "res.jsonl"), *extra]


def test_the_cli_writes_the_results_file_the_sheet_command_reads(tmp_path, built, adapter, capsys):
    mpath, sha, manifest, items = built
    argv = _cli(tmp_path, built, adapter)
    assert pr.main(argv, backend_factory=lambda: w1_backend(adapter)) == 0
    assert json.loads(capsys.readouterr().out)["written"] == len(items)
    assert pr.main(argv, backend_factory=lambda: w1_backend(adapter)) == 0  # resume: nothing left to do
    assert json.loads(capsys.readouterr().out)["skipped"] == len(items)
    res = tmp_path / "res.jsonl"
    sheet, key = tmp_path / "s.jsonl", tmp_path / "k.jsonl"
    assert probes.main(["sheet", "--manifest", str(mpath), "--expect-sha256", sha, "--results", f"W1={res}", "--sheet-out", str(sheet),
                        "--key-out", str(key)]) == 0


def test_the_cli_exits_1_when_a_probe_failed(tmp_path, built, adapter, capsys):
    _, _, _, items = built
    be = lambda: w1_backend(adapter, FakeText(fail_for=[items[0]["question"]]))  # noqa: E731
    assert pr.main(_cli(tmp_path, built, adapter), backend_factory=be) == 1
    assert json.loads(capsys.readouterr().out)["failed"] == 1


def test_the_cli_refuses_a_wrong_manifest_arm_as_of_and_e3_without_its_inputs_before_anything_runs(tmp_path, built, adapter, capsys):
    built_ = []
    factory = lambda: built_.append(1) or w1_backend(adapter)  # noqa: E731
    argv = _cli(tmp_path, built, adapter)
    bad_sha = argv.copy()
    bad_sha[bad_sha.index("--expect-sha256") + 1] = "0" * 64
    no_zone = argv.copy()
    no_zone[no_zone.index("--as-of") + 1] = "2027-02-01T00:00:00"
    for a in (bad_sha, no_zone):
        assert pr.main(a, backend_factory=factory) == 2, a
        assert "error:" in capsys.readouterr().err
    assert built_ == [] and not (tmp_path / "res.jsonl").exists()
    assert pr.main(_cli(tmp_path, built, adapter, arm="E3")) == 2
    assert "arm E3 needs --elicited-records" in capsys.readouterr().err  # E3's inputs are checked before anything is built
    assert pr.main(argv, backend_factory=lambda: SimpleNamespace(arm="E3")) == 2  # a backend of the other arm
    assert "not --arm W1" in capsys.readouterr().err


def test_the_cli_refuses_to_write_inside_the_public_repo(tmp_path, built, adapter, capsys):
    argv = _cli(tmp_path, built, adapter)
    argv[argv.index("--out") + 1] = str(pr.__file__).replace("probe_runner.py", "inside.jsonl")
    assert pr.main(argv, backend_factory=lambda: w1_backend(adapter)) == 2
    assert "error:" in capsys.readouterr().err


def test_help_has_no_bare_percent(capsys):
    with pytest.raises(SystemExit):
        pr.main(["run", "--help"])
    out = capsys.readouterr().out
    assert "--arm" in out and "--adapter" in out and "%" not in out
