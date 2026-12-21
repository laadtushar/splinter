"""Voice v0 slice 3: the local 4B generator (`voice.generate.LocalGenerator`) and arm A3's replay path. A fake text backend
stands in for the model (no torch, no GPU, no network); synthetic text only."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from splinter.eval import replay as rp
from splinter.eval.testset import FrozenTestSet
from splinter.twin.contract import ReplyContract
from splinter.twin.errors import UpstreamError
from splinter.twin.generate import Generation
from splinter.twin.pricing import Usage, cost_usd
from splinter.voice import generate as vg

SYSTEM = [{"type": "text", "text": "You are Sam.", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "Reply briefly."}]
MESSAGES = [{"role": "user", "content": "synthetic question?"}, {"role": "assistant", "content": "earlier reply"},
            {"role": "user", "content": [{"type": "text", "text": "second question"}]}]


class FakeBackend:
    def __init__(self, text="hello there<|im_end|>\n<|im_start|>user\nmore", n_in=11, n_out=3):
        self.text, self.n_in, self.n_out, self.calls = text, n_in, n_out, []

    def complete(self, prompt, *, max_new_tokens, temperature, top_p, seed, stop):
        self.calls.append({"prompt": prompt, "max_new_tokens": max_new_tokens, "temperature": temperature, "top_p": top_p, "seed": seed,
                           "stop": tuple(stop)})
        return vg.Completion(self.text, self.n_in, self.n_out)


@pytest.fixture()
def adapter(tmp_path):
    d = tmp_path / "adapter"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"synthetic adapter weights")
    return d


def make(adapter=None, backend=None, **kw):
    return vg.LocalGenerator("/models/Qwen3-4B-Base", str(adapter) if adapter else None, backend=backend or FakeBackend(), **kw)


# --- the prompt template ---------------------------------------------------------------------------------------------

def test_the_prompt_is_the_fixed_plain_template():
    assert vg.render_prompt(SYSTEM, MESSAGES) == (
        "<|im_start|>system\nYou are Sam.\n\nReply briefly.<|im_end|>\n"
        "<|im_start|>user\nsynthetic question?<|im_end|>\n"
        "<|im_start|>assistant\nearlier reply<|im_end|>\n"
        "<|im_start|>user\nsecond question<|im_end|>\n"
        "<|im_start|>assistant\n")


def test_the_template_sha256_is_stable_and_covers_the_template():
    assert vg.TEMPLATE_SHA256 == hashlib.sha256(json.dumps(vg.TEMPLATE_SPEC, sort_keys=True).encode()).hexdigest()
    changed = dict(vg.TEMPLATE_SPEC, assistant_open="<|im_start|>assistant\n\n")
    assert hashlib.sha256(json.dumps(changed, sort_keys=True).encode()).hexdigest() != vg.TEMPLATE_SHA256


def test_a_block_with_no_text_is_a_failed_generation_without_content():
    with pytest.raises(UpstreamError) as e:
        vg.render_prompt([{"type": "image"}], [])
    assert str(e.value) == "the prompt holds a block with no text"


# --- generation ------------------------------------------------------------------------------------------------------

def test_generate_returns_a_plain_reply_with_no_claims_and_zero_cost(adapter):
    be = FakeBackend()
    g = make(adapter, be).generate(SYSTEM, MESSAGES, model="claude-opus-5-5")
    assert isinstance(g, Generation) and g.contract == ReplyContract("hello there", (), ())
    assert g.reply == "hello there" and g.contract.claims == () and g.contract.commitments == ()
    assert g.usage == Usage(input_tokens=11, output_tokens=3) and cost_usd(g.model, g.usage) == 0.0
    assert g.rendered_prompt == {"system": SYSTEM, "messages": MESSAGES}
    assert be.calls[0]["prompt"] == vg.render_prompt(SYSTEM, MESSAGES)  # the model's own id is ignored: the local one generates


def test_the_stop_marker_ends_the_reply_at_the_first_one_and_the_reply_is_stripped():
    assert vg.cut_reply("  hi there \n<|im_end|>junk<|endoftext|>") == "hi there"
    assert vg.cut_reply("a<|endoftext|>b<|im_end|>") == "a"
    assert vg.cut_reply("no marker at all \n") == "no marker at all"
    assert vg.cut_reply("one<|im_start|>user\ntwo") == "one"  # the model started a new turn


@pytest.mark.parametrize("raw", ["", "   \n", "<|im_end|>", "  <|endoftext|>later text"])
def test_an_empty_reply_is_a_failed_generation(raw):
    with pytest.raises(UpstreamError) as e:
        make(backend=FakeBackend(raw)).generate(SYSTEM, MESSAGES)
    assert "later text" not in str(e.value)


def test_a_backend_failure_is_an_upstream_error_that_carries_no_text():
    class Boom:
        def complete(self, prompt, **kw):
            raise RuntimeError(f"CUDA out of memory {prompt}")

    with pytest.raises(UpstreamError) as e:
        make(backend=Boom()).generate(SYSTEM, MESSAGES)
    assert str(e.value) == "generation failed: RuntimeError"


# --- decoding and provenance -----------------------------------------------------------------------------------------

def test_decoding_defaults_are_sent_and_recorded(adapter):
    be = FakeBackend()
    g = make(adapter, be).generate(SYSTEM, MESSAGES)
    sent = be.calls[0]
    assert {k: sent[k] for k in vg.DEFAULT_DECODING} == vg.DEFAULT_DECODING and sent["stop"] == vg.STOP_MARKERS
    for k, v in vg.DEFAULT_DECODING.items():
        assert g.params[k] == v
    assert g.params["template_sha256"] == vg.TEMPLATE_SHA256 and g.params["template"] == vg.TEMPLATE_VERSION
    assert g.params["adapter_sha256"] == hashlib.sha256(b"synthetic adapter weights").hexdigest()
    assert g.params["base_model"] == "Qwen3-4B-Base" and g.params["base_model_revision"] == vg.UNPINNED
    assert g.model == f"local:Qwen3-4B-Base+lora-{g.params['adapter_sha256'][:12]}"


def test_a_registered_decoding_overrides_the_defaults_and_is_recorded():
    be = FakeBackend()
    g = make(backend=be, decoding={"temperature": 0, "seed": 7, "max_new_tokens": 64}).generate(SYSTEM, MESSAGES)
    assert (be.calls[0]["temperature"], be.calls[0]["seed"], be.calls[0]["max_new_tokens"]) == (0, 7, 64)
    assert (g.params["temperature"], g.params["seed"], g.params["max_new_tokens"], g.params["top_p"]) == (0, 7, 64, vg.DEFAULT_DECODING["top_p"])
    assert g.params["adapter_sha256"] is None and g.model == "local:Qwen3-4B-Base"


@pytest.mark.parametrize("bad", [{"top_k": 5}, {"temperature": "hot"}, {"seed": 1.5}, {"top_p": 0}, {"max_new_tokens": 0}, {"temperature": -1}])
def test_a_bad_decoding_is_refused(bad):
    with pytest.raises(ValueError):
        vg.checked_decoding(bad)


def test_the_same_inputs_and_seed_give_the_same_generation(adapter):
    a, b = make(adapter), make(adapter)
    assert a.generate(SYSTEM, MESSAGES) == b.generate(SYSTEM, MESSAGES)
    assert a.provenance() == b.provenance()


def test_the_adapter_hash_is_of_its_weights_and_a_missing_adapter_is_refused(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        vg.adapter_sha256(empty)
    with pytest.raises(ValueError):
        vg.adapter_sha256(tmp_path / "nope")


def test_base_revision_reads_a_cache_snapshot_name_or_the_config_commit_hash(tmp_path):
    snap = tmp_path / "models--x" / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)
    assert vg.base_revision(snap) == "a" * 40
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps({"_commit_hash": "b" * 40}))
    assert vg.base_revision(plain) == "b" * 40


def _download_metadata(model_dir, first_line, name="config.json.metadata"):
    d = model_dir / ".cache" / "huggingface" / "download"
    d.mkdir(parents=True)
    (d / name).write_text(f"{first_line}\netag-synthetic\n1766000000.0\n", encoding="utf-8")


def test_base_revision_reads_the_local_dir_download_metadata(tmp_path):
    local = tmp_path / "model"
    local.mkdir()
    (local / "config.json").write_text(json.dumps({"_commit_hash": "b" * 40}))
    _download_metadata(local, "c" * 40)
    assert vg.base_revision(local) == "c" * 40  # the download metadata comes before the config's _commit_hash
    bare = tmp_path / "bare"
    bare.mkdir()
    _download_metadata(bare, "d" * 40)
    assert vg.base_revision(bare) == "d" * 40  # and needs no config.json commit hash
    snap = tmp_path / "models--x" / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)
    _download_metadata(snap, "c" * 40)
    assert vg.base_revision(snap) == "a" * 40  # a cache snapshot's own name still wins


@pytest.mark.parametrize("first", ["", "C" * 40, "c" * 39, "c" * 41, "not-a-hash", "g" * 40])
def test_a_malformed_download_metadata_line_falls_back(tmp_path, first):
    local = tmp_path / "model"
    local.mkdir()
    _download_metadata(local, first)
    assert vg.base_revision(local) == vg.UNPINNED
    (local / "config.json").write_text(json.dumps({"_commit_hash": "b" * 40}))
    assert vg.base_revision(local) == "b" * 40


def test_the_generator_records_the_local_dir_revision(tmp_path):
    local = tmp_path / "Qwen3-4B-Base"
    local.mkdir()
    _download_metadata(local, "e" * 40)
    g = vg.LocalGenerator(str(local), backend=FakeBackend())
    assert g.params["base_model_revision"] == "e" * 40


# --- merged adapter and batched generation (opt-in) ------------------------------------------------------------------

class BatchBackend(FakeBackend):
    def complete_batch(self, prompts, *, max_new_tokens, temperature, top_p, seed, stop):
        self.calls.append({"batch": list(prompts), "seed": seed, "max_new_tokens": max_new_tokens})
        return [vg.Completion(f"reply {i}<|im_end|>", 5, 2) for i in range(len(prompts))]


def test_the_default_params_are_unchanged_and_the_options_are_recorded_when_set(adapter):
    base = make(adapter).params
    assert "merged_adapter" not in base and "batch_size" not in base
    opt = make(adapter, merge_adapter=True, batch_size=8).params
    assert opt["merged_adapter"] is True and opt["batch_size"] == 8
    assert {k: v for k, v in opt.items() if k not in ("merged_adapter", "batch_size")} == base


@pytest.mark.parametrize("kw", [{"batch_size": 0}, {"batch_size": True}, {"merge_adapter": True}, {"merge_adapter": True, "load_in_4bit": True}])
def test_bad_speed_options_are_refused(adapter, kw):
    with pytest.raises(ValueError):
        make(adapter, **kw) if "load_in_4bit" in kw or "batch_size" in kw else make(None, **kw)


def test_generate_batch_chunks_by_batch_size_and_keeps_the_generation_structure(adapter):
    be = BatchBackend()
    g = make(adapter, be, batch_size=3)
    reqs = [(SYSTEM, [{"role": "user", "content": f"q{i}"}]) for i in range(7)]
    out = g.generate_batch(reqs)
    assert [len(c["batch"]) for c in be.calls] == [3, 3, 1]
    assert [o.reply for o in out] == ["reply 0", "reply 1", "reply 2"] * 2 + ["reply 0"]
    assert all(o.params == g.params and o.model == g.model and o.contract.claims == () for o in out)
    assert out[0].rendered_prompt["messages"] == reqs[0][1]
    assert all(c["seed"] == vg.DEFAULT_DECODING["seed"] for c in be.calls if "batch" in c)


def test_generate_batch_with_batch_size_one_is_the_single_path(adapter):
    be = BatchBackend()
    out = make(adapter, be).generate_batch([(SYSTEM, MESSAGES)] * 2)
    assert len(out) == 2 and all("batch" not in c for c in be.calls)


def test_generate_batch_failed_and_empty_replies(adapter):
    class Empty(BatchBackend):
        def complete_batch(self, prompts, **kw):
            return [vg.Completion("ok<|im_end|>", 1, 1), vg.Completion("<|im_end|>", 1, 0)]

    g = make(adapter, Empty(), batch_size=2)
    reqs = [(SYSTEM, MESSAGES)] * 2
    with pytest.raises(UpstreamError):
        g.generate_batch(reqs)
    got = g.generate_batch(reqs, return_exceptions=True)
    assert got[0].reply == "ok" and isinstance(got[1], UpstreamError)

    class Boom(BatchBackend):
        def complete_batch(self, prompts, **kw):
            raise RuntimeError("SECRET-WORDS")

    got = make(adapter, Boom(), batch_size=2).generate_batch(reqs, return_exceptions=True)
    assert [str(e) for e in got] == ["generation failed: RuntimeError"] * 2


def test_the_package_and_generator_import_without_torch():
    assert not any(m in sys.modules for m in ("torch", "transformers", "peft"))


# --- the A3 replay ---------------------------------------------------------------------------------------------------

A = "aa" * 32
FROZEN = FrozenTestSet([A], sha256="0" * 64)
AS_OF = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)


class StubStores:
    def index_models(self, caller):
        return ["fake/embed"]

    def load_records(self, caller, ids, as_of):
        return []

    def replayed_turn(self, caller, turn_id):
        return SimpleNamespace(replay=True, model_id="local:x", step_down=False, guard_outcome="ok", cost_usd=0.002)


class StubService:
    def __init__(self, generator):
        stores = StubStores()
        self.generator = generator
        self.config = SimpleNamespace(relationship_classes={}, owner_id="o", embed_model="fake/embed", embed_revision="r1")
        self.embedder = SimpleNamespace(name="fake/embed", revision="r1")
        self.frozen = FROZEN
        self.database = SimpleNamespace(session=lambda: contextlib.nullcontext(None), owner_stores=lambda conn, owner, emb, fz: (stores, stores))

    def ask(self, caller, conv, prompt, as_of, *, relationship=None, replay=False):
        g = self.generator.generate(SYSTEM, [{"role": "user", "content": prompt}])
        return SimpleNamespace(turn_id="t1", conversation_id="c1", reply=g.reply, evidence_ids=(), blocked=False, claim_checks=())


OWNER = SimpleNamespace(grant_id=None)


def a3_backend(adapter, **kw):
    return rp.TwinReplayBackend(StubService(make(adapter, **kw)), OWNER, arm=rp.ARM_A3)


def test_the_replay_labels_rows_a3_and_records_the_adapter_sha256(tmp_path, adapter):
    out = tmp_path / "r.jsonl"
    items = rp.load_items([json.dumps({"item_id": "i0", "prompt_message": "synthetic?", "as_of": AS_OF.isoformat(), "record_ids": [A]})], FROZEN)
    s = rp.replay_all(items, out, backend=a3_backend(adapter), manifest_sha256="1" * 64, code_version="v")
    assert s.replayed == 1 and s.failed == 0 and s.cost_usd == 0.002
    (row,) = rp.load_results(out.read_text().splitlines())
    assert row["arm"] == "A3" and rp.arm_of(row) == "A3"
    assert row["model_id"] == "local:x" and row["reply_text"] == "hello there"
    gen = row["generator"]
    assert gen["adapter_sha256"] == hashlib.sha256(b"synthetic adapter weights").hexdigest()
    assert gen["model_id"].startswith("local:Qwen3-4B-Base+lora-") and gen["seed"] == vg.DEFAULT_DECODING["seed"]
    assert gen["template_sha256"] == vg.TEMPLATE_SHA256 and gen["base_model_revision"] == vg.UNPINNED


def test_a_results_file_of_another_adapter_or_decoding_or_arm_is_refused(tmp_path, adapter):
    out = tmp_path / "r.jsonl"
    items = rp.load_items([json.dumps({"item_id": "i0", "prompt_message": "q", "as_of": AS_OF.isoformat(), "record_ids": [A]}),
                           json.dumps({"item_id": "i1", "prompt_message": "q", "as_of": AS_OF.isoformat(), "record_ids": [A]})], FROZEN)
    rp.replay_all(items[:1], out, backend=a3_backend(adapter), manifest_sha256="1" * 64, code_version="v")
    rp.replay_all(items, out, backend=a3_backend(adapter), manifest_sha256="1" * 64, code_version="v")  # same generator: resumes
    assert len(out.read_text().splitlines()) == 2
    with pytest.raises(rp.ReplayMismatch, match="another generator"):
        rp.replay_all(items, out, backend=a3_backend(adapter, decoding={"seed": 1}), manifest_sha256="1" * 64, code_version="v")


def test_arm_and_generator_must_agree(adapter):
    with pytest.raises(ValueError):
        rp.TwinReplayBackend(StubService(make(adapter)), OWNER)  # A3o with the local generator
    with pytest.raises(ValueError):
        rp.TwinReplayBackend(StubService(SimpleNamespace()), OWNER, arm=rp.ARM_A3)  # A3 with the Claude generator
    assert rp.TwinReplayBackend(StubService(SimpleNamespace()), OWNER).provenance() is None  # A3o unchanged: no generator field


def test_the_cli_refuses_inconsistent_generator_options_and_runs_a3_with_the_local_generator(tmp_path, capsys, adapter):
    from test_replay import FakeBackend, item_line, manifest_file

    m, sha = manifest_file(tmp_path)
    its = tmp_path / "items.jsonl"
    its.write_text(item_line("x", ids=(A,)) + "\n")
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    base = ["run", "--manifest", str(m), "--expect-sha256", sha, "--items", str(its), "--owner-id", "00000000-0000-4000-8000-00000000000a",
            "--claims-json", str(claims), "--out", str(tmp_path / "o.jsonl")]
    built = []
    factory = lambda: built.append(1) or FakeBackend()  # noqa: E731
    for extra in (["--arm", "A3"], ["--generator", "local"], ["--base-model", "x"], ["--arm", "A1", "--generator", "local", "--base-model", "x"],
                  ["--generator", "local", "--base-model", "x", "--decoding", "{not json"],
                  ["--generator", "local", "--base-model", "x", "--decoding", '{"top_k": 3}']):
        assert rp.main([*base, *extra], backend_factory=factory) == 2, extra
        assert "error:" in capsys.readouterr().err
    assert built == [] and not (tmp_path / "o.jsonl").exists()

    class A3Backend(FakeBackend):
        arm = "A3"

    assert rp.main([*base, "--generator", "local", "--base-model", "/m/Qwen3-4B-Base", "--adapter", str(adapter)],
                   backend_factory=lambda: A3Backend()) == 0  # --generator local alone implies --arm A3
    capsys.readouterr()
    assert {rp.arm_of(r) for r in rp.load_results((tmp_path / "o.jsonl").read_text().splitlines())} == {"A3"}


def test_the_cli_passes_the_speed_options_and_refuses_them_without_a_local_generator(tmp_path, capsys, adapter, monkeypatch):
    from test_replay import FakeBackend as ReplayFake, item_line, manifest_file

    m, sha = manifest_file(tmp_path)
    its = tmp_path / "items.jsonl"
    its.write_text(item_line("x", ids=(A,)) + "\n")
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    base = ["run", "--manifest", str(m), "--expect-sha256", sha, "--items", str(its), "--owner-id", "00000000-0000-4000-8000-00000000000a",
            "--claims-json", str(claims)]
    for i, extra in enumerate((["--merge-adapter"], ["--batch-size", "4"])):
        assert rp.main([*base, "--out", str(tmp_path / f"r{i}.jsonl"), *extra], backend_factory=ReplayFake) == 2
        assert "error:" in capsys.readouterr().err
    seen = []
    real = vg.LocalGenerator
    monkeypatch.setattr(vg, "LocalGenerator", lambda *a, **kw: seen.append(kw) or real(*a, backend=FakeBackend(), **kw))

    class A3Backend(ReplayFake):
        arm = "A3"

    assert rp.main([*base, "--out", str(tmp_path / "ok.jsonl"), "--generator", "local", "--base-model", "/m/Qwen3-4B-Base", "--adapter",
                    str(adapter), "--merge-adapter", "--batch-size", "8"], backend_factory=A3Backend) == 0
    assert seen[0]["merge_adapter"] is True and seen[0]["batch_size"] == 8
    capsys.readouterr()
    for bad in (["--batch-size", "0"], ["--load-in-4bit", "--merge-adapter"]):
        assert rp.main([*base, "--out", str(tmp_path / "bad.jsonl"), "--generator", "local", "--base-model", "/m/Q", "--adapter", str(adapter), *bad],
                       backend_factory=A3Backend) == 2
        assert "error:" in capsys.readouterr().err


def test_help_has_no_bare_percent(capsys):
    with pytest.raises(SystemExit):
        rp.main(["run", "--help"])
    out = capsys.readouterr().out
    assert "--generator" in out and "--decoding" in out and "%" not in out
