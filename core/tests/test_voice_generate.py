"""Voice v0 slice 3: the local 4B generator (`voice.generate.LocalGenerator`) and arm A3's replay path. A fake text backend
stands in for the model (no torch, no GPU, no network); synthetic text only."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from splinter.voice import render

SYSTEM = [{"type": "text", "text": "You are Sam.", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "Reply briefly."}]
MESSAGES = [{"role": "user", "content": "synthetic question?"}, {"role": "assistant", "content": "earlier reply"},
            {"role": "user", "content": [{"type": "text", "text": "second question"}]}]


class FakeBackend:
    def __init__(self, text=" hello there<|endoftext|>\nUser: more", n_in=11, n_out=3):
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
        "You are Sam.\n\nReply briefly.\n\n"
        "User: synthetic question?\n"
        "Assistant: earlier reply\n"
        "User: second question\n"
        "Assistant:")
    assert vg.render_prompt([], MESSAGES[:1]) == "User: synthetic question?\nAssistant:"  # no system text, no blank line


def test_the_template_sha256_is_stable_and_covers_the_template():
    assert vg.TEMPLATE_SHA256 == hashlib.sha256(json.dumps(render.TEMPLATE_SPEC, sort_keys=True).encode()).hexdigest()
    changed = dict(render.TEMPLATE_SPEC, assistant_open="Assistant: ")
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
    assert vg.cut_reply("  hi there \n<|endoftext|>junk") == "hi there"
    assert vg.cut_reply("a<|endoftext|>b\nUser: c") == "a"
    assert vg.cut_reply("no marker at all \n") == "no marker at all"
    assert vg.cut_reply("one\nUser: two") == "one" and vg.cut_reply("one\nAssistant: two") == "one"  # the model started a new turn
    assert vg.cut_reply("ask the User: he knows") == "ask the User: he knows"  # only a line that opens a turn


@pytest.mark.parametrize("raw", ["", "   \n", "\nUser: later text", "  <|endoftext|>later text"])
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
        return [vg.Completion(f"reply {i}<|endoftext|>", 5, 2) for i in range(len(prompts))]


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
            return [vg.Completion("ok<|endoftext|>", 1, 1), vg.Completion("<|endoftext|>", 1, 0)]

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


# --- turns run at once are batched in turn order, not arrival order (#132) -------------------------------------------

class EchoBackend(FakeBackend):
    """Answers each prompt with `A:<its last user turn>`; `batches` holds the user turns of every backend call, in order."""

    def __init__(self, fail_on=None):
        super().__init__()
        self.batches, self.fail_on = [], fail_on

    def _answer(self, prompts):
        asked = [re.findall(r"^User: (.*)$", p, re.M)[-1] for p in prompts]
        self.batches.append(asked)
        if self.fail_on in asked:
            raise RuntimeError("SECRET-WORDS")
        return [vg.Completion(f" A:{q}<|endoftext|>", 4, 2) for q in asked]

    def complete(self, prompt, **kw):
        return self._answer([prompt])[0]

    def complete_batch(self, prompts, **kw):
        return self._answer(prompts)


def user(text):
    return [{"role": "user", "content": text}]


def run_turns(gen, turns):
    """Run each `turn(gen)` in its slot, on its own thread; returns the batch and each turn's result or exception."""
    batch = gen.ordered_batch(len(turns))

    def one(i):
        with batch.slot(i):
            time.sleep(random.random() * 0.01)  # threads arrive in any order
            return turns[i](gen)

    with ThreadPoolExecutor(len(turns)) as pool:
        futures = [pool.submit(one, i) for i in range(len(turns))]
    return batch, [f.exception() or f.result() for f in futures]


def test_batches_follow_turn_order_whatever_order_the_threads_arrive_in(adapter):
    def turn(i):
        def run(g):
            first = g.generate(SYSTEM, user(f"q{i}")).reply
            return g.generate(SYSTEM, user(f"q{i} again")).reply if i in (0, 2) else first  # two of four are regenerated

        return run

    for _ in range(20):
        be = EchoBackend()
        batch, out = run_turns(make(adapter, be, batch_size=4), [turn(i) for i in range(4)])
        assert be.batches == [["q0", "q1", "q2", "q3"], ["q0 again", "q2 again"]]
        assert batch.calls == [(0, 1, 2, 3), (0, 2)]
        assert out == ["A:q0 again", "A:q1", "A:q2 again", "A:q3"]


def test_a_turn_that_never_generates_or_fails_first_does_not_stall_its_batch(adapter):
    def refused(g):
        return "refused"

    def broken(g):
        raise KeyError("x")

    be = EchoBackend()
    batch, out = run_turns(make(adapter, be, batch_size=4), [refused, lambda g: g.generate(SYSTEM, user("q1")).reply, broken,
                                                             lambda g: g.generate(SYSTEM, user("q3")).reply])
    assert be.batches == [["q1", "q3"]] and batch.calls == [(1, 3)]
    assert (out[0], out[1], out[3]) == ("refused", "A:q1", "A:q3") and isinstance(out[2], KeyError)


def test_a_failed_batch_fails_every_turn_in_it_without_text(adapter):
    _, out = run_turns(make(adapter, EchoBackend(fail_on="q1"), batch_size=2), [lambda g, i=i: g.generate(SYSTEM, user(f"q{i}")) for i in range(2)])
    assert [type(e) for e in out] == [UpstreamError] * 2 and out[0] is not out[1]
    assert {str(e) for e in out} == {"generation failed: RuntimeError"}


def test_an_ordered_batch_is_bounded_and_a_slot_is_entered_once(adapter):
    g = make(adapter, EchoBackend(), batch_size=2)
    for n in (0, 3):
        with pytest.raises(ValueError):
            g.ordered_batch(n)
    batch = g.ordered_batch(1)
    with batch.slot(0):
        pass
    with pytest.raises(ValueError):
        with batch.slot(0):
            pass
    assert g.generate(SYSTEM, user("alone")).reply == "A:alone"  # outside a slot: decoded alone


<<<<<<< HEAD
# --- scoring a prompt again (#134) ------------------------------------------------------------------------------------

class ScoringBackend(BatchBackend):
    def next_token_probs(self, prompt, tokens):
        if "boom" in prompt:
            raise RuntimeError("SECRET-WORDS")
        self.scored = (prompt, tokens)
        return [0.5, 0.25]


def test_a_recorded_prompt_can_be_scored_and_sampled_without_a_reply(adapter):
    be = ScoringBackend()
    g = make(adapter, be)
    with g.recorded_prompts() as prompts:
        g.generate(SYSTEM, MESSAGES)
    g.generate(SYSTEM, MESSAGES)  # outside the block: not recorded
    assert prompts == [(SYSTEM, MESSAGES)]
    assert g.first_token_probs(*prompts[0], ["A", "B"]) == [0.5, 0.25]
    assert be.scored == (vg.render_prompt(SYSTEM, MESSAGES), [" A", " B"])  # the space the template puts before a reply
    assert g.sample_starts(*prompts[0], n=3, seed=5, max_new_tokens=16) == ["hello there"] * 3
    assert [(c["prompt"], c["seed"], c["max_new_tokens"]) for c in be.calls[-3:]] == [(vg.render_prompt(SYSTEM, MESSAGES), s, 16) for s in (5, 6, 7)]
    with pytest.raises(UpstreamError, match="^scoring failed: RuntimeError$"):
        g.first_token_probs([], user("boom"), ["A", "B"])


=======
>>>>>>> origin/main
class ToyTok:
    """Ids 1.. are single characters, 0 is the end token."""

    def __call__(self, s, add_special_tokens):
        return {"input_ids": [0] if s == vg.REPLY_END else [ord(c) for c in s]}

    def decode(self, ids, skip_special_tokens):
        return "".join(vg.REPLY_END if i == 0 else chr(i) for i in ids)


def test_a_marker_that_is_one_token_stops_on_its_id_and_the_others_on_text():
    assert vg.split_stops(ToyTok(), vg.STOP_MARKERS) == ([0], ["\nUser:", "\nAssistant:"])
    assert vg.ends_a_turn("bye\nUser:", vg.TURN_STARTS) and not vg.ends_a_turn("bye\nUser", vg.TURN_STARTS)
    assert max(len(s) for s in vg.TURN_STARTS) <= vg.STOP_TAIL  # one token per character at worst: the tail always holds a whole marker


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


class RegeneratingService(StubService):
    """`ask` as the pipeline calls the generator: once per draft, and a second time for every third item (the claim check)."""

    def __init__(self, generator, broken=()):
        super().__init__(generator)
        self.broken = set(broken)

    def ask(self, caller, conv, prompt, as_of, *, relationship=None, replay=False):
        time.sleep(random.random() * 0.01)
        if prompt in self.broken:
            raise RuntimeError("SECRET-WORDS")
        g = self.generator.generate(SYSTEM, user(prompt))
        if int(prompt[1:]) % 3 == 0:
            g = self.generator.generate(SYSTEM, user(prompt + " again"))
        return SimpleNamespace(turn_id="t1", conversation_id="c1", reply=g.reply, evidence_ids=(), blocked=False, claim_checks=())


def n_items(n):
    return rp.load_items([json.dumps({"item_id": f"i{i}", "prompt_message": f"q{i}", "as_of": AS_OF.isoformat(), "record_ids": [A]})
                          for i in range(n)], FROZEN)


def batched_replay(adapter, out, items, batch_size, broken=(), **kw):
    be, log = EchoBackend(), io.StringIO()
    backend = rp.TwinReplayBackend(RegeneratingService(make(adapter, be, batch_size=batch_size), broken), OWNER, arm=rp.ARM_A3)
    s = rp.replay_all(items, out, backend=backend, manifest_sha256="1" * 64, code_version="v", run_id="r", log=log, **kw)
    return be, s, rp.load_results(out.read_text().splitlines()), log.getvalue()


def test_a_batched_replay_cuts_chunks_in_item_order_and_records_each_rows_batches(tmp_path, adapter):
    be4, s4, rows4, _ = batched_replay(adapter, tmp_path / "b4", n_items(6), 4)
    be1, s1, rows1, _ = batched_replay(adapter, tmp_path / "b1", n_items(6), 1)
    assert be4.batches == [["q0", "q1", "q2", "q3"], ["q0 again", "q3 again"], ["q4", "q5"]]
    assert all(len(b) == 1 for b in be1.batches) and (s4.replayed, s4.failed) == (s1.replayed, s1.failed) == (6, 0)
    assert [r["item_id"] for r in rows4] == [r["item_id"] for r in rows1] == [f"i{i}" for i in range(6)]
    assert [r["reply_text"] for r in rows4] == [r["reply_text"] for r in rows1]
    assert rows4[0]["generator_batches"] == [["i0", "i1", "i2", "i3"], ["i0", "i3"]] and rows4[4]["generator_batches"] == [["i4", "i5"]]
    assert all(set(b) - set(a) == {"generator_batches"} and set(a) <= set(b) for a, b in zip(rows1, rows4))
    assert rows4[0]["generator"] == rows1[0]["generator"] | {"batch_size": 4}


def test_a_resumed_batched_replay_keeps_the_chunk_borders_and_shows_a_smaller_batch(tmp_path, adapter):
    out = tmp_path / "r"
    _, s, _, log = batched_replay(adapter, out, n_items(8), 4, broken=["q1"])
    assert (s.replayed, s.failed) == (7, 1) and "item_id=i1 error=RuntimeError" in log and "SECRET" not in log
    for size in (1, 8):
        with pytest.raises(rp.ReplayMismatch, match="another generator"):
            batched_replay(adapter, out, n_items(8), size)
    be, s, rows, _ = batched_replay(adapter, out, n_items(8), 4)
    assert (s.skipped, s.replayed, be.batches) == (7, 1, [["q1"]])
    assert rows[-1]["item_id"] == "i1" and rows[-1]["generator_batches"] == [["i1"]]


def test_a_run_cut_between_chunks_resumes_with_the_batches_of_an_uncut_run(tmp_path, adapter):
    whole, _, rows, _ = batched_replay(adapter, tmp_path / "whole", n_items(8), 4)
    out = tmp_path / "cut"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows[:4]))
    be, s, resumed, _ = batched_replay(adapter, out, n_items(8), 4)
    assert s.skipped == 4 and be.batches == whole.batches[2:] and resumed == rows


def test_a_batched_replay_checks_the_spend_ceiling_before_each_chunk(tmp_path, adapter):
    out = tmp_path / "r"
    _, _, rows, _ = batched_replay(adapter, out, n_items(4), 2)
    out.write_text("".join(json.dumps(r | {"cost_usd": 1.0}) + "\n" for r in rows[:2]))
    be, s, _, _ = batched_replay(adapter, out, n_items(4), 2, max_cost_usd=2.0)
    assert (s.stopped, s.replayed, be.batches) == ("max_cost", 0, [])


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


def test_a_batched_row_keeps_the_end_token_the_model_wrote_even_when_it_is_also_the_pad_token():
    def got(text, pads, pad=0, stop_ids=(0,)):
        return vg.written(ToyTok(), [*map(ord, text), *[pad] * pads], pad, stop_ids, vg.TURN_STARTS)

    assert got("ab", 3) == ("ab<|endoftext|>", 3)  # wrote two tokens and ended; the rest is padding
    assert got("a\nUser:", 2) == ("a\nUser:", 7)  # opened another turn: every pad is padding
    assert got("abc", 0) == ("abc", 3)  # hit the length limit
    assert got("", 2) == ("<|endoftext|>", 1)  # an empty reply
    assert vg.written(ToyTok(), [97, 0, 7], 7, (0,), ()) == ("a<|endoftext|>", 2)  # a pad token of its own is never the model's
    assert got("ab", 2, stop_ids=()) == ("ab", 2)  # nothing says the pad token was written


def test_the_generator_prompts_in_the_template_the_export_renders():
    msgs = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}]
    text, spans = render.render_example([*msgs, {"role": "assistant", "content": "a2"}], [3])
    assert text == vg.render_prompt([], msgs) + render.REPLY_OPEN + "a2" + render.REPLY_END + "\n"
    assert text.count(render.REPLY_END) == 1 and render.REPLY_END in vg.STOP_MARKERS  # only the reply the loss is on ends on it
    assert vg.cut_reply(text[spans[0][0]:]) == "a2"


def test_the_persona_for_a_plain_text_generator_is_the_same_text_without_its_answer_format():
    from splinter.twin.generate import ClaudeGenerator
    from splinter.twin.prompts import BundledPromptTemplates, without_answer_format
    from splinter.twin.seams import PromptTemplate

    full = BundledPromptTemplates().get("o", "system")
    text = without_answer_format(full)
    assert full.text.startswith(text.text) and full.text[len(text.text):].startswith("\n\nAnswer format: reply with one JSON object")
    assert "JSON" not in text.text and text.text.endswith("Keep replies short, like a chat message.")
    assert text.name == "system_text" and text.sha256 == hashlib.sha256(text.text.encode()).hexdigest() != full.sha256
    with pytest.raises(ValueError, match="no 'Answer format:' part"):
        without_answer_format(PromptTemplate("system", "a private persona", "0" * 64))
    assert vg.LocalGenerator.reply_format == "text" and getattr(ClaudeGenerator, "reply_format", "json") == "json"
