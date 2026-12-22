"""Turn every remaining guessed or unmeasured claim of the Voice pipeline into a measurement, on synthetic data only.

Owner decision 2026-12-21: Modal only TESTS and MEASURES the code the laptop runs. Every text here is invented
(`splinter.voice.verify_fixture`); no real Record, reply or adapter trained on real text is involved.

Each check is its OWN Modal function (own container, own timeout, no keep-warm, `restrict_modal_access`), so one failing check does not
stop the others and they run in parallel. Image, rates, the 12 GiB cap and `estimate_usd` come from `scripts/modal_verify_voice.py` by
import; the pure helpers (comparators, sizing, runbook parsing) are in `splinter.voice.verify_claims` and unit-tested.

Checks (name: what it settles):
  greedy_equivalence      greedy token ids, 8 prompts x 64 new tokens: unmerged batch 1 vs merged batch 1 vs merged batch 8 (Amendment 1n)
  sampled_reproducibility registered sampling (temp 0.7, top_p 0.9, seed 20261221): same seed twice; merged vs unmerged
  ordered_batches         `OrderedBatch` at batch 8: the same turns twice give the same sampled replies; tok/s (#132)
  decision_scoring        p_a (first-token probabilities, both option orders) and five samples per decision item (#134)
  stop_tokens             does a reply end, is it chat text, and does the backend's stopping give the replies transformers' stop_strings gives
  load_in_4bit_generation `load_in_4bit` + adapter, batch 1: tok/s, peak memory, non-empty replies, greedy agreement with bf16
  sft_determinism         two SFT runs from scratch, same seed and data: adapter sha256 and validation loss equal?
  epoch_slice             the same on a tenth of the set (~180k tokens): the rate in minutes
  token_cap               16 examples per step, at most 2,048 padded tokens per micro-batch (#138)
  micro_batch_sweep       the slice at micro-batch 8 x 2 and 16 x 1, same effective batch of 16 (#138)
  full_scale_epoch        ONE epoch of the registered recipe at ~1.8M train tokens (30k examples x ~60 tokens): time, tokens/s, peak memory
  gpu_monitor_command     the runbook's nvidia-smi logging command, run for real, field by field
  w1_beside_a3            W1's second adapter beside A3's (Amendment 1z): training time and peak memory at typical and full lengths, A3's file
                          unchanged, and generation with both adapters active (bf16 and 4-bit base)
  memorisation_audit      `splinter.voice.audit` end to end on the real trainer: canaries inserted once must pass, canaries inserted 100 times must fail
  library_versions        torch/transformers/peft/bitsandbytes/accelerate/CUDA/driver, GPU name and compute capability

Library versions are ALSO folded into every check's output (`environment`), so the separate check is only a cheap way to get them alone.
Every output is plain JSON (no torch types). The 12 GiB cap is applied in every check, as on the laptop.

Run on Modal (spawns the selected checks and prints their function-call ids; `--detach` keeps them running after this command exits):
    modal run --detach scripts/modal_verify_claims.py --checks greedy_equivalence,sft_determinism
    modal run scripts/modal_verify_claims.py --collect fc-...,fc-...      # prints each result, or "pending"
    modal run scripts/modal_verify_claims.py --dry-run                    # the plan and estimates; also runs locally with python
Run on a local GPU (the laptop):
    python scripts/modal_verify_claims.py --checks greedy_equivalence [--model-path DIR] [--where laptop]
Estimates are GUESSES from earlier measurements (see CHECKS); the dry run says so.
"""
import json
import math
import sys
from pathlib import Path

try:
    import modal
except ImportError:  # the laptop run and --dry-run do not need Modal
    modal = None

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), "/app/scripts"):  # locally the scripts folder; in the container the copy made below
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import modal_verify_voice as base  # noqa: E402  (also puts core/src on sys.path)

from splinter.voice import verify_claims as vc  # noqa: E402

CAP_GIB = base.CAP_GIB
GEN_NEW_TOKENS = 64
N_PROMPTS = 8
SAMPLING = {"temperature": 0.7, "top_p": 0.9, "seed": 20261221}  # the values the task registers (generate.DEFAULT_DECODING's)
RUNBOOK = _HERE.parent / "docs" / "runbooks" / "laptop-training.md"
GPU_MONITOR = "gpu_monitor_command"

# name -> (estimated seconds, timeout seconds, one line). Estimates are GUESSES built from measured pieces (comments), not measurements.
CHECKS = {
    "greedy_equivalence": (300, 1200, "greedy ids: unmerged b1 vs merged b1 vs merged b8"),  # 40 start + ~100 SFT + 3 loads 45 + gen 51+35+5
    "sampled_reproducibility": (380, 1200, "sampled: same seed twice; merged vs unmerged"),  # as above with unmerged twice (51 x 2)
    "ordered_batches": (260, 900, "replay batches in turn order: the same turns twice give the same sampled replies; tok/s at batch 8, unmerged and merged"),  # SFT ~100 + 2 loads + 4 x ~20
    "decision_scoring": (220, 900, "p_a and five samples per decision item: seconds, memory at three prompt lengths, agreement with generate"),
    "stop_tokens": (480, 900, "end-token probability, the Twin's real prompt on adapter and base model, stopping against stop_strings: same replies, seconds per call"),
    "load_in_4bit_generation": (400, 1200, "4-bit + adapter: tok/s, memory, greedy agreement with bf16"),  # SFT + 4-bit gen + 4-bit greedy + bf16 greedy
    "sft_determinism": (300, 1200, "two SFT runs, same seed: sha256 and val loss"),  # 40 + 2 x (load 20 + ~100)
    "epoch_slice": (700, 1500, "1 epoch over a tenth of the registered set (~180k train tokens): the rate, without the full epoch's all-or-nothing risk"),
    "token_cap": (420, 1200, "16 examples per step in micro-batches of at most 2,048 tokens: rate on short examples, peak memory on full-length ones"),
    "micro_batch_sweep": (1150, 2400, "the epoch slice at micro-batch 8 x 2 and 16 x 1, no token cap (4 x 4 measured by epoch_slice before Amendment 1o): rate, peak memory, validation loss"),  # 2 x (554 measured at 4 x 4 + load)
    "full_scale_epoch": (2700, 5400, "1 epoch at ~1.8M train tokens, registered recipe. FAILED on Modal at the 5400 s timeout (returned nothing): do not rerun before the slice's rate is known"),  # 1.8M / 702 tok/s = 2564 s + val + load; 702 was at 475-token examples
    "memorisation_audit": (480, 2400, "the memorisation audit twice: canaries x1 (expected pass), canaries x100 (expected fail)"),  # 476 s measured
    "w1_beside_a3": (900, 2400, "W1 training and generation with A3's adapter beneath: seconds, peak memory under the cap, A3's file unchanged"),  # no measured piece for two adapters
    GPU_MONITOR: (100, 300, "the runbook's nvidia-smi logging command, run for real"),  # 70 s of logging + field queries
    "library_versions": (30, 300, "library, CUDA, driver and GPU versions"),
}
ALL_CHECKS = tuple(CHECKS)
LONG_REPEAT = 24  # as scripts/modal_verify_voice.py: examples up to 475 tokens
MICRO_BATCHES = ((8, 2), (16, 1))  # (batch_size, grad_accum), each 16 examples per step, like the 4 x 4 that was the default until Amendment 1o
if modal is not None:
    app = modal.App("splinter-verify-claims")
    # the same image as modal_verify_voice (model layer shared) + that module's file, so `import modal_verify_voice` works in the container
    image = base.image.add_local_file(str(_HERE / "modal_verify_voice.py"), "/app/scripts/modal_verify_voice.py")


def parse_checks(text):
    """`"all"` or a comma list of check names, in the order of CHECKS; an unknown name or an empty list is an error."""
    want = {x.strip() for x in str(text).split(",") if x.strip()}
    if want == {"all"}:
        return ALL_CHECKS
    bad = sorted(want - set(ALL_CHECKS))
    if bad or not want:
        raise ValueError(f"--checks takes 'all' or a comma list of {', '.join(ALL_CHECKS)}; got {text!r}")
    return tuple(x for x in ALL_CHECKS if x in want)


def to_jsonable(x):
    """Round-trip through JSON so nothing but plain types leaves a check; a stray numpy/torch scalar or tensor is converted, any other object is repr'd."""
    def fallback(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if hasattr(o, "item"):
            return o.item()
        return repr(o)
    return json.loads(json.dumps(x, default=fallback))


# --- the GPU context shared by the model checks --------------------------------------------------------------------------------

class Ctx:
    """torch imported, the GiB cap set, a work directory outside any checkout, and the helpers every check uses."""

    def __init__(self, model_path, where):
        import gc
        import os
        import tempfile
        import time

        if sys.platform != "win32":
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch initialises CUDA
        import torch

        from splinter.voice import generate, train, verify_fixture

        self.torch, self.generate, self.train, self.vf, self.time, self.gc = torch, generate, train, verify_fixture, time, gc
        self.model_path, self.where = model_path, where
        self.work = Path(tempfile.mkdtemp(prefix="splinter-claims-"))
        props = torch.cuda.get_device_properties(0)
        self.props = props
        cap = min(CAP_GIB * 2 ** 30, props.total_memory)
        self.cap_gib = round(cap / 2 ** 30, 2)
        torch.cuda.set_per_process_memory_fraction(cap / props.total_memory, 0)

    def gib(self, n):
        return round(n / 2 ** 30, 2)

    def sync(self):
        self.torch.cuda.synchronize()

    def free(self):
        self.gc.collect()
        self.torch.cuda.empty_cache()

    def reset_peaks(self):
        self.free()
        self.torch.cuda.reset_peak_memory_stats()

    def peaks(self):
        return {"peak_allocated_gib": self.gib(self.torch.cuda.max_memory_allocated()), "peak_reserved_gib": self.gib(self.torch.cuda.max_memory_reserved())}

    def environment(self):
        import platform
        import subprocess

        t, p = self.torch, self.props
        try:
            smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
            driver = smi.stdout.strip() if smi.returncode == 0 else f"nvidia-smi rc {smi.returncode}"
        except (OSError, subprocess.SubprocessError) as e:
            driver = f"unavailable ({type(e).__name__})"
        return {"python": platform.python_version(), "torch": t.__version__, "cuda_runtime": t.version.cuda, "cudnn": t.backends.cudnn.version(),
                "gpu": p.name, "compute_capability": list(t.cuda.get_device_capability(0)), "total_gib": self.gib(p.total_memory), "cap_gib": self.cap_gib,
                "bf16_supported": bool(t.cuda.is_bf16_supported()), "driver_and_gpu_name": driver, "libraries": self.train.library_versions(), "where": self.where}


def run_summary(run_dir):
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    keep = ("status", "stage", "where", "gpu_name", "wall_time_s", "gpu_hours", "adapter_sha256", "base_revision", "error", "counts", "config_hash")
    s = {k: run[k] for k in keep if k in run}
    s["epochs"] = [{k: v for k, v in e.items() if isinstance(v, (int, float, bool)) or v is None} for e in run.get("epochs", [])]
    return s


def timed_backend(ctx):
    """The real `TorchBackend`; only times the model load and `train()` (as modal_verify_voice's)."""
    torch, time = ctx.torch, ctx.time

    class TimedBackend(ctx.train.TorchBackend):
        load_s = train_s = None

        def _load(self, cfg, init_adapter):
            ctx.sync()
            t = time.time()
            r = super()._load(cfg, init_adapter)
            ctx.sync()
            self.load_s = time.time() - t
            return r

        def train(self, job):
            ctx.sync()
            t = time.time()
            try:
                return super().train(job)
            finally:
                ctx.sync()
                self.train_s = time.time() - t

    return TimedBackend()


def train_sft(ctx, files, name, *, epochs=1, seed=0, backend=None, overrides=None):
    """`train.main sft` (the real trainer, shipped defaults except `epochs` and `overrides`) on `files`; returns `(run directory, run summary)`."""
    data = ctx.vf.write_files(files, ctx.work / f"{name}_export")
    cfg = ctx.work / f"{name}.json"
    cfg.write_text(json.dumps({"base_model": ctx.model_path, "epochs": epochs} | (overrides or {})), encoding="utf-8")
    out = ctx.work / f"{name}_out"
    rc = ctx.train.main(["sft", "--config", str(cfg), "--data", str(data), "--out", str(out), "--where", ctx.where, "--seed", str(seed)],
                        backend=backend or ctx.train.TorchBackend())
    if rc != 0:
        raise RuntimeError(f"train.main returned {rc}")
    ctx.free()
    return out, run_summary(out)


class generator:
    """`with generator(ctx, adapter, merge=True) as (g, backend):` a real `LocalGenerator` and its loaded `HFBackend`; freed on exit.
    `self.load_s` and `self.load_peak_gib` describe the load."""

    def __init__(self, ctx, adapter, *, merge=False, four_bit=False, batch_size=1, under=None):
        self.c, self.adapter, self.kw = ctx, adapter, {"merge_adapter": merge, "load_in_4bit": four_bit, "batch_size": batch_size}
        if under is not None:
            self.kw["under"] = str(under)

    def __enter__(self):
        c = self.c
        c.reset_peaks()
        self.g = c.generate.LocalGenerator(c.model_path, str(self.adapter), decoding={"max_new_tokens": GEN_NEW_TOKENS}, **self.kw)
        c.sync()
        t = c.time.time()
        self.backend = self.g.backend  # loads the base model and the adapter (merges when asked)
        c.sync()
        self.load_s, self.load_peak_gib = round(c.time.time() - t, 1), c.gib(c.torch.cuda.max_memory_allocated())
        return self.g, self.backend

    def __exit__(self, *exc):
        # the caller's `with ... as (g, be)` names outlive the block, so drop the weights from the objects themselves; deleting only
        # this object's references left the unmerged bf16 model (7.6 GiB) on the GPU when the merged one loaded (OOM under the 12 GiB cap)
        self.backend.model = self.backend.tokenizer = None
        self.g._backend = None
        del self.g, self.backend
        self.c.free()
        return False


def gen_ids(ctx, backend, prompts, *, batch, temperature=0.0, top_p=0.9, seed=SAMPLING["seed"]):
    """Run `backend.complete` (batch 1) or `complete_batch` (batch > 1) on `prompts` and return `(token ids per prompt, seconds, output tokens, non-empty count)`.
    The ids are the real `model.generate` outputs, captured by wrapping that one method (no copy of the backend's code), cut of the prompt and of trailing pad
    tokens. Greedy when `temperature` is 0."""
    gen = ctx.generate
    tok = backend.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rendered = [gen.render_prompt([], [{"role": "user", "content": p}]) for p in prompts]
    seen, orig = [], backend.model.generate

    def wrapped(*a, **k):
        out = orig(*a, **k)
        seen.append((out.detach().cpu(), int(k["input_ids"].shape[1])))
        return out

    backend.model.generate = wrapped
    kw = {"max_new_tokens": GEN_NEW_TOKENS, "temperature": temperature, "top_p": top_p, "seed": seed, "stop": gen.STOP_MARKERS}
    try:
        ctx.sync()
        t = ctx.time.time()
        done = []
        if batch == 1:
            done = [backend.complete(p, **kw) for p in rendered]
        else:
            for lo in range(0, len(rendered), batch):
                done += backend.complete_batch(rendered[lo:lo + batch], **kw)
        ctx.sync()
        dt = ctx.time.time() - t
    finally:
        backend.model.__dict__.pop("generate", None)  # back to the class's method
    ids = [vc.trim_pad(row[width:].tolist(), pad) for out, width in seen for row in out]
    return ids, round(dt, 2), sum(d.output_tokens for d in done), sum(bool(gen.cut_reply(d.text).strip()) for d in done)


def _row(label, ids, secs, n_tok, n_ok):
    return {label: {"seconds": secs, "output_tokens": n_tok, "tok_per_s": round(n_tok / secs, 1) if secs else None, "n_non_empty": n_ok,
                    "token_counts": [len(x) for x in ids]}}


# --- the checks ----------------------------------------------------------------------------------------------------------------

def check_greedy_equivalence(c):
    out, summ = train_sft(c, c.vf.build_sft_export(), "sft")
    adapter, ps, res = out / "adapter", list(c.vf.PROMPTS[:N_PROMPTS]), {"train": summ, "decoding": {"do_sample": False, "max_new_tokens": GEN_NEW_TOKENS, "n_prompts": N_PROMPTS}}
    gu, gm = generator(c, adapter), generator(c, adapter, merge=True)
    with gu as (_, be):
        a, *ra = gen_ids(c, be, ps, batch=1)
        res["unmerged_batch1"] = {**_row("x", a, *ra)["x"], **c.peaks(), "load_s": gu.load_s}
        u8, *ru8 = gen_ids(c, be, ps, batch=N_PROMPTS)  # the path the arms would take if merging is ruled out: batched, adapter unmerged
        res["unmerged_batch8"] = {**_row("x", u8, *ru8)["x"], **c.peaks()}
    with gm as (_, be):
        b, *rb = gen_ids(c, be, ps, batch=1)
        d, *rd = gen_ids(c, be, ps, batch=N_PROMPTS)
        res["merged_batch1"], res["merged_batch8"] = _row("x", b, *rb)["x"], _row("x", d, *rd)["x"]
        res["merged_load_s"], res["merged_peaks"] = gm.load_s, c.peaks()
    res["unmerged_vs_merged_batch1"] = vc.compare_ids(a, b)
    res["unmerged_vs_merged_batch8"] = vc.compare_ids(a, d)
    res["merged_batch1_vs_merged_batch8"] = vc.compare_ids(b, d)
    res["unmerged_batch1_vs_unmerged_batch8"] = vc.compare_ids(a, u8)
    res["merging_changes_greedy_replies"] = not res["unmerged_vs_merged_batch1"]["all_match"]
    res["batching_changes_greedy_replies"] = not res["merged_batch1_vs_merged_batch8"]["all_match"]
    res["batching_changes_unmerged_greedy_replies"] = not res["unmerged_batch1_vs_unmerged_batch8"]["all_match"]
    res["note"] = "token ids of model.generate, prompt and trailing pad removed; first_diff is the 0-based position in the generated ids"
    return res


def check_sampled_reproducibility(c):
    out, summ = train_sft(c, c.vf.build_sft_export(), "sft")
    adapter, ps = out / "adapter", list(c.vf.PROMPTS[:N_PROMPTS])
    res = {"train": summ, "sampling": SAMPLING, "generate.DEFAULT_DECODING": {k: c.generate.DEFAULT_DECODING[k] for k in SAMPLING}}
    with generator(c, adapter) as (_, be):
        s1, *r1 = gen_ids(c, be, ps, batch=1, **SAMPLING)
        s2, *r2 = gen_ids(c, be, ps, batch=1, **SAMPLING)
    with generator(c, adapter, merge=True) as (_, be):
        m1, *rm = gen_ids(c, be, ps, batch=1, **SAMPLING)
        m8, *r8 = gen_ids(c, be, ps, batch=N_PROMPTS, **SAMPLING)
    res["unmerged_batch1_run1"], res["unmerged_batch1_run2"] = _row("x", s1, *r1)["x"], _row("x", s2, *r2)["x"]
    res["unmerged_run1_vs_run2"] = vc.compare_ids(s1, s2)
    res["merged_batch1_vs_unmerged_batch1"] = vc.compare_ids(m1, s1)
    res["merged_batch8_vs_merged_batch1"] = vc.compare_ids(m8, m1)  # extra: batching changes the sampled stream
    res["same_seed_reproducible"] = res["unmerged_run1_vs_run2"]["all_match"]
    res["merged_equals_unmerged_sampled"] = res["merged_batch1_vs_unmerged_batch1"]["all_match"]
    return res


def check_ordered_batches(c):
    """`OrderedBatch` on the real model (#132): 16 turns in two chunks of 8, each turn one registered sampled reply and every third turn a second one (as the
    claim check regenerates), threads started in a shuffled order, the whole thing twice per path. The replies must be the same both times; the rate is output tokens
    over wall time for the generator alone (a real replay also waits on Claude for the query expansion and the claim check)."""
    import random
    from concurrent.futures import ThreadPoolExecutor

    out, summ = train_sft(c, c.vf.build_sft_export(), "sft")
    prompts = [f"{p} ({k})" for k in ("first", "second") for p in c.vf.PROMPTS[:N_PROMPTS]]

    def run(g, seed):
        replies, calls, tokens, rng = {}, [], 0, random.Random(seed)

        def turn(batch, slot, i, wait):
            with batch.slot(slot):
                c.time.sleep(wait)
                gens = [g.generate([], [{"role": "user", "content": prompts[i]}])]
                if i % 3 == 0:
                    gens.append(g.generate([], [{"role": "user", "content": prompts[i] + " Say it again, shorter."}]))
                return [x.reply for x in gens], sum(x.usage.output_tokens for x in gens)

        c.sync()
        t = c.time.time()
        for lo in range(0, len(prompts), N_PROMPTS):
            batch = g.ordered_batch(N_PROMPTS)
            with ThreadPoolExecutor(N_PROMPTS) as pool:
                futures = [pool.submit(turn, batch, k, lo + k, rng.random() * 0.05) for k in range(N_PROMPTS)]
            for k, f in enumerate(futures):
                replies[lo + k], n = f.result()
                tokens += n
            calls.append(batch.calls)
        c.sync()
        dt = c.time.time() - t
        return [replies[i] for i in range(len(prompts))], calls, {"seconds": round(dt, 2), "output_tokens": tokens, "tok_per_s": round(tokens / dt, 1)}

    res = {"train": summ, "sampling": SAMPLING, "max_new_tokens": GEN_NEW_TOKENS}
    for name, merge in (("unmerged", False), ("merged", True)):
        with generator(c, out / "adapter", merge=merge, batch_size=N_PROMPTS) as (g, _):
            r1, calls1, rate1 = run(g, 1)
            r2, calls2, rate2 = run(g, 2)
        res[name] = {"run1": rate1, "run2": rate2, "same_batches": calls1 == calls2, "batches": calls1,
                     "n_turns_same_replies": sum(a == b for a, b in zip(r1, r2)), "n_turns": len(prompts), **c.peaks()}
    return res


def check_decision_scoring(c):
    """`p_a` and the five samples of the decision runner (#134) on the real model: seconds per item and peak memory at three prompt lengths, whether the first-token
    probabilities equal the ones `generate` itself computes for that prompt, and whether both repeat exactly. Unmerged adapter: the path the runner takes."""
    out, summ = train_sft(c, c.vf.build_sft_export(), "sft")
    item = ("You are at the station and the bus is about to leave.\n\nOption A: {}\nOption B: {}\n\nWhich would you choose? "
            "Begin your reply with the single letter A or B, then give your reason in one sentence.")
    filler = "Evidence line: we met near the old bridge and talked about the lantern. "
    res = {"train": summ, "n_samples": 5, "sample_tokens": 16}
    with generator(c, out / "adapter") as (g, be):
        for words in (0, 120, 280):
            q = [[{"role": "user", "content": filler * words + item.format(*o)}] for o in (("run for it", "take the next one"), ("take the next one", "run for it"))]
            prompt = c.generate.render_prompt([], q[0])
            enc = be.tokenizer(prompt, return_tensors="pt").to(be.model.device)
            c.reset_peaks()
            c.sync()
            t = c.time.time()
            probs = [g.first_token_probs([], m, ["A", "B"]) for m in q]
            c.sync()
            t_probs = c.time.time() - t
            samples = g.sample_starts([], q[0], n=5, seed=SAMPLING["seed"] + 1, max_new_tokens=16)
            c.sync()
            t_all, peaks = c.time.time() - t, c.peaks()
            with c.torch.no_grad():
                step = be.model.generate(**enc, max_new_tokens=1, do_sample=False, output_logits=True, return_dict_in_generate=True).logits[0][0].float()
            ref = [float(c.torch.softmax(step, -1)[be.tokenizer(x, add_special_tokens=False)["input_ids"][0]]) for x in (" A", " B")]
            res[f"prompt_{int(enc['input_ids'].shape[1])}_tokens"] = {
                "letter_probs": probs, "generate_probs": ref, "max_abs_difference": max(abs(a - b) for a, b in zip(probs[0], ref)),
                "seconds_two_orders": round(t_probs, 2), "seconds_item": round(t_all, 2), "sample_starts": samples, **peaks,
                "repeats_exactly": probs == [g.first_token_probs([], m, ["A", "B"]) for m in q]
                and samples == g.sample_starts([], q[0], n=5, seed=SAMPLING["seed"] + 1, max_new_tokens=16)}
    return res


# Invented people and messages. (evidence lines, message)
PIPELINE_CASES = (
    (("[R1] 2026-03-02 friend: are you still going to the climbing gym", "[R2] 2026-03-02 Owner: yes twice a week, tuesday and friday"), "climbing this week?"),
    (("[R1] 2026-02-11 colleague: did the deploy go out", "[R2] 2026-02-11 Owner: it did, took three tries though"), "how did that deploy end up going"),
    (("[R1] 2026-01-20 friend: what did you cook", "[R2] 2026-01-20 Owner: dal and rice, burnt the first batch"), "what was that thing you burnt"),
    (("[R1] 2026-04-05 friend: movie on saturday?", "[R2] 2026-04-05 Owner: cant, visiting my cousin"), "free on saturday?"),
    (("[R1] 2026-03-15 friend: which laptop did you get", "[R2] 2026-03-15 Owner: the refurbished one, half the price"), "is the new laptop any good"),
    (("[R1] 2026-02-27 friend: hows the plant", "[R2] 2026-02-27 Owner: dead. i forgot it for two weeks"), "how is your plant doing"),
    (("[R1] 2026-05-01 friend: did you finish the book", "[R2] 2026-05-01 Owner: halfway, the middle drags"), "should i read that book you had"),
    (("[R1] 2026-03-30 friend: tea or coffee", "[R2] 2026-03-30 Owner: tea always, coffee makes me jittery"), "coffee tomorrow?"),
)


def pipeline_prompts(c) -> dict[str, list[str]]:
    """The 8 cases as the replay sends them (`as_sent`: persona without its answer format, evidence block, message, the shipped template), and the two
    prompts it replaced: `with_json`, the persona with its "Answer format" part, and `chatml`, `as_sent` in ChatML turns (templates v1 and v2).
    `a0`: the same messages as arm A0 sends them, its instruction and an invented bio and no evidence (Amendment 1q)."""
    from datetime import datetime, timezone

    from splinter.eval import arm_a0
    from splinter.twin import prompts as tp

    bio = arm_a0.Bio("They like routine, keep messages short and dry, tease close friends and decide quickly on small things. They avoid making plans far ahead.",
                     "0" * 64, "2026-06-01", "0" * 64)
    full, asof = tp.BundledPromptTemplates().get("o", "system"), datetime(2026, 6, 1, tzinfo=timezone.utc)
    persona = {"json": full.text, "text": tp.without_answer_format(full).text}
    persona = {k: v.replace("{owner_name}", "Sam").strip() for k, v in persona.items()}
    users = [tp.user_block(m, "\n".join(e), asof) for e, m in PIPELINE_CASES]
    ours = {k: [c.generate.render_prompt([p], [{"role": "user", "content": u}]) for u in users] for k, p in (("as_sent", persona["text"]), ("with_json", persona["json"]))}
    ours["a0"] = [c.generate.render_prompt([arm_a0.system_text(bio, asof)], [{"role": "user", "content": m}]) for _, m in PIPELINE_CASES]
    return ours | {"chatml": [f"<|im_start|>system\n{persona['text']}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n" for u in users]}


def check_stop_tokens(c):
    """Whether the local models end their replies, on an adapter of the epoch slice (2,720 examples) and on the base model (arms A0 and A2).
    `p_end`: the probability of the end token where 16 validation replies really end. `replies`: the prompts of `pipeline_prompts` at the
    registered decoding and limit; `n_ended` counts replies that stopped before the limit, `n_marker` those with a stop marker in the text, `n_json`
    those written as JSON. `stopping`: the backend's own stopping against transformers' `stop_strings` on the same calls: equal replies, and seconds."""
    measure = _epoch_measure(c, vc.TARGET_TRAIN_TOKENS // 10, overrides=TOKEN_CAP, name="stop")
    c.free()
    out, summ = c.work / "stop_out", {k: measure[k] for k in ("train", "tok_per_s", "n_train_examples")}
    cfg = c.train.load_config("sft", {"base_model": c.model_path, "epochs": 1} | TOKEN_CAP)
    val = c.train.plan_sft(cfg, c.work / "stop_export")[1][:16]
    short = [c.generate.render_prompt([], [{"role": "user", "content": p}]) for p in c.vf.PROMPTS[:N_PROMPTS]]
    twin, stops, limit = pipeline_prompts(c), c.generate.STOP_MARKERS, c.generate.DEFAULT_DECODING["max_new_tokens"]
    kw = {k: SAMPLING[k] for k in ("temperature", "top_p", "seed")} | {"stop": stops}
    res = {"train": summ, "template": c.generate.TEMPLATE_VERSION, "p_end": {}, "replies": {}, "stopping": {}}
    shipped = c.generate.HFBackend._stop_kwargs

    def by_strings(be, stop, width):
        return {"stop_strings": list(stop), "tokenizer": be.tokenizer}, [], list(stop)

    with generator(c, out / "adapter", batch_size=N_PROMPTS) as (_, be):
        end_ids, texts = c.generate.split_stops(be.tokenizer, stops)
        res["stops"] = {"ids": end_ids, "texts": texts, "text_tokens": [len(be.tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]}

        def p_end():
            ps = []
            for e in val:
                ids, labels, _ = c.train.TorchBackend._encode(be.tokenizer, e["messages"], e["loss_turns"], cfg.max_seq_len)
                at = max(i for i, x in enumerate(labels) if x != -100)
                if ids[at] != end_ids[0]:
                    raise RuntimeError("a validation target does not end on the end marker")
                with c.torch.no_grad():
                    logits = be.model(input_ids=c.torch.tensor([ids[:at]], device=be.model.device)).logits[0, -1].float()
                ps.append(round(float(c.torch.softmax(logits, -1)[end_ids[0]]), 4))
            return {"min": min(ps), "median": sorted(ps)[len(ps) // 2], "max": max(ps)}

        def replies(prompts):
            done = be.complete_batch(prompts, max_new_tokens=limit, **kw)
            cut = [c.generate.cut_reply(x.text) for x in done]
            return {"n": len(done), "n_ended": sum(x.output_tokens < limit for x in done), "n_marker": sum(any(m in x.text for m in stops) for x in done),
                    "n_json": sum(t.startswith(("{", "```")) or '"reply_text"' in t for t in cut), "output_tokens": [x.output_tokens for x in done],
                    "prompt_tokens": max(x.input_tokens for x in done), "replies": [t[:120] for t in cut]}

        def compare(prompts, tokens, singles):
            """Both ways twice, alternating, and the second pass is timed: the first pays for first-call costs."""
            got, secs = {}, {}
            try:
                for name, fn in (("stop_strings", by_strings), ("shipped", shipped)) * 2:
                    c.generate.HFBackend._stop_kwargs = fn
                    c.sync()
                    t = c.time.time()
                    one = [be.complete(p, max_new_tokens=tokens, **kw) for p in prompts] if singles else []
                    c.sync()
                    t1 = c.time.time()
                    many = be.complete_batch(prompts, max_new_tokens=tokens, **kw)
                    c.sync()
                    secs[name] = {"batch_of_8": round(c.time.time() - t1, 2)} | ({"per_single_call": round((t1 - t) / len(prompts), 2)} if singles else {})
                    got[name] = [c.generate.cut_reply(x.text) for x in [*one, *many]]
            finally:
                c.generate.HFBackend._stop_kwargs = shipped
            return {"n": len(got["shipped"]), "n_equal": sum(a == b for a, b in zip(*got.values())), "seconds": secs, "limit": tokens}

        res["p_end"]["adapter"] = p_end()
        res["replies"]["adapter"] = {k: replies(twin[k]) for k in ("as_sent", "with_json")}
        res["stopping"]["adapter"] = compare(short, GEN_NEW_TOKENS, True)
        with be.model.disable_adapter():
            res["p_end"]["base"] = p_end()
            res["replies"]["base"] = {k: replies(v) for k, v in twin.items()}
            res["replies"]["base"]["message_only"] = replies(short)  # no persona: where a base model is most likely to run on
            res["stopping"]["base"] = compare(short, 128, False)
    return res


def check_load_in_4bit_generation(c):
    out, summ = train_sft(c, c.vf.build_sft_export(), "sft")
    adapter, ps = out / "adapter", list(c.vf.PROMPTS[:N_PROMPTS])
    res = {"train": summ}
    g4 = generator(c, adapter, four_bit=True)
    with g4 as (g, be4):
        res["load_s"], res["load_peak_allocated_gib"] = g4.load_s, g4.load_peak_gib
        replies, tot_tok, tot_s = [], 0, 0.0
        for p in ps:  # the registered decoding through the real LocalGenerator, one reply at a time
            c.sync()
            t = c.time.time()
            try:
                d = g.generate([], [{"role": "user", "content": p}])
            except Exception as e:  # noqa: BLE001 - an empty reply raises by design: recorded as a failed reply
                replies.append({"error": type(e).__name__})
                continue
            c.sync()
            dt = c.time.time() - t
            tot_tok, tot_s = tot_tok + d.usage.output_tokens, tot_s + dt
            replies.append({"chars": len(d.reply), "output_tokens": d.usage.output_tokens, "non_empty": bool(d.reply.strip())})
        res["registered_decoding"] = {"replies": replies, "all_non_empty": all(r.get("non_empty") for r in replies), "output_tokens": tot_tok,
                                      "seconds": round(tot_s, 2), "tok_per_s": round(tot_tok / tot_s, 1) if tot_s else None}
        res.update(c.peaks())  # this generator alone: reset when it opened
        ids4, *r4 = gen_ids(c, be4, ps, batch=1)
        res["greedy_4bit"] = _row("x", ids4, *r4)["x"]
    with generator(c, adapter) as (_, be):
        ids16, *r16 = gen_ids(c, be, ps, batch=1)
        res["greedy_bf16_unmerged"] = _row("x", ids16, *r16)["x"]
    res["greedy_agreement_4bit_vs_bf16"] = vc.compare_ids(ids4, ids16)
    return res


def check_sft_determinism(c):
    runs = []
    for name in ("run_a", "run_b"):
        out, summ = train_sft(c, c.vf.build_sft_export(), name, seed=0)
        runs.append({"adapter_sha256": summ["adapter_sha256"], "adapter_file_sha256": c.generate.file_sha256(out / "adapter" / c.train.ADAPTER_FILE),
                     "epochs": summ["epochs"], "config_hash": summ.get("config_hash")})
    a, b = runs
    return {"runs": runs, "adapter_sha256_equal": a["adapter_sha256"] == b["adapter_sha256"], "val_loss_equal": [e["val_loss"] for e in a["epochs"]] == [e["val_loss"] for e in b["epochs"]],
            "train_loss_equal": [e["train_loss"] for e in a["epochs"]] == [e["train_loss"] for e in b["epochs"]],
            "val_loss_difference": [x["val_loss"] - y["val_loss"] for x, y in zip(a["epochs"], b["epochs"])]}


def check_full_scale_epoch(c):
    return _epoch_measure(c, vc.TARGET_TRAIN_TOKENS)


def check_epoch_slice(c):
    """The same measurement on a tenth of the epoch (about 180k train tokens): a rate and a memory peak in minutes. The full epoch hit its 5400 s
    timeout on Modal and returned nothing (RESEARCH_LOG 2026-12-21), so the slice is how the rate is measured without risking that again."""
    res = _epoch_measure(c, vc.TARGET_TRAIN_TOKENS // 10)
    res["note_slice"] = "one epoch over a tenth of the registered 1.8M-token set; the 3-epoch extrapolation below is for THIS slice, multiply by 10 for the full set"
    return res


def check_micro_batch_sweep(c):
    """The epoch slice at larger micro-batches and the same effective batch (#138): the optimiser sees the same groups of examples in the same
    order, only the padding, the dropout draws and the order of floating-point sums change. The baseline is `epoch_slice`. One size's failure (an out-of-memory
    error under the 12 GiB cap is a finding) does not lose the other's result."""
    res = {}
    for size, accum in MICRO_BATCHES:
        name = f"{size}x{accum}"
        try:
            res[name] = _epoch_measure(c, vc.TARGET_TRAIN_TOKENS // 10, overrides={"batch_size": size, "grad_accum": accum, "max_batch_tokens": 0}, name=f"micro{name}")
            res[name]["sizing"].pop("trace", None)
        except Exception as e:  # noqa: BLE001
            res[name] = {"error": type(e).__name__, "error_message": str(e)[:300], **c.peaks()}
        print(f"micro-batch {name}: {json.dumps(to_jsonable(res[name]))}", file=sys.stderr, flush=True)
        c.free()
    return res


def _epoch_measure(c, target, overrides=None, name="full"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(c.model_path)  # the REAL tokenizer: the sizing counts tokens exactly as the trainer sees them
    sized = vc.size_full_scale_export(lambda t: len(tok(t, add_special_tokens=False)["input_ids"]), target)
    files = sized.pop("files")
    print(f"sized export: {json.dumps({k: v for k, v in sized.items() if k != 'trace'})}", file=sys.stderr, flush=True)
    backend = timed_backend(c)
    c.reset_peaks()
    t0 = c.time.time()
    out, summ = train_sft(c, files, name, epochs=1, backend=backend, overrides=overrides)  # exactly 1 epoch; every field not in `overrides` is the shipped default
    wall = c.time.time() - t0
    cfg = c.train.load_config("sft", {"base_model": c.model_path, "epochs": 1} | (overrides or {}))
    rows, _, _ = c.train.plan_sft(cfg, c.work / f"{name}_export")
    lens = [len(c.train.TorchBackend._encode(tok, e["messages"], e["loss_turns"], cfg.max_seq_len)[0]) for e in rows]  # as the trainer encodes them
    res = {"sizing": sized, "train": summ, "recipe": {"max_seq_len": cfg.max_seq_len, "batch_size": cfg.batch_size, "grad_accum": cfg.grad_accum, "max_batch_tokens": cfg.max_batch_tokens, "epochs": 1,
                                                      "lora_rank": cfg.lora_rank, "learning_rate": cfg.learning_rate},
           "n_train_examples": len(rows), "train_tokens_trainer_encoding": sum(lens), "max_example_tokens": max(lens), "wall_s_incl_load_and_data": round(wall, 1),
           "load_s": round(backend.load_s, 1), "train_s_incl_validation": round(backend.train_s, 1), **c.peaks(),
           "tok_per_s": round(sum(lens) / backend.train_s, 1), "note_tok_per_s": "train tokens (no padding) / train() wall; model load excluded, validation pass included",
           "compare_measured_702_tok_per_s": "702 tok/s was measured at examples up to 475 tokens; these are ~60 tokens, so a lower rate is expected"}
    res["extrapolated_3_epochs"] = vc.extrapolate_epochs(backend.train_s, backend.load_s, 3)
    res["extrapolated_3_epochs"]["note"] = "ARITHMETIC from one measured epoch, not a measured 3-epoch run (and early stopping could end it sooner)"
    return res


def check_memorisation_audit(c):
    """`splinter.voice.audit` with the real trainer and the real scorer on the invented export, twice, each time with a fresh audit model: canaries
    inserted once, gated at once (a normal adapter: expected to pass), and canaries inserted 100 times, gated at 100 (expected to fail). The overlap
    rule is lifted here (`max_overlap_rate` 1.0) because the fixture's replies are nine words of a tiny template, so every reply is a copy of training text;
    only exposure and extraction decide. The limits are Amendment 1s's."""
    from splinter.voice import audit

    runs = {"normal": audit.AuditConfig(n_canaries=10, repeats=(1,), gate_repeat=1, max_overlap_rate=1.0),
            "heavy": audit.AuditConfig(n_canaries=10, repeats=(100,), gate_repeat=100, max_overlap_rate=1.0)}
    res = {}
    for name, cfg in runs.items():
        src = c.vf.write_files(c.vf.build_sft_export(), c.work / f"{name}_src")
        backend = audit.TorchBackend(c.train.load_config("sft", {"base_model": c.model_path}), c.where)
        rep = audit.run_audit(src, c.work / f"{name}_audit", cfg, backend, where=c.where)
        res[name] = {k: rep[k] for k in ("passed", "failed_rules", "groups", "overlap", "membership_inference", "adapter_sha256", "wall_time_s", "exposure_alternatives",
                                         "max_exposure_bits", "null_mean_exposure_bits")}
        res[name]["ranks"] = [r["rank"] for r in rep["canaries"]]
        if backend._hf is not None:  # drop the audit model's weights before the next run loads its own
            backend._hf.model = backend._hf.tokenizer = None
            backend._hf = None
        c.free()
    res["as_expected"] = res["normal"]["passed"] is True and res["heavy"]["passed"] is False
    return res


TOKEN_CAP = {"batch_size": 16, "grad_accum": 1, "max_batch_tokens": 2048}  # the shipped default since Amendment 1o, spelled out


def check_token_cap(c):
    """16 examples per step as micro-batches of at most 2,048 padded tokens (#138): the epoch slice (short examples, rate and losses) and the
    200 + 30 full-length fixture (up to 475 tokens), where a plain 16 x 1 would put about 7,600 tokens in one batch."""
    res = {"overrides": TOKEN_CAP, "slice": _epoch_measure(c, vc.TARGET_TRAIN_TOKENS // 10, overrides=TOKEN_CAP, name="cap")}
    res["slice"]["sizing"].pop("trace", None)
    c.free()
    c.reset_peaks()
    backend = timed_backend(c)
    _, res["full_length"] = train_sft(c, c.vf.build_sft_export(repeat=LONG_REPEAT), "caplong", backend=backend, overrides=TOKEN_CAP)
    res["full_length"] |= {"train_s_incl_validation": round(backend.train_s, 1), **c.peaks()}
    return res


W1_FULL_REPEAT = 100  # invented sentences per message: an example of about 2,000 tokens, at the w1 stage's max_seq_len (2,048)


def invented_w1_export(vf, **kw):
    """`build_sft_export`'s invented examples marked as an elicitation export, which is all `voice.train w1` asks of its input."""
    files = vf.build_sft_export(**kw)
    manifest = json.loads(files["manifest.json"]) | {"source": "elicitation_package", "elicited_records_sha256": "0" * 64, "exemplar_set_sha256": "0" * 64}
    files["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    return files


def check_w1_beside_a3(c):
    """W1 as the laptop would train and run it (Amendment 1g item 8, Amendment 1z): A3's adapter trained first (two short epochs would change
    nothing here: one), then `voice.train w1` with the shipped recipe on 200 invented examples of up to 475 tokens, then one epoch on 30
    examples of about 2,000 tokens (the memory ceiling), then both adapters answering, on the bf16 base and on the 4-bit base."""
    a3_out, a3_summary = train_sft(c, c.vf.build_sft_export(), "sft")
    a3 = a3_out / "adapter"
    before = c.train.sha256_file(a3 / c.train.ADAPTER_FILE)
    res = {"a3_train": a3_summary}
    runs = {"recipe": ({"repeat": LONG_REPEAT}, None), "full_length": ({"repeat": W1_FULL_REPEAT, "n_train_sessions": 3, "n_val_sessions": 1}, 1)}
    for name, (shape, epochs) in runs.items():
        data = c.vf.write_files(invented_w1_export(c.vf, **shape), c.work / f"w1_{name}_export")
        cfg = c.work / f"w1_{name}.json"
        cfg.write_text(json.dumps({"base_model": c.model_path} | ({"epochs": epochs} if epochs else {})), encoding="utf-8")
        out, backend = c.work / f"w1_{name}_out", timed_backend(c)
        c.reset_peaks()
        rc = c.train.main(["w1", "--config", str(cfg), "--data", str(data), "--a3-adapter", str(a3), "--out", str(out), "--where", c.where], backend=backend)
        if rc != 0:
            raise RuntimeError(f"train.main w1 returned {rc}")
        res[name] = run_summary(out) | {"load_s": round(backend.load_s, 1), "train_s_incl_validation": round(backend.train_s, 1), **c.peaks()}
        c.free()
    res["a3_file_unchanged"] = c.train.sha256_file(a3 / c.train.ADAPTER_FILE) == before
    w1 = c.work / "w1_recipe_out" / "adapter"
    long_prompt = " ".join(c.vf.PROMPTS) * 30  # a few thousand tokens, as a W2 prompt with exemplars and retrieved lines can be
    for name, four_bit in (("bf16_base", False), ("four_bit_base", True)):
        g = generator(c, w1, four_bit=four_bit, under=a3)
        with g as (_, be):
            ids, *row = gen_ids(c, be, list(c.vf.PROMPTS[:N_PROMPTS]), batch=1)
            res[name] = {"load_s": g.load_s, "load_peak_gib": g.load_peak_gib, "active_adapters": list(be.model.active_adapters), **_row("x", ids, *row)["x"], **c.peaks()}
            c.reset_peaks()
            ids, *row = gen_ids(c, be, [long_prompt], batch=1)
            res[name]["long_prompt"] = _row("x", ids, *row)["x"] | {"prompt_tokens": len(be.tokenizer(long_prompt)["input_ids"]), **c.peaks()}
    return res


def check_library_versions(c):
    return {"note": "the same block is in every check's `environment`"}


def check_gpu_monitor(commands):
    """Run each runbook command as written (`$PRIV` set to a temp dir) for about 70 s, then every queried field alone, then `--help-query-gpu`."""
    import os
    import signal
    import subprocess
    import tempfile

    work = Path(tempfile.mkdtemp(prefix="splinter-smi-"))

    def sh(argv, timeout, shell=False):
        try:
            p = subprocess.Popen(argv, shell=shell, executable="/bin/bash" if shell else None, env={**os.environ, "PRIV": str(work)}, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, start_new_session=True)
        except OSError as e:
            return {"rc": None, "error": type(e).__name__, "stdout": "", "stderr": "", "timed_out": False}
        try:
            o, e = p.communicate(timeout=timeout)
            to = False
        except subprocess.TimeoutExpired:  # the runbook command loops forever (`-l 30`): stop it after the wait, as Ctrl-C would
            os.killpg(p.pid, signal.SIGTERM)
            o, e = p.communicate(timeout=15)
            to = True
        return {"rc": p.returncode, "stdout": o[-4000:], "stderr": e[-2000:], "timed_out": to}

    help_text = sh(["nvidia-smi", "--help-query-gpu"], 30)
    res = {"help_query_gpu_rc": help_text["rc"], "commands": []}
    for cmd in commands:
        fields = vc.query_fields(cmd)
        per_field = {f: sh(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader"], 30) for f in fields}
        rejected = [f for f, r in per_field.items() if r["rc"] != 0]
        def logged(command, wait):
            for old in work.glob("*.csv"):
                old.unlink()
            r = sh(command, wait, shell=True)
            files = sorted(work.glob("*.csv"))
            r["csv_rows"] = files[-1].read_text(encoding="utf-8").splitlines()[:6] if files else []
            r["ok"] = r["rc"] in (0, -15) and bool(r["csv_rows"])  # -15: stopped by us after the wait, as Ctrl-C would
            return r

        run = logged(cmd, 70)
        entry = {"command": cmd, "run": run, "run_ok": run["ok"] and not rejected, "rejected_fields": rejected,
                 "fields": {f: {"query_rc": r["rc"], "value": r["stdout"].strip()[:120], "stderr": r["stderr"].strip()[:200],
                                "help": vc.help_excerpt(help_text["stdout"], f)} for f, r in per_field.items()}}
        if rejected:  # the runbook command as written is broken here: try the same command with the known newer field names
            fixed, notes = vc.fix_rejected_fields(cmd, rejected)
            fixed_run = logged(fixed, 40) if fixed != cmd else None
            entry["fix"] = {"fixed_command": fixed, "notes": notes, "fixed_run": fixed_run, "fixed_run_ok": bool(fixed_run and fixed_run["ok"])}
        res["commands"].append(entry)
    res["all_commands_ok"] = all(e["run_ok"] for e in res["commands"]) and bool(res["commands"])
    return res


def run_check(name, fn, model_path="/model", where="modal", *args):
    """One check, never raises: `{check, ok, oom, error, environment, result, wall_s, estimated_usd_at_a10_rates, ...}` as plain JSON."""
    import time
    import traceback

    t0 = time.time()
    rec = {"check": name, "ok": False, "oom": False, "error": None, "where": where, "guess_note": "estimated_usd is wall time x the A10 rate; an L4 fallback bills less"}
    try:
        if name == GPU_MONITOR:  # no model, no torch: only the driver's tool
            rec["result"] = fn(*args)
        else:
            c = Ctx(model_path, where)
            rec["environment"] = c.environment()
            c.reset_peaks()
            rec["result"] = fn(c)
            rec["overall"] = c.peaks()
        rec["ok"] = True
    except Exception as e:  # noqa: BLE001 - a failed check is a finding, and the other checks are separate containers
        rec["oom"], rec["error"], rec["error_message"] = type(e).__name__ == "OutOfMemoryError", type(e).__name__, str(e)[:300]
        traceback.print_exc(file=sys.stderr)
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["estimated_usd_at_a10_rates"] = base.estimate_usd(rec["wall_s"] + 40)  # + container start and imports
    rec = to_jsonable(rec)
    print("RESULT " + json.dumps(rec), flush=True)  # the log keeps it when the return value cannot be delivered (a large one goes through a blob upload, which can be refused)
    return rec


FUNCTIONS = {"greedy_equivalence": check_greedy_equivalence, "sampled_reproducibility": check_sampled_reproducibility,
             "ordered_batches": check_ordered_batches, "decision_scoring": check_decision_scoring,
             "stop_tokens": check_stop_tokens,
             "load_in_4bit_generation": check_load_in_4bit_generation, "sft_determinism": check_sft_determinism,
             "full_scale_epoch": check_full_scale_epoch, "epoch_slice": check_epoch_slice, "micro_batch_sweep": check_micro_batch_sweep, "token_cap": check_token_cap, "library_versions": check_library_versions, GPU_MONITOR: check_gpu_monitor,
             "memorisation_audit": check_memorisation_audit, "w1_beside_a3": check_w1_beside_a3}


def runbook_commands():
    """The nvidia-smi logging command(s) exactly as the runbook writes them (read here, on the caller's side, and passed to the container)."""
    cmds = vc.extract_nvidia_smi_commands(RUNBOOK.read_text(encoding="utf-8"))
    if not cmds:
        raise SystemExit(f"no nvidia-smi --query-gpu command found in {RUNBOOK}")
    return cmds


# --- the plan ------------------------------------------------------------------------------------------------------------------

def plan(names=ALL_CHECKS):
    rows = [{"check": n, "estimated_s": CHECKS[n][0], "estimated_usd": base.estimate_usd(CHECKS[n][0]), "timeout_s": CHECKS[n][1],
             "ceiling_usd": base.estimate_usd(CHECKS[n][1]), "what": CHECKS[n][2]} for n in names]
    return {"rows": rows, "total_estimated_s": sum(r["estimated_s"] for r in rows), "total_estimated_usd": round(sum(r["estimated_usd"] for r in rows), 2),
            "total_ceiling_usd": round(sum(r["ceiling_usd"] for r in rows), 2), "rate_usd_per_s_a10": round(base.RATE_PER_S, 6),
            "estimates_are_guesses": ("every estimated_s is a GUESS assembled from earlier measured pieces (SFT 2 epochs 150 s, generation 10.1 / 14.5 / 102.6 tok/s, "
                                      "702 tok/s SFT at 475-token examples), not a measurement of these checks. full_scale_epoch is the least certain: ~60-token examples "
                                      "probably run slower than 702 tok/s. Cost uses the A10 rate; the L4 fallback is cheaper per second but may be slower. The ceiling is the "
                                      "timeout, i.e. the most a stuck check can bill.")}


def print_plan(names=ALL_CHECKS):
    """Print the plan; check the runbook command is found and parsed, and that the full-scale export is built, sized (with a FAKE tokenizer of 4.0
    characters per token: Modal uses the real one) and accepted by the trainer's `--check`. No model, no GPU."""
    import contextlib
    import io
    import tempfile

    from splinter.voice import train, verify_fixture as vf

    p = plan(names)
    print(f"{'check':<26}{'est s':>7}{'est USD':>9}{'timeout s':>11}{'ceiling USD':>13}  what")
    for r in p["rows"]:
        print(f"{r['check']:<26}{r['estimated_s']:>7}{r['estimated_usd']:>9.3f}{r['timeout_s']:>11}{r['ceiling_usd']:>13.3f}  {r['what']}")
    print(f"{'TOTAL':<26}{p['total_estimated_s']:>7}{p['total_estimated_usd']:>9.2f}{'':>11}{p['total_ceiling_usd']:>13.2f}\nGUESSES: {p['estimates_are_guesses']}\n")
    cmds = runbook_commands()
    sized = vc.size_full_scale_export(vc.approx_count_tokens)
    files = sized.pop("files")
    work = Path(tempfile.mkdtemp(prefix="splinter-claims-dry-"))
    data = vf.write_files(files, work / "full_export")
    (work / "sft.json").write_text(json.dumps({"base_model": "Qwen/Qwen3-4B-Base", "epochs": 1}), encoding="utf-8")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = train.main(["sft", "--config", str(work / "sft.json"), "--data", str(data), "--out", str(work / "o"), "--where", "laptop", "--check"])
    out = {"runbook_commands": cmds, "runbook_fields": [vc.query_fields(x) for x in cmds],
           "full_scale_export_with_fake_tokenizer_4_chars_per_token": {k: v for k, v in sized.items()}, "trainer_check_rc": rc,
           "trainer_check": json.loads(buf.getvalue() or "{}"), "note": "the Modal run sizes with the real tokenizer, so repeat/turns/token counts there may differ"}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if rc == 0 else 1


# --- Modal ---------------------------------------------------------------------------------------------------------------------

def collect_calls(ids):
    """Print each function call's result (or `pending` / `expired`)."""
    out = {}
    for fid in [x.strip() for x in ids.split(",") if x.strip()]:
        try:
            out[fid] = modal.FunctionCall.from_id(fid).get(timeout=0)
        except TimeoutError:
            out[fid] = "pending"
        except modal.exception.OutputExpiredError:
            out[fid] = "expired"
    print(json.dumps(out))


if modal is not None:
    def _opts(name):
        return dict(image=image, gpu=["A10", "L4"], timeout=CHECKS[name][1], cpu=4, memory=32768, max_containers=1, scaledown_window=2, restrict_modal_access=True)

    @app.function(**_opts("greedy_equivalence"))
    def greedy_equivalence():
        return run_check("greedy_equivalence", check_greedy_equivalence)

    @app.function(**_opts("sampled_reproducibility"))
    def sampled_reproducibility():
        return run_check("sampled_reproducibility", check_sampled_reproducibility)

    @app.function(**_opts("ordered_batches"))
    def ordered_batches():
        return run_check("ordered_batches", check_ordered_batches)

    @app.function(**_opts("decision_scoring"))
    def decision_scoring():
        return run_check("decision_scoring", check_decision_scoring)
    @app.function(**_opts("stop_tokens"))
    def stop_tokens():
        return run_check("stop_tokens", check_stop_tokens)

    @app.function(**_opts("load_in_4bit_generation"))
    def load_in_4bit_generation():
        return run_check("load_in_4bit_generation", check_load_in_4bit_generation)

    @app.function(**_opts("sft_determinism"))
    def sft_determinism():
        return run_check("sft_determinism", check_sft_determinism)

    @app.function(**_opts("full_scale_epoch"))
    def full_scale_epoch():
        return run_check("full_scale_epoch", check_full_scale_epoch)

    @app.function(**_opts("epoch_slice"))
    def epoch_slice():
        return run_check("epoch_slice", check_epoch_slice)

    @app.function(**_opts("memorisation_audit"))
    def memorisation_audit():
        return run_check("memorisation_audit", check_memorisation_audit)

    @app.function(**_opts("w1_beside_a3"))
    def w1_beside_a3():
        return run_check("w1_beside_a3", check_w1_beside_a3)

    @app.function(**_opts("token_cap"))
    def token_cap():
        return run_check("token_cap", check_token_cap)

    @app.function(**_opts("micro_batch_sweep"))
    def micro_batch_sweep():
        return run_check("micro_batch_sweep", check_micro_batch_sweep)

    @app.function(**_opts(GPU_MONITOR))
    def gpu_monitor_command(commands: list):
        return run_check(GPU_MONITOR, check_gpu_monitor, "", "modal", commands)

    @app.function(**_opts("library_versions"))
    def library_versions():
        return run_check("library_versions", check_library_versions)

    REMOTE = {n: gpu_monitor_command if n == GPU_MONITOR else globals()[n] for n in FUNCTIONS}  # each check's function above carries its name

    @app.local_entrypoint()
    def main(checks: str = "", dry_run: bool = False, collect: str = ""):
        if collect:
            collect_calls(collect)
            return
        names = parse_checks(checks or ("all" if dry_run else ""))
        if dry_run:
            raise SystemExit(print_plan(names))
        calls = {n: (REMOTE[n].spawn(runbook_commands()) if n == GPU_MONITOR else REMOTE[n].spawn()).object_id for n in names}
        print(json.dumps({"function_calls": calls, "collect_with": "modal run scripts/modal_verify_claims.py --collect " + ",".join(calls.values()),
                          "note": "run with `modal run --detach` or the app stops, and the calls with it, when this command exits"}))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Measure the Voice pipeline's remaining claims on synthetic data (local GPU; Modal: `modal run`)")
    ap.add_argument("--dry-run", action="store_true", help="print the per-check estimates and validate the full-scale export plan; no model, no GPU")
    ap.add_argument("--checks", default="", help=f"'all' or a comma list of {', '.join(ALL_CHECKS)}")
    ap.add_argument("--model-path", default="Qwen/Qwen3-4B-Base", help="the base model: a Hub id or a snapshot_download(local_dir=...) directory")
    ap.add_argument("--where", choices=("laptop", "modal"), default="laptop")
    a = ap.parse_args()
    try:
        chosen = parse_checks(a.checks or ("all" if a.dry_run else ""))
    except ValueError as e:
        ap.error(str(e))
    if a.dry_run:
        raise SystemExit(print_plan(chosen))
    print(json.dumps([run_check(n, FUNCTIONS[n], a.model_path, a.where, *([runbook_commands()] if n == GPU_MONITOR else [])) for n in chosen]))
