"""End-to-end check of the REAL Voice trainer and generator on synthetic data, with the laptop's memory cap.

Owner decision 2026-12-21: Modal is used only to TEST and MEASURE the code the laptop will run, so the laptop training runs
carry no guessed numbers. Real data never goes to Modal in this script: every text is invented (`splinter.voice.verify_fixture`).

What runs, in one container (or on the laptop), in this order:
  1. build a synthetic SFT export (200 train + 30 validation examples, `voice.export` format, `template_sha256` of `voice.render`)
     and a synthetic preference export (24 + 6 pairs, the layout `voice.train` reads);
  2. cap this process's GPU memory at 12 GiB (`torch.cuda.set_per_process_memory_fraction`) to emulate the laptop card;
  3. `python -m splinter.voice.train sft` (its `main()`, the real `TorchBackend`) on Qwen3-4B-Base, shipped defaults, epochs 2;
  4. `python -m splinter.voice.train dpo` from that SFT adapter, shipped defaults, on the preference export;
  5. `voice.generate.LocalGenerator` (the real `HFBackend`) with the best adapter, 8 invented prompts, 64 new tokens each, through THREE
     paths on the same prompts: current (unmerged PEFT adapter, batch 1), merged adapter at batch 1 (what a replay uses) and merged
     adapter at batch 8.
     Each reports tokens/s, peak memory (under the same cap) and whether every reply is non-empty, plus the speedup.
It returns one JSON dict: GPU, memory total and cap, wall seconds per stage, SFT tokens/s, peak allocated and reserved GiB per stage,
OOM per stage (captured, not raised: a stage that OOMs is recorded and the later stages that need it are skipped), adapter sha256,
the run JSON summaries (early_stopping block and per-epoch losses), generation tokens/s for all three paths, and per reply only its length and whether it
is non-empty (no reply text leaves this script).

Early stopping: epochs 2 with the shipped patience 3 can never trigger a stop; the run JSON's `early_stopping` block still shows the
evaluations (the stop logic itself is unit-tested). Not measured here: the 4-bit generation path (`load_in_4bit`), a cap that includes
the laptop's desktop (Windows takes about 1 GiB of the card), and anything on real data.

Cost (A10, 4 cores, 32 GiB; rates from `scripts/modal_smoke.py`'s measurement, modal.com/pricing read 2026-12-20): GPU 0.000275/s +
CPU 4 x 0.0000131/s + memory 32 x 0.00000222/s = USD 0.000398/s, so USD 1.43/h. Expected wall time about 610 s
(container start and imports 40 s, SFT 150 s, DPO 110 s, three generation paths 200 s, margin the rest) = about USD 0.24. This is a GUESS: the 110 s
for DPO is from the short-pair run, and full-length pairs are not measured, so DPO will take longer. Hard ceiling:
`timeout=1200` s = USD 0.48, under the USD 0.60 target. Building the image runs on CPU for a few minutes and the model layer is
shared with `modal_smoke.py`'s image. `python scripts/modal_verify_voice.py --dry-run` prints this plan and estimate (it builds and
checks the synthetic exports with the trainer's `--check`; it loads no model and needs no GPU).

Run on Modal: modal run scripts/modal_verify_voice.py [--stages dpo]
Run on a local GPU (from the repo, with `pip install -e 'core[train]'` and a CUDA 12.8+ torch):
    python scripts/modal_verify_voice.py [--model-path DIR] [--stages sft,dpo,generate] [--where laptop]
Both print one JSON line with the same fields. `--stages` takes a comma list of sft, dpo, generate (default: all three). `--stages dpo`
measures only DPO at full pair length: it first runs a one-epoch `sft_prep` on the short export, only to have an adapter to start from
(reported under that name, not as the SFT measurement).

DPO at full length: the preference pairs use DPO_REPEAT (20) sentences per prompt and per completion, not LONG_REPEAT (24): at 24 every
rejected completion is longer than max_seq_len and the trainer would drop every pair. The run JSON reports `dpo_max_pair_tokens` and
`n_skipped_too_long`.
"""
import json
import sys
from pathlib import Path

try:
    import modal
except ImportError:  # the laptop run and --dry-run do not need Modal
    modal = None

_SRC = Path(__file__).resolve().parents[1] / "core" / "src"
if _SRC.is_dir():  # run from a checkout: the real package, no install
    sys.path.insert(0, str(_SRC))

CAP_GIB = 12  # the laptop card
LONG_REPEAT = 24  # invented sentences per message: SFT examples reach max_seq_len 512 (longest 475 tokens), so peak memory is measured at full length
# DPO pairs are prompt + one completion, each side repeated, so LONG_REPEAT would be too long: at 24 every rejected completion
# tokenises to more than 512 (longest pair 602 tokens) and the trainer's skip-too-long rule (`completion_is_whole`) would drop ALL
# pairs ("no preference row survives tokenisation"). Sized offline with a Qwen3-family tokenizer (Qwen3-4B-Instruct-2507's, a proxy for the
# base model's) over the exact fixture rows: repeat 20 gives a longest pair of 504 tokens, none over 512; 21 already drops 29 of the 60
# sequences (rejected side). The run itself reports `dpo_max_pair_tokens` and `n_skipped_too_long` with the real tokenizer.
DPO_REPEAT = 20
ALL_STAGES = ("sft", "dpo", "generate")
EPOCHS = 2
N_PROMPTS = 8
GEN_NEW_TOKENS = 64
TIMEOUT_S = 1200
EXPECTED_S = 610  # a GUESS, not measured: stage times of the earlier runs; its DPO share (110 s) is from short pairs, so full-length DPO will take longer
# Modal A10 container, 4 cores and 32 GiB, as measured in modal_smoke's run (USD per second)
RATE_GPU, RATE_CPU_CORE, RATE_MEM_GIB, CORES, MEM_GIB = 0.000275, 0.0000131, 0.00000222, 4, 32
RATE_PER_S = RATE_GPU + CORES * RATE_CPU_CORE + MEM_GIB * RATE_MEM_GIB


def estimate_usd(seconds):
    return round(seconds * RATE_PER_S, 3)


if modal is not None:
    app = modal.App("splinter-verify-voice")
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
        .pip_install("transformers==4.57.6", "peft==0.22.0", "bitsandbytes==0.51.0",
                     "accelerate==1.16.0", "hf_transfer", "huggingface_hub")
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
        .run_commands("python -c \"from huggingface_hub import snapshot_download; "
                      "snapshot_download('Qwen/Qwen3-4B-Base', local_dir='/model')\"")
        # the splinter package imports presidio (via splinter.eval) at import time; the source is added last so only it rebuilds
        .pip_install("presidio-analyzer>=2.2,<2.3", "phonenumbers>=9", "faker>=40,<41")
        .env({"PYTHONPATH": "/app/core/src"})
        .add_local_dir(str(_SRC), "/app/core/src", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
    )


def parse_stages(text):
    """`"sft,dpo,generate"` (the default) or any non-empty subset, in pipeline order; an unknown name is an error."""
    want = {x.strip() for x in str(text).split(",") if x.strip()}
    bad = sorted(want - set(ALL_STAGES))
    if bad or not want:
        raise ValueError(f"--stages takes a comma list of {', '.join(ALL_STAGES)}; got {text!r}")
    return tuple(x for x in ALL_STAGES if x in want)


def measure(model_path="/model", where="modal", stages=ALL_STAGES):
    stages = parse_stages(",".join(stages) if not isinstance(stages, str) else stages)
    import gc
    import os
    import tempfile
    import time
    import traceback

    if sys.platform != "win32":  # as modal_smoke; the allocator option does not exist on Windows
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    from splinter.voice import generate, train, verify_fixture as vf

    GiB = 2 ** 30
    gib = lambda n: round(n / GiB, 2)  # noqa: E731
    work = Path(tempfile.mkdtemp(prefix="splinter-verify-"))  # outside any checkout: the trainer refuses an --out inside the public repo
    props = torch.cuda.get_device_properties(0)
    cap_bytes = min(CAP_GIB * GiB, props.total_memory)
    frac = cap_bytes / props.total_memory
    out = {"gpu": props.name, "torch": torch.__version__, "cuda": torch.version.cuda, "where": where,
           "bf16_supported": torch.cuda.is_bf16_supported(), "total_gib": gib(props.total_memory), "cap_gib": gib(cap_bytes),
           "cap_fraction": round(frac, 4), "library_versions": train.library_versions(), "stages_requested": list(stages), "stages": {}}
    torch.cuda.set_per_process_memory_fraction(frac, 0)  # before any model is loaded

    class TimedBackend(train.TorchBackend):
        """The real backend; only times the model load and records memory right after it (training resets the peak counters)."""

        load_s = load_peak = load_reserved = train_s = None

        def _load(self, cfg, init_adapter):
            torch.cuda.synchronize()
            t = time.time()
            r = super()._load(cfg, init_adapter)
            torch.cuda.synchronize()
            self.load_s = time.time() - t
            self.load_peak, self.load_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
            return r

        def train(self, job):
            torch.cuda.synchronize()
            t = time.time()
            try:
                return super().train(job)
            finally:
                torch.cuda.synchronize()
                self.train_s = time.time() - t

    def run_stage(name, fn):
        """Run `fn`; an OOM is recorded, any other failure is recorded by class name; peaks are per stage. Never raises."""
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rec = {"ok": False, "oom": False, "error": None}
        t0 = time.time()
        try:
            rec["result"] = fn()
            rec["ok"] = True
        except torch.OutOfMemoryError:
            rec["oom"] = True
        except Exception as e:  # noqa: BLE001 - a failed stage is a finding; the later stages that do not need it still run
            rec["error"] = type(e).__name__
            traceback.print_exc(file=sys.stderr)
        torch.cuda.synchronize()
        rec["wall_s"] = round(time.time() - t0, 1)
        rec["peak_allocated_gib"] = gib(torch.cuda.max_memory_allocated())
        rec["peak_reserved_gib"] = gib(torch.cuda.max_memory_reserved())
        out["stages"][name] = rec
        gc.collect()
        torch.cuda.empty_cache()
        return rec

    def run_summary(run_dir):
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        keep = ("status", "stage", "where", "gpu_name", "wall_time_s", "gpu_hours", "adapter_sha256", "adapter_file", "template_sha256",
                "base_revision", "error", "counts", "early_stopping", "config_hash", "init_adapter_sha256")
        s = {k: run[k] for k in keep if k in run}
        s["epochs"] = [{k: v for k, v in e.items() if isinstance(v, (int, float, bool)) or v is None} for e in run.get("epochs", [])]
        s["data"] = {k: run["data"].get(k) for k in ("kind", "n_train", "n_val", "manifest_sha256")}
        s["files"] = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file())
        return s

    sft_dir, pref_dir = work / "sft_export", work / "pref_export"
    vf.write_files(vf.build_sft_export(repeat=LONG_REPEAT), sft_dir)
    vf.write_files(vf.build_preference_export(repeat=DPO_REPEAT), pref_dir)
    (work / "sft.json").write_text(json.dumps({"base_model": model_path, "epochs": EPOCHS}), encoding="utf-8")  # every other field: the shipped default
    (work / "dpo.json").write_text(json.dumps({"base_model": model_path, "epochs": EPOCHS}), encoding="utf-8")

    # --- SFT -----------------------------------------------------------------------------------------------------------------
    # `--stages dpo` (or `generate`) alone still needs an SFT adapter to start from. It is made by a cheap "sft_prep": the short
    # export (repeat 1) for ONE epoch, reported under its own name and never as the SFT measurement.
    sft_name = "sft" if "sft" in stages else ("sft_prep" if {"dpo", "generate"} & set(stages) else None)
    sft_cfg_file = work / "sft.json"
    if sft_name == "sft_prep":
        sft_dir = vf.write_files(vf.build_sft_export(), work / "sft_prep_export")
        sft_cfg_file = work / "sft_prep.json"
        sft_cfg_file.write_text(json.dumps({"base_model": model_path, "epochs": 1}), encoding="utf-8")
    sft_backend = TimedBackend()

    def sft():
        rc = train.main(["sft", "--config", str(sft_cfg_file), "--data", str(sft_dir), "--out", str(work / "sft_out"),
                         "--where", where, "--seed", "0"], backend=sft_backend)
        if rc != 0:
            raise RuntimeError(f"train.main returned {rc}")
        return run_summary(work / "sft_out")

    r = run_stage(sft_name, sft) if sft_name else None
    if r is None:
        r = {"ok": False}
    r["load_s"] = None if sft_backend.load_s is None else round(sft_backend.load_s, 1)
    r["load_peak_allocated_gib"] = None if sft_backend.load_peak is None else gib(sft_backend.load_peak)
    r["load_peak_reserved_gib"] = None if sft_backend.load_reserved is None else gib(sft_backend.load_reserved)
    if r["ok"] and sft_backend.train_s is not None and sft_name == "sft":
        # tokens the optimiser saw per second: real train tokens (no padding) x epochs run, over the time after the model load
        # (includes tokenising and each epoch's validation pass, which the real run also pays)
        cfg = train.load_config("sft", json.loads((work / "sft.json").read_text(encoding="utf-8")))
        rows, _, _ = train.plan_sft(cfg, sft_dir)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_path)
        lens = [len(train.TorchBackend._encode(tok, e["messages"], e["loss_turns"], cfg.max_seq_len)[0]) for e in rows]
        n_epochs = len(r["result"]["epochs"])
        r["train_tokens_per_epoch"], r["max_example_tokens"], r["epochs_run"] = sum(lens), max(lens), n_epochs
        r["tok_per_s"] = round(sum(lens) * n_epochs / sft_backend.train_s, 1)
        r["note_tok_per_s"] = "train tokens x epochs / train() wall (model load excluded; includes validation passes)"
    sft_adapter = work / "sft_out" / "adapter"

    # --- DPO -----------------------------------------------------------------------------------------------------------------
    dpo_backend = TimedBackend()
    if "dpo" in stages and not (out["stages"].get(sft_name) or {}).get("ok"):
        out["stages"]["dpo"] = {"ok": False, "skipped": "the SFT stage did not produce an adapter"}
    elif "dpo" in stages:
        def dpo():
            rc = train.main(["dpo", "--config", str(work / "dpo.json"), "--data", str(pref_dir), "--adapter", str(sft_adapter),
                             "--out", str(work / "dpo_out"), "--where", where, "--seed", "0"], backend=dpo_backend)
            if rc != 0:
                raise RuntimeError(f"train.main returned {rc}")
            return run_summary(work / "dpo_out")

        r = run_stage("dpo", dpo)
        r["load_s"] = None if dpo_backend.load_s is None else round(dpo_backend.load_s, 1)
        r["load_peak_allocated_gib"] = None if dpo_backend.load_peak is None else gib(dpo_backend.load_peak)
        r["load_peak_reserved_gib"] = None if dpo_backend.load_reserved is None else gib(dpo_backend.load_reserved)
        if r["ok"]:
            # the longest pair as the real tokenizer sees it, and how many pairs the trainer's skip-too-long rule drops
            cfg = train.load_config("dpo", json.loads((work / "dpo.json").read_text(encoding="utf-8")))
            rows_t, rows_v, _ = train.plan_dpo(pref_dir, sft_adapter)
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_path)
            enc = [train.TorchBackend._encode(tok, [*x["prompt"], x[k][0]], [len(x["prompt"])], cfg.max_seq_len)
                   for x in rows_t + rows_v for k in ("chosen", "rejected")]
            r["dpo_repeat"], r["max_seq_len"] = DPO_REPEAT, cfg.max_seq_len
            r["dpo_max_pair_tokens"] = max(len(e[0]) for e in enc if e)
            r["n_skipped_too_long"] = (r["result"].get("counts") or {}).get("n_skipped_too_long")
            r["n_pairs_train_validation"] = [len(rows_t), len(rows_v)]
            r["note_pair_tokens"] = ("max over chosen and rejected sequences (prompt + completion) of train and validation pairs, "
                                     "after the trainer's own truncation at max_seq_len")

    # --- generation with the best adapter --------------------------------------------------------------------------------------
    dpo_ok = (out["stages"].get("dpo") or {}).get("ok")
    adapter, which = (work / "dpo_out" / "adapter", "dpo") if dpo_ok else (sft_adapter, "sft")
    if "generate" not in stages:
        pass
    elif not (adapter / train.ADAPTER_FILE).is_file():
        out["stages"]["generate"] = {"ok": False, "skipped": "no adapter was saved"}
    else:
        def measure_path(label, **opts):
            """Load a fresh `LocalGenerator` with `opts` and generate the same prompts; peaks are for this path alone. Never raises:
            an OOM or another failure is recorded for this path and the other path still runs."""
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            res = {"path": label, "ok": False, "oom": False, "error": None, "merged_adapter": bool(opts.get("merge_adapter")),
                   "batch_size": opts.get("batch_size", 1), "replies": []}
            g = None
            try:
                g = generate.LocalGenerator(model_path, str(adapter), decoding={"max_new_tokens": GEN_NEW_TOKENS}, **opts)
                res["adapter_sha256"], res["base_model_revision"] = g.adapter_sha256, g.params["base_model_revision"]
                torch.cuda.synchronize()
                t = time.time()
                g.backend  # loads the base model and the adapter (and merges it, when asked)
                torch.cuda.synchronize()
                res["load_s"] = round(time.time() - t, 1)
                res["load_peak_allocated_gib"] = gib(torch.cuda.max_memory_allocated())
                msgs = [([], [{"role": "user", "content": p}]) for p in vf.PROMPTS[:N_PROMPTS]]
                total_tok, total_s = 0, 0.0
                if opts.get("batch_size", 1) > 1:
                    torch.cuda.synchronize()
                    t = time.time()
                    done = g.generate_batch(msgs, return_exceptions=True)
                    torch.cuda.synchronize()
                    total_s = time.time() - t
                    for d in done:
                        if isinstance(d, Exception):
                            res["replies"].append({"error": type(d).__name__})
                        else:
                            total_tok += d.usage.output_tokens
                            res["replies"].append({"chars": len(d.reply), "output_tokens": d.usage.output_tokens, "non_empty": bool(d.reply.strip())})
                else:
                    for mm in msgs:
                        torch.cuda.synchronize()
                        t = time.time()
                        try:
                            d = g.generate(*mm)
                        except Exception as e:  # noqa: BLE001 - an empty reply raises UpstreamError by design: record it as a failed reply
                            res["replies"].append({"error": type(e).__name__})
                            continue
                        torch.cuda.synchronize()
                        dt = time.time() - t
                        total_tok, total_s = total_tok + d.usage.output_tokens, total_s + dt
                        res["replies"].append({"chars": len(d.reply), "output_tokens": d.usage.output_tokens, "seconds": round(dt, 2),
                                               "non_empty": bool(d.reply.strip())})
                res["n_prompts"] = len(res["replies"])
                res["n_non_empty"] = sum(bool(x.get("non_empty")) for x in res["replies"])
                res["all_non_empty"] = res["n_non_empty"] == len(msgs)
                res["output_tokens"], res["generate_s"] = total_tok, round(total_s, 2)
                res["tok_per_s"] = round(total_tok / total_s, 1) if total_s else None
                res["ok"] = True
            except torch.OutOfMemoryError:
                res["oom"] = True
            except Exception as e:  # noqa: BLE001 - recorded; the other path still runs
                res["error"] = type(e).__name__
                traceback.print_exc(file=sys.stderr)
            finally:
                torch.cuda.synchronize()
                res["peak_allocated_gib"], res["peak_reserved_gib"] = gib(torch.cuda.max_memory_allocated()), gib(torch.cuda.max_memory_reserved())
                del g
                gc.collect()
                torch.cuda.empty_cache()
            return res

        def gen():
            # the same adapter and the same prompts through both paths, one after the other (the first generator is freed before the
            # second loads, so each path's peak is its own and stays under the cap)
            current = measure_path("current")  # the default path: unmerged PEFT adapter, one sequence at a time
            if not current["ok"]:
                raise torch.OutOfMemoryError() if current["oom"] else RuntimeError(current["error"] or "current path failed")
            res = current | {"adapter": which}
            ratio = lambda r: round(r["tok_per_s"] / current["tok_per_s"], 2) if r["ok"] and r["tok_per_s"] and current["tok_per_s"] else None  # noqa: E731
            for key, kw in (("merged_single", {"merge_adapter": True}),  # what a replay uses: merged, one reply at a time
                            ("merged_batched", {"merge_adapter": True, "batch_size": N_PROMPTS})):
                res[key] = measure_path(key, **kw)
                res[key]["speedup_vs_current"] = ratio(res[key])
            res["speedup_tok_per_s"] = res["merged_batched"]["speedup_vs_current"]  # kept from the two-path version
            res["note_speedup"] = ("each path's tok/s over the current path's, on the same prompts; sampled replies differ between paths "
                                   "(one seed per batch), so only lengths and non-emptiness are compared")
            return res

        run_stage("generate", gen)

    # --- cross-checks ----------------------------------------------------------------------------------------------------------
    st = out["stages"]
    final_sha = (st.get("dpo", {}).get("result") or {}).get("adapter_sha256") if which == "dpo" else ((st.get(sft_name) or {}).get("result") or {}).get("adapter_sha256")
    gen_sha = (st.get("generate", {}).get("result") or {}).get("adapter_sha256")
    out["adapter_sha256"] = final_sha
    out["generation_adapter_matches_run_json"] = (bool(final_sha) and final_sha == gen_sha) if "generate" in stages else None  # None: not run
    paths = {k: (st.get("generate", {}).get("result") or {}).get(k) or {} for k in ("merged_single", "merged_batched")}
    out["any_oom"] = any(s.get("oom") for s in st.values()) or any(p.get("oom") for p in paths.values())
    out["merged_paths_ok"] = all(p.get("ok") and p.get("all_non_empty") for p in paths.values()) if "generate" in stages else None
    revs = {(st.get(k, {}).get("result") or {}).get("base_revision") for k in ("sft", "sft_prep", "dpo") if k in st}
    gen_rev = (st.get("generate", {}).get("result") or {}).get("base_model_revision")
    # provenance: the trainer's run.json and the generator both record the base model's commit hash when the directory has one
    out["base_revision_recorded"] = {"train": sorted(r for r in revs if r), "generate": gen_rev,
                                     "consistent": len(revs) == 1 and None not in revs and (gen_rev in revs or "generate" not in stages)}
    out["all_ok"] = (all(s.get("ok") for s in st.values()) and out["generation_adapter_matches_run_json"] is not False
                     and out["merged_paths_ok"] is not False and any(k in st for k in ("sft", "dpo", "generate")))
    out["total_wall_s"] = round(sum(s.get("wall_s", 0) for s in st.values()), 1)
    out["estimated_usd_at_a10_rates"] = estimate_usd(out["total_wall_s"] + 40)  # + container start and imports
    return out


def dry_run(stages=ALL_STAGES):
    """Print the plan and the cost estimate; build both synthetic exports and validate them with the trainer's own `--check`."""
    import tempfile

    from splinter.voice import train, verify_fixture as vf

    work = Path(tempfile.mkdtemp(prefix="splinter-verify-dry-"))
    sft, pref = vf.write_files(vf.build_sft_export(repeat=LONG_REPEAT), work / "sft_export"), vf.write_files(vf.build_preference_export(repeat=DPO_REPEAT), work / "pref_export")
    (work / "sft.json").write_text(json.dumps({"base_model": "Qwen/Qwen3-4B-Base", "epochs": EPOCHS}), encoding="utf-8")
    (work / "dpo.json").write_text(json.dumps({"base_model": "Qwen/Qwen3-4B-Base"}), encoding="utf-8")
    fake = work / "adapter"
    fake.mkdir()
    (fake / train.ADAPTER_FILE).write_bytes(b"dry-run")
    (fake / "adapter_config.json").write_text("{}", encoding="utf-8")
    checks = {}
    for stage, argv in (("sft", ["sft", "--config", str(work / "sft.json"), "--data", str(sft)]),
                        ("dpo", ["dpo", "--config", str(work / "dpo.json"), "--data", str(pref), "--adapter", str(fake)])):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = train.main([*argv, "--out", str(work / f"{stage}_out"), "--where", "laptop", "--check"])
        checks[stage] = {"rc": rc, **json.loads(buf.getvalue() or "{}")}
    plan = {"plan": [f"synthetic SFT export (200 train + 30 validation, {LONG_REPEAT} sentences per message) and preference export (24 + 6 pairs, {DPO_REPEAT} sentences per prompt and per completion)",
                     f"cap GPU memory at {CAP_GIB} GiB",
                     f"voice.train sft: Qwen3-4B-Base, shipped defaults, epochs {EPOCHS}",
                     "voice.train dpo: from the SFT adapter, shipped defaults; reports n_skipped_too_long and the longest pair in tokens",
                     f"voice.generate.LocalGenerator (HFBackend): best adapter, {N_PROMPTS} prompts x {GEN_NEW_TOKENS} new tokens, current, merged batch 1, "
                     f"merged batch {N_PROMPTS} (tokens/s, peak memory and non-empty replies for each)"],
            "trainer_check": checks, "rate_usd_per_s": round(RATE_PER_S, 6), "rate_usd_per_h": round(RATE_PER_S * 3600, 2),
            "stages": list(stages), "stages_note": ("--stages dpo or generate without sft first runs a one-epoch sft_prep on the short export, "
                                                    "only to have an adapter to start from"),
            "expected_wall_s": EXPECTED_S, "expected_usd": estimate_usd(EXPECTED_S),
            "estimate_is_a_guess": ("expected_wall_s and expected_usd are guesses: the stage times of the earlier runs (DPO 110 s was measured on short pairs); "
                                    "DPO at full pair length is not measured and will take longer. Only the 6.38 s per 4-pair step at 512 tokens is measured."),
            "timeout_s": TIMEOUT_S, "ceiling_usd": estimate_usd(TIMEOUT_S), "target_usd": 0.60}
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0 if all(c["rc"] == 0 for c in checks.values()) else 1


if modal is not None:
    @app.function(image=image, gpu=["L4", "T4", "A10"], timeout=TIMEOUT_S, cpu=4, memory=32768,
                  max_containers=1, scaledown_window=2, restrict_modal_access=True)
    def verify(stages: str = ",".join(ALL_STAGES)):
        return measure("/model", "modal", parse_stages(stages))

    @app.local_entrypoint()
    def main(stages: str = ",".join(ALL_STAGES)):
        parse_stages(stages)  # refuse a bad name before a container starts
        print(json.dumps(verify.remote(stages)))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Verify the Voice trainer and generator on synthetic data (laptop or local GPU; Modal: `modal run`)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the estimate; no model, no GPU")
    ap.add_argument("--stages", default=",".join(ALL_STAGES),
                    help="comma list of sft, dpo, generate (default: all). `dpo` alone first runs a one-epoch sft_prep to get an adapter")
    ap.add_argument("--model-path", default="Qwen/Qwen3-4B-Base",
                    help="the base model: a Hub id, or a directory made with snapshot_download(local_dir=...) so base_revision is recorded")
    ap.add_argument("--where", choices=("laptop", "modal"), default="laptop", help="recorded in each run JSON (default laptop)")
    a = ap.parse_args()
    try:
        chosen = parse_stages(a.stages)
    except ValueError as e:
        ap.error(str(e))
    if a.dry_run:
        raise SystemExit(dry_run(chosen))
    print(json.dumps(measure(a.model_path, a.where, chosen)))
