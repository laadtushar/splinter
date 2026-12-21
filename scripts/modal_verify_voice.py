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
CPU 4 x 0.0000131/s + memory 32 x 0.00000222/s = USD 0.000398/s, so USD 1.43/h. Expected wall time about 610 s (container start
and imports 40 s, SFT 150 s, DPO 110 s, three generation paths 200 s, margin the rest [a guess, not measured]) = about USD 0.24. Hard ceiling:
`timeout=1200` s = USD 0.48, under the USD 0.60 target. Building the image runs on CPU for a few minutes and the model layer is
shared with `modal_smoke.py`'s image. `python scripts/modal_verify_voice.py --dry-run` prints this plan and estimate (it builds and
checks the synthetic exports with the trainer's `--check`; it loads no model and needs no GPU).

Run on Modal: modal run scripts/modal_verify_voice.py
Run on a local GPU (from the repo, with `pip install -e 'core[train]'` and a CUDA 12.8+ torch): python scripts/modal_verify_voice.py
Both print one JSON line with the same fields.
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
LONG_REPEAT = 24  # invented sentences per message: examples reach max_seq_len 512, so peak memory is measured at full length
EPOCHS = 2
N_PROMPTS = 8
GEN_NEW_TOKENS = 64
TIMEOUT_S = 1200
EXPECTED_S = 610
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


def measure(model_path="/model", where="modal"):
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
           "cap_fraction": round(frac, 4), "library_versions": train.library_versions(), "stages": {}}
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
    vf.write_files(vf.build_preference_export(), pref_dir)
    (work / "sft.json").write_text(json.dumps({"base_model": model_path, "epochs": EPOCHS}), encoding="utf-8")  # every other field: the shipped default
    (work / "dpo.json").write_text(json.dumps({"base_model": model_path}), encoding="utf-8")

    # --- SFT -----------------------------------------------------------------------------------------------------------------
    sft_backend = TimedBackend()

    def sft():
        rc = train.main(["sft", "--config", str(work / "sft.json"), "--data", str(sft_dir), "--out", str(work / "sft_out"),
                         "--where", where, "--seed", "0"], backend=sft_backend)
        if rc != 0:
            raise RuntimeError(f"train.main returned {rc}")
        return run_summary(work / "sft_out")

    r = run_stage("sft", sft)
    r["load_s"] = None if sft_backend.load_s is None else round(sft_backend.load_s, 1)
    r["load_peak_allocated_gib"] = None if sft_backend.load_peak is None else gib(sft_backend.load_peak)
    r["load_peak_reserved_gib"] = None if sft_backend.load_reserved is None else gib(sft_backend.load_reserved)
    if r["ok"] and sft_backend.train_s is not None:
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
    if out["stages"]["sft"]["ok"]:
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
    else:
        out["stages"]["dpo"] = {"ok": False, "skipped": "the SFT stage did not produce an adapter"}

    # --- generation with the best adapter --------------------------------------------------------------------------------------
    adapter, which = (work / "dpo_out" / "adapter", "dpo") if out["stages"]["dpo"]["ok"] else (sft_adapter, "sft")
    if not (adapter / train.ADAPTER_FILE).is_file():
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
    final_sha = (st.get("dpo", {}).get("result") or {}).get("adapter_sha256") if which == "dpo" else (st["sft"].get("result") or {}).get("adapter_sha256")
    gen_sha = (st.get("generate", {}).get("result") or {}).get("adapter_sha256")
    out["adapter_sha256"] = final_sha
    out["generation_adapter_matches_run_json"] = bool(final_sha) and final_sha == gen_sha
    paths = {k: (st.get("generate", {}).get("result") or {}).get(k) or {} for k in ("merged_single", "merged_batched")}
    out["any_oom"] = any(s.get("oom") for s in st.values()) or any(p.get("oom") for p in paths.values())
    out["merged_paths_ok"] = all(p.get("ok") and p.get("all_non_empty") for p in paths.values())
    revs = {(st.get(k, {}).get("result") or {}).get("base_revision") for k in ("sft", "dpo")}
    gen_rev = (st.get("generate", {}).get("result") or {}).get("base_model_revision")
    # provenance: the trainer's run.json and the generator both record the base model's commit hash when the directory has one
    out["base_revision_recorded"] = {"train": sorted(r for r in revs if r), "generate": gen_rev,
                                     "consistent": len(revs) == 1 and None not in revs and gen_rev in revs}
    out["all_ok"] = all(s.get("ok") for s in st.values()) and out["generation_adapter_matches_run_json"] and out["merged_paths_ok"]
    out["total_wall_s"] = round(sum(s.get("wall_s", 0) for s in st.values()), 1)
    out["estimated_usd_at_a10_rates"] = estimate_usd(out["total_wall_s"] + 40)  # + container start and imports
    return out


def dry_run():
    """Print the plan and the cost estimate; build both synthetic exports and validate them with the trainer's own `--check`."""
    import tempfile

    from splinter.voice import train, verify_fixture as vf

    work = Path(tempfile.mkdtemp(prefix="splinter-verify-dry-"))
    sft, pref = vf.write_files(vf.build_sft_export(), work / "sft_export"), vf.write_files(vf.build_preference_export(), work / "pref_export")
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
    plan = {"plan": ["synthetic SFT export (200 train + 30 validation) and preference export (24 + 6)",
                     f"cap GPU memory at {CAP_GIB} GiB",
                     f"voice.train sft: Qwen3-4B-Base, shipped defaults, epochs {EPOCHS}",
                     "voice.train dpo: from the SFT adapter, shipped defaults",
                     f"voice.generate.LocalGenerator (HFBackend): best adapter, {N_PROMPTS} prompts x {GEN_NEW_TOKENS} new tokens, current, merged batch 1, "
                     f"merged batch {N_PROMPTS} (tokens/s, peak memory and non-empty replies for each)"],
            "trainer_check": checks, "rate_usd_per_s": round(RATE_PER_S, 6), "rate_usd_per_h": round(RATE_PER_S * 3600, 2),
            "expected_wall_s": EXPECTED_S, "expected_usd": estimate_usd(EXPECTED_S),
            "timeout_s": TIMEOUT_S, "ceiling_usd": estimate_usd(TIMEOUT_S), "target_usd": 0.60}
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0 if all(c["rc"] == 0 for c in checks.values()) else 1


if modal is not None:
    @app.function(image=image, gpu=["L4", "T4", "A10"], timeout=TIMEOUT_S, cpu=4, memory=32768,
                  max_containers=1, scaledown_window=2, restrict_modal_access=True)
    def verify():
        return measure("/model", "modal")

    @app.local_entrypoint()
    def main():
        print(json.dumps(verify.remote()))


if __name__ == "__main__":
    # On the Owner's laptop: python scripts/modal_verify_voice.py  (downloads the base model from Hugging Face)
    if "--dry-run" in sys.argv:
        raise SystemExit(dry_run())
    print(json.dumps(measure("Qwen/Qwen3-4B-Base", "laptop")))
