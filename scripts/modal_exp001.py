"""Run EXP-001 (the 4B base model choice) on Modal. Synthetic data only.

    modal run --detach scripts/modal_exp001.py::fetch                      # CPU: the three ungated models to the volume
    modal run --detach scripts/modal_exp001.py::smoke                      # one GPU container, arm by arm, 12 GiB cap
    modal run --detach scripts/modal_exp001.py::run --max-usd 9            # the missing cells, one container at a time
    modal volume get splinter-exp001 run data/exp-001/                     # collect, then apply the registered rule:
    python -m splinter.eval.exp001 data/exp-001/run                        # pip install -e 'core[exp001]'

Each command starts a function on Modal and returns, so nothing runs on this machine. Protocol and open choices:
docs/experiments/EXP-001-run-sheet.md. A cell is one arm as-is (`asis`) or with a LoRA of one seed; each is one file on the
volume, so `run` again does only what is missing. Start one of these at a time: max_containers=1 holds within one run.

Gemma 3 is gated. When there is a token, put it in a Modal secret `huggingface` as `HF_TOKEN`, then:
    EXP001_GEMMA3=1 modal run --detach scripts/modal_exp001.py::fetch --arms gemma3
    modal run --detach scripts/modal_exp001.py::smoke --arms gemma3
    modal run --detach scripts/modal_exp001.py::run --arms gemma3 --max-usd 3

Recipe, the same for every arm: 4-bit NF4 base, LoRA r=16, alpha=32 on the language model's attention and MLP projections,
one epoch, loss on completions only, otherwise `splinter.voice.train.SftConfig`'s values; greedy replies in batches of 8 that
end at the tokenizer's end token or a new turn line. The CUDA allocator is capped at 12 GiB.
"""
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

try:
    import modal
except ImportError:  # the CPU tests do not need Modal
    modal = None

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), "/app/scripts"):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import modal_verify_voice as base  # noqa: E402  (rates and the 12 GiB cap; also puts core/src on sys.path)

from splinter.eval import exp001  # noqa: E402

ROOT = _HERE.parent
VOL = "/vol"
GPU_DATA = "/app/data/exp-001"
UNGATED = "qwen3,qwen35,gemma4"
GEN_BATCH, MAX_NEW_TOKENS = 8, 192  # the longest test reference is 550 characters
SMOKE_STEPS = 3
SMOKE_TIMEOUT_S, CELL_TIMEOUT_S, DRIVER_TIMEOUT_S = 900, 2400, 86400
EXPECTED_S = {"qwen3": 700, "qwen35": 1400, "gemma4": 1000, "gemma3": 700}  # GUESSES per cell, until a smoke run measures them
# one set for every arm: qwen3_5 needs transformers >= 5.2 and gemma4 >= 5.5
PINS = ("transformers==5.18.0", "peft==0.22.0", "bitsandbytes==0.51.0", "accelerate==1.16.0", "tokenizers==0.23.3",
        "huggingface_hub==2.8.0", "safetensors==0.8.0")

if modal is not None:
    app = modal.App("splinter-exp001")
    volume = modal.Volume.from_name("splinter-exp001", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")  # modal_verify_voice's layer
        .pip_install(*PINS, "presidio-analyzer>=2.2,<2.3", "phonenumbers>=9", "faker>=40,<41")
        .env({"PYTHONPATH": "/app/core/src:/app/scripts", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        .add_local_dir(str(ROOT / "core" / "src"), "/app/core/src", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
        .add_local_dir(str(ROOT / "data" / "exp-001"), GPU_DATA, copy=True, ignore=["run/**", "smoke/**"])
        .add_local_file(str(_HERE / "modal_verify_voice.py"), "/app/scripts/modal_verify_voice.py")
    )


# --- on the GPU -------------------------------------------------------------------------------------------------------

def _load(source, revision):
    """A fresh tokenizer and 4-bit model, under the cap (a warm container may have run another cell)."""
    import gc

    import torch
    import transformers as tf

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(base.CAP_GIB * 2**30, total) / total, 0)
    tok = tf.AutoTokenizer.from_pretrained(source, revision=revision)
    tok.padding_side = "left"
    bnb = tf.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=torch.bfloat16)
    # Qwen3.5 loads as its text-only class; the Gemmas only as the multimodal one (their text-only class would silently
    # start from random weights), whose vision and audio towers then sit idle
    model, info = tf.AutoModelForCausalLM.from_pretrained(source, revision=revision, quantization_config=bnb, dtype=torch.bfloat16,
                                                          device_map={"": 0}, output_loading_info=True)
    if info["missing_keys"]:
        raise RuntimeError(f"weights missing from the checkpoint: {sorted(info['missing_keys'])[:5]}")
    return tok, model


def _prepare(model, seed, cfg):
    """The casts both conditions get, so only the adapter differs between them; then the LoRA when `seed` is not None."""
    import torch
    import peft

    model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=seed is not None,
                                                 gradient_checkpointing_kwargs={"use_reentrant": False})
    # the helper widens every 16-bit table to 32 bits; Gemma 4's per-layer embeddings alone would then pass 12 GiB
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            module.to(torch.bfloat16)
    if seed is None:
        return model
    model.config.use_cache = False
    return peft.get_peft_model(model, peft.LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                                      target_modules=exp001.LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))


def _examples(tok, rows, cfg):
    from splinter.voice import render

    data = [exp001.example_ids(tok, render.render_prompt([], [("user", r["prompt"])]), r["completion"]) for r in rows]
    if any(len(ids) > cfg.max_seq_len for ids, _ in data):
        raise RuntimeError("an example is longer than max_seq_len")
    return data


def _pad_id(tok):
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def _train(model, data, order, pad, cfg):
    """One pass over `data` in `order`; (mean loss per completion token, completion tokens, input tokens)."""
    import torch

    from splinter.voice import render, train

    lengths = [len(ids) for ids, _ in data]
    params = [p for p in model.parameters() if p.requires_grad]
    opt, sched = train.TorchBackend()._schedule(torch, params, cfg, len(data))
    step, total, n = cfg.batch_size * cfg.grad_accum, 0.0, 0
    model.train()
    for g in range(0, len(order), step):
        group = order[g:g + step]
        tokens = sum(sum(t != render.IGNORE for t in data[i][1][1:]) for i in group)
        for part in train.micro_batches(group, lengths, cfg.batch_size, cfg.max_batch_tokens):
            ids, lab, mask = train.TorchBackend._batch(torch, [data[i] for i in part], pad)
            nll = train.TorchBackend._token_nll(torch, model, ids, lab, mask).sum()
            (nll / tokens).backward()
            total += nll.item()
        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        n += tokens
    model.config.use_cache = True
    return total / n, n, sum(lengths[i] for i in order)


def _generate(tok, model, prompts):
    """Greedy replies; (replies, how many the token cap cut, new tokens). The same ending rule for every arm."""
    import torch

    from splinter.voice import generate, render

    pad = _pad_id(tok)
    model.eval()
    replies, truncated, new = [], 0, 0
    for lo in range(0, len(prompts), GEN_BATCH):
        enc = tok([render.render_prompt([], [("user", p)]) for p in prompts[lo:lo + GEN_BATCH]], return_tensors="pt",
                  padding=True).to(model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # 16-bit tables, 32-bit norms and scalars
            got = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=tok.eos_token_id,
                                 pad_token_id=pad, stop_strings=list(render.TURN_STARTS), tokenizer=tok)
        for row in got[:, enc["input_ids"].shape[1]:].tolist():
            text = tok.decode(row, skip_special_tokens=True)
            unfinished = len(row) == MAX_NEW_TOKENS and row[-1] not in (pad, tok.eos_token_id)
            truncated += int(unfinished and not any(m in text for m in generate.STOP_MARKERS))
            new += next((i + 1 for i, t in enumerate(row) if t == tok.eos_token_id), len(row))
            replies.append(generate.cut_reply(text))
    return replies, truncated, new


def _header(arm, seed, cfg):
    import torch

    from splinter.voice import train

    return {"arm": arm, "seed": seed, "repo": exp001.ARMS[arm]["repo"], "revision": exp001.ARMS[arm]["revision"],
            "test_sha256": exp001.DATA_SHA["test"], "train_sha256": exp001.DATA_SHA["train"], "gpu": torch.cuda.get_device_name(0),
            "cap_gib": base.CAP_GIB, "versions": train.library_versions(), "config": train.config_dict(cfg)}


def _peaks():
    import torch

    return {"peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}


def run_cell(arm, seed, source, data_dir, revision=None):
    """Train (unless `seed` is None) and generate the 200 test replies of one cell; returns plain JSON."""
    import torch
    import transformers as tf

    from splinter.voice import train

    t0 = time.time()
    cfg = train.SftConfig(epochs=1, lora_rank=16, seed=seed or 0)
    rows, test = exp001.load_split(Path(data_dir), "train"), exp001.load_split(Path(data_dir), "test")
    tf.set_seed(cfg.seed)
    out = _header(arm, seed, cfg)
    try:
        tok, model = _load(source, revision)
        model = _prepare(model, seed, cfg)
        if seed is not None:
            order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(cfg.seed)).tolist()
            out["train_loss"], out["train_tokens"], _ = _train(model, _examples(tok, rows, cfg), order, _pad_id(tok), cfg)
    except torch.cuda.OutOfMemoryError:  # only loading and training decide whether an arm fits
        return out | {"does_not_fit": True} | _peaks()
    replies, truncated, _ = _generate(tok, model, [r["prompt"] for r in test])
    return out | {"replies": replies, "n_truncated": truncated, "seconds": round(time.time() - t0, 1)} | _peaks()


def run_smoke(arm, source, data_dir, revision=None):
    """A few steps at the longest TRAIN examples, adapter save and reload, 8 TRAIN replies. No reply text is returned."""
    import torch
    import transformers as tf

    from splinter.voice import train

    t0 = time.time()
    cfg = train.SftConfig(epochs=1, lora_rank=16, seed=0)
    rows = exp001.load_split(Path(data_dir), "train")
    tf.set_seed(cfg.seed)
    out = _header(arm, 0, cfg)
    try:
        tok, model = _load(source, revision)
        model = _prepare(model, 0, cfg)
        out["load_s"] = round(time.time() - t0, 1)
        data = _examples(tok, rows, cfg)
        longest = sorted(data, key=lambda d: -len(d[0]))[:SMOKE_STEPS * cfg.batch_size * cfg.grad_accum]
        t = time.time()
        loss, _, seen = _train(model, longest, list(range(len(longest))), _pad_id(tok), cfg)
        train_s = time.time() - t
    except torch.cuda.OutOfMemoryError:
        return out | {"does_not_fit": True} | _peaks()
    out |= {"does_not_fit": False, "train_loss": loss, "loss_is_finite": math.isfinite(loss), "longest_example_tokens": len(longest[0][0]),
            "train_tokens_per_s": round(seen / train_s, 1), "train_peak": _peaks(),
            "bos_first": data[0][0][0] == tok.bos_token_id, "eos_token": tok.eos_token,
            "lora_modules": sum(hasattr(m, "lora_A") for m in model.modules())}

    model.eval()
    ids = torch.tensor([data[0][0]]).to(model.device)

    def logits():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=ids).logits.float()

    trained = logits()
    with model.disable_adapter():
        out["adapter_changes_logits"] = not torch.equal(trained, logits())
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        model.load_adapter(d, adapter_name="reloaded")
        model.eval()
        weights = dict(model.named_parameters())
        out["reloaded_weights_equal"] = all(torch.equal(w, weights[n.replace(".default.", ".reloaded.")])
                                            for n, w in weights.items() if ".default." in n)
        saved = logits()  # both measured with the two adapters loaded: loading a second one alone can move the last bits
        model.set_adapter("reloaded")
        out["reloaded_logits_max_diff"] = float((saved - logits()).abs().max())

    prompts = [r["prompt"] for r in rows[:GEN_BATCH]]
    t = time.time()
    replies, truncated, new = _generate(tok, model, prompts)
    gen_s = time.time() - t
    alone = [_generate(tok, model, [p])[0][0] for p in prompts[:2]]
    n_test = exp001.N_TEST
    seconds = (out["load_s"] + gen_s * n_test / GEN_BATCH + sum(len(i) for i, _ in data) / (seen / train_s))
    return out | {"gen_tokens_per_s": round(new / gen_s, 1), "gen_replies_empty": sum(not r for r in replies),
                  "gen_replies_cut": truncated, "batch_equals_single": f"{sum(a == b for a, b in zip(alone, replies))}/2",
                  "cell_seconds_estimate": round(seconds), "seconds": round(time.time() - t0, 1)} | _peaks()


# --- the drivers (CPU; no GPU code, tested with fake cells) -----------------------------------------------------------

def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def drive_smoke(smoke_fn, arms, root, commit=lambda: None):
    for arm in arms:
        try:
            out = smoke_fn(arm)
        except Exception as e:  # one broken arm must not hide the others
            out = {"arm": arm, "error": f"{type(e).__name__}: {e}"[:2000]}
        _write(root / "smoke" / f"{arm}.json", out)
        marker = root / "run" / exp001.excluded_name(arm)
        if out.get("does_not_fit"):
            _write(marker, out)
        elif "error" not in out:
            marker.unlink(missing_ok=True)
        commit()
        print(json.dumps(out, sort_keys=True))


def drive(cell_fn, arms, root, max_usd, commit=lambda: None, clock=time.time):
    """Runs the missing cells of `arms`, one at a time, and stops before one that would pass `max_usd` (this invocation)."""
    run_dir, spent = root / "run", 0.0
    for arm in arms:
        if (run_dir / exp001.excluded_name(arm)).is_file():
            print(f"{arm}: does not fit the {base.CAP_GIB} GiB cap, excluded")
            continue
        smoke = root / "smoke" / f"{arm}.json"
        measured = json.loads(smoke.read_text(encoding="utf-8")) if smoke.is_file() else {}
        seconds = measured.get("cell_seconds_estimate")
        if not seconds:
            print(f"{arm}: no passing smoke run on the volume; run `smoke` first")
            continue
        if seconds > 0.8 * CELL_TIMEOUT_S:
            print(f"{arm}: a cell is estimated at {seconds} s, too close to the {CELL_TIMEOUT_S} s timeout; not started")
            continue
        for c in exp001.cells_of([arm]):
            path = run_dir / exp001.cell_name(*c)
            if path.is_file():
                continue
            if spent + base.estimate_usd(seconds) > max_usd:
                print(f"stopped at about USD {spent:.2f}: the next cell would pass --max-usd {max_usd}")
                return spent
            t = clock()
            try:
                out = cell_fn(*c)
            except Exception as e:  # the arm's other cells would fail the same way
                spent += base.estimate_usd(clock() - t)
                print(f"{path.name} failed ({type(e).__name__}: {e}); skipping the rest of {arm}")
                break
            spent += base.estimate_usd(clock() - t)  # wall time: includes the wait and the container start
            if out.get("does_not_fit"):
                _write(run_dir / exp001.excluded_name(arm), out)
                commit()
                print(f"{arm}: out of memory in training under the {base.CAP_GIB} GiB cap, excluded")
                break
            _write(path, out)
            commit()
            seconds = max(seconds, round(out["seconds"]))
            print(f"{path.name} done in {out['seconds']} s, about USD {spent:.2f} so far")
    missing = [exp001.cell_name(*c) for c in exp001.cells_of([a for a in arms if not (run_dir / exp001.excluded_name(a)).is_file()])
               if not (run_dir / exp001.cell_name(*c)).is_file()]
    print(f"finished, about USD {spent:.2f}; missing: {', '.join(missing) or 'none'}")
    return spent


def _arms(arms):
    names = [a.strip() for a in arms.split(",") if a.strip()]
    if not names or (unknown := [a for a in names if a not in exp001.ARMS]):
        raise exp001.Exp001Error(f"unknown or no arm: {arms!r} (planned: {', '.join(exp001.ARMS)})")
    return names


# --- Modal ------------------------------------------------------------------------------------------------------------

if modal is not None:
    # no GPU function may reach the Modal API: the CPU drivers write and commit what they return
    GPU = dict(image=image, gpu="A10", cpu=base.CORES, memory=base.MEM_GIB * 1024, volumes={VOL: volume}, max_containers=1,
               scaledown_window=2, restrict_modal_access=True)
    # declared only for the gated fetch: a missing secret would fail every other command
    SECRETS = [modal.Secret.from_name("huggingface")] if os.environ.get("EXP001_GEMMA3") else []

    @app.function(image=image, cpu=2, memory=8192, volumes={VOL: volume}, secrets=SECRETS, timeout=3600, max_containers=1)
    def fetch_models(arms: list) -> None:
        from huggingface_hub import snapshot_download

        for arm in arms:
            a = exp001.ARMS[arm]
            snapshot_download(a["repo"], revision=a["revision"], local_dir=f"{VOL}/models/{arm}")
            volume.commit()
            print(f"{arm}: {a['repo']}@{a['revision']} is on the volume")

    @app.function(timeout=SMOKE_TIMEOUT_S, **GPU)
    def smoke_gpu(arm: str) -> dict:
        return run_smoke(arm, f"{VOL}/models/{arm}", GPU_DATA)

    @app.function(timeout=CELL_TIMEOUT_S, **GPU)
    def cell(arm: str, seed: int | None) -> dict:
        return run_cell(arm, seed, f"{VOL}/models/{arm}", GPU_DATA)

    @app.function(image=image, volumes={VOL: volume}, timeout=DRIVER_TIMEOUT_S, max_containers=1)
    def smoke_driver(arms: list) -> None:
        drive_smoke(smoke_gpu.remote, arms, Path(VOL), volume.commit)

    @app.function(image=image, volumes={VOL: volume}, timeout=DRIVER_TIMEOUT_S, max_containers=1)
    def run_driver(arms: list, max_usd: float) -> None:
        drive(cell.remote, arms, Path(VOL), max_usd, volume.commit)

    @app.local_entrypoint()
    def fetch(arms: str = UNGATED):
        names = _arms(arms)
        if "gemma3" in names and not SECRETS:
            raise exp001.Exp001Error("gemma3 is gated: set EXP001_GEMMA3=1 and the Modal secret `huggingface` (HF_TOKEN)")
        fetch_models.spawn(names)
        print("started; follow with `modal app logs`, check with `modal volume ls splinter-exp001 models`")

    @app.local_entrypoint()
    def smoke(arms: str = UNGATED):
        names = _arms(arms)
        print(f"at most USD {len(names) * base.estimate_usd(SMOKE_TIMEOUT_S):.2f} if every arm hits its {SMOKE_TIMEOUT_S} s timeout")
        smoke_driver.spawn(names)
        print("started; read with `modal volume get splinter-exp001 smoke data/exp-001/`")

    @app.local_entrypoint()
    def run(arms: str = UNGATED, max_usd: float = 0.0):
        names = _arms(arms)
        if max_usd <= 0:
            raise exp001.Exp001Error("give --max-usd")
        run_driver.spawn(names, max_usd)
        print("started; progress: `modal volume ls splinter-exp001 run`; collect: `modal volume get splinter-exp001 run data/exp-001/`")
