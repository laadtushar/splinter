"""Run EXP-001 (the 4B base model choice) and apply its registered rule, in one command. Synthetic data only.

    pip install -e 'core[exp001]' modal
    modal run scripts/modal_exp001.py                 # runs the missing cells, then prints the decision
    python scripts/modal_exp001.py --dry-run          # plan and estimate; nothing is built or spent
    python scripts/modal_exp001.py --local            # on a local or Kaggle GPU (needs core[train], torch and the Hub models)

Protocol and open choices: docs/experiments/EXP-001-run-sheet.md. A cell is one arm as-is (`asis`) or with a LoRA of one seed;
each is its own container and its own file in the run directory, so a rerun of the command does only what is missing. The rule
is applied only when every cell is there (`splinter.eval.exp001`).

Before the first run: the Gemma 3 4B weights are gated, so Modal needs a secret named `huggingface` holding `HF_TOKEN` of an
account that accepted the licence.

Recipe, the same for every arm: 4-bit NF4 base, LoRA r=16, alpha=32 on the language model's linear layers, one epoch, loss on
completions only (all registered), and otherwise `splinter.voice.train.SftConfig`'s values; greedy replies in batches of 8.

Cost: A10, 4 cores, 32 GiB at modal_verify_voice's rate. Expected seconds per cell are GUESSES (nothing of this has run). The
command refuses a plan estimated above `--max-usd`, stops before a cell that would pass it, and each function has a timeout.
"""
import argparse
import json
import sys
import time
from pathlib import Path

try:
    import modal
except ImportError:  # --dry-run and --local do not need Modal
    modal = None

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), "/app/scripts"):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import modal_verify_voice as base  # noqa: E402  (rates; also puts core/src on sys.path)

from splinter.eval import exp001  # noqa: E402

ROOT = _HERE.parent
DATA = ROOT / "data" / "exp-001"
GEN_BATCH, MAX_NEW_TOKENS = 8, 192  # the longest test reference is 550 characters
TIMEOUT_S = 2400
EXPECTED_S = {"asis": 700, "lora": 650}  # GUESSES: cold start 60, training 170 at 325 tok/s, 200 greedy replies 420 to 640

if modal is not None:
    app = modal.App("splinter-exp001")
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
        .pip_install("transformers==4.57.6", "peft==0.22.0", "bitsandbytes==0.51.0", "accelerate==1.16.0", "huggingface_hub",
                     "presidio-analyzer>=2.2,<2.3", "phonenumbers>=9", "faker>=40,<41")
    )
    for _arm in exp001.REGISTERED:
        _a = exp001.ARMS[_arm]
        image = image.run_commands(
            f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{_a['repo']}', "
            f"revision='{_a['revision']}', local_dir='/models/{_arm}')\"",
            secrets=[modal.Secret.from_name("huggingface")] if _arm == "gemma3" else [])
    image = (image.env({"PYTHONPATH": "/app/core/src:/app/scripts"})
             .add_local_dir(str(ROOT / "core" / "src"), "/app/core/src", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
             .add_local_dir(str(DATA), "/app/data/exp-001", copy=True)
             .add_local_file(str(_HERE / "modal_verify_voice.py"), "/app/scripts/modal_verify_voice.py"))


def run_cell(arm, seed, source, data_dir, revision=None):
    """Train (unless `seed` is None) and generate one cell on this GPU; returns plain JSON."""
    import torch
    import transformers as tf
    import peft

    from splinter.voice import generate, render, train

    t0 = time.time()
    cfg = train.SftConfig(epochs=1, lora_rank=16, seed=seed or 0)
    rows, test = exp001.load_split(Path(data_dir), "train"), exp001.load_split(Path(data_dir), "test")
    tf.set_seed(cfg.seed)
    tok = tf.AutoTokenizer.from_pretrained(source, revision=revision)
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bnb = tf.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=torch.bfloat16)
    model = tf.AutoModelForCausalLM.from_pretrained(source, revision=revision, quantization_config=bnb, torch_dtype=torch.bfloat16,
                                                    device_map={"": 0})
    # as-is cells get the same casts, so only the adapter differs between the two conditions
    model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=seed is not None,
                                                 gradient_checkpointing_kwargs={"use_reentrant": False})
    out = {"arm": arm, "seed": seed, "repo": exp001.ARMS[arm]["repo"], "revision": exp001.ARMS[arm]["revision"],
           "test_sha256": exp001.DATA_SHA["test"], "train_sha256": exp001.DATA_SHA["train"], "gpu": torch.cuda.get_device_name(0),
           "versions": train.library_versions(), "config": train.config_dict(cfg)}
    if seed is not None:
        model.config.use_cache = False
        model = peft.get_peft_model(model, peft.LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                                           target_modules=exp001.LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
        data = [exp001.example_ids(tok, render.render_prompt([], [("user", r["prompt"])]), r["completion"]) for r in rows]
        if any(len(ids) > cfg.max_seq_len for ids, _ in data):
            raise RuntimeError("an example is longer than max_seq_len")
        lengths = [len(ids) for ids, _ in data]
        params = [p for p in model.parameters() if p.requires_grad]
        opt, sched = train.TorchBackend()._schedule(torch, params, cfg, len(data))
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(cfg.seed)).tolist()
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
        out["train_loss"], out["train_tokens"] = total / n, n
        model.config.use_cache = True
    model.eval()
    replies, truncated = [], 0
    for lo in range(0, len(test), GEN_BATCH):
        enc = tok([render.render_prompt([], [("user", r["prompt"])]) for r in test[lo:lo + GEN_BATCH]], return_tensors="pt",
                  padding=True).to(model.device)
        with torch.no_grad():
            got = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=tok.eos_token_id,
                                 pad_token_id=pad, stop_strings=list(render.TURN_STARTS), tokenizer=tok)
        for row in got[:, enc["input_ids"].shape[1]:]:
            text = tok.decode(row, skip_special_tokens=True)
            unfinished = len(row) == MAX_NEW_TOKENS and row[-1].item() not in (pad, tok.eos_token_id)
            truncated += int(unfinished and not any(m in text for m in generate.STOP_MARKERS))
            replies.append(generate.cut_reply(text))
    out |= {"replies": replies, "n_truncated": truncated, "seconds": round(time.time() - t0, 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    return out


if modal is not None:
    @app.function(image=image, gpu="A10", cpu=base.CORES, memory=base.MEM_GIB * 1024, timeout=TIMEOUT_S, max_containers=1,
                  scaledown_window=2, restrict_modal_access=True)
    def cell(arm: str, seed: int | None) -> dict:
        out = run_cell(arm, seed, f"/models/{arm}", "/app/data/exp-001")
        print(json.dumps(out))  # also in the log, in case the return value is lost
        return out


def plan(arms, seeds, run_dir):
    """The cells still to run and the estimate for them; refuses an arm the pinned libraries cannot load."""
    exp001.check_plan(arms, seeds)
    if newer := [a for a in arms if not exp001.ARMS[a]["pinned"]]:
        raise exp001.Exp001Error(f"{', '.join(newer)}: not loadable with transformers 4.57.6 (run sheet, 'Candidate models'); "
                                 "upgrading the pin is an Owner decision, logged before the run")
    for split in ("train", "test"):
        exp001.load_split(DATA, split)
    todo = [c for c in exp001.cells_of(arms, seeds) if not (run_dir / exp001.cell_name(*c)).is_file()]
    seconds = {c: EXPECTED_S["asis" if c[1] is None else "lora"] for c in todo}
    return todo, {c: base.estimate_usd(s) for c, s in seconds.items()}


def drive(run_cell_fn, arms, seeds, run_dir, max_usd, *, english=None, dry_run=False):
    """One command: check, estimate, run what is missing through `run_cell_fn(arm, seed)`, analyse."""
    todo, usd = plan(arms, seeds, run_dir)
    total = round(sum(usd.values()), 2)
    print(f"{len(todo)} cell(s) to run, estimated USD {total} (guess; ceiling USD {round(len(todo) * base.estimate_usd(TIMEOUT_S), 2)} "
          f"if every cell hits its {TIMEOUT_S} s timeout)")
    for c in todo:
        print(f"  {exp001.cell_name(*c)}  ~USD {usd[c]}")
    if dry_run:
        return None
    if total > max_usd:
        raise exp001.Exp001Error(f"the estimate USD {total} is above --max-usd {max_usd}")
    english = exp001.english_words() if english is None else english  # fail before spending, not after
    run_dir.mkdir(parents=True, exist_ok=True)
    plan_file = run_dir / "plan.json"
    want = {"arms": list(arms), "seeds": list(seeds)}
    if plan_file.is_file() and json.loads(plan_file.read_text(encoding="utf-8")) != want:
        raise exp001.Exp001Error("this run directory was started with other arms or seeds: use another --out")
    plan_file.write_text(json.dumps(want) + "\n", encoding="utf-8")
    spent = 0.0
    for c in todo:
        if spent + usd[c] > max_usd:
            raise exp001.Exp001Error(f"stopped at about USD {spent:.2f}: the next cell would pass --max-usd {max_usd}; no decision yet")
        out = run_cell_fn(*c)
        spent += base.estimate_usd(out["seconds"])
        (run_dir / exp001.cell_name(*c)).write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{exp001.cell_name(*c)} done, about USD {spent:.2f} so far (container start not counted)")
    decision = exp001.analyse(run_dir, DATA, english)
    print(json.dumps(decision, sort_keys=True, indent=2))
    return decision


def _options(arms, seeds, out):
    return ([a.strip() for a in arms.split(",") if a.strip()], [int(s) for s in seeds.split(",") if s.strip()],
            Path(out) if out else DATA / "run")


if modal is not None:
    @app.local_entrypoint()
    def main(arms: str = "qwen3,gemma3", seeds: str = "0,1,2,3,4", out: str = "", max_usd: float = 5.0, dry_run: bool = False):
        a, s, run_dir = _options(arms, seeds, out)
        drive(lambda arm, seed: cell.remote(arm, seed), a, s, run_dir, max_usd, dry_run=dry_run)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="qwen3,gemma3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-usd", type=float, default=5.0)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--local", action="store_true", help="run on this machine's GPU")
    o = ap.parse_args()
    a, s, run_dir = _options(o.arms, o.seeds, o.out)
    drive(lambda arm, seed: run_cell(arm, seed, exp001.ARMS[arm]["repo"], DATA, exp001.ARMS[arm]["revision"]), a, s, run_dir,
          o.max_usd, dry_run=o.dry_run)
