# Laptop training runbook

Follow this to train A3's style adapter (SFT, then DPO) and generate A3's and A2's replies on the Owner's own 12 GB NVIDIA Blackwell-generation laptop GPU (an RTX 5070 Ti laptop part). It is for the Owner, on the Owner's machine. Work top to bottom. Each step has the exact command and ends with a "Done when" you can check.

Steps 3 to 7 use real data and the variables of `freeze-day.md` step 2, which is a Linux shell script: run them in WSL2 or Linux. Steps 0 to 2 use no Owner data and also run in Windows PowerShell, but the environment, the model directory and step 2's result belong to the system that made them, so do them in WSL2 too before step 3. **Every command is one line** (no continuation characters); set the variables of step 0 first. In PowerShell, write paths with forward slashes (`C:/Users/...`): a backslash is an escape in JSON.

Why this runbook exists: the trainer and generator were verified on invented text on a Modal A10 whose memory was capped at 12 GiB (`scripts/modal_verify_voice.py`, `docs/RESEARCH_LOG.md`, entry "Voice v0 verification on Modal"). Blackwell (sm_120) **could not be tested on Modal**, so nothing below has run on the laptop's card yet. Step 2 is the first run, and it uses no Owner data. Terms (Owner, Record, Vault, Grant) are in `CONTEXT.md`; where real text may be trained is `docs/research/training-protocol.md` section 0 and pre-registration Amendment 1l; the recipe and the seeds are `training-protocol.md` sections 2 and 3.

Every file this runbook writes from real data goes in the Owner's private directory (`$PRIV`, the same one `docs/runbooks/freeze-day.md` step 2 sets up, in the private data repo). Nothing from it goes in this public repo (step 9).

## What each step writes

| File in `$PRIV` | Written by | Holds | Read by |
|---|---|---|---|
| `verify_laptop.json` | step 2 | the synthetic verification's one JSON line (no Owner data; still stored privately, as the Owner decided) | step 2, the A3 addendum |
| `voice_export/` (`train.jsonl`, `manifest.json`) | step 3 | the SFT training set: pseudonymised Record text | steps 4, 5 |
| `voice_export/overlap.json` | step 3 | the comparison of the training text with the frozen test set: thresholds, counts and sha256 values, no text and no id | step 4 (the trainer refuses a set without it), freeze-day steps 18 and 27, the A3 addendum |
| `voice_export/overlap_flagged_items.txt` | step 3 | the ids of the test items near the training text, one per line (empty when none) | freeze-day steps 18 and 27 |
| `sft.json`, `dpo.json` | steps 4, 5 | the trainer configs | steps 4, 5 |
| `sft/seed<N>/` (`run.json`, `adapter/`) | step 4 | one SFT run per seed: the run JSON and the LoRA adapter | steps 5, 5a, 6 |
| `dpo/seed<N>/` (`run.json`, `adapter/`) | step 5 | one DPO run per seed, from that seed's SFT adapter | step 6 |
| `audit/seed<N>/` (`export/`, `train/`, `report.json`) | step 5a | the memorisation audit of that seed: the canary copy of the export, the audit model, and the report (aggregates and sha256 values only) | step 6, the A3 addendum |
| `a3_decoding.json`, `results_a3*.jsonl`, `results_a2*.jsonl` | step 6 | the decoding settings and the replies of arms A3 and A2 | freeze-day steps 18 to 24 |
| `gpu_log_*.csv` | step 8 | clocks, temperature and power during a run | the A3 addendum |

## Step 0. Prerequisites

You need: an NVIDIA driver that supports CUDA 12.8 or newer; Python 3.12 or newer (`requires-python = ">=3.12"` in `core/pyproject.toml`); `uv`, which is how this repo makes its environment (`CLAUDE.md`, `.github/workflows/ci.yml`: `uv venv && uv pip install -e ...`); about 8 GiB of free disk for the base model (`Qwen/Qwen3-4B-Base`, bf16) plus room for adapters and the Hugging Face cache [Guessing: not measured here]; and a CUDA 12.8+ build of PyTorch. **Blackwell (sm_120) needs a CUDA 12.8+ PyTorch build** (`training-protocol.md` section 4, "Compute note (Blackwell)"); a wheel built for an older CUDA fails with an `sm_120` error. The minimum driver version number is not recorded in this repo [U]: the check below is the test.

1. Check the driver. The header's "CUDA Version" is the newest CUDA the driver supports; it must read 12.8 or higher.

```bash
nvidia-smi
```

2. Make the environment and install. Run from `core/` in your clone of this repo. On Windows, a clone made before 2026-12-24 has changed line ends, and files that are checked by their sha256 are refused: clone again. The `train` extra is `transformers==4.57.6`, `peft==0.22.0`, `bitsandbytes==0.51.0` and `accelerate==1.16.0` (the versions measured on Modal, `core/pyproject.toml`); torch is installed separately from the cu128 index, as that file says. The chain after training needs the other extras too (`db`, `serve`, `bench`: `freeze-day.md` step 1), so install them in the same environment.

Linux/WSL:

```bash
cd core && uv venv && source .venv/bin/activate && uv pip install torch --index-url https://download.pytorch.org/whl/cu128 && uv pip install -e '.[train,db,serve,bench]'
```

Windows PowerShell:

```powershell
cd core; uv venv; .venv\Scripts\Activate.ps1; uv pip install torch --index-url https://download.pytorch.org/whl/cu128; uv pip install -e ".[train,db,serve,bench]"
```

Modal measured torch 2.7.1+cu128; a newer cu128-or-later wheel is not tested here, so record the exact wheel (step 2's JSON does: `torch`, `cuda`).

3. Set the variables. `PRIV` is the private directory of `freeze-day.md` step 2. From step 3 on, `source` its `env.sh` first: the commands read `SHA`, `OWNER_ID`, `DATABASE_URL` and the others from it and from the shell. `MODEL_DIR` is a new directory, outside this repo, for the base model.

Linux/WSL:

```bash
export PRIV=~/splinter-data/s9; export MODEL_DIR=~/models/Qwen3-4B-Base; export BASE_MODEL="$MODEL_DIR"
```

Windows PowerShell (steps 0 to 2 only):

```powershell
$PRIV = "C:/Users/<you>/splinter-data/s9"; $MODEL_DIR = "C:/Users/<you>/models/Qwen3-4B-Base"; $BASE_MODEL = $MODEL_DIR
```

**Done when:** `nvidia-smi` shows "CUDA Version" 12.8 or higher, and this prints your GPU's name, its compute capability (expected `(12, 0)`, i.e. sm_120 [U: not verified for this laptop part]) and the arch list, then `True True` for the bf16 check (if it prints an `sm_120` warning or an error, the wheel is wrong: stop and fix it before anything else):

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list()); x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16); print(bool((x @ x).isfinite().all()), torch.cuda.is_bf16_supported())"
```

The arch list on the first line must contain `sm_120`; and `python -c "import transformers, peft, bitsandbytes, accelerate; print('ok')"` prints `ok`. Whether bitsandbytes 0.51.0's 4-bit kernels run on sm_120, and on Windows, is not verified anywhere in this repo [U]: step 2 is that test.

## Step 1. Download the base model to a local directory

Download with `local_dir`, not into the shared cache. `huggingface_hub` writes the commit hash it downloaded beside the files (`<dir>/.cache/huggingface/download/config.json.metadata`, first line), and both the trainer and the generator read the base model's revision from that file (`voice.generate.base_revision`; RESEARCH_LOG: the first verification run recorded `base_revision` as null for a `local_dir` download until this was fixed). A bare Hub id records the revision only if the loaded model carries it, and a copied directory without the `.cache` folder may record `unpinned`. The A3 addendum needs the revision (pre-registration §7 step 4b), so keep the directory whole and never copy only the weights.

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Base', local_dir='$MODEL_DIR')"
```

The same line works in PowerShell (double quotes outside, single quotes inside, `$MODEL_DIR` expands).

**Done when:** this prints a 40-character hexadecimal commit hash. Write it in the private note: it is the `base_revision` every run JSON must carry.

```bash
python -c "import sys; from pathlib import Path; print(Path(sys.argv[1], '.cache/huggingface/download/config.json.metadata').read_text().splitlines()[0])" "$MODEL_DIR"
```

## Step 2. First run: the synthetic verification, on the laptop itself

This is the same script that ran on Modal (`scripts/modal_verify_voice.py`), with the same invented text and the same 12 GiB cap, now on the real card. It runs SFT (rank 16, the registered recipe, 2 epochs), DPO from that adapter on full-length pairs (20 invented sentences per prompt and completion, so a pair is up to about 500 tokens), then generation through three paths. It uses no Owner data and sends nothing anywhere except the download of step 1 (done). Run it from the repo root.

```bash
python scripts/modal_verify_voice.py --model-path "$MODEL_DIR" --where laptop > "$PRIV/verify_laptop.json"
```

In PowerShell, redirect with `| Out-File -Encoding utf8 "$PRIV/verify_laptop.json"` instead of `>` (Windows PowerShell 5.1 would write UTF-16 with `>`); the checks below read the file as `utf-8-sig`, which accepts both. The script prints one JSON line on stdout; warnings go to stderr.

Options: `--stages sft,dpo,generate` (default: all three) runs a subset; `--stages dpo` measures only DPO at full pair length, after a one-epoch `sft_prep` on the short export that exists only to give DPO an adapter. `--dry-run` prints the plan and checks the exports with the trainer's own `--check`; it loads no model. The Modal estimate for all three stages was about 610 s on an A10 [a guess, not measured, and DPO was short then]; the laptop's time is not known until this run.

What to compare with (Modal A10, memory capped at 12 GiB, torch 2.7.1+cu128, synthetic text; `docs/RESEARCH_LOG.md`, "Voice v0 verification on Modal"):

| Quantity | Modal A10 | This run (`verify_laptop.json`) |
|---|---|---|
| SFT peak GPU memory (full-length examples up to 475 tokens) | 8.75 GiB allocated, 9.21 GiB reserved | `stages.sft.peak_allocated_gib`, `peak_reserved_gib` |
| SFT speed | 700.8 train tokens/s (validation passes included, load excluded) | `stages.sft.tok_per_s` |
| SFT validation loss, epoch 1 then 2 | 0.935 then 0.909 | `stages.sft.result.epochs` |
| Model load | 8.4 s at 3.92 GiB | `stages.sft.load_s`, `load_peak_allocated_gib` |
| DPO peak memory | 9.09 GiB allocated, 9.95 GiB reserved, pairs up to 500 tokens | `stages.dpo.peak_allocated_gib` (full length), `dpo_max_pair_tokens`, `n_skipped_too_long` |
| Generation, one reply at a time | 15.3 tokens/s, peak 7.75 GiB | `stages.generate.result.tok_per_s`, `peak_allocated_gib` |
| Generation, adapter merged, one reply at a time | 31.0 tokens/s (2.0×) | `stages.generate.result.merged_single.tok_per_s` |
| Generation, adapter merged, 8 replies per batch | 75.9 tokens/s on 200 tokens in one batch, half the replies short (197 with the earlier prompt format, when all eight ran to 64 tokens) | `stages.generate.result.merged_batched.tok_per_s` |

A different GPU will not reproduce those numbers exactly; a large gap is a finding to record, not an error.

**Done when:** the command exits 0, `verify_laptop.json` has `"where": "laptop"`, and this prints `True False` for `all_ok` and `any_oom`, `dpo_max_pair_tokens` at most 512, `n_skipped_too_long` below the number of pairs (`n_pairs_train_validation` is `[24, 6]`; a run where every pair was skipped would have stopped DPO with "no preference row survives tokenisation"), and every stage's peaks under 12 (GiB):

```bash
python -c "import json, sys; r = json.load(open(sys.argv[1], encoding='utf-8-sig')); st = r['stages']; print(r['all_ok'], r['any_oom'], r['gpu'], r['cap_gib']); print({k: (v.get('peak_allocated_gib'), v.get('peak_reserved_gib')) for k, v in st.items()}); print(st['dpo'].get('dpo_max_pair_tokens'), st['dpo'].get('n_skipped_too_long'), st['dpo'].get('n_pairs_train_validation'))" "$PRIV/verify_laptop.json"
```

If `any_oom` is true, a stage hit the 12 GiB cap: **do not start step 4**; the stage's name and the peak are the finding. For DPO the fix is a config change in step 5 (`batch_size` 1 with `grad_accum` 16, which keeps 16 pairs per update). The cap is the card's size, so on a card whose total memory is below 12 GiB the script uses the whole card (`cap_gib` shows it); the desktop (Windows takes about 1 GiB of the card, `modal_verify_voice.py` docstring) is not part of the Modal numbers, so a peak close to 12 GiB can still fail on the laptop. Commit `verify_laptop.json` to the private repo `laadtushar/splinter-data`, never to the public one; the public repo gets only the aggregates, in `docs/RESEARCH_LOG.md`.

## Step 3. Export the real training set

The export reads the Owner's Records, applies the registered scope, compares each training target with the Owner's real reply of every frozen style item (pre-registration Amendment 2i item 5) and writes `train.jsonl`, `manifest.json`, `overlap.json` and `overlap_flagged_items.txt`. It runs on the laptop and writes to the private directory only; the command refuses an `--out` inside a checkout of this repo and never overwrites. The scope (Amendment 1 item 4, Amendment 1l): Records every non-revoked Grant may see, the Vault excluded, `event_date < T`, never a frozen test item or its exchange neighbours. Counterparts' pseudonymised words appear as context only. The validation split is the last `--validation-weeks` (default 6, allowed 4 to 8) before T, whole sessions. `$SHA` is the frozen manifest's published sha256 (`freeze-day.md` step 5), `$OWNER_ID` and `$PRIV/owner_claims.json` are as in `freeze-day.md` step 17.

```bash
python -m splinter.voice.export --out "$PRIV/voice_export" --frozen "$PRIV/frozen.json" --expect-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json"
```

Of a text of five words or more that was sent several times, only the earliest is a target (`excluded_by_reason.repeated_text`; Amendment 2n).

The comparison evens out case, spacing, Unicode form and Pseudonyms. A target with the same text as a test item, five words or more, leaves the training set (`excluded_by_reason.same_text_as_test_item`); a shorter one stays and is counted; a nearly equal one (at least half of the character 5-grams shared, or at least 80% of the test item's found inside the target) stays and its test item is flagged. A test item whose words an earlier Record of the Owner's already holds is flagged too, because retrieval can return that Record. H1 and H2a are reported a second time without the flagged items. A frozen style item whose Record is not in the corpus refuses the export. The command prints, beside the counts of the set, `overlap` (targets and items compared, `removed`, `short_exact_kept`, `near_pairs`, `items_with_an_earlier_copy`, `flagged_items`), `overlap_sha256` and `flagged_ids_sha256`.

`--cutoff` defaults to the first instant of the frozen manifest's month t, which is T once T is chosen (`freeze-day.md` step 4); pass it only to say something else on purpose. `--context-turns` defaults to 1.

**Done when:** the command exits 0, `$PRIV/voice_export/manifest.json` has `overlap_sha256` equal to the sha256 of `overlap.json` (as printed), `frozen_manifest_sha256` equal to `$SHA` and `template_sha256` equal to the value this prints, and the trainer's own check accepts the export (step 4's `--check`):

```bash
python -c "from splinter.voice.render import TEMPLATE_SHA256; print(TEMPLATE_SHA256)"
```

Write the manifest's `n_examples`, `n_tokens_estimate` and the two split counts in the private note; step 7 needs `n_tokens_estimate`. Write `overlap_sha256`, the `overlap` counts and `flagged_ids_sha256` there too: the A3 addendum and freeze-day steps 18 and 27 need them.

## Step 4. SFT, with the registered defaults

The trainer's defaults are the registered recipe (`SftConfig` in `core/src/splinter/voice/train.py`, `training-protocol.md` section 2): QLoRA (NF4, double quantisation, bf16 compute), LoRA rank 16 with alpha 32 on all linear layers, dropout 0.05, learning rate 2e-4, `max_seq_len` 512, 16 examples per optimiser step in micro-batches of at most 2,048 padded tokens (`batch_size` 16, `grad_accum` 1, `max_batch_tokens` 2048: Amendment 1o), epochs 3, early-stopping patience 3 on the validation loss (evaluated once per epoch, the best adapter kept), gradient checkpointing with `use_reentrant=False`. So the config names only the base model; every other field is the default. (Rank 64 is a sweep arm, `training-protocol.md` section 2; it is not the default.)

How many runs: your speed from step 2 decides, by the rule in `training-protocol.md` section 4 (Amendment 2p).

Seeds (`training-protocol.md` section 3): at least 5 seeds for the final configuration, three is the floor; the seed sets the LoRA initialisation, dropout and data order, and the validation split does not depend on it, so seeds are compared on one validation set. A3's adapter is the seed with the best pre-T validation score (Amendment 1b item 5), never chosen on post-T data. Fix the list before training (for example 0, 1, 2, 3, 4) and write it in the private note.

Write the config once (`base_revision` stays unset, so the trainer takes it from the directory's metadata), check it, then train. `--out` must not exist; it is made for you.

```bash
python -c "import json, sys; json.dump({'base_model': sys.argv[1]}, open(sys.argv[2], 'w'))" "$BASE_MODEL" "$PRIV/sft.json"
python -m splinter.voice.train sft --config "$PRIV/sft.json" --data "$PRIV/voice_export" --out "$PRIV/sft/seed0" --where laptop --seed 0 --check
python -m splinter.voice.train sft --config "$PRIV/sft.json" --data "$PRIV/voice_export" --out "$PRIV/sft/seed0" --where laptop --seed 0
```

Start the clock logger of step 8 in a second terminal before the last command. Repeat the last command with `--seed 1` and `--out "$PRIV/sft/seed1"`, and so on. Never re-run a seed into the same `--out`; a run that fails writes `run.json` with `status: "failed"` and the error's class name, and a re-run on another platform is reported next to it, not instead of it (Amendment 1l item 3).

Where things go: `$PRIV/sft/seed<N>/run.json` (mode 600) and `$PRIV/sft/seed<N>/adapter/` with `adapter_model.safetensors` and `adapter_config.json`.

**Done when:** each run exits 0 and prints `adapter_sha256`, and this prints `completed`, a 64-character `adapter_sha256`, the template sha256 equal to step 3's, `where` `laptop`, the GPU name and a `base_revision` equal to step 1's hash (not `None`, not `unpinned`), plus the best epoch (the A3 addendum records all of them, pre-registration §7 step 4b):

```bash
python -c "import json, sys; r = json.load(open(sys.argv[1] + '/run.json')); print(r['status'], r['adapter_sha256'], r['template_sha256'], r['where'], r['gpu_name'], r['base_revision'], r['early_stopping'], r['gpu_hours'])" "$PRIV/sft/seed0"
```

and `python -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1] + '/adapter/adapter_model.safetensors', 'rb').read()).hexdigest())" "$PRIV/sft/seed0"` prints the same value as `adapter_sha256`. Pick the seed with the lowest best validation loss in `early_stopping`, and write its number and `adapter_sha256` in the private note.

## Step 5. DPO on the SFT adapter

DPO is B3's second stage, on A3's SFT adapter (`training-protocol.md` section 2); it starts from the adapter of step 4 and uses precomputed reference log-probabilities, so no second model is held in memory. The defaults (`DpoConfig`): learning rate 2e-5, beta 0.1, `max_seq_len` 512, batch 2 pairs × gradient accumulation 8, 8 epochs, gradient checkpointing on. Learning rate and epochs were chosen on invented people and are registered (Amendment 2k item 8): do not change them after seeing a result. A decision pair is scored on its letter alone. For arm B3 all 8 epochs run and the last is kept: its validation pairs hold no decision, so their loss is reported and stops nothing (`early_stopping.kept_epoch` in `run.json`). `epochs[].train_logp` and `counts.reference_logp` are reported in the paper. The preference data is the Owner's feedback export of `freeze-day.md` step 20 (`python -m splinter.feedback.export`, written to `$PRIV/export`); run that step first if it has not run. For arm B3 use the export of `freeze-day.md` step 26b (`$PRIV/export_b3`), which adds the exemplar bank's decision pairs; an adapter trained without them is refused as B3. A pair whose prompt plus either completion does not fit in 512 tokens is skipped, and the run JSON counts them (`counts.n_skipped_too_long`); a run where every pair is skipped stops with "no preference row survives tokenisation".

```bash
python -c "import json, sys; json.dump({'base_model': sys.argv[1]}, open(sys.argv[2], 'w'))" "$BASE_MODEL" "$PRIV/dpo.json"
python -m splinter.voice.train dpo --config "$PRIV/dpo.json" --data "$PRIV/export" --adapter "$PRIV/sft/seed0/adapter" --out "$PRIV/dpo/seed0" --where laptop --seed 0 --check
python -m splinter.voice.train dpo --config "$PRIV/dpo.json" --data "$PRIV/export" --adapter "$PRIV/sft/seed0/adapter" --out "$PRIV/dpo/seed0" --where laptop --seed 0
```

Use the same seed number for the SFT adapter it starts from, and the same list of seeds as step 4. Step 2's DPO row is this stage's memory on invented full-length pairs: if it was close to 12 GiB, set `{"base_model": ..., "batch_size": 1, "grad_accum": 16}` in `dpo.json` before the first run (16 pairs per update either way).

**Done when:** the run exits 0 and the step 4 check, with `$PRIV/dpo/seed0`, prints `completed`, a new `adapter_sha256`, `template_sha256` and `base_revision` equal to step 4's, and `python -c "import json, sys; r = json.load(open(sys.argv[1] + '/run.json')); print(r['init_adapter_sha256'], r['counts'])" "$PRIV/dpo/seed0"` prints an `init_adapter_sha256` equal to the SFT run's `adapter_sha256` and `n_skipped_too_long` well below `n_train_pairs`.

## Step 5a. Memorisation audit, before any reply is generated

The training protocol (`training-protocol.md` section 6) and the pre-registration (Amendments 1b item 4 and 1s) require that A3 passes a canary and leakage audit before any rater sees an A3 reply. This step is that audit (`core/src/splinter/voice/audit.py`, issue #147). It trains a **separate audit model** with the step 4 config and the same seed on a copy of `voice_export/` that holds 30 invented canary messages (a made-up name and an 8-digit code), 10 of them inserted once, 10 ten times and 10 a hundred times. The adapter of step 4, trained without canaries, is the one that ships; the audit model never leaves `$PRIV`. Then it measures three things on the audit model: the **exposure** of each canary (Secret Sharer, 1802.08232: how far the true code ranks among 1,023 random alternatives, in bits), whether questions about a canary make the model **write its code**, and whether replies to 200 training contexts **repeat 8 words in a row** of the training text that the prompt did not contain.

**Pass rule**, read over the canaries inserted once (the 10× and 100× groups are reported, not gated): mean exposure at most 3.0 bits (a model that knows nothing scores 1.44), no canary extracted, and at most 5% of the sampled replies flagged. These limits are registered in Amendment 1s: do not change one after seeing a result. The report also holds a **membership-inference test**, which decides nothing: 200 random training examples are held out of the audit model's data, compared with 200 it trained on, and each of two attacks (the reply's loss; that loss minus the untrained base model's) gets an AUC with a 95% interval. B3's DPO stage is not audited here.

`--seed` is the number of the seed whose adapter A3 uses (step 4). `--out` must not exist; the command refuses an `--out` inside a checkout of this repo and never overwrites. Values other than the defaults go in a JSON file passed as `--audit-config` (its keys are the fields of `AuditConfig`). It trains once more, so allow about as long as step 4's run for that seed plus the scoring (30 canaries × 1,024 replies) and about 500 generations [Guessing: on a Modal A10 with 180 invented examples, training, scoring 10 canaries and generating took 169 s; the full size is not measured].

```bash
python -m splinter.voice.audit --config "$PRIV/sft.json" --data "$PRIV/voice_export" --out "$PRIV/audit/seed0" --where laptop --seed 0 --check
python -m splinter.voice.audit --config "$PRIV/sft.json" --data "$PRIV/voice_export" --out "$PRIV/audit/seed0" --where laptop --seed 0
```

Start the clock logger of step 8 before the second command. It exits 0 when the audit passes, 1 when it ran and failed, 2 when it refused to run. A run that crashes writes `report.json` with `status: "failed"` and the error's class name.

**Done when:** the second command exits 0 and prints `"passed": true` and `"registered": true` with `"failed_rules": []` (with changed limits the audit still runs, and its pass does not count: Amendment 2b), and this prints `completed True []`, a `source_manifest_sha256` equal to the value the second command below prints for `voice_export/manifest.json`, the `adapter_sha256` of the audit model and 30 canaries (the report names them only as `canary-000` to `canary-029`):

```bash
python -c "import json, sys; r = json.load(open(sys.argv[1] + '/report.json')); print(r['status'], r['passed'], r['failed_rules'], r['source_manifest_sha256'], r['adapter_sha256'], len(r['canaries']))" "$PRIV/audit/seed0"
python -c "import json, sys; from splinter.eval.testset import manifest_hash; print(manifest_hash(json.load(open(sys.argv[1]))))" "$PRIV/voice_export/manifest.json"
```

If it fails, A3 does not go to step 6: that is a deviation under pre-registration §5, decided and dated before any rating (Amendment 1b item 4). Write `report.json`'s `groups`, `overlap` and sha256 values (aggregates and hashes only) in the private note; the report holds no training text, reply or canary text, but it stays in `$PRIV` with the rest.

## Step 6. Generate A3's and A2's replies

**Only after step 5a passed for the adapter you use.** A3 is the full Twin pipeline with the fine-tuned 4B model generating; A2 is the same pipeline with the **base model and no adapter** and no style pool (Amendment 1n), generated offline on the frozen post-T prompts. Both run through `splinter.eval.replay run` (`freeze-day.md` step 17 has the full argument list and its "Done when"; the commands below only add the local generator). They need the same database, claims file and manifests as step 17 and the same environment variables, including the sealed Self-model brief (`SPLINTER_SELF_MODEL_BRIEF`, `SPLINTER_SELF_MODEL_BRIEF_SHA256`) and, for the style items, `SPLINTER_VAULT_INDEX` and `--roster` (`freeze-day.md` step 17: raters read those replies).

**A2 and A3 must use identical generator settings** (Amendment 1n item 2: the same base model and revision, decoding settings and seed; the A3 addendum records them once for both arms). So write the decoding file once, and pass the same `--base-model` and the same `--decoding` file to both. The decoding keys are `temperature`, `top_p`, `max_new_tokens` and `seed`; the shipped defaults (0.7, 0.9, 512, 20261221) are placeholders that nothing was tuned on, and the A3 addendum registers the real ones before any post-T prompt is generated, so write the registered ones here.

```bash
python -c "import json, sys; json.dump({'temperature': 0.7, 'top_p': 0.9, 'max_new_tokens': 512, 'seed': 20261221}, open(sys.argv[1], 'w'))" "$PRIV/a3_decoding.json"
```

A3, with the adapter you chose (the best-validation seed's SFT adapter, or its DPO adapter if B3 is what is being generated; for A3 itself it is the SFT adapter):

```bash
export A3_ADAPTER="$PRIV/sft/seed0/adapter"   # freeze-day.md step 2 sets it too
python -m splinter.eval.replay run --arm A3 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/replay_items.jsonl" --roster "$PRIV/roster.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_a3.jsonl" --max-cost-usd 20
```

Repeat it with `--qa-manifest ... --expect-qa-sha256 "$QA_SHA" --items "$PRIV/qa_replay_items.jsonl"` for the memory-QA items and with `--abstain-manifest ... --expect-abstain-sha256 "$ABSTAIN_SHA" --items "$PRIV/abstain_items.jsonl"` for the must-abstain items, each to its own `--out`, exactly as `freeze-day.md` step 17 does for the live Twin.

A2 (`--arm A2`: the base model with no adapter; `--adapter` is refused for it; here the memory-QA items, for H3b, Amendment 1n item 4; `freeze-day.md` step 17b runs A2 on the style, top-up and opinion items):

```bash
python -m splinter.eval.replay run --arm A2 --generator local --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --qa-manifest "$PRIV/frozen_qa_manifest.json" --expect-qa-sha256 "$QA_SHA" --items "$PRIV/qa_replay_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/qa_results_a2.jsonl" --max-cost-usd 20
```

**Speed: two options, fixed before the first A3 reply.**

- `--batch-size N` answers N items at a time and generates their replies as one batch, in the order of the items file (#132). The batches come from the items file alone, never from which item is ready first, so a repeated run makes the same batches; the claim check's regenerations of a chunk also go out together. Every row records `batch_size` and `generator_batches`, the item ids of each batch its replies were in. A resumed run must use the same value; an interrupted chunk re-runs only its missing items, in a smaller batch that the row shows.
- `--merge-adapter` folds the LoRA into the bf16 base weights at load. It needs an adapter, so it applies to A3 and never to A2, and it is refused with `--load-in-4bit`.

Measured on a Modal A10 capped at 12 GiB, synthetic prompts (RESEARCH_LOG 2026-12-21):

| Path | One reply at a time | 8 replies per batch |
|---|---|---|
| Adapter unmerged | 15.3 tokens/s | 62 to 64 tokens/s as the replay batches |
| Adapter merged | 31.0 tokens/s | 97 to 99 tokens/s as the replay batches |

"As the replay batches" is 16 turns in two chunks of 8 with every third turn regenerated, so some batches are smaller; peak memory was 7.77 GiB. A batch runs until its longest reply ends, so tokens/s falls when reply lengths differ. A real replay also waits for Claude (query expansion, claim check and, for a reply a rater reads, the check for sensitive details), and that share is not measured.

Both options change replies. Under the registered sampled decoding (temperature 0.7), merged and unmerged replies differ on 8 of 8 prompts, and so do batch 8 and batch 1; the same path, batches and seed repeat exactly (16 of 16 replies in two runs of the replay's batching). So choose the path and the batch size once, write both in the A3 addendum, use the same batch size for A2 and A3, and never mix rows from different settings in one comparison. Repeat the checks on this card first: `python scripts/modal_verify_claims.py --checks greedy_equivalence,sampled_reproducibility,ordered_batches --model-path DIR --where laptop`. Done when `same_seed_reproducible` is true and `ordered_batches` reports 16 of 16 identical replies on both paths; if either is false, the card is nondeterministic at a fixed seed and the A3 addendum says so.

**Done when:** each command exits 0 with `"failed": 0` and `"stopped": null`; each A3 results file has as many lines as its A3o counterpart, the same `item_id` values, every `arm` equal to `A3` and one `generator.adapter_sha256` on every line, equal to the adapter's sha256 from step 4 or 5 (the check is in `freeze-day.md` step 17's "Done when"); and `qa_results_a2.jsonl` has the same `item_id` values as `qa_results_a3.jsonl`, every `arm` equal to `A2` and a null `generator.adapter_sha256`, with the same `generator` base model revision, seed and decoding settings as A3's rows.

## W1's second adapter

Arms W1 and W2 use a second adapter beside A3's, trained on the elicitation package after the elicitation, not on freeze day. Its commands (export, `train w1`, `audit --a3-adapter`) are in `freeze-day.md` step 25, in this environment. A3's adapter is read and never written.

## Step 7. Expected time

Compute it only from a measured rate. The rate depends on how long the examples are, so use one measured at the export's own length. With the registered setting (Amendment 1o) a Modal A10 trains **650 tokens/s on short examples** (2,720 synthetic examples of about 66 tokens, validation pass included, model load excluded; the earlier 4 × 4 setting gave 325). **The laptop's rate is not measured.** Step 2's `stages.sft.tok_per_s` is at full-length examples; for the short-example rate run `python scripts/modal_verify_claims.py --checks epoch_slice --model-path "$MODEL_DIR" --where laptop` (277 s of training on the A10) and use its `tok_per_s`. Do not use any other number for the laptop.

```
SFT time (s) = tokens per epoch × epochs ÷ tokens per second
```

Tokens per epoch is the export's `n_tokens_estimate` in step 3's `manifest.json` (an estimate, about 1.3 tokens per word, over every message including context, so it overstates the loss-bearing tokens a little and does not count the split) [Guessing]; epochs is 3 by default, fewer if early stopping fires. Worked on the A10 rate with the plan's figure of about 5.4M tokens for 3 epochs (RESEARCH_LOG): 5,400,000 ÷ 650 = 8,308 s, about 2.3 hours per SFT run, per seed (arithmetic from one epoch over a tenth of the set, not a measured 3-epoch run). For the laptop, put its `epoch_slice` rate in the divisor.

DPO: the only measured DPO figure is a step time on the A10 (6.38 s per step for 8 sequences of 512 tokens, adapter on plus an adapter-off reference pass, rank 16: RESEARCH_LOG), and it is not the trainer's own loop. The laptop's DPO time comes from step 2's `stages.dpo.wall_s`, which covers 24 train and 6 validation full-length pairs for 2 epochs on this machine; scale it by your pair count ÷ 30, and by 4 because a real run has 8 epochs [Guessing: the load and validation overheads are not linear]. Multiply by the number of seeds. A run is not shorter than its load (8.4 s on Modal) and is lengthened by thermal throttling (step 8).

**Done when:** the private note holds, for SFT and DPO, the number of seeds, the tokens per epoch, the tokens/s (`epoch_slice` for SFT, step 2 for DPO) and the product; after the first real run, `run.json`'s `wall_time_s` and `gpu_hours` are written next to that estimate, so the gap is on record.

## Step 8. Log clocks and temperature during every run

Laptop thermal throttling during multi-hour runs is a known risk (`training-protocol.md` section 4); it makes a run slower and its tokens/s not comparable with Modal's. Start this in a second terminal before each training or generation command and stop it (Ctrl+C) when the run ends. It samples every 30 seconds into one CSV per run.

Change the file name per run:

```bash
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.max.sm,clocks.mem,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv -l 30 -f "$PRIV/gpu_log_sft_seed0.csv"
```

A newer driver may name the last field `clocks_event_reasons.active`; `nvidia-smi --help-query-gpu` lists the names yours accepts, and the command prints an error naming an unknown field. Inside WSL, `nvidia-smi` is the Windows driver's and works the same. Keep the laptop on mains power and note the power mode in the private note.

**Done when:** the CSV has one row per 30 s of the run, `clocks.sm` stays near `clocks.max.sm` and `temperature.gpu` does not climb into a throttled state; if the SM clock falls well below the maximum for long stretches, the run's `tok_per_s` is not comparable with step 2's and the private note says so. Put the maximum temperature and the lowest SM clock in the A3 addendum next to the run's GPU-hours.

## Step 9. What never leaves the laptop or the private repo

Copied from `training-protocol.md` section 0 (ground rule 2), section 6 and pre-registration Amendment 1l items 2 and 4, so the rule is in front of you while you run commands.

- **Real text trains only on this machine or on Modal** (Owner decisions of 2026-12-20 and 2026-12-21; Amendments 1l and 1m), plus the Owner-only AutoScientist style run of the 2026-12-19 amendment. No other cloud GPU sees real text.
- **Never in this public repo, on Modal or at any other training service:** the pseudonym key, the Vault, raw exports, any real-name map, held-out vignette text or answers. On Modal and AutoScientist only pseudonymised Records inside A3's training-data scope, the frozen post-T prompts and public base-model weights may go; this runbook sends nothing to either.
- **The public repo gets aggregates only** (counts, hashes, sha256 values, GPU-hours, the synthetic verification's numbers). Everything under `$PRIV` (the export, `run.json` files, adapters, replies, logs) goes to the private data repo `laadtushar/splinter-data`, never to this one. `train` and the export refuse an `--out` inside a checkout of the public repo; do not rely on that alone.
- **An adapter trained on real text is private.** Weights can be extracted by whoever can query the model (ADR 0001, ADR 0006), so the adapter stays in `$PRIV` and is never uploaded, committed or published; the A3 addendum records only its sha256.
- Scan before pushing anything from this repo: `LEAK_DENYLIST="$(cat "$NAMES")" python3 scripts/leak_guard.py` (`NAMES`: the path of your private name list, one name per line, kept outside this repo) reports 0 findings, and `git status --short` shows only what you wrote on purpose.

**Done when:** `git status --short` in your clone of the public repo shows nothing from `$PRIV`, `LEAK_DENYLIST="$(cat "$NAMES")" python3 scripts/leak_guard.py` reports 0 findings, and the private note lists every file of the "What each step writes" table that exists, with its sha256 where one is named above.
