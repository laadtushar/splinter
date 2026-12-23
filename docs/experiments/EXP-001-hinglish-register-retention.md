# EXP-001: Hinglish register retention by base model

Status: **pre-registered 2026-12-05, partly run 2026-12-22.** Qwen3 and Qwen3.5 have run, Gemma 4 is excluded, Gemma 3 waits for access; no score is read before that ([run sheet](EXP-001-run-sheet.md)). Registered before any output was seen; changes after this date are listed under Deviations.

## Question
Which candidate base model keeps romanised Hinglish register when continuing a casual chat, before and after a small style LoRA? (FR-5.5; SYNTHESIS "Open technical risks".)

## Data
- Training and test: Adaption dataset `splinter-synthetic-hinglish-chat-v1` (id `015f1983-5bb7-429c-ba7f-17ea597d6bc8`), 1,000 invented prompt/reply rows, fictional people only. **Synthetic: no Owner or Counterpart data** (ADR 0003).
- Split 800 train / 200 test by a seeded shuffle (seed 2026); the test file's SHA-256 is recorded here before any model sees it.
- **Split done 2026-12-05** with `scripts/exp001_split.py` (rows put in SHA-256 order, then shuffled), before any model saw the data:
  - download (Adaption JSONL, 1,000 rows): `a0ff4701ee9ac98129218e428ee4f910dec4fdf51c6e31edccdcf1eb2571af99`
  - `data/exp-001/train.jsonl` (800): `2518b71416816980f1df2267efa68191351044c59b23ba150f21915480385a64`
  - `data/exp-001/test.jsonl` (200): `49fce0ea31cdcfa0328bf9a2abc673c3f71bc728cc8057af13a681afed5e66a5`
  - The same hashes come out when the download's rows are reversed; no prompt is in both files.

## Candidates
Qwen3-4B-Base, Gemma 3 4B (base), each as-is and with a LoRA (r=16, alpha=32, 1 epoch, loss on completions only).

## Metrics (primary first)
1. **Code-Mixing Index** (Das & Gambäck 2014) of each generated reply vs the reference reply; primary score = mean absolute CMI difference (lower is better).
2. **English-drift rate**: share of replies whose Hindi-token share is below 10% when the reference's is above 30%.
3. **Adapter effect check** (release gate, FR-5.4): outputs with and without adapter differ on ≥ 95% of test prompts at temperature 0, and vLLM output matches HF PEFT on ≥ 95%.

Token language tags come from a word-list tagger fixed in code before the run.

## Analysis
Paired comparison across the 200 test prompts; 95% bootstrap CI (10,000 resamples) for each model's primary score and for the difference between models. The decision rule: choose the model with the lower primary score if its CI on the difference excludes 0; otherwise choose the one with better serving support (vLLM LoRA works without the known Qwen3.5 issues).

## Limits
Synthetic Hinglish may be cleaner than real chat. A second run on the Owner's own messages, on our own GPU, follows once Privacy has processed them; that run gets its own registration.

## Deviations
None to the protocol. Data notes recorded at the split (2026-12-05), before any model output:
- Adaption returned the pairs in `enhanced_prompt` / `enhanced_completion`; every other text column was empty. No duplicate prompts.
- The data is more uniform than real chat: 697 of 1,000 replies open with "Arre", and 99 prompts embed an `Incoming: … | Reply:` template (82 train, 17 test). Kept as generated, because dropping rows now would be a choice made after seeing the data. This strengthens the Limit below.
- One reply contains Devanagari. A rough Hindi-word share (a quick word list, not the run's tagger) has median 0.35; no reply is below 10%. [Likely]

### 2026-12-22, before any model output (laadtushar/splinter#174)
1. **Arms.** Added `Qwen/Qwen3.5-4B-Base` and `google/gemma-4-E4B` to the two registered arms: four in all. This follows the default in `docs/research/training-protocol.md` (adopted 2026-12-18), which named three and did not say that Gemma 3 is dropped.
2. **Versions.** All four arms run on one set that loads all four: transformers 5.18.0, peft 0.22.0, bitsandbytes 0.51.0, accelerate 1.16.0, torch 2.7.1. `google/gemma-3-4b-pt` is gated and there is no token, so it runs later on the same set; no mirror is used.
3. **Exclusion rule.** An arm is left out only if it does not train within a 12 GiB cap at the registered recipe (the protocol's "Drop Gemma-4-E4B if the smoke run does not fit", applied to every arm): a CUDA out-of-memory error while loading or training, in the smoke run or a cell. No decision is made until every planned arm is complete or excluded this way, and none if Qwen3 is excluded.
4. **Where the registration is silent.** The LoRA condition decides; five seeds (0 to 4) averaged per prompt before the bootstrap; the as-is result is reported.
5. **More than two arms.** An arm replaces Qwen3-4B-Base only if its paired difference interval lies wholly below 0; several such arms: the lowest mean. The 95% level is not corrected for three comparisons, as registered.
6. **How it is run.** 16-bit embedding tables; LoRA on the language model's attention and MLP projections (on Qwen3.5 not on the linear-attention `in_proj_*`/`out_proj`); greedy replies from the 4-bit base in batches of 8. The rest is in [EXP-001-run-sheet.md](EXP-001-run-sheet.md).
