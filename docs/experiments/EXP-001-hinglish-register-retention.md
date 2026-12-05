# EXP-001: Hinglish register retention by base model

Status: **pre-registered 2026-12-05**, not run. Registered before any output was seen; changes after this date are listed under Deviations.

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
