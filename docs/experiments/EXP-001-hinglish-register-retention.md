# EXP-001: Hinglish register retention by base model

Status: **pre-registered 2026-12-05**, not run. Registered before any output was seen; changes after this date are listed under Deviations.

## Question
Which candidate base model keeps romanised Hinglish register when continuing a casual chat, before and after a small style LoRA? (FR-5.5; SYNTHESIS "Open technical risks".)

## Data
- Training and test: Adaption dataset `splinter-synthetic-hinglish-chat-v1` (id `015f1983-5bb7-429c-ba7f-17ea597d6bc8`), 1,000 invented prompt/reply rows, fictional people only. **Synthetic: no Owner or Counterpart data** (ADR 0003).
- Split 800 train / 200 test by a seeded shuffle (seed 2026); the test file's SHA-256 is recorded here before any model sees it.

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
None yet.
