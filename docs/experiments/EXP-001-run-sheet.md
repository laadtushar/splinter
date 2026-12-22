# EXP-001 run sheet

Prepared 2026-12-22. **Nothing has been run.** The registration is [EXP-001-hinglish-register-retention.md](EXP-001-hinglish-register-retention.md) and is unchanged; where this sheet and it differ, it governs.

## Run it
1. Owner: create the Modal secret `huggingface` with `HF_TOKEN` of an account that accepted the Gemma licence (the weights are gated).
2. Owner: settle the open choices below, then copy the draft log entry A into `docs/RESEARCH_LOG.md`.
3. From the repo root:

```
pip install -e 'core[exp001]' modal
python scripts/modal_exp001.py --dry-run      # plan and estimate, no Modal, nothing spent
modal run scripts/modal_exp001.py             # runs what is missing, then prints the decision
```

On a local or Kaggle GPU: `python scripts/modal_exp001.py --local`. Cells and results go to `data/exp-001/run/`: `scores.jsonl` (per reply) and `decision.json`. `python -m splinter.eval.exp001 data/exp-001/run` redoes the analysis without a GPU.

## The registered protocol
| What | Registered text | How it is run |
|---|---|---|
| Arms | "Qwen3-4B-Base, Gemma 3 4B (base), each as-is and with a LoRA (r=16, alpha=32, 1 epoch, loss on completions only)." | `qwen3`, `gemma3`; conditions `asis`, `lora` |
| Data | "Split 800 train / 200 test by a seeded shuffle (seed 2026)" | `data/exp-001/`, refused unless the sha256 values match |
| Primary metric | "Code-Mixing Index (Das & Gambäck 2014) of each generated reply vs the reference reply; primary score = mean absolute CMI difference (lower is better)." | Equation 2 of the [paper](https://aclanthology.org/W14-5152.pdf): 100 × (1 − most frequent language / tagged words), 0 with no tagged word |
| Secondary | "share of replies whose Hindi-token share is below 10% when the reference's is above 30%" | reported per arm |
| Release gate | "outputs with and without adapter differ on ≥ 95% of test prompts at temperature 0, and vLLM output matches HF PEFT on ≥ 95%" | first half reported; **the vLLM half is not built**. Neither decides the base model |
| Tagger | "Token language tags come from a word-list tagger fixed in code before the run." | `splinter.eval.exp001` (its sha256 is written into `decision.json`) |
| Interval | "95% bootstrap CI (10,000 resamples) for each model's primary score and for the difference between models" | paired over the 200 prompts |
| Decision | "choose the model with the lower primary score if its CI on the difference excludes 0; otherwise choose the one with better serving support" | Qwen3-4B-Base on a tie (preregistration Amendment 1 item 4: "Qwen3-4B-Base on a tie") |
| Seeds | **silent** | see open choice 2 |

The metric counts words in the generated text, so tokenizers do not enter it. Only the 192-token cap is in tokens; replies cut at it are counted per arm.

## Silent or contradictory: proposed, open to the Owner
1. **Which condition decides**, as-is or LoRA. Silent. Proposed: LoRA, since A3 is the adapted model. The as-is verdict is printed beside it, for information.
2. **Seeds.** Silent. `training-protocol.md` §3 asks "≥5 seeds" for final SFT and DPO configs and "Three seeds is the floor". Proposed: 5 (seeds 0 to 4), the score per prompt averaged over seeds before the bootstrap.
3. **Arms.** `training-protocol.md`: "EXP-001 runs three arms: Qwen3-4B-Base, Qwen3.5-4B-Base and Gemma-4-E4B. Adding the two new arms is logged as a Deviation before the run." Two arms plus two new ones is four, not three, so it does not say whether Gemma 3 is dropped. No such Deviation is logged. The two added arms cannot load in the pinned library (below). Proposed: run the two registered arms; adding arms means a library upgrade, decided and logged first (draft B).
4. **Overlap rule.** `training-protocol.md` says Qwen3 is the default "if the CIs overlap"; the registration says the CI **on the difference** excludes 0. These are different tests. The registration's is used.
5. **More than two arms.** The rule is written for two. Proposed: an arm replaces Qwen3 only if its difference interval against Qwen3 lies wholly below 0; several such arms are settled by the lowest mean, then serving support.
6. **"Better serving support"** beyond Qwen3 first and the Qwen3.5 issues is not ranked. Proposed order: Qwen3, Gemma 3, Gemma 4, Qwen3.5.
7. **Tagger choices.** Hindi list hand-labelled from `train.jsonl` only; English is wordfreq 3.1.1's top 20,000; spellings both languages use (`to`, `the`, `me`, `is`, `main`, `so` and a few more) and the names in the data are untagged. It tags about 91% of reference words (measured on the references, 2026-12-22). Bootstrap seed 2026.
8. **Generation.** Silent except temperature 0 for the adapter check. Proposed: greedy, 4-bit NF4 base for both conditions, batches of 8, at most 192 new tokens, plain `User:` / `Assistant:` turns for every arm (no chat template). A3 itself generates in bf16 with sampling.
9. **Recipe beyond rank, alpha, epoch and loss.** Silent. `SftConfig`'s values: learning rate 2e-4, dropout 0.05, 16 examples per step, about 50 steps.
10. **Where.** `training-protocol.md` §4 names Kaggle's free tier for synthetic sweeps and Modal for the Owner's runs; this experiment on Modal is not named. The data is synthetic.

A weakness of the registered metric, left as it is: CMI is the same for all-Hindi and all-English text (both 0), and an empty reply scores 0. Read the English-drift rate and `replies_with_no_tagged_word` beside the decision.

## What synthetic text can show
It can show which base model, after the same small LoRA, mixes Hindi and English in proportions closer to these 200 invented replies. It cannot show which keeps the Owner's register: the text is generated by one vendor's model, is more uniform than chat (697 of 1,000 replies open with "Arre"; 99 prompts carry an `Incoming: … | Reply:` template), has no real spelling variation, threads or relationships, and says nothing about quality, facts or how a person would judge the reply.

## Candidate models (checked 2026-12-22)
Certain: read from the Hub API, `config.json` or the transformers wheels this day. Guessing: arithmetic only.

| Repository and revision | Licence | Parameters (safetensors) | Loads in transformers 4.57.6 | 12 GB card, 4-bit QLoRA |
|---|---|---|---|---|
| [`Qwen/Qwen3-4B-Base`](https://huggingface.co/Qwen/Qwen3-4B-Base) `906bfd4b4dc7f14ee4320094d8b41684abff8539` | Apache-2.0 (Certain) | 4,022,468,096 (Certain) | yes, `qwen3` (Certain) | yes: measured under a 12 GiB cap, RESEARCH_LOG 2026-12-21 (Certain) |
| [`google/gemma-3-4b-pt`](https://huggingface.co/google/gemma-3-4b-pt) `cc012e0a6d0787b4adcc0fa2c4da74402494554d` | Gemma terms, gated (Certain) | 4,300,079,472 with the vision tower (Certain) | yes, `gemma3` (Certain); 4-bit training of it has never run here | likely (Likely) |
| [`Qwen/Qwen3.5-4B-Base`](https://huggingface.co/Qwen/Qwen3.5-4B-Base) `1001bb4d826a52d1f399e183466143f4da7b741b` | Apache-2.0 (Certain) | 4,659,865,088 with vision (Certain) | **no**: no `qwen3_5` module; present from 5.2.0, absent in 5.1.0 (Certain) | likely (Guessing) |
| [`google/gemma-4-E4B`](https://huggingface.co/google/gemma-4-E4B) `11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd` | Apache-2.0 (Certain) | 7,996,156,490; the card says 4.5B effective, 8B with embeddings (Certain) | **no**: no `gemma4` module; present in 5.5.0, absent in 5.4.0 (Certain) | at risk: per-layer embeddings may stay 16-bit, about 7 GB (Guessing) |

Versions were checked against the [transformers releases on PyPI](https://pypi.org/project/transformers/#history). The pin in `core/pyproject.toml` is unchanged.

## Cost
Modal A10 with 4 cores and 32 GiB at USD 0.000398/s (GPU rate read on [modal.com/pricing](https://modal.com/pricing) 2026-12-22). Seconds per cell are **guesses** (700 as-is, 650 per LoRA seed); no container start beyond that and no image build is counted.

| Plan | Per arm | Total |
|---|---|---|
| Registered 2 arms, 1 seed (cheapest that satisfies the registration) | USD 0.54 | USD 1.08 |
| 2 arms, 3 seeds | USD 1.05 | USD 2.11 |
| 2 arms, 5 seeds (the command's default) | USD 1.57 | USD 3.15 |
| 4 arms, 3 / 5 seeds (needs the upgrade; above USD 5 at 5) | as above | about USD 4.2 / 6.3 |

About USD 6.5 of the month's USD 30 is used. The command refuses an estimate above `--max-usd` (5), stops before a cell that would pass it, and times a cell out at 2,400 s (ceiling USD 0.96 a cell, USD 11.47 if all 12 hit it).

## Draft log entries (not yet logged)
**A, before the run** — `## <date> — EXP-001: choices made before the run (Deviations; no model output seen)`
> The registered arms, data, metric, resamples and decision rule are unchanged. Fixed where the registration was silent: the LoRA condition decides; 5 seeds, averaged per prompt; greedy replies from the 4-bit base, at most 192 new tokens, plain-turn template; learning rate 2e-4, dropout 0.05, 16 examples per step; the tagger in `splinter.eval.exp001` (sha256 …); bootstrap seed 2026. The two arms `training-protocol.md` §2 adds (Qwen3.5-4B-Base, Gemma-4-E4B) are not run: neither loads in transformers 4.57.6. The vLLM half of the adapter check is not run.

**B, only if the Owner adds arms** — `## <date> — Deviation: EXP-001 gains Qwen3.5-4B-Base and Gemma-4-E4B`
> Added before any arm has produced output. transformers is raised from 4.57.6 to <version> for every arm, with peft, bitsandbytes and accelerate at <versions>; all four arms run on these. The registered rule is kept; an added arm replaces Qwen3-4B-Base only if its difference interval lies wholly below 0.

Draft B also needs: the two arms marked `pinned` and added to the image in `scripts/modal_exp001.py`, and a check that the trainer's measurements still hold on the new versions.
