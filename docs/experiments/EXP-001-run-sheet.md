# EXP-001 run sheet

Prepared 2026-12-22. **Status, 2026-12-22:** steps 1 to 5 are done for Qwen3 and Qwen3.5 (about 500 s and USD 0.20 per LoRA cell); Gemma 4 ran out of memory in the smoke run and is excluded; Gemma 3 (steps 6 to 9) waits for access to the gated weights. No score has been computed and there is no decision. The cost and time columns are the guesses made before the run. The registration is [EXP-001-hinglish-register-retention.md](EXP-001-hinglish-register-retention.md); its Deviations section holds what was decided before the run, and where this sheet differs from that file, the file governs.

## Run it
From the repo root. Each `modal run --detach` command starts a function on Modal and returns. The first one also builds the image, which can take more than 90 s: if the shell cuts it, start it again (built layers are kept) or run it under `nohup`. Run one command's work to the end before starting the next.

| # | Command | USD (guess unless said) | Time (guess) |
|---|---|---|---|
| 0 | `pip install -e 'core[exp001]' modal` | 0 | 1 min |
| 1 | `modal run --detach scripts/modal_exp001.py::fetch` | under 0.05 (CPU) | 5 to 15 min |
| 2 | `modal run --detach scripts/modal_exp001.py::smoke` | about 0.40; at most 1.07 (timeouts) | 15 to 20 min |
| 3 | `modal volume get --force splinter-exp001 smoke data/exp-001/` | 0 | seconds |
| 4 | `modal run --detach scripts/modal_exp001.py::run --max-usd 9` | about 7.40 for 18 cells | about 5 h |
| 5 | `modal volume get --force splinter-exp001 run data/exp-001/` | 0 | seconds |

Then gemma3, when there is a token (Modal secret `huggingface` with `HF_TOKEN` of an account that accepted the Gemma licence; no mirror):

| # | Command | USD | Time |
|---|---|---|---|
| 6 | `EXP001_GEMMA3=1 modal run --detach scripts/modal_exp001.py::fetch --arms gemma3` | under 0.05 | 5 min |
| 7 | `modal run --detach scripts/modal_exp001.py::smoke --arms gemma3` | about 0.12; at most 0.36 | 5 min |
| 8 | `modal run --detach scripts/modal_exp001.py::run --arms gemma3 --max-usd 3` | about 1.70 | 1.2 h |
| 9 | `modal volume get --force splinter-exp001 run data/exp-001/` then `python -m splinter.eval.exp001 data/exp-001/run` | 0 | 1 min |

Progress: `modal volume ls splinter-exp001 run`, and `modal app logs <app id printed by modal run>`.

**Read the smoke files before step 4.** Each arm should show `does_not_fit: false`, `loss_is_finite`, `adapter_changes_logits` and `reloaded_weights_equal`. `bos_first` should be true for the Gemmas and false for the Qwens. `cell_seconds_estimate` replaces the guess below, and `run` uses it. `batch_equals_single` is information only: 4-bit arithmetic moves greedy replies with the batch (the project measured 3 of 8 on Qwen3, RESEARCH_LOG 2026-12-21).

`run` starts only arms with a passing smoke file, one cell at a time, and writes each cell to the volume; starting it again does only what is missing. `--max-usd` limits one invocation, counted from wall time: it stops before a cell that would pass it. If Modal preempts and restarts the CPU driver, that count restarts. A cell times out at 2,400 s (USD 0.96). A cell that fails skips the rest of its arm. The decision is refused until every planned arm is complete or excluded.

## The protocol as run
| What | Registered text | How it is run |
|---|---|---|
| Arms | "Qwen3-4B-Base, Gemma 3 4B (base), each as-is and with a LoRA (r=16, alpha=32, 1 epoch, loss on completions only)." | `qwen3`, `gemma3`, plus `qwen35` and `gemma4` (Deviation 2026-12-22); conditions `asis`, `lora` |
| Data | "Split 800 train / 200 test by a seeded shuffle (seed 2026)" | `data/exp-001/`, refused unless the sha256 values match |
| Primary metric | "Code-Mixing Index (Das & Gambäck 2014) of each generated reply vs the reference reply; primary score = mean absolute CMI difference (lower is better)." | Equation 2 of the [paper](https://aclanthology.org/W14-5152.pdf): 100 × (1 − most frequent language / tagged words), 0 with no tagged word |
| Secondary | "share of replies whose Hindi-token share is below 10% when the reference's is above 30%" | reported per arm |
| Release gate | "outputs with and without adapter differ on ≥ 95% of test prompts at temperature 0, and vLLM output matches HF PEFT on ≥ 95%" | first half reported; **the vLLM half is not built**. Neither decides the base model |
| Tagger | "Token language tags come from a word-list tagger fixed in code before the run." | `splinter.eval.exp001` (its sha256 is written into `decision.json`) |
| Interval | "95% bootstrap CI (10,000 resamples) for each model's primary score and for the difference between models" | paired over the 200 prompts |
| Decision | "choose the model with the lower primary score if its CI on the difference excludes 0; otherwise choose the one with better serving support" | Qwen3-4B-Base on a tie (preregistration Amendment 1 item 4: "Qwen3-4B-Base on a tie") |
| Seeds | silent | 0 to 4, the score per prompt averaged over seeds before the bootstrap |
| Which condition decides | silent | LoRA; the as-is verdict is printed beside it |
| More than two arms | written for two | an arm replaces Qwen3 only if its paired difference interval lies wholly below 0; several such arms: the lowest mean. The 95% level is **not corrected for three comparisons**, as registered |
| Exclusion | none | only "does not train within a 12 GiB cap at the registered recipe" |

The metric counts words in the generated text, so tokenizers do not enter it. Only the 192-token cap is in tokens; replies cut at it, and empty replies, are counted per arm.

## Choices where the registration is silent
- **Tagger.** Hindi list hand-labelled from `train.jsonl` only; English is wordfreq 3.1.1's top 20,000; spellings both languages use (`to`, `the`, `me`, `is`, `main`, `so` and a few more) and the names in the data are untagged. It tags about 91% of reference words (measured on the references, 2026-12-22). Bootstrap seed 2026.
- **Generation.** Greedy, 4-bit NF4 base for both conditions, batches of 8, at most 192 new tokens, plain `User:` / `Assistant:` turns (no chat template). Every arm's reply ends at its tokenizer's end token or at a new turn line. A3 itself generates in bf16 with sampling.
- **Recipe.** `SftConfig`'s values: learning rate 2e-4, dropout 0.05, 16 examples per step, about 50 steps.
- **Where.** `training-protocol.md` §4 names Kaggle for synthetic sweeps; this runs on Modal. The data is synthetic.

A weakness of the registered metric, left as it is: CMI is the same for all-Hindi and all-English text (both 0), and an empty reply scores 0. Read the English-drift rate and `replies_with_no_tagged_word` beside the decision.

## What synthetic text can show
It can show which base model, after the same small LoRA, mixes Hindi and English in proportions closer to these 200 invented replies. It cannot show which keeps the Owner's register: the text is generated by one vendor's model, is more uniform than chat (697 of 1,000 replies open with "Arre"; 99 prompts carry an `Incoming: … | Reply:` template), has no real spelling variation, threads or relationships, and says nothing about quality, facts or how a person would judge the reply.

## The arms (checked 2026-12-22: Hub API, `config.json`, transformers wheels)

| Arm | Repository and revision | Licence | Loaded as |
|---|---|---|---|
| `qwen3` | [`Qwen/Qwen3-4B-Base`](https://huggingface.co/Qwen/Qwen3-4B-Base) `906bfd4b4dc7f14ee4320094d8b41684abff8539` | Apache-2.0 | `Qwen3ForCausalLM` |
| `qwen35` | [`Qwen/Qwen3.5-4B-Base`](https://huggingface.co/Qwen/Qwen3.5-4B-Base) `1001bb4d826a52d1f399e183466143f4da7b741b` | Apache-2.0 | `Qwen3_5ForCausalLM` (text only) |
| `gemma4` | [`google/gemma-4-E4B`](https://huggingface.co/google/gemma-4-E4B) `11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd` | Apache-2.0 | `Gemma4ForConditionalGeneration` (towers idle) |
| `gemma3` | [`google/gemma-3-4b-pt`](https://huggingface.co/google/gemma-3-4b-pt) `cc012e0a6d0787b4adcc0fa2c4da74402494554d` | Gemma terms, gated | `Gemma3ForConditionalGeneration` (tower idle) |

One library set for every arm: torch 2.7.1 (cu128), transformers 5.18.0, peft 0.22.0, bitsandbytes 0.51.0, accelerate 1.16.0, tokenizers 0.23.3, huggingface_hub 2.8.0, safetensors 0.8.0 ([PyPI](https://pypi.org/project/transformers/5.18.0/)). The pin in `core/pyproject.toml` is unchanged. The analysis refuses cells run on different versions.

- The text-only classes of Gemma 3 and Gemma 4 load these checkpoints with random weights, so the multimodal classes are used; the runner also refuses a load with missing weights.
- LoRA goes on the language model's `q, k, v, o, gate, up, down` projections. Qwen3.5's linear-attention layers (three of every four) have none of the first four, so they get an adapter on the MLP only ([infra.md](../research/infra.md) §2).
- The embedding tables stay in 16-bit. PEFT's helper, which the project trainer uses, widens them to 32-bit; Gemma 4's per-layer tables would then pass 12 GiB alone.
- Gemma 4 may still not fit [Guessing]: about 6.5 GiB of embedding tables, and the trainer's loss holds logits for 262,144 tokens.
- Qwen3.5 runs transformers' PyTorch implementation of its recurrence (the faster kernel packages are not installed), so its cells may be slow [Guessing].

## Cost
Modal A10 with 4 cores and 32 GiB at USD 0.000398/s (GPU rate read on [modal.com/pricing](https://modal.com/pricing) 2026-12-22). Guessed seconds per cell: `qwen3` and `gemma3` 700, `gemma4` 1,000, `qwen35` 1,400. That is USD 1.67, 2.39 and 3.34 per arm of 6 cells. About USD 6.5 of the month's USD 30 is used; steps 1 to 8 add about 9.7.
