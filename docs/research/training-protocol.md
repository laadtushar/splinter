# Training protocol: Voice model, ADR 0006 adapters and reranker

Checked 2026-12-18; Owner decisions of the same day applied (section "Decisions"). **[Certain]** read in a primary source this session; **[Likely]** supported by a source I did not read in full, or from memory of a paper; **[Guessing]** my estimate; **[U]** not verified. No Owner data was read or sent anywhere.

## Amendment 2026-12-19 (Owner decisions; A3 now depends on this protocol)

1. **A3's generator is the 4B model trained here.** The pre-registration (Amendment 1) redefines arm A3 as the full Twin pipeline with the EXP-001 winner (Qwen3-4B-Base on a tie) plus the SFT style LoRA generating, replacing Opus 5.5. Its rating items are generated offline on the Owner's laptop or on Modal (Amendment 1l) for the frozen post-T prompts. Every primary hypothesis therefore waits on EXP-001 and the final SFT run (Amendment 1b names A3 as "Twin" throughout; old: H1 only). If training slips, rating is delayed, never moved to another arm. The A3 adapter is the seed with the best pre-T validation score (section 3), recorded in the A3 addendum. **Data scope:** because Grantees rate this model's outputs, it trains only on Records every Grant may see (Vault excluded) and never on frozen test-set items (decision 6 below; ADR 0001, ADR 0006). **A3s is replaced by A3o** (Opus 5.5 generating, the live configuration), and **B3 (DPO/KTO) is a second stage on A3's SFT adapter**, so it shares A3's SFT run.
2. **AutoScientist may be used for training** (Owner, 2026-12-19). FR-5.3 still governs: Adaption may receive only the Owner's own pseudonymised outgoing text.
   - *Synthetic runs.* EXP-001 and the hyperparameter or recipe search may run on AutoScientist with synthetic chats, as an alternative to Kaggle or the laptop.
   - *Real text, Owner-only.* A secondary style SFT run may train there on Owner-only text. Pairs are built only from the Owner's own messages: earlier Owner message(s) in the same thread → the next Owner message, or a fixed neutral instruction → the Owner message. No Counterpart text, no Vault Records, no frozen test-set items or their exchange neighbours (`FrozenTestSet.exclude`). Data augmentation is 0 domain and 0 general rows, so no generated text enters the training set.
   - *The laptop run stays primary.* The laptop SFT, which can use Counterpart context, defines A3's LoRA. This is fixed now, before any training. The AutoScientist Owner-only run is an exploratory comparison and is not part of H1.
   - *DPO is not run there:* alignment runs need at least 12,000 preference pairs and we expect about 1,000.
   - *Reproducibility.* AutoScientist chooses the recipe automatically and scores by its own win rate; its docs say "Changing individual hyperparameters is not recommended." For every run commit to the private data repo (only aggregates and config go public): the exported config JSON, run id and model id, best iteration, and win rate. Score the downloaded adapter on **our frozen test set**, never on the win rate. The paper says plainly that the recipe search is a vendor black box.
   - *Cost.* No fixed per-run price is documented; pricing is in credits with a quote before launch. Get the quote and compare it with the project's $100 budget before any run.
   - *Facts [V by the coordinator, 2026-12-19; not re-read by me]:* Qwen/Qwen3-4B-Base supports sft and dpo, lora and full; Qwen3.5-4B, Qwen3.5-9B (LoRA) and Gemma 3 4B PT (SFT) are listed; minimum 1,000 effective rows for SFT and 12,000 preference pairs for alignment; the download is the best iteration's checkpoint (`adapter_model.safetensors`, `adapter_config.json`). Sources: https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/ , .../download-the-model/ , .../recommended-hyperparameters/ .
   - *Deviation.* This narrows ground rule 2 below (real text trains only on the laptop): Owner-only text may also train on AutoScientist. Logged as a Deviation, dated 2026-12-19, by the Owner.

## 0. Ground rules

1. **Adaption.** Adaption receives only what FR-5.3 of `voice/design.md` permits: the Owner's own pseudonymised outgoing text, never Counterparts' words, Vault content or the pseudonym key.
2. **Real text is trained on the Owner's own machine or on Modal (Owner, 2026-12-20; pre-registration Amendment 1l), plus the Owner-only AutoScientist style run (Amendment 2026-12-19, Deviation).** Modal receives only pseudonymised Records inside A3's training-data scope, W1's elicitation-package training examples (Amendment 1m, Owner, 2026-12-21) and the frozen post-T prompts; never the pseudonym key, the Vault, raw exports or a real-name map. No other cloud GPU is used for real text. Synthetic-data sweeps may run on Kaggle's free tier (section 4).

## 1. Base model for the Voice model

EXP-001 (pre-registered, not run) tests Qwen3-4B-Base and Gemma 3 4B. No source I found evaluates any current open model on Hinglish chat generation (`decisions-drift-language.md` records the same gap), so a card cannot pick the winner; EXP-001 must.

| Model | Licence | Evidence read | Notes |
|---|---|---|---|
| Qwen3-4B-Base / 8B-Base | Apache-2.0 [Likely: family licence; Hub tags empty] | [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) | Dense; listed by AutoScientist. |
| Qwen3.5-4B / 9B (+Base) | Apache-2.0 [Certain] | [card](https://huggingface.co/Qwen/Qwen3.5-9B): "Expanded support to 201 languages and dialects"; base card: control tokens "trained to allow efficient LoRA-style PEFT" ([Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base)) | Hybrid Gated-DeltaNet: LoRA serving bugs in `infra.md` §2. Language breadth is a claim, not a Hinglish result. |
| Gemma 4 E4B (+ 12B, 31B) | Apache-2.0 [Certain] | [card](https://huggingface.co/google/gemma-4-E4B): "pre-trained on 140+ languages"; 4.5B effective, 8B with embeddings | Licence is now Apache, unlike Gemma 3 (`license:gemma`, gated; [Certain] from Hub tags). |
| Gemma 3 4B PT | Gemma terms, gated [Certain] | [Hub](https://huggingface.co/google/gemma-3-4b-pt) | Keep as the pre-registered comparator only. |
| Sarvam-30B / 105B | Apache-2.0 [Certain] | [card](https://huggingface.co/sarvamai/sarvam-30b): "state-of-the-art performance across 22 Indian languages" for its size | MoE, 30B total (2.4B active): does not fit free GPUs for QLoRA [Guessing]. Stretch arm only. |
| Sarvam-1 (2B) | "Sarvam non-commercial license" [Certain] ([card](https://huggingface.co/sarvamai/sarvam-1)) | 10 Indic languages | Research only; blocks SaaS replication. |
| Krutrim-2 12B, Llama 3.1/4 | Krutrim Community Licence; Llama community licence, gated [Certain] ([Krutrim](https://huggingface.co/krutrim-ai-labs/Krutrim-2-instruct), [Llama](https://huggingface.co/meta-llama/Llama-3.1-8B)) | No Hinglish evidence read | Custom licences; Krutrim too big for free GPUs. |

`decisions-drift-language.md` cites Indi-RomCoM (arXiv:2606.30790): most open models answer in English rather than the code-mixed register, Indic-pretrained ones hold it. I did not re-read the paper [Likely].

**Adopted default (2026-12-18, the Owner did not object).** EXP-001 runs three arms: Qwen3-4B-Base, Qwen3.5-4B-Base and Gemma-4-E4B. Adding the two new arms is logged as a Deviation *before* the run. The registered decision rule is kept, and treat Qwen3-4B-Base as the default if the CIs overlap (dense architecture, mature LoRA and vLLM paths, Apache). A Sarvam-30B arm is out of reach on a 12 GB card (section 4). [Likely]

**Open model, not a hosted API.**
- OpenAI: "The self-serve fine-tuning API and the Fine-tuning tab in the dashboard shut down on December 15, 2026" ([deprecations](https://developers.openai.com/api/docs/deprecations)). [Certain] This is the deprecation risk that pinned weights avoid.
- Anthropic: a docs search for fine-tuning returned no such page ([docs](https://platform.claude.com/docs/en/models/overview)); I found no first-party fine-tuning API. [Likely]
- Vertex AI: Gemini SFT on seven models, preference tuning on only 2.5 Flash and 2.5 Flash-Lite; the page names no open models ([docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/tune-models)). [Certain] Weights are not ours.
- Fireworks: "Managed SFT and DPO no longer accept new jobs" ([docs](https://docs.fireworks.ai/fine-tuning/fine-tuning-models)). [Certain]
- Together: LoRA and DPO on Qwen3.5 4B/9B, Llama 3.1 8B ([models](https://docs.together.ai/docs/fine-tuning-models)). Not used: real text is never sent to a vendor.
- Adaption AutoScientist: see §4.

Open weights on the Owner's own GPU give pinned artefacts and per-Owner replication.

## 2. Method

**LoRA/QLoRA, not full fine-tuning.** Style from ~30k short messages is a small-data task.
- Thinking Machines: "for dataset sizes that are typical in post-training, LoRA has sufficient capacity to store the essential information", and "applying LoRA to all layers, in particular, the MLP" matters; "Optimal LR is 10 times higher for LoRA" ([LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)). [Certain]
- Biderman et al.: LoRA "substantially underperforms full finetuning" in code/maths at large data, but "better maintains the base model's performance on tasks outside the target domain" ([2405.09673](https://arxiv.org/abs/2405.09673)). [Certain] Less forgetting suits us.
- QLoRA: 4-bit NF4 base with LoRA, "preserving full 16-bit finetuning task performance" ([2305.14314](https://arxiv.org/abs/2305.14314)). [Certain] It lets a 4B-class model train on a 12 GB card (section 4).

**Sweep starting values** ([Likely]; QLoRA's 2e-4 and r=64 are from memory):
- SFT: rank 16 and 64, alpha = 2×rank (also AutoScientist's rule: `lora_alpha` "must be exactly one or two times `lora_r`", `lora_r` ≤ 64), all linear layers, dropout 0.05, LR 1e-4 to 4e-4, 2–3 epochs, cosine, loss on Owner turns only (as in `voice/design.md`). Avoid embeddings, `use_rslora` and GDN `in_proj_*` on Qwen3.5 (`infra.md`).
- DPO/KTO with LoRA: TRL says "keeping the learning rate between 5e-7 and 5e-6" for full fine-tuning, and "for the default setting of beta = 0.1, the learning rate should typically not exceed 1e-6" ([TRL KTO docs](https://github.com/huggingface/trl/blob/main/docs/source/kto_trainer.md)). [Certain] A LoRA run can go ~10× higher by the Thinking Machines ratio, so sweep 5e-6 to 5e-5 [Guessing], beta 0.05–0.2.

**Preference method.**
- **DPO** ([2305.18290](https://arxiv.org/abs/2305.18290)) for rewrite and pick pairs: the data is natively paired (rejected = the Twin's own reply). Run it on top of the SFT Voice adapter, with the reference as the same adapter frozen.
- **KTO** ([2402.01306](https://arxiv.org/abs/2402.01306)) for Grantee thumbs, which are unpaired: "it matches or exceeds the performance of preference-based methods at scales from 1B to 30B, despite only learning from a binary signal". [Certain] TRL weighting: "the ratio of (`desirable_weight` × number of positives) to (`undesirable_weight` × number of negatives) is in the range 1:1 to 4:3". [Certain] Thumbs will be mostly up, so with n+ = 900 and n− = 100, set `undesirable_weight` ≈ 9 (1:1) to 12 (4:3) at `desirable_weight` 1. Recompute per export.
- **ORPO** ([2403.07691](https://arxiv.org/abs/2403.07691)) and **SimPO** ([2405.14734](https://arxiv.org/abs/2405.14734)) are reference-free. I found no evidence they beat DPO at ~1k pairs: ablations only. [Guessing]
- TRL DPO can combine losses (`loss_type=["sigmoid", "bco_pair", "sft"]`) [Certain]; an SFT term guards against likelihood collapse on tiny data [Likely].
- Pre-register the null: no source shows weight-level preference training on one person beating persona prompt plus retrieval (ADR 0006), and Twin-2K found light fine-tuning worse (69.61% vs 71.72%). It ships only if it beats the other two adapters on the frozen post-T set.

**Keeping fact edits out** (ticket 43: fact fixes become Owner-correction Records, never training pairs).
1. The exporter takes rewrites whose `rewrite_tag` (the `feedback_event` column) is `style` or `judgement` only; an untagged rewrite is left out too, and a unit test fails on any `fact` row (S8, `splinter.feedback.export`).
2. A mixed edit is split by the Owner or dropped, never auto-split. A thumb on a reply whose claim check failed is excluded.
3. After training, run a weight-fact probe: 50 dated questions on Owner facts with retrieval off; a rise in answer rate over the untuned base means facts went into weights. [Guessing on threshold]

## 3. Rigour

- **Seeds.** ≥5 seeds (LoRA init, data order, dropout) for the final SFT and DPO configs. Report mean ± SD and a paired bootstrap (10,000 resamples) over test prompts, as EXP-001 does, on the same seeds for every arm. Three seeds is the floor. [Likely]
- **Search budget.** ≤12 configurations per method (e.g. rank {16, 64} × LR {1e-4, 2e-4, 4e-4} × epochs {2, 3}), fixed before training and equal for every baseline. Report all runs, via expected validation performance ([Dodge et al. 1909.03004](https://arxiv.org/abs/1909.03004): "test-set performance scores alone are insufficient"). [Certain]
- **Splits.** Train < validation window < T < test. Validation is the most recent 4–8 weeks before T. Early-stop on validation loss (patience 3) and also track the register metric, since loss can fall while CMI error rises. The post-T set stays frozen and is scored once per registered arm. [Likely]
- **Leakage audit** (script run before every training, output stored with the manifest):
  1. Exact: `content_hash` and normalised-text duplicates within train and between train and post-T. Drop from train, never from test.
  2. N-gram: MinHash on character 5-grams, Jaccard ≥ 0.5 flagged; report by message length, since short replies ("haan", "ok") collide by nature.
  3. Embedding: BGE-M3 (or ticket 36's model) cosine ≥ 0.9 between each test item and its nearest train item; report the distribution and re-score on the clean subset.
  4. Split by thread as well as time.
- **Forgetting and safety.** Score base vs tuned on a general set (e.g. MMLU subset, IFEval), Hindi/English fluency probes and a refusal/safety set (e.g. XSTest), same prompts and decoding. Gate: no drop beyond a registered margin. [Likely]
- **Responsible NLP checklist (ACL Rolling Review).** Training-relevant items: C1 "the number of parameters in the models used, the total computational budget (e.g., GPU hours), and computing infrastructure used"; C2 "hyperparameter search and best-found hyperparameter values", including "early stopping on validation data"; C3 descriptive statistics, "single run" vs "max across seeds"; C4 packages and versions ([ARR checklist](https://aclrollingreview.org/responsibleNLPresearch/)). [Certain] NeurIPS checklist not re-read.

## 4. Compute and cost

**Where.** Real-text training (SFT, DPO, KTO, the canary audit model) runs on the Owner's own machine (a 12 GB consumer laptop GPU of the NVIDIA Blackwell generation) or on Modal's cloud GPUs (Owner, 2026-12-20; pre-registration Amendment 1l, which fixes what may go there, retention and cost; Amendment 1m applies the same limits to W1's adapter). Each run records where it ran, the GPU type and the library versions. Synthetic-data sweeps (EXP-001 on synthetic text, search-space dry runs) may run on Kaggle's free tier, because no Owner data is involved.

**Compute note (Blackwell).** Blackwell needs CUDA 12.8 or newer and PyTorch 2.7 or newer. PyTorch 2.7's release post lists "support for the NVIDIA Blackwell GPU architecture and pre-built wheels for CUDA 12.8" and calls Blackwell support a prototype feature, shipping Triton 3.3 for it ([PyTorch 2.7 release](https://pytorch.org/blog/pytorch-2-7/)). [Certain] for that sentence. Later release notes say PyPI wheels moved to CUDA 13.0 and that CUDA 12.8 binaries stay on `download.pytorch.org` or were removed from the build matrix, depending on the version ([release notes](https://github.com/pytorch/pytorch/releases); the version of that page was not recorded) [Likely]: install a wheel built for CUDA 12.8 or newer, and record the exact wheel in the run JSON. The consumer-card compute capability (sm_120) and the minimum NVIDIA driver version are [U]: I did not read the NVIDIA release notes for them. A forum thread reports "sm_120" errors with a wrong wheel, so first run `torch.cuda.get_arch_list()` and a bf16 matmul ([thread](https://www.reddit.com/r/LocalLLaMA/comments/1law1go/rtx_5090_training_issues_pytorch_doesnt_support/), secondary source). bitsandbytes 4-bit, flash-attention and vLLM builds for this architecture are [U] and are part of the smoke run.

**12 GB VRAM feasibility (QLoRA, 4-bit NF4 base, LoRA on all linear layers).** No arm has been run on this card. Every verdict below is "to be measured in a smoke run" (one SFT step and one DPO step, peak memory from `torch.cuda.max_memory_allocated`, at the planned sequence length of about 512 tokens and batch 4 with gradient checkpointing [Guessing: planned settings]). The arithmetic is mine [Guessing]:

| Arm | Size | 4-bit weights (estimate) | Verdict |
|---|---|---|---|
| Qwen3-4B-Base | about 4B [Likely: card not re-read] | about 2.5–3 GB, embeddings kept in 16-bit | Likely fits with room for activations. To be measured in a smoke run |
| Qwen3.5-4B-Base | parameter count and any vision tower not read [U] | about 3–5 GB [Guessing] | Likely fits. To be measured in a smoke run; the hybrid Gated-DeltaNet layers' kernels and their memory on Blackwell are [U] |
| Gemma-4-E4B | **4.5B effective, 8B with embeddings** ([card](https://huggingface.co/google/gemma-4-E4B), Total Parameters row) [Certain]; the card also lists vision (~150M) and audio (~300M) encoders | about 2.5 GB for the 4.5B effective part, **plus about 3.5B of per-layer embedding parameters** (8B − 4.5B, derived [Likely]). Quantisation libraries normally quantise linear layers only, so those tables may stay in 16-bit, about 7 GB [Guessing] | **At risk: weights alone may reach about 9–10 GB, leaving little for activations.** To be measured in a smoke run; mitigations: keep the embedding tables on CPU, load text tower only, or drop the arm |

**DPO with the LoRA-disabled reference.** The reference model is the same weights with the adapter switched off, so there is no second copy of the base (TRL's behaviour when a PEFT model is passed without a separate reference [Likely: documentation read earlier, not re-read now]). The extra cost is a forward pass without gradients per step and a chosen-plus-rejected batch, so activations are about double those of SFT at the same batch size [Likely]. Where DPO starts from the SFT adapter, the reference is that adapter frozen (section 2), which needs the SFT adapter and a second trainable adapter in memory, or precomputed reference log-probabilities (`precompute_ref_log_probs` [U: option name not re-checked]). Each of the three arms is "to be measured in a smoke run" for DPO as well; Gemma-4-E4B carries the same flag.

**Workload.** 30k messages × ~60 tokens with template and one turn of context ≈ 1.8M tokens per epoch, ~5M for 3 epochs [Guessing]. **Measured 2026-12-21 on a Modal A10 (24 GB), synthetic data, `scripts/modal_smoke.py`:** QLoRA SFT on Qwen3-4B-Base at 512 tokens × batch 4 runs at 764 tokens/s (rank 16, peak 7.78 GB) and 732 tokens/s (rank 64, peak 8.89 GB); a DPO-shaped step at 4 pairs peaks at 12.0–13.1 GB; batched generation runs at 287 tokens/s (RESEARCH_LOG 2026-12-21) [Certain]. **Measured 2026-12-21 on a Modal A10 at the real message length (66 tokens per example, registered recipe, micro-batch 4):** 325 tokens/s and a 5.13 GiB peak on a tenth of the set; the full epoch did not finish in 5,400 s (RESEARCH_LOG 2026-12-21). One epoch of 1.8M tokens is therefore about 1.5 hours and a 3-epoch run about 4.6 A10-hours (arithmetic), not 2.0. A larger micro-batch at the same effective batch is untested. The 2.0 A10-hour figure below assumed 702 tokens/s and is superseded. At 764 tokens/s one 3-epoch SFT run would be **about 2.0 A10-hours** (old guess: 0.4–0.8 GPU-h at 2–4k tokens/s). **Measured 2026-12-21 with the real trainer (`scripts/modal_verify_voice.py`, A10 capped at 12 GiB to stand in for the laptop, synthetic examples up to 475 tokens):** SFT peaks at 8.86 GiB and runs at 702 tokens/s; generation peaks at 7.75 GiB and runs at 10.1 tokens/s one reply at a time, 14.5 with the adapter merged and 102.6 with the adapter merged and 8 replies per batch (RESEARCH_LOG 2026-12-21) [Certain]. DPO on pairs of up to 504 tokens peaks at 9.13 GiB allocated (10.01 GiB reserved). Greedy replies change when the adapter is merged (4 of 8 prompts differ) and, with the adapter unmerged, when replies are batched (3 of 8 differ); with the adapter merged, greedy batch 8 equals batch 1 on 8 of 8. Under the registered sampled decoding, merged and unmerged differ on 8 of 8, and so do batch 8 and batch 1, while the same path and seed repeat exactly: A3's path and batch size are fixed before its first reply and batches follow item order. 4-bit generation peaks at 3.73 GiB, runs at 8.4 tokens/s and gives different greedy replies from bf16 (0 of 8 equal) (RESEARCH_LOG 2026-12-21) [Certain on A10]. The laptop card is still unmeasured; `docs/runbooks/laptop-training.md` step 2 is the run that measures it (the same script, now with full-length DPO pairs). About 1k DPO pairs at ~300 tokens is ~0.3M tokens: **under 0.5 h**. Plan: 12 sweep runs + 5 SFT seeds + ablations + DPO sweeps and seeds + EXP-001. At the measured 325 tokens/s the A10 needs about 4.6 hours (about USD 6.6) per 3-epoch SFT run, so Modal's USD 30 monthly credit buys about 4 SFT runs and the plan's roughly 25 SFT runs would need over 100 A10-hours [Likely: arithmetic from the slice]; the laptop does the bulk, and its rate, unmeasured, decides whether the plan fits. On a 12 GB card, DPO runs at 2 pairs per step with gradient accumulation, or with precomputed reference log-probabilities [Likely]. Laptop thermal throttling during multi-hour runs is a known risk [Likely]: log clocks and temperature.

| Option | Used for | Price / limit (page read 2026-12-18) |
|---|---|---|
| Owner's laptop GPU (12 GB) | Real-text training and the canary audit | No rental cost; electricity only |
| Modal (Amendments 1l, 1m) | Real-text training, the canary audit and A3's offline generation, within the scope of Amendment 1l; W1's adapter and offline generation, within the scope of Amendment 1m | Free monthly credits of USD 30 only: estimate before each run, cheapest GPU that fits, one container, a timeout, workspace spend limit USD 0. Prices on Modal's pricing page, not read this session [U] |
| Kaggle free | Synthetic-data sweeps only | T4×2 / P100; "GPU quota: 30 hours remaining" in a [Kaggle thread](https://www.kaggle.com/discussions/product-feedback/760923) (weekly quota has varied 30–43 h, [dataset](https://www.kaggle.com/datasets/headsortails/kaggle-weekly-gpu-quotas)) [Likely]. Queue delays reported |
| Colab free | Backup for synthetic runs | "access to expensive resources like GPUs is heavily restricted", ≤12 h sessions ([FAQ](https://research.google.com/colaboratory/faq.html)) [Certain] |
| Adaption AutoScientist | Synthetic EXP-001 and recipe search; one secondary Owner-only style SFT (Amendment 2026-12-19); only what FR-5.3 permits | Public docs state no price ("training credits"). SFT minimum 1,000 rows; **alignment needs ≥12,000 preference pairs** ([supported models](https://docs.adaptionlabs.ai/autoscientist/supported-models/)) [Certain]; our ~1k DPO pairs are far below that floor. Lists `Qwen3-4B-Base`, `Qwen3.5-4B/9B`, `gemma-3-4b-pt` |

Other paid GPU clouds (RunPod, Lambda, Together's managed tuning) are not used. Modal sees the pseudonymised training text in plain form; the Owner accepted that on 2026-12-20. Expected cash cost: **$0** (Modal within its free credits), except any AutoScientist credits (quote first, against the $100 budget).

## 5. Logging and model card

Per run, in the model registry row (`voice.model`) and a run JSON:
- `config_hash` (sha256 of the canonical config incl. LoRA, optimiser, decoding), `data_manifest_hash` (the manifest of `records.export_training_set`: Record-id hash, Pseudonyms present, filter versions), `seed`, `git_sha` (and dirty flag), base model id **and revision sha**, library versions (torch, transformers, peft, trl, vllm), hardware and wall-clock GPU-h, train/val/test split hashes, leakage-audit output, early-stop step, metrics with CIs, adapter file sha256.

**Model card (Mitchell et al., [1810.03993](https://arxiv.org/abs/1810.03993): "documentation detailing their performance characteristics")** [Certain]. Fields: model details; intended use (Owner, or Grantees, style only) and out-of-scope (impersonating the Owner to third parties, factual claims); factors (relationship, era, channel, language mix); metrics (CMI error, English-drift, blind ratings) with CIs; evaluation data (frozen post-T, hash); training data (aggregates only); sliced quantitative analyses; ethical considerations (Counterpart data, consent scope, extraction risk); caveats (N=1, one language pair). The public repo carries the empty template and aggregates only.

## 6. Privacy

- **Memorisation.** Carlini et al.'s Secret Sharer introduces a testing methodology "for quantitatively assessing the risk that rare or unique training-data sequences are unintentionally memorized" ([1802.08232](https://arxiv.org/abs/1802.08232)). [Certain] Extraction from trained models by querying is shown in [2012.07805](https://arxiv.org/abs/2012.07805): "an adversary can perform a training data extraction attack to recover individual training examples by querying the language model." [Certain]
- **Canary protocol.** Train a separate audit model with 30 synthetic canary messages (random digit strings, invented names) inserted 1×, 10× and 100×; compute exposure (rank of the true canary among random alternatives). Report it; ship only a canary-free model with the same config. [Likely]
- **Membership inference.** Expect weak signals on large pre-training sets: MIAs "barely outperform random guessing for most settings" because of "a large dataset and few training iterations", and look strong only under distribution shift ([2402.07841](https://arxiv.org/abs/2402.07841)). [Certain] Ours is the opposite (small data, several epochs): run loss-threshold and reference-model MIAs with a **temporally matched** non-member set, else the test measures time shift. [Likely]
- **Per-Grant scope cannot hold in weights.** ADR 0001: "anything trained into weights can be extracted by whoever can query the model, so weights cannot honour per-Grant scope"; ADR 0006: "Weights cannot hide one Facet from a Grantee who lacks it." Consequences: (a) a Voice model serving Grantees trains only on Records every Grant may see (Grants cover everything but the Vault, ticket 39), so exclude Vault-tagged Records; (b) a model trained on anything narrower (Vault, withheld Facets, Counterpart text beyond consent) serves **the Owner only**; (c) consent withdrawal marks the model stale and triggers a retrain without that Pseudonym (`voice/design.md`).

## Recommended v1 training protocol

- [ ] Install a CUDA 12.8+ PyTorch 2.7+ build on the Owner's laptop; run the VRAM smoke run for all three arms (SFT and DPO step) and record peak memory; `scripts/modal_smoke.py` is the same measurement for the Qwen3-4B arm (A10 results: §4).
- [ ] Log a Deviation in EXP-001 adding Qwen3.5-4B-Base and Gemma-4-E4B *before* the run; run it on synthetic data (Kaggle free or the laptop); apply the registered rule. Drop Gemma-4-E4B if the smoke run does not fit.
- [ ] Freeze the post-T test set; build train / validation (4–8 weeks pre-T) / test by time and by thread.
- [ ] Run the leakage audit (content_hash, MinHash 5-gram, embedding cosine) and store its output.
- [ ] Mask entities; exclude Vault Records; loss on Owner turns only.
- [ ] Pre-register: arms, metrics, ≤12-config search budget, ≥5 seeds, forgetting/safety gates, the null (adapter ships only if it beats profile and reranker).
- [ ] QLoRA SFT (r 16/64, alpha 2r, all linear layers, LR sweep 1e-4–4e-4, 2–3 epochs); early stop on validation.
- [ ] Release gates: HF PEFT vs vLLM output-diff, adapter-effect check, forgetting and safety checks.
- [ ] DPO on style and judgement pairs; KTO on thumbs with weight ratio in 1:1–4:3; fact rows blocked by test; weight-fact probe.
- [ ] Reranker: small LoRA reward head or judge, scored by held-out pair accuracy with Wilson CI.
- [ ] Canary audit model plus MIA; ship the canary-free model. (Canary audit built 2026-12-21: `python -m splinter.voice.audit`, runbook step 5a; tested with fake models only, not run on a real model; its thresholds beyond "0 extracted canaries" need registration. The MIA is not built: it needs a temporally matched non-member set.)
- [ ] Log config hash, data manifest hash, seed, git sha, versions, GPU-h; fill the model card; fill ARR checklist C1–C4.

## Decisions (Owner, 2026-12-18)

1. **Adaption and real text, decided.** Adaption receives only what FR-5.3 of `voice/design.md` permits: the Owner's own pseudonymised outgoing text, never Counterparts' words, Vault content or the pseudonym key.
2. **Base model, adopted default.** EXP-001 with three arms (Qwen3-4B-Base, Qwen3.5-4B-Base, Gemma-4-E4B), logged as a Deviation before the run; Qwen3-4B-Base on a tie.
3. **Where real text is trained, decided.** Only on the Owner's own 12 GB Blackwell-generation laptop GPU; nothing goes to a cloud GPU. Kaggle free tier for synthetic sweeps only. **Changed 2026-12-20 (Owner):** Modal may also run real-text training and A3's generation, within pre-registration Amendment 1l (A3) and Amendment 1m (W1's adapter, 2026-12-21).
4. **Preference method, adopted default.** DPO for pairs, KTO for thumbs; ORPO and SimPO only as ablations.
5. **Seeds and search budget, adopted default.** 5 seeds and at most 12 search configurations per method, all reported.
6. **Who the weight-trained model serves, adopted default.** The Owner only until it wins (ADR 0006); the Grantee-serving model trains only on every-Grant-visible text. **2026-12-19:** A3's model is the Grantee-rated one, so it falls under the second clause (Amendment above).
7. **Canary audit, adopted default.** Run it and report it.
