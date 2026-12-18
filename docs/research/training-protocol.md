# Training protocol: Voice model, ADR 0006 adapters and reranker

Checked 2026-12-18. **[Certain]** read in a primary source this session; **[Likely]** supported by a source I did not read in full, or from memory of a paper; **[Guessing]** my estimate. No Owner data was read or sent anywhere.

## 0. Two things to settle first

1. **ADR 0003 and the Voice design disagree.** ADR 0003 says Adaption receives "only synthetic data" until a DPA and licence carve-out exist. `voice/design.md` and ticket 35 (FR-5.3) allow the Owner's own pseudonymised outgoing text on Adaption. Until the Owner reconciles them, this memo treats ADR 0003 as binding: **no real text goes to Adaption.** [Certain]
2. **Every GPU host sees plaintext training data.** ADR 0003 names only Adaption; the terms of Modal, RunPod, Kaggle and Colab are **not read** here. See DECISION 3.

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

**Recommendation.** Add Qwen3.5-4B-Base and Gemma-4-E4B to EXP-001 as a logged Deviation *before* the run, keep the registered decision rule, and treat Qwen3-4B-Base as the default if the CIs overlap (dense architecture, mature LoRA and vLLM paths, Apache). Add a Sarvam-30B arm only if the Owner has a larger GPU. [Likely]

**Open model, not a hosted API.**
- OpenAI: "The self-serve fine-tuning API and the Fine-tuning tab in the dashboard shut down on December 15, 2026" ([deprecations](https://developers.openai.com/api/docs/deprecations)). [Certain] This is the deprecation risk that pinned weights avoid.
- Anthropic: a docs search for fine-tuning returned no such page ([docs](https://platform.claude.com/docs/en/models/overview)); I found no first-party fine-tuning API. [Likely]
- Vertex AI: Gemini SFT on seven models, preference tuning on only 2.5 Flash and 2.5 Flash-Lite; the page names no open models ([docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/tune-models)). [Certain] Weights are not ours.
- Fireworks: "Managed SFT and DPO no longer accept new jobs" ([docs](https://docs.fireworks.ai/fine-tuning/fine-tuning-models)). [Certain]
- Together: LoRA and DPO on Qwen3.5 4B/9B, Llama 3.1 8B ([models](https://docs.together.ai/docs/fine-tuning-models)). Real data would go to a vendor whose terms are unread.
- Adaption AutoScientist: see §4.

Open weights on a rented or free GPU give pinned artefacts and per-Owner replication.

## 2. Method

**LoRA/QLoRA, not full fine-tuning.** Style from ~30k short messages is a small-data task.
- Thinking Machines: "for dataset sizes that are typical in post-training, LoRA has sufficient capacity to store the essential information", and "applying LoRA to all layers, in particular, the MLP" matters; "Optimal LR is 10 times higher for LoRA" ([LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)). [Certain]
- Biderman et al.: LoRA "substantially underperforms full finetuning" in code/maths at large data, but "better maintains the base model's performance on tasks outside the target domain" ([2405.09673](https://arxiv.org/abs/2405.09673)). [Certain] Less forgetting suits us.
- QLoRA: 4-bit NF4 base with LoRA, "preserving full 16-bit finetuning task performance" ([2305.14314](https://arxiv.org/abs/2305.14314)). [Certain] It lets a 4B–9B model train on a 16 GB card.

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
1. The exporter takes `edit_class ∈ {style, judgement}` only; a unit test fails on any `fact` row.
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

**Workload [Guessing].** 30k messages × ~60 tokens with template and one turn of context ≈ 1.8M tokens per epoch, ~5M for 3 epochs. QLoRA on a 4B model at roughly 2–4k tokens/s on an L4 or T4-class card gives **0.4–0.8 GPU-h per SFT run**; budget 1 h. About 1k DPO pairs at ~300 tokens is ~0.3M tokens: **under 0.5 h**. Plan: 12 sweep runs (≈6 h) + 5 SFT seeds (≈5 h) + ablations (≈6 h) + DPO sweeps and seeds (≈4 h) + EXP-001 (≈1 h) → **~25–35 GPU-h**. Measure the first run and replace these numbers.

| Option | Price / limit (page read 2026-12-18) | Fit |
|---|---|---|
| Kaggle free | T4×2 / P100; "GPU quota: 30 hours remaining" in a [Kaggle thread](https://www.kaggle.com/discussions/product-feedback/760923) (weekly quota has varied 30–43 h, [dataset](https://www.kaggle.com/datasets/headsortails/kaggle-weekly-gpu-quotas)) [Likely] | Whole sweep in 1–2 weeks. Queue delays reported. Data uploaded to Kaggle. |
| Colab free / Pro | Free: "access to expensive resources like GPUs is heavily restricted", ≤12 h sessions ([FAQ](https://research.google.com/colaboratory/faq.html)) [Certain]. Paid prices not retrievable (page empty) [unverified] | Backup; unreliable for seeds. |
| Modal | L4 $0.7416/h, A10 $0.99, L40S $1.99, A100-80 $2.69, H100 $4.29; Starter "$30 / month free credits" ([pricing](https://modal.com/pricing)) [Certain] | ~40 L4-h a month free; per-second billing; clean scripting for config hash and manifest. |
| RunPod | Secure Cloud: 4090 $0.89/h, L40S $1.09, A100-80 PCIe $2.09, H100 SXM $4.39 ([pricing](https://www.runpod.io/pricing)) [Certain] | Cheapest paid L40S. |
| Lambda | A10 $1.29, A100-40 $1.99, H100 PCIe $3.79, GH200 $2.59 ([pricing](https://lambda.com/pricing)) [Certain] | No free tier; dearer than Modal at the low end. |
| Together (managed) | $0.34 per 1M tokens SFT, $0.84 DPO, $4 minimum, 4B–9B ([pricing](https://www.together.ai/pricing)) [Certain] | ~$2 per SFT run; terms unread. |
| Adaption AutoScientist | Public docs state no price ("training credits"). SFT minimum 1,000 rows; **alignment needs ≥12,000 preference pairs** ([supported models](https://docs.adaptionlabs.ai/autoscientist/supported-models/)) [Certain] | Our ~1k DPO pairs are far below the floor and ADR 0003 bars real data. Synthetic SFT only (`Qwen3-4B-Base`, `Qwen3.5-4B/9B`, `gemma-3-4b-pt` are listed). |

**Recommendation (free first).** Develop and sweep on **synthetic data on Kaggle free**. Run **final real-data runs on Modal inside the $30/month credit** (≈40 L4-h), with an ephemeral volume deleted after each run, once DECISION 3 is settled. Expected cost: **$0 to ~$25**. Fallback if no third-party GPU may see real text: a local 12–16 GB GPU [Guessing].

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

- [ ] Reconcile ADR 0003 with FR-5.3; decide which GPU hosts may see real text (DECISIONs 1, 3).
- [ ] Log a Deviation in EXP-001 adding Qwen3.5-4B-Base and Gemma-4-E4B; run it on synthetic data on Kaggle free; apply the registered rule.
- [ ] Freeze the post-T test set; build train / validation (4–8 weeks pre-T) / test by time and by thread.
- [ ] Run the leakage audit (content_hash, MinHash 5-gram, embedding cosine) and store its output.
- [ ] Mask entities; exclude Vault Records; loss on Owner turns only.
- [ ] Pre-register: arms, metrics, ≤12-config search budget, ≥5 seeds, forgetting/safety gates, the null (adapter ships only if it beats profile and reranker).
- [ ] QLoRA SFT (r 16/64, alpha 2r, all linear layers, LR sweep 1e-4–4e-4, 2–3 epochs); early stop on validation.
- [ ] Release gates: HF PEFT vs vLLM output-diff, adapter-effect check, forgetting and safety checks.
- [ ] DPO on style and judgement pairs; KTO on thumbs with weight ratio in 1:1–4:3; fact rows blocked by test; weight-fact probe.
- [ ] Reranker: small LoRA reward head or judge, scored by held-out pair accuracy with Wilson CI.
- [ ] Canary audit model plus MIA; ship the canary-free model.
- [ ] Log config hash, data manifest hash, seed, git sha, versions, GPU-h; fill the model card; fill ARR checklist C1–C4.

## DECISION: the Owner's choices

1. **Adaption and real text.** *Recommend:* keep ADR 0003 (synthetic only) and amend `voice/design.md` FR-5.3 to match. *Alternative:* sign a DPA and carve-out first, then allow pseudonymised outgoing text; note the 12,000-pair floor still blocks DPO there.
2. **Base model.** *Recommend:* EXP-001 with three arms (Qwen3-4B-Base, Qwen3.5-4B-Base, Gemma-4-E4B), Qwen3-4B-Base on a tie. *Alternative:* keep the two registered arms and add nothing.
3. **Where real text is trained.** *Recommend:* Modal inside the $30 free credit after reading its data terms, sweeps on synthetic data on Kaggle. *Alternative:* local GPU only (slower, no third party).
4. **Preference method.** *Recommend:* DPO for pairs, KTO for thumbs, ORPO/SimPO as ablations. *Alternative:* skip weight-level training in v1 and ship only the profile and reranker adapters.
5. **Seeds and search budget.** *Recommend:* 5 seeds, ≤12 configs. *Alternative:* 3 seeds, ≤6 configs if compute is short, declared in the registration.
6. **Who the weight-trained model serves.** *Recommend:* Owner only until it beats the other adapters; the Grantee-serving model trains only on every-Grant-visible text. *Alternative:* no Grantee-serving fine-tune at all.
7. **Canary audit.** *Recommend:* run it and report it. *Alternative:* skip and state the extraction risk as unmeasured in the paper.
