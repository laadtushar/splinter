# Prior art: digital-twin LLM of one person, served under scoped grants

Sources were read through Lacuna (summaries/full text) or Firecrawl on 2026-12-05. Items marked **[unverified]** are cited from memory and were not re-read in this session.

## 1. Fine-tuning vs retrieval/prompting to imitate one individual

- **Twin-2K-500** (Toubia et al. 2025, arXiv 2505.17479): 2,058 US adults, 500+ items over 4 waves, plus a 2-week retest. A text persona prompt on GPT-4.1-mini predicts 88 held-out behavioural items at **71.7%**. The human test-retest ceiling is **81.7%**, so the twin reaches 87.7% of it. SFT on 500 personas was *worse* (69.6%), and a compressed trait summary was worse again (68.0%). Twins come out "too rational" and skew liberal and pro-institution.
- **Jev Digital Twin** (arXiv 2612.03130, Dec 2026): one shared LoRA on a 4B model, conditioned on a profile plus 20 past choices, with no per-person training. It reaches **92%** of human retest agreement against 85% for GPT-4.1, and its population calibration error is 1.2 pp against 9.5 pp. A prompted GPT-4.1 twin did *not* beat a baseline that ignores the person.
- **StyleTunedLM** (arXiv 2409.04574): a per-author LoRA on Llama-2-7B with named entities masked from the loss, then merged with an instruction LoRA. An authorship classifier identified **87.9%** of its outputs against ~69% for few-shot prompting, and MMLU was unchanged. 1k–50k tokens of text was enough.
- **Personality Latents** (arXiv 2610.36805): a per-person soft-prefix vector learned from the person's own posts and fed to a frozen LLM. MBTI AUC **0.782**, ahead of PPlug and in-context baselines. It transfers across model families (AUC 0.592).
- **TRACE** (arXiv 2611.19155): continual email-reply prediction that keeps a per-relationship (dyadic) style for each contact. Style MSE **0.043** against 0.051 for plain RAG and 0.096 for the base LLM on 8 Enron users. A single global profile update leaks one relationship's register into the others.
- **Character-LLM** (Shao et al., EMNLP 2023, doi 10.18653/v1/2023.emnlp-main.814): "experience upload" fine-tuning of LLaMA-7B on reconstructed scenes for each historical figure. It beat prompted Alpaca and Vicuna on judge-rated interviews. **[unverified: exact scores]**
- **MemoryBank** (Zhong et al. 2023, arXiv 2305.10250): long-term memory with forgetting-curve updates for companion bots. **PersonaChat** (Zhang et al. 2018, arXiv 1801.07243): a 5-sentence persona as conditioning. **[unverified: both from memory]**

Implication for our design: start with retrieval plus a structured persona and per-relationship style state. Treat fine-tuning as an optional *style* layer (LoRA with entities masked), not the store of facts. Naive SFT for behaviour has measured worse than prompting.

## 2. Predicting an individual's decisions

- Park et al. 2024 (already known): interview-based agents reach 0.85 normalised GSS accuracy.
- Twin-2K-500 and Jev (above) set the evaluation pattern: score held-out items **normalised by the person's own retest agreement**, and compare against an "ignore the person" baseline and a shuffled-history control. Jev loses half of its gain when another person's history is substituted.
- **BehaviorChain** (ACL Findings 2025, openreview vRGTG8h2lC): 1,001 personas and 15,846 behaviours. GPT-4o picks the right next behaviour 4-way at **0.559**, and its cumulative chain score is below 0.20. Errors compound over a chain (the "snowball" effect).

Implication for our design: measure decision fidelity on held-out choices against a retest ceiling and two controls (population prior, shuffled persona). Expect ~70–90% of ceiling at best, and none of it on long chains of actions taken on the person's behalf.

## 3. "Does it sound or act like X?" evaluation

- **ECHO** (arXiv 2404.13957): the person's acquaintances try to pick the real answer out of a pair. Custom GPTs with knowledge files fooled them **48.3%** of the time (50% means indistinguishable). LLM judges preferred AI text and rated it more human than the real person's answers.
- **Impersonating individual authors** (arXiv 2611.05771): in a LUAR authorship-embedding test on Amazon reviews, prompted frontier models mostly failed (Claude Opus 2.5% under the same-author threshold). Gemini's 32.5% came from verbatim copying (>700 exact sentence matches). Each model leaves its own stylistic fingerprint.
- **LLM as personalized judge** (EMNLP Findings 2024, doi 10.18653/v1/2024.findings-emnlp.592): judges agree with the target person ~70% of the time and near chance on subjective tasks. Keeping only high-certainty judgments raises this to **79.2%**, ahead of human crowd proxies at 71.4%.

Acquaintance-judged tests of one person's imitation are now a small literature: ITT (arXiv 2603.01289), IMPersona (2504.04332), PTT-Lab (2612.06886), ECHO (above) and the Personal Imitation Game (2611.24888) [V, 2026-12-19; protocols compared in `preregistration-draft.md` §2]. Using the format is not novel; the registered analysis is.

Implication for our design: use three metrics. (a) A blinded pairwise test with people who know the person. (b) An authorship-verification embedding distance, checked for copied text. (c) An LLM judge used only with certainty filtering and calibrated against (a).

## 4. Memorisation and extraction risk from fine-tuning on private data

- Carlini et al. 2021 (arXiv 2012.07805) extracted verbatim training sequences, PII included, from GPT-2. Carlini et al. 2022 (arXiv 2202.07646) found memorisation grows log-linearly with model size, duplication and prompt length. Nasr et al. 2023 (arXiv 2311.17035) extracted training data from production ChatGPT at scale. **[unverified: these three not re-read here]**
- **LoRA lowers but does not remove the risk.** arXiv 2506.20856 measured plagiarism-style leakage near **0%** for LoRA against **>50%** paraphrase leakage for full fine-tuning at 20x duplication (GPT-2). **LoRA-Leak** (arXiv 2507.18302) uses the public base model as a reference for membership inference and reaches **AUC 0.775** (Llama-2, MedQA), rising with epochs. DP worked but slowed training up to 31x, and dropout 0.95 was the practical mitigation.
- **Input-only PII** (arXiv 2601.17480): PII that appears only in training *inputs* still gets memorised. How often it appears predicts memorisation poorly (R²=0.237). The best mitigations (DPO with PII as the rejected answer, unlearning) cut direct extraction by only ~**40%**. DP-FT gave >60% reduction but was unstable.
- DP fine-tuning at ε≈3–8 can keep utility close to non-private (Li et al. 2021, arXiv 2110.05679; Yu et al. 2021, arXiv 2110.06500). **[unverified]**

Implication for our design: assume anything in fine-tuning data can be extracted by anyone who can query the model, and weights cannot carry per-grant permissions. Fine-tune only on the owner-approved "public persona" tier, after PII scrubbing and dedup, with few epochs. Private facts go in access-controlled retrieval, never in weights.

## 5. Prompt injection and exfiltration under scoped retrieval

- **"Spill the Beans"** (ICLR 2025, openreview Y4aWwRh25b): prompt-injected extraction reproduces retrieved context near-verbatim (ROUGE-L **99.15**, Qwen-72B). It leaked datastores from **25/25** production GPTs and recovered 41% of a book in 100 queries. A safety prompt plus PINE only lowered reconstruction from 88.9% to 52.3%. More capable models leak more.
- **CaMeL** (arXiv 2503.18813): a privileged planner never sees untrusted data, a quarantined LLM parses it, and an interpreter enforces capability tags on data flow. AgentDojo attacks drop to ~0 while 67–77% of tasks are still solved, at ~2.8x tokens. Information-flow-control framing: arXiv 2409.19091.
- AgentPoison (NeurIPS 2024) and InjecAgent (ACL Findings 2024) show retrieved memory and documents themselves carry injections.

Implication for our design: enforce grants **before retrieval** (filter the index by the grantee's scope), so out-of-scope text never enters the context window. Treat "the model may still say anything it was shown" as the threat model, so prompt rules are defence in depth only. Mark retrieved message content as untrusted data, give the serving agent no outbound tools, and log every query for the owner.

## 6. Commercial products

| Product | What it does | Access and disclosure | Pricing |
|---|---|---|---|
| **Delphi** (delphi.ai / delphi.co) | "Digital mind" of an expert or creator, trained on their content, served as text and voice | Owner controls data and access. "Always admits it's AI if asked." ID verification at onboarding, so only consenting people can be cloned ([blog](https://www.delphi.co/blog/digital-identity-protection)) | Free tier. Scaler $5k/yr, Scaler+API $10k/yr, Immortal custom ([pricing](https://www.delphi.ai/pricing)) |
| **Viven** (WisdomLabs.AI, $35M, Oct 2025) | A twin per employee, built from email, docs, messages and meetings, that answers colleagues | "Pairwise context and privacy": the twin decides what to share with each asker. The owner can limit it to certain colleagues or topics and sees every question asked ([SiliconANGLE](https://siliconangle.com/2025/10/15/ai-startup-viven-raises-35m-create-digital-twins-fill-absent-team-members/), [Foundation Capital](https://foundationcapital.com/ideas/announcing-our-investment-in-viven-a-personalized-ai-for-every-employee)). Enforcement mechanism not public **[unverified]** | Not public |
| **Personal AI** (Human AI Labs) | A "Personal Language Model" per memory stack. Now mostly enterprise personas over SMS and voice | SOC 2, HIPAA and GDPR claimed ([Agentic Index](https://agenticindex.io/vendors/personal-ai)) | Pricing page not readable; enterprise **[unverified]** |
| **Sensay** | Started as a consumer "replica". Now AI-led offboarding interviews that build a knowledge base queried in Slack and Teams | Admin-managed access | $500/yr per knowledge base ([pricing](https://sensay.io/pricing)) |

Implication for our design: comparable products sell either a public expert clone (Delphi) or an enterprise twin with per-asker filtering (Viven). None publishes how per-grant enforcement works. Our differentiators should be verifiable retrieval-level scoping, an owner-visible query log, mandatory AI disclosure, and consent with ID verification of the person being cloned. Scoped, audience-bound memory is itself published as designs tested on constructed data (arXiv 2609.36373, 2609.35233, 2609.12320; `related-work.md`), so the access model is not new here; a human-subject test of Grant enforcement is the claim.
