# Research brief: decisions, temporal drift and Hinglish voice for a personal digital twin

**[unverified]** marks items recalled from memory or rules of thumb; everything else was checked through PubMed, Lacuna or Firecrawl.

## 1. Eliciting decision data

| Method | Effort per data point | Validity | Data points needed for one person |
|---|---|---|---|
| Critical incident technique (Flanagan 1954, doi:10.1037/h0061470 **[unverified]**) | 20–40 min interview | Rich context and reasons; biased toward memorable events | 15–30 incidents **[unverified]** |
| Retrospective interviews (Klein's Critical Decision Method, doi:10.1109/21.31053 **[unverified]**) | 1–2 h per decision | Good on cues and options; hindsight bias, rationalisation | Tens of decisions |
| Diary / ESM / EMA | 1–3 min per prompt, 2–4 weeks | Highest ecological validity; misses rare big choices | 50–100+ observations for idiographic models **[unverified]** |
| Conjoint / discrete choice | 10–30 s per task | Clean trade-off weights; hypothetical bias | 10–20 tasks with hierarchical-Bayes pooling; more for pure N=1 **[unverified]** |
| Economic games | 1–5 min per game | Incentivised; modest test-retest reliability **[unverified]** | 5–20 rounds per construct |
| Moral dilemmas (Moral Machine, doi:10.1038/s41586-018-0637-6 **[unverified]**) | 10–30 s per item | Shows trade-off structure; artificial | 50–100 items **[unverified]** |

**Can an LLM twin predict decisions?**
- Park et al. (arXiv:2411.10109): a 2-hour interview per person let agents match each person's General Social Survey answers 85% as accurately as the person matched their own answers two weeks later.
- Twin-2K-500 (arXiv:2505.17479): about 500 questions from each of 2,058 people.
- BDE (arXiv:2611.08730): sorting a person's history into Background, Decision-procedure and Evaluation (values) profiles beats raw transcripts by about 1.2 points. The values profile drives most of the gain.

**Mining decisions from logs.**
- Prior work covers meetings only: Hsueh & Moore, NAACL 2007 (https://aclanthology.org/N07-1004); Deleris et al., NAACL 2018 (doi:10.18653/v1/n18-5019).
- I found no tool that extracts personal decisions from chat or email. The practical route is LLM extraction into a schema, then human confirmation.
- arXiv:2610.36813 warns that LLMs over-trust what people say they will do.

**Implication for our design:**
- Keep a dated decision ledger: context, options, choice, reasons, outcome.
- Seed it by LLM extraction from his logs and have him confirm each entry.
- Add one Park-style interview, a 2–4 week ESM diary, about 30 critical incidents, and a short conjoint and dilemma battery.
- Store it in a BDE-like schema, and weight revealed choices above stated intentions.

## 2. Temporal drift

**Evidence (via PubMed).**
- Roberts & DelVecchio (2000; doi:10.1037/0033-2909.126.1.3), over a 6.7-year retest interval: rank-order consistency is .54 in the college years, .64 at 30 and about .74 at ages 50–70. Longer intervals lower it.
- Bleidorn et al. (2022; doi:10.1037/bul0000365; N≈178k): stability plateaus in young adulthood with little rise after 25. Mean-level change runs toward maturity, especially emotional stability. Facets are less stable than broad domains.
- So his traits are moderately stable. Preferences, opinions and circumstances move faster.

**ML work.**
- Time-Aware LMs (arXiv:2106.15110): a date prefix lets one model answer "as of" different times.
- Temporal Semantic Memory (arXiv:2601.07468): indexing memories by when events happened, plus per-period persona summaries, gave up to +12.2 points on LongMemEval.
- TWICE (arXiv:2602.22222): models a single user's long-term temporal features.

**Option A: "as-of date" twin.** Every datum carries its event date. A query names a date T; the twin retrieves only evidence from before T and uses the persona summary for that period. This gives leak-free backtests.

**Option B: recency-weighted twin.** Weight evidence by w = exp(−Δt/τ):
- τ of 3–5 years for traits and values;
- τ of 6–12 months for preferences and circumstances.
An explicit later statement ("I don't do X any more") overrides older evidence.

**Implication for our design:**
- Build A as the backbone; serve B as A queried at T = now plus the recency kernels.
- Re-run trait and value questionnaires every 6–12 months to measure his own drift rate.

## 3. Code-mixed Hinglish

**Benchmarks.**
- LinCE (https://aclanthology.org/2020.lrec-1.223) and GLUECoS (https://aclanthology.org/2020.acl-main.329) test classification, not generation.
- COMI-LINGUA (https://aclanthology.org/2025.findings-emnlp.422) is an expert-annotated multitask Hindi-English dataset.
- Indi-RomCoM (arXiv:2606.30790), 19 models:
  - Accuracy falls as mixing increases; Claude 4.6 Opus went from 68.7% to 61.2%.
  - Most open models answer in English instead of the code-mixed register (>98%); Indic-pretrained models hold it.
  - QLoRA on code-mixed data reaches about 86% exact match.
- CodeMixQA (arXiv:2601.07153; Gemma 3, Llama 3.3, Qwen3): code-switching costs about 11% F1, and LLM Hinglish reads "too polished".
- arXiv:2611.09085: Qwen3.5-35B often falls back to English, and BERTScore/BGE-M3 still score that failure as perfect.

**Gap.** I found no published Hinglish evaluation of Gemma 4 or Qwen3.6, so they must be measured locally.

**Tokenisers.**
- HingLM (https://openreview.net/forum?id=MNjwYUHErQ): a Hinglish-trained BPE needs 24.9% fewer tokens than GPT-2's, rising to 29.9% on heavily mixed text.
- Spelling variation (*nahi/nahin/nhi*) adds further cost. Large vocabularies should narrow the gap **[unverified]**.

**Personal style transfer.**
- I found no single-person Hinglish study. QLoRA closing the register gap and PEFT style tuning (arXiv:2409.04574) suggest a few thousand messages should carry over his switch rate, spellings and fillers.
- Whether it carries over his switch-point grammar is unproven **[unverified]**.

**Implication for our design:**
- Choose the base model with an in-house test on his messages: register retention, code-mixing index and switch-point match, spelling overlap, and blind ratings by people who know him.
- Do not use embedding metrics.
- LoRA-tune with an audience label on each message: he likely mixes more with family than with London colleagues.
- Measure tokens per word on his corpus.

## 4. N=1 and idiographic modelling

**The argument.**
- Molenaar (2004; doi:10.1207/s15366359mea0204_1): group findings carry over to individuals only when processes are ergodic, and human psychological processes rarely are.
- Fisher, Medaglia & Jeronimus (2018, PNAS; doi:10.1073/pnas.1711978115, via PubMed): means roughly agreed between group and individual, but within-person variance was 2–4× the between-person variance.

**What this means for evaluation.**
- Population data serve only as priors. Judge the twin on his own held-out behaviour.
- His observations are autocorrelated, so use forward-chaining splits (train before T, test after); random splits leak.
- Normalise accuracy by his own test-retest consistency, as Park et al. did: since pre-registration Amendment 1g, every held-out vignette (200) is answered twice, at least 14 days apart.
- Compare against two baselines: his base-rate choice and a generic LLM. Report block-bootstrap confidence intervals and paired permutation tests.
- Plot accuracy against the gap between training data and test date; the slope estimates his drift.

**Implication for our design:**
- Build a forward-chaining backtest harness on the dated decision ledger, with reliability-normalised scores, both baselines and an accuracy-versus-time-gap curve.
- The registered held-out bank is 200 vignettes: power .80 to .99 for a 10-point lift, .31 to .55 for a 5-point lift (`preregistration/power_amendment1g-output.txt`).
