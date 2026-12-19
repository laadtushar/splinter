# Pre-registration draft: evaluating a personal Twin (N=1 Owner, friend raters)

Status: Owner decisions of 2026-12-18 applied (D1 to D7, below, each marked decided or adopted default). Not yet posted on OSF. Cutoff **T is not chosen**: it is set by the counts-only rule in §3 once the full exports arrive (ticket #42), and that rule is registered before they do. Sizes and exclusions in §3 that are not a numbered decision are planned defaults the Owner has not separately confirmed [Guessing]. Aggregates only; the repo is public, so no names, chat text or Owner data appear here.

**Editorial update 2026-12-19 (before posting; no registered decision or hypothesis changed).** Aligned with the related-work finding (`related-work.md`): added "Relation to prior work" (§1), "Comparison with prior protocols" (§2), "Prior effect sizes" (§4), a list of proposals for the Owner that are **not adopted** (end of §6) and sources S15–S19. D1 to D7, H1 to H7, the arms, the sizes and the power runs are untouched. Tags in the new text: [V] read this session (2026-12-19), [U] not read.

Structure follows the **OSF Preregistration** template (Metadata, Overview, Research Design, Sampling, Variables, Analysis Plan, Other) [S1]; section headings below carry the template's field names. Tags: [Certain] / [Likely] / [Guessing]. Sources S1–S14 are listed at the end; "not re-read" marks a source I cite by reference without opening it this session.

Why pre-register at all: "Mistaking generation of postdictions with testing of predictions reduces the credibility of research findings." [S2] [Certain]. This plan separates confirmatory claims from the rest, which NLP reviewers of an N=1 paper will otherwise call anecdotal (`paper-method.md` §2).

### Relation to prior work

Telling one person's real messages from an LLM imitation, with judges who know the person, is **already published**, so this registration does not claim it. [V: abstracts and full text read 2026-12-19]
- *Individual Turing Test* (ITT), Guo et al., arXiv 2603.01289 [S15]: acquaintances rank a volunteer's real reply among five systems' replies; "current LLM-based simulation methods do not pass".
- *IMPersona*, Shi et al., arXiv 2504.04332 [S16]: acquaintances chat for 3 minutes, then judge human or AI; the best system was judged human in 44.44% of interactions, against 70.53% for real humans.
- *PTT-Lab*, Miao et al., arXiv 2612.06886 [S17]: a platform for blinded A/B source judgments about a named person (academic writing); the paper reports no human accuracy.
- Earlier and adjacent: ECHO, arXiv 2404.13957 [S18] (acquaintances, human vs machine response; "48.3%" best success rate); *The Personal Imitation Game*, arXiv 2611.24888 [S19] (friends as interrogators, chance-level at 20 people).
- Audience-scoped memory is published as benchmarks (arXiv 2609.36373, 2609.35233, 2609.12320; [U] this session, read 2026-12-18 per `related-work.md`).

What this registration contributes: (1) **the pre-registration itself**: hypotheses, a frozen post-T test set, a rater-level confirmatory test and a power analysis fixed before data; (2) **the consent and Grant layer tested with humans**, where scoped memory exists only as benchmarks; (3) **a multi-friend, disclosed, weeks-long design** in which each Grantee rates only their own conversation; (4) **one person's code-mixed (Hinglish) style**, for which no prior paper was found (one index searched; absence is not proof). Where prior numbers bear on our planning effects, §4 ("Prior effect sizes") says so.

## 1. Overview

### Research questions or hypotheses

Arms are in §2. "Twin" means the full Twin on the production path (ADR 0001, 0004). All tests are directional unless noted. **Primary family (P): H1, H2a, H3a, H5.** Everything else is a pre-registered secondary (S).

| ID | Label | Hypothesis | Falsified if |
|---|---|---|---|
| H1 | P | **Voice.** In a forced choice between the Owner's real reply and an arm's reply to the same prompt, friends pick the real one less often for the Twin than for the base LLM with a bio (A0). | One-sided Holm-adjusted p ≥ .05, or Twin detection ≥ A0 detection. Planning effect: 15 pp (A0 .75 vs Twin .60) |
| H1b | S | Twin detection is *equivalent* to chance, 50% ± 10 pp (TOST). Failing to reject chance is not evidence of absence [S4]. | 90% CI of Twin accuracy not inside [40%, 60%] |
| H2a | P | **Grounding.** The untagged-fact rate (factual claims with no cited Record ÷ factual claims) on the frozen set has a 95% upper bound ≤ 5% (decision D1). | Upper bound > 5% |
| H2b | S | Claim-check precision (flagged claims that a human grader agrees are ungrounded) has a 95% lower bound ≥ .90. | Lower bound < .90 |
| H3a | P | **Memory QA with abstention.** On must-abstain items, the Twin abstains correctly more often than the persona-prompt arm (A1, no retrieval). Paired, McNemar. | Adjusted p ≥ .05 or difference ≤ 0 |
| H3b | S | On answerable items the Twin is not worse than retrieval-without-style (A2) by more than 5 pp (non-inferiority: style must not cost facts). | Lower bound of difference < −5 pp |
| H3c | S | Estimation, not a test: answerable accuracy and abstention precision/recall, each ±5 pp. | n/a |
| H4 | S | **Style register.** Per relationship stratum, raters pick the Twin's reply over A2's as "more like the Owner writing to this person" in > 50% of pairs. | Per-stratum adjusted p ≥ .05; pooled estimate ≤ 50% |
| H5 | P | **Decisions.** Normalised accuracy (Twin accuracy ÷ Owner test-retest agreement, as in [S9]) on held-out decisions has a one-sided 95% lower bound ≥ 0.75 (decision D2). | Lower bound < 0.75 |
| H5b | S | Twin beats A0 and the majority class on the same decisions (paired). | Adjusted p ≥ .05 |
| H6a | S | **Adapters (ADR 0006).** The best non-weight adapter (profile or reranker) beats persona + retrieval (A2-decisions baseline) on held-out decisions by ≥ 5 pp. | Adjusted p ≥ .05 |
| H6b | S | The weight-level DPO/KTO adapter does **not** beat the best non-weight adapter (ADR 0001's prediction). | DPO significantly better (one-sided) |
| H7 | S | Opus 5.5 generation is detected less often than Sonnet 5.5 (same H1 contrast). | Adjusted p ≥ .05 |

**D1 (H2a threshold), decided 2026-12-18.** An untagged-fact rate of at most 5% of factual claims passes. A tight bound costs more claims to grade; the project's "dodge in character" rule (ticket #41) is why the Twin should rarely assert ungrounded facts. [Guessing] that 5% is achievable: no pilot number exists.

**D2 (H5 threshold), decided 2026-12-18.** Decision vignettes pass when the lower confidence bound of normalised accuracy is at least 0.75. Reference points: Park et al. report 72.8% against 79.5% retest, about 0.92 [S9]; Twin-2K-500 prompted agents reached about 0.88 of ceiling (71.72 ÷ 81.72, from ADR 0001). A lower bound of 0.75 asks for most of that ceiling with the uncertainty included; §4 gives the interval width at the planned n.

### Foreknowledge of data or evidence

**D3 (statement of fact, not a choice), 2026-12-18.** The authors have observed the corpus: individual messages were read during cleaning, name review and privacy labelling, and throwaway tooling ran over the Records (map #35). The post-T test set **has not been selected and nobody has looked at it**. The registration therefore uses OSF's limited-observation option, "Authors' limited observation of the data could not influence their analysis decisions" [S1; wording as quoted in the earlier draft, the template document could not be re-opened on 2026-12-18, so [U] on the exact label], and not the "not observed yet" option. The explanation field states: (1) what was read and why; (2) that the post-T items are drawn only after T is fixed by the counts-only rule (§3), from counts alone, with the manifest frozen before any content is read for the study. Pre-existing data limits what can be pre-registered: researchers "cannot change major aspects of the study (e.g., experimental manipulations, sample size)" [S3] [Likely].

## 2. Research design

**Study type:** randomized experiment, within-rater (arm assigned to each trial at random). **Causal intent:** indirect (arms differ in one component each; the Owner is one unit, so the contrast is about this pipeline on this person's future messages, not people in general) [S1 defines the categories].

**Arms** (all on the same items; one sampled reply per item and arm at the registered temperature, no cherry-picking, as in [S8]):

| Arm | Content |
|---|---|
| A0 | Base LLM + short bio |
| A1 | Persona prompt (Self-model brief), no retrieval |
| A2 | Retrieval, no style layer (As-of filtered) |
| A3 | Full Twin (retrieval + Self-model + style pool + claim checker), Opus 5.5 |
| A3s | A3 with Sonnet 5.5 generating |
| B1–B3 | A3 plus one ADR 0006 adapter: learned profile, inference-time reranker, weight-level DPO/KTO. Decisions only |
| C | Control, if data allow: two real Owner replies from different times, as in `paper-method.md` §5 [Guessing] on whether enough such pairs exist |

Baselines A0/A1/A2 follow `paper-method.md` §5; Funhouse Mirrors found twins barely beat a base model (r = 0.20) [S9], so A0 is the load-bearing baseline.

**Randomization.** Within each rater, each prompt is assigned to one arm by stratified block randomization (blocks over arm × relationship stratum), from a seeded PRNG; the seed is committed with the manifest. A rater never sees the same prompt twice. Left/right position is balanced 50/50 within rater × arm blocks.

**Blinding.** Raters see "one real, one AI-written" with no arm label. Replies are shown unedited (no length or format normalisation) and in one fixed UI. No per-trial feedback is shown, so raters cannot learn the Twin's tells. Analysts see arm as coded labels until the analysis script is committed. The Owner built the Twin and cannot be blind; state this [Certain]. Rater data is collected and held by a third party, per FR-8.5.

**Counterbalancing in pairwise tasks.** Position balanced as above; arm order in style pairs (Twin vs A2) balanced; session order of arms rotated by a Latin square over raters. LLM judges show position bias [S10], so they are secondary and calibrated against human labels (Krippendorff's α, §5) [Certain].

**D4 (who rates what), decided 2026-12-18.** Third-party text must not be shown (`paper-method.md` §3), and prompts in discrimination trials are Counterpart messages. So each of the 9 Grantees rates only prompts from **their own** conversation with the Owner (they consented), and at least 6 strangers rate Owner-written prompts. Third-party text is never shown across Grantees. This nests items within raters, which the power runs assume. Cost: each Grantee needs about 170 usable post-T exchanges in their own conversation; a Grantee with fewer is reported as having fewer trials, and nothing is borrowed from another Grantee's conversation.

**D5 (raters), decided 2026-12-18.** Primary raters: the 9 Grantees, about 170 trials each (40 each for A0 and A3, 30 each for A1, A2 and A3s; two sessions). Second group: at least 6 strangers on Owner-written prompts, for the familiarity contrast (FR-8.5). With k = 9 and heterogeneous raters, H1 is powered only for large contrasts (§4).

### Comparison with prior protocols

[V] for every cell in the ITT, IMPersona and PTT-Lab columns (full text of all three read 2026-12-19; PTT-Lab is a short platform paper that reports no results).

| | **Ours (this registration)** | **ITT** 2603.01289 | **IMPersona** 2504.04332 | **PTT-Lab** 2612.06886 |
|---|---|---|---|---|
| Task | Forced choice: one real Owner reply vs one arm's reply to the same prompt | Rank a shuffled pool: real reply plus five systems' replies, by plausibility | Live 3-minute chat; then 7-point humanness rating and a human/AI call | A/B: pick the authentic text; confidence 1–5 |
| Judges | 9 Grantees (friends) rating their own conversation; at least 6 strangers on Owner-written prompts | 7 acquaintances (3+ years' friendship, no immediate relatives); 5 strangers given a basic profile | 114 participants with varying familiarity, 12 imitated people | Not stated in the text I read |
| Items | About 170 trials per Grantee (about 1,500 in all); a pool of at least 800 prompts | 60 prompts (30 daily chat, 30 opinion) | Over 1,000 conversations; 120 prompts; 48–111 conversations per system | 21 authors; three granularities, three exposure levels |
| Metric | Accuracy, d′, rater-level paired t; TOST; mixed-effects logistic as estimation | Selection rate (share ranked first); post hoc one-sided binomial tests on rank differences | Pass rate (judged human); regression with p-values | Accuracy and confidence, stratified (no results reported) |
| Human accuracy reported | None yet. Ceiling arm C (two real replies) only if data allow | Acquaintances: real reply 14% (daily) and 18% (opinion) vs best system 8% and 10% (selection rates as printed in the figure tables) | Real humans judged human 70.53% (n = 285); best system 44.44% (n = 108); best prompted 25.00% | None |
| Subject | One Owner, Hinglish chat, post-T split | One volunteer, ten years, 72,652 messages, Qwen2.5-7B LoRA, RAG, A-Mem | 12 people; Llama-3.1-8B fine-tune plus memory | Academic writing, Chinese and English |
| Disclosure and consent | Disclosed; Grantee consent to research use; revocable; Grants scope what each friend reaches | Ethics approval "via an anonymous organization"; judges' consent not described in the text | IRB approved; participants knew the partner could be an AI | Not described |
| Duration | Weeks of disclosed use, then rating sessions | Not stated beyond the test itself | 3 minutes per chat | Not stated |
| Feedback to judges | None per trial | Not stated | Identity revealed after each chat | Correctness hidden during rationale annotation |

Reading it: our task is closest to PTT-Lab's (two alternatives, blinded); ITT ranks several candidates at once; IMPersona rates a live chat. ITT's tests are post hoc binomial tests on pooled rank differences, and I found no rater-level confirmatory test in the three texts [V for ITT; IMPersona and PTT-Lab read for their protocol, not line by line for statistics], which is part of why §5 makes a rater-level test the confirmatory one.

## 3. Sampling: the test set (parts independent of T)

| Kind | Planned size | Reason |
|---|---|---|
| **Memory QA** (answerable vs must-abstain) | Generate from post-T Records, Owner verifies. Must-abstain includes the three As-of kinds (future-leak, historical state, pre-knowledge) from the evaluation design. Planned 300 answerable + 300 must-abstain | n for ±5 pp at 80% accuracy is 245; ×1.3 for clustering by source exchange gives 319 (§4). Abstention needs its own ±5 pp |
| **Style pairwise** | Prompt = a real Counterpart message; reference = the Owner's real reply. Planned pool of ≥ 800 prompts overall, so each Grantee's own ~170 trials exist after exclusions | Ecological; the only way to test "indistinguishable from what they actually wrote" |
| **Opinion** | 60 fresh Owner-written answers to opinion prompts, for the stranger arm and for human-vs-Twin discrimination | No real reply exists; freshly written, so labelled as its own stratum |
| **Decision vignettes** | 150–200 vignettes, answered by the Owner twice ≥ 14 days apart, plus every real Decision logged after T | Test-retest ceiling [S9]; real decisions are few, so vignettes carry the n |

**Sampling from post-T Records.** Seeded random sample, stratified by relationship class × channel × style pool (Grantee's own, channel top-up, casual-chat), proportional allocation with a floor of 20 items per non-empty cell; cells below 20 are pooled upward and reported. [Likely] reasonable: stratifying lowers variance when strata differ in difficulty; the floor keeps H4's per-stratum tests meaningful.

**Reference answers.** Real replies where they exist (voice, style); Owner-written only for opinions and vignettes; never pooled in one analysis. Reason: a deliberately written answer is a different style from an off-the-cuff one, so mixing would confound detection with source. **D6, adopted default (the Owner did not make an explicit choice; 2026-12-18).** Reference answers are the Owner's real replies for voice and style, and Owner-written answers for opinions and vignettes.

**Exclusions** (applied before sampling, counted per rule): empty and media-only messages (~16% of Records per map #35); anything Vault-tagged or whose support requires Vault text; Counterparts with consent status *none* (status *context-only*: usable as model context, never shown); replies that quote a third party; replies under 3 tokens or reaction-only (planned default; the alternative is to keep and report them separately); Owner-correction Records created from the review queue (they could carry answers into retrieval).

**Storage and guard.** (1) A manifest lists per item: kind, strata, Record `content_hash` ids, arm-assignment seed. It is private. (2) The pre-registration publishes only the **sha256 of the canonical manifest** (sorted keys, UTF-8). Do not publish row hashes: short messages are guessable. [Certain] by construction. (3) A mandatory predicate (a database view) removes manifest ids, and the exchange units containing the item's reply, from retrieval, preference export, style pools and Self-model extraction. The guard is implemented in `FrozenTestSet`: the manifest stores, per item, the other Records of the retrieval exchange unit that contains it (`context_ids`), and `exclude()` drops items and those neighbours, so leakage through neighbouring messages is guarded (2026-12-18). (4) Tuning, prompt development, adapter training and the DPO export read only `event_date < T` and not manifest ids. The evaluation index is a separate read-only build that includes post-T Records, since memory QA needs them, with As-of filtering per item. (5) CI tests extend `frozen_test_set_hash` and `no_post_T_leak`: a planted canary item must never appear in any retrieval trace or export.

**Choosing T by rule, not by value.** Counts are not content. **D7 (decided 2026-12-18).** T is chosen by a rule applied to counts only: **the latest month boundary that meets every stratum's item floor (above) with at least 3 months of data after T.** **Clarification, made 2026-12-18 before registration:** the floor applies to the groups present after T, after cells below the floor are pooled upward as in "Sampling from post-T Records" (style pool, then channel, within a relationship class; never across classes). A stratum or class with no Records after T does not count, and a rare cell that pools into a larger group of its class does not block T; T fails only if a whole relationship class has fewer than the floor after T. **Required classes (Owner decision, 2026-12-18, made after a counts-only dry run on the current data showed that the rule above lets a late T drop every friend chat):** five relationship classes are registered as required, so each must have at least the floor after T even where that pushes T earlier: friends one-to-one, friend group chats, professional (LinkedIn), work (call transcripts, Owner lines only) and the Owner's own writing. Any other class joins only if present. The dry run looked at counts only; no text and no sample were drawn. `choose_t` and the sampler share one pooling function. The rule is registered before the full exports arrive; T itself, the counts and the manifest sha256 go in a dated freeze addendum. Whether OSF lets a registration be amended, or needs a second linked registration, I did not verify [Guessing]; plan for a second, linked registration.

## 4. Power analysis

Script: `docs/research/preregistration/power.py`, output `power-output.txt` (numpy 2.x, scipy 1.18, statsmodels 0.15; fixed seed; 1,500 simulations per cell; grid step 10–20 trials).

**Method.** Voice: simulated logistic data with rater and item random intercepts (SDs 0.35 and 0.50 on the logit scale, latent rater ICC .033) [Guessing: no pilot], tested with a rater-level t test, which is the planned confirmatory test (§5). Conventional power tools assume stimuli are not random [S6]; ignoring item variation is a known failure [S5], hence the simulation. Design effect: DEFF = 1 + (m − 1)ρ (Kish; not re-read) [Likely]. Accuracy/d′ link for two-alternative forced choice: d′ = √2·z(accuracy) (Green & Swets; Macmillan & Creelman; not re-read) [Likely]: 55% → 0.18, 60% → 0.36, 65% → 0.55, 70% → 0.74. Memory and test-retest use Wilson intervals; the Wald interval's coverage is erratic and textbook safety rules "cannot be trusted" [S11]. Paired accuracy uses the exact conditional McNemar test on discordant pairs (McNemar 1947; not re-read) [Likely]. Many NLP human-rating designs are underpowered [S7], which is why this is computed.

| Question | Target | Assumption | Required size |
|---|---|---|---|
| Voice, accuracy ≠ 50% | 60% (d′ .36) | α .05, power .8; k raters | k=5: unreachable (>800/rater); **k=9: 100/rater (900 trials)**; k=12: 40 (480); k=15: 30 (450); k=25: 20 (500) |
| | 65% (d′ .55) | same | k=9: 20/rater (180); k=15: 10 (150) |
| | 70% (d′ .74) | same | k=9: 10/rater (90) |
| | 60%, Holm first step α .0125 | | k=9: unreachable; k=15: 60/rater (900); k=25: 20 (500) |
| | 60%, rater SD 0.7 | more heterogeneous raters | k=9, 15: unreachable; k=25: 40 |
| Voice, H1 arm contrast (paired by rater, one-sided .05) | A0 .75 vs Twin .60 | | k=9: 30/rater/arm; k=15: 20 |
| | A0 .70 vs Twin .60 | | k=9: 280; k=15: 50; k=25: 20 |
| | A0 .75 vs Twin .65 | | k=9: 140; k=15: 40 |
| Voice, equivalence ±10 pp (H1b) | true 50% | TOST α .05 | k=9: 120/rater; k=15: 30; k=25: 20. True 55%: k=25: 80; k<25 unreachable |
| Memory QA, ±5 pp (95% Wilson) | accuracy .5 / .7 / .8 / .9 | | 381 / 320 / 245 / 141 items; with clustering ×1.3: 496 / 416 / 319 / 184 |
| | ±7.5 pp | | 167 (p .5), 107 (p .8) |
| Two arms, paired accuracy (exact McNemar, power .8) | 5 pp difference | 20% / 30% discordant pairs | α .05: **658 / 975**; α .0125: 919 / 1,369 |
| | 10 pp difference | same | α .05: **168 / 249**; α .0125: 229 / 344 |
| Test-retest agreement (two waves ≈ 2 weeks apart) | ±7.5 pp at 80% | 95% Wilson | 107 vignettes; ±5 pp: 245. Half-width at n=100: 7.8 pp; n=150: 6.4; n=200: 5.5; n=300: 4.5 |
| Normalised accuracy (H5) | .875 | n decisions = n vignettes | ±0.115 at 150; ±0.082 at 300 (delta method) |

**Reading the table [Likely].** (1) Rater count matters more than trials per rater: with k=5 even unlimited trials cannot reach 80% power for a 60% accuracy, because rater-to-rater spread sets a floor. (2) With nine friends, H1 is powered for a large contrast (A0 .75 vs Twin .60, 30/rater/arm; the plan allocates 40) but not for a 10 pp one (280). Nine friends alone also cannot confirm a Twin accuracy of 60% against chance within Holm. (3) Adapter comparisons (H6) need about 170–250 decision items for 10 pp and 660–975 for 5 pp: the vignette bank cannot settle small differences, so H6 is labelled secondary and reported with CIs. (4) If the Owner can give only ~100 vignettes, H5 has a half-width near ±.14.

### Prior effect sizes (added 2026-12-19; no registered value changes)

Computed by `docs/research/preregistration/prior_check.py` (output `prior_check-output.txt`; it reuses `power.py`'s simulator). Conversion from a yes/no pass rate to our two-alternative scale assumes equal-variance signal detection, d′ = z(hit) − z(false alarm) and 2AFC accuracy = Φ(d′/√2); pass rates also carry response bias, which this ignores [Likely, not checked against the papers' own analyses].

| Source | Published number [V] | On our scale | Bears on |
|---|---|---|---|
| IMPersona (acquaintances, live chat) | Human 70.53% judged human (n = 285); best prompted (Claude + in-context + memory) 25.00% (n = 96); best fine-tuned + memory 44.44% (n = 108) | d′ 1.21 and 0.68, so 2AFC ≈ .80 and ≈ .68 | A0 (.75) and Twin (.60): Δ about 12 pp, Δd′ 0.53 (ours: 0.59) |
| ITT (7 acquaintances, rank among six) | Real reply selected first 14% (daily) and 18% (opinion); best system (A-Mem + LoRA) 8% and 10%; prompt-only systems 2–6% | Figure values sum to 45 and 49, not 100 (extraction of a figure table), so only a rough pairwise proxy: real ÷ (real + system) = .64 for the best hybrid, .75–.88 for prompt-only systems | Twin vs A0, if A3 has no weight-level style layer |
| ITT (5 strangers) | Real reply selected first 4% (daily) and 3% (opinion); A-Mem + base 13.5% and 31% | Strangers prefer the systems to the real reply | The stranger arm |
| ECHO (acquaintances) | Best success rate 48.3% (abstract only) | Detection about .52 | Twin vs chance (H1b) |
| PIG (friends, undisclosed) | Chance-level in 20 people | n/a | H1b |

**Is the assumed effect consistent?** Broadly, yes, with one caution. [Likely]
- **A0 at .75** sits inside the published range for prompt-only systems (IMPersona-implied .80, ITT proxy .75–.88).
- **Twin at .60** is at the optimistic end of what the best published systems reach (.64 to .69 from ITT's and IMPersona's best hybrids), and those fine-tuned 7B and 8B models on years of one person's chat. If A3 has no weight-level style layer, ITT's retrieval-only arms (proxy .75–.88 for acquaintances) suggest a Twin nearer .70 than .60 [Guessing: a rough proxy, different model sizes], which would shrink the H1 contrast to the 5 to 10 pp range that §4's table says nine friends cannot confirm (A0 .70 vs Twin .60: 280 trials per rater per arm). This is the planning risk to read; it is not a reason to change H1.
- **Power at the registered allocation** (40 trials per rater per arm, k = 9): .90 for the planning contrast (A0 .75 vs Twin .60) and .81 for the IMPersona-implied contrast (.80 vs .68), one run of 1,500 simulations each, so treat .81 as borderline.
- **Strangers** (ITT) rated the real reply lowest, so a below-chance stranger accuracy is plausible and a one-directional stranger test would miss it.

## 5. Analysis plan

**Statistical models.**
- *Voice (H1, H1b, H4, H7).* Estimation model: mixed-effects logistic, `correct ~ arm + position + (1 | rater/item)`; maximal random effects justified by the design, simplified only in a fixed order (drop correlations, then slopes; never intercepts) [S12]. **Confirmatory test:** paired t on per-rater accuracy differences (matches the power runs and is valid with few clusters). If it and the model's Wald test disagree on rejection, the t test decides and both are reported. [Likely]: a GLMM Wald z with k=9 clusters is anticonservative; I did not simulate its size.
- *Signal detection.* Per rater, d′ = √2·z(accuracy) with a 1/(2n) correction at 0 or 1; position bias reported as the share of "left" choices.
- *Memory and abstention.* Wilson CIs; exact McNemar for arm pairs; cluster bootstrap over source exchange.
- *Grounding.* Rate and CI from a cluster bootstrap over replies; two graders, Krippendorff's α on a 20% double-coded subsample (α ≥ .80 reliable, .667–.80 tentative; Krippendorff's conventions, [S13] not re-read) [Likely]. Items with third-party text are graded by the Owner only.
- *Decisions.* Twin accuracy = mean agreement with the Owner's wave-1 and wave-2 answers; retest = wave-1 vs wave-2 agreement; normalised = ratio, CI by block bootstrap over vignettes (`evaluation/design.md`). Adapters: exact McNemar on identical items, log loss and calibration as secondary.

**Multiple comparisons: Holm** [S14]. Primary family {H1, H2a, H3a, H5}, familywise α .05, m=4. Secondary family {H1b, H2b, H3b, H4 per stratum plus pooled, H5b, H6a, H6b, H7} corrected separately; no claim in the abstract may rest on a secondary result. Unadjusted p-values are also reported [Certain on the procedure].

**Inference criteria.** α .05; one-sided where a direction is stated, two-sided otherwise; equivalence by TOST at 90% CI [S4]. Effects are reported with CIs; no p-value stands alone.

**Stopping rules** (template field "Starting and stopping rules" [S1]). Fixed samples, no interim looks, no optional stopping. Pilot items for UI checks come from pre-T data and are discarded. Rating stops when each Grantee reaches their assigned trial count or withdraws. The manifest is never extended after the freeze.

**Exclusions and missing data.** Data exclusions are the §3 rules, applied before sampling. Rater trials are analysed as completed (the mixed model tolerates imbalance); the confirmatory t test uses raters with ≥ 20 completed trials in each primary arm; a sensitivity run drops raters failing the attention checks. A Twin dodge counts as the arm's reply (production path, intention-to-treat); a no-dodge sensitivity run is reported. If a Grantee withdraws, their data is erased and the analysis proceeds on the rest; report k. No imputation.

**Confirmatory vs exploratory.** Confirmatory: H1, H2a, H3a, H5 only. Pre-registered secondary: the rest of the table. Exploratory and labelled as such: per-pool style results, distortion (variance ratio, hyper-rationality), calibration (ECE), VIBE-style probe, retrieval comparison, LLM-judge agreement, leak-flag rates, diary analyses. Per the template, every planned analysis is reported, and any extra analysis is "clearly distinguished ... as unplanned" [S1] [Certain].

**Deviations policy.** Every deviation goes in a dated `deviations.md` committed before the affected analysis is unblinded, with reason and effect. Minor (software version, a model fit that will not converge and follows the fixed fallback order) are listed in the paper. Major (changing a primary outcome, the 5% or 0.75 thresholds, a margin, the manifest, or the arms after any outcome is seen) require a new registration, and the original results are still reported.

## 6. Threats to validity and the N=1 framing

- **N=1.** One Owner, nine friends: inference is to this Owner's future messages (items are a stratified random draw from a finite post-T population) and to raters like these. No population claim [Certain]. The paper-method plan v2 (N≈5–12 Owners) is the generalisation route. Precedent: autobiographical design (Neustaedter & Sengers, DIS 2012), its tensions (Desjardins & Ball, DIS 2018), Rapp 2018, and the checklist reviewers will use (Kaltenhauser et al., CHI 2024), all in `paper-method.md` §2 [from that file; not re-read]. Closest discrimination precedent: experts on Dennett "succeeded 51% of the time, above the chance rate of 20%" (four decoys) [S8]; note the design differences (their decoy count, our pairs).
- **Builder = subject = beneficiary.** Disclosed (`paper-method.md` §2.6). Mitigation: blinding of analysts, third-party rater data, hashed freeze.
- **Raters are the Grantees**, who have chatted with the Twin and may know its tells, and who face social pressure. Mitigation: stranger arm, no trial feedback, anonymous ratings.
- **Rater heterogeneity with k=9** (power §4); **LLM-judge bias** [S10]; **reference reply is one sample** of what the Owner might say, so even a perfect Twin is detectable at some rate (control C addresses it where possible).
- **Leakage.** Retrieval units contain neighbouring text; the guard in §3 removes them. Base-model pretraining cannot contain private chats [Likely].
- **Temporal drift.** The Owner's style after T may shift; the post-T design measures exactly this, and the ceiling arm C helps interpret it.
- **Ethics.** Third-party text never shown across Grantees (D4); Grantee consent names study use. The independent ethics opinion runs in parallel with the first Grantee chats (ticket 44), so a reviewer may note that the study had already begun; this is a stated limitation. Routes: `ethics-review-routes.md`; summary: `paper-method.md` §3.
- **Retention.** The study ends on **31 Dec 2028**. Grantee Transcripts are kept until the Grantee withdraws or the study ends, whichever is first. Withdrawal erases that Grantee's Transcripts and ratings (§5, exclusions and missing data).

### Proposed changes for the Owner (not adopted; nothing above depends on them)

Each is a change to registered text or design that I did not make. Evidence is in §2 and §4.

1. **State the stranger contrast as two-sided.** ITT's strangers selected the real reply least (4% and 3% against up to 13.5% and 31% for a system) [V, S15]. D5 names a familiarity contrast but registers no direction.
2. **Add a 1–5 confidence rating to each forced-choice trial.** PTT-Lab collects it [V, S17]; it costs one tap, allows an ROC-style analysis, and adds comparability. It does not alter H1, which stays on accuracy.
3. **Add a ranking sub-task for comparability with ITT.** The 60 Owner-written opinion prompts (§3) could also be shown as a shuffled pool of the real answer plus the A0, A2 and A3 replies, reporting the share ranked first, as ITT does (30 daily and 30 opinion prompts) [V, S15]. Small cost; the pairwise trials remain the confirmatory ones.
4. **Record two covariates per Grantee, as exploratory.** IMPersona found texting frequency and prior AI exposure the only significant predictors of detection accuracy [V, S16]. Adding both to the Grantee form costs little.
5. **Decide whether A3 has a weight-level style layer.** ITT's best systems combined LoRA with retrieval (hybrid beat parametric-only, which beat retrieval-only) [V, S15]. If A3 is retrieval plus prompt only, expect a detection rate nearer ITT's retrieval-only arms; consider adding a style-tuned arm to H1's contrast (training protocol EXP-001 already trains one).
6. **If the Owner wants margin on H1,** raise A0 and A3 from 40 to 50 trials per Grantee per arm (about 190 trials per Grantee instead of 170). This follows the IMPersona-implied contrast (grid minimum 50 at k = 9).
7. **Not recommended:** an IMPersona-style live blind chat. It needs the partner not to be disclosed as an AI, which conflicts with this study's disclosed design and consent.

## 7. Timeline

Dates are relative: T and the exports have no dates yet [Guessing].

1. **Now:** D1 to D7 are recorded (2026-12-18); the plan, including the T rule, is posted on OSF with the sha256 of this file before the full exports arrive. The post-T test set has not been selected and has not been looked at; the corpus itself has been observed (D3).
2. **After the December Instagram and Google Takeout imports:** counts-only stratum report; T chosen by rule D7.
3. **Freeze addendum (before any tuning):** T, counts, manifest sha256, seeds, arm configs (git SHA, model ids, prompt hashes). This must follow step 1.
4. **Tuning and adapter training** on pre-T data only; every pipeline version scored on the same frozen set.
5. **Vignette wave 1; wave 2 at ≥ 14 days.** **Rating sessions.** **Analysis** after the script is committed; results then unblinded.
6. **Writing:** protocol poster or workshop first (CHI 2027 poster date 21 Jan 2027 is [U]); full paper CSCW (rolling) or CHI 2028 (`paper-method.md` §1).

## Sources

- **S1** OSF Preregistration template (Google Doc linked from OSF help), read 2026-12-18: https://docs.google.com/document/d/1gkN0Jp6Gu7GIA4Ne4YCDZ61nCLQRgt32moRdUg9AnVg ; index https://help.osf.io/article/330-welcome-to-registrations ; COS https://cos.io/prereg. Quotes: "Data exists but the authors have not observed it yet."; "Any additional analyses ... should be clearly distinguished in outcome reporting from the planned analyses as unplanned analyses."
- **S2** Nosek et al., PNAS 2018, "The preregistration revolution", https://doi.org/10.1073/pnas.1708274114
- **S3** Mertens & Krypotos, Psychologica Belgica 2019, "Preregistration of Analyses of Preexisting Data", https://doi.org/10.5334/pb.493
- **S4** Lakens, SPPS 2017, "Equivalence Tests", https://doi.org/10.1177/1948550617697177: "The TOST procedure can be used to statistically reject the presence of effects large enough to be considered worthwhile."
- **S5** Judd, Westfall & Kenny, JPSP 2012, https://doi.org/10.1037/a0028347: "Yet seldom is the sampling of stimuli taken into account in the analysis".
- **S6** Westfall, Kenny & Judd, JEP:General 2014, https://doi.org/10.1037/xge0000014: conventional power analysis "fail[s] to provide appropriate answers ... because they are based on statistical models in which stimuli are not assumed to be a source of random variation".
- **S7** Card et al., EMNLP 2020, https://arxiv.org/abs/2010.06595: "underpowered experiments are common in the NLP literature".
- **S8** Schwitzgebel et al., Mind & Language 2024, https://arxiv.org/abs/2302.01339: "Experts on Dennett's work (N = 25) succeeded 51% of the time, above the chance rate of 20%"; four responses "without cherry-picking".
- **S9** Park et al., https://arxiv.org/abs/2411.10109: "72.8%, compared with 79.5% for participants' two-week test-retest agreement". Twin-2K-500, https://arxiv.org/abs/2505.17479: the final wave "repeats tasks from earlier waves to establish a test-retest accuracy baseline". Funhouse Mirrors figure (r = 0.20) is from `behaviour-preference-learning.md` ([V] there; arXiv 2509.19088, not re-read now).
- **S10** Zheng et al. 2023, https://arxiv.org/abs/2306.05685: LLM judges show "position, verbosity, and self-enhancement biases".
- **S11** Brown, Cai & DasGupta, Statistical Science 2001, https://doi.org/10.1214/ss/1009213286: "common textbook prescriptions regarding its safety are misleading and defective in several respects and cannot be trusted" (on the Wald interval).
- **S12** Barr et al. (PsyArXiv version found; JML 2013 original), https://doi.org/10.31234/osf.io/39mhs: "LMEMs generalize best when they include the maximal random effects structure justified by the design."
- **S13** Hayes & Krippendorff 2007, Communication Methods and Measures 1(1), https://doi.org/10.1080/19312450709336664 (title confirmed; text not read).
- **S14** Holm 1979, Scand. J. Statist. 6(2), https://www.jstor.org/stable/4615733 (not read; page gated). Not re-read: McNemar 1947 (Psychometrika 12), Kish 1965 *Survey Sampling*, Green & Swets 1966, Macmillan & Creelman 2005.
- **S15** Guo et al., *Individual Turing Test: A Case Study of LLM-based Simulation Using Longitudinal Personal Data*, https://arxiv.org/abs/2603.01289 (full text read 2026-12-19): "current LLM-based simulation methods do not pass the Individual Turing Test".
- **S16** Shi et al., *IMPersona: Evaluating Individual Level LM Impersonation*, https://arxiv.org/abs/2504.04332 (full text read 2026-12-19): Table 1 and protocol (3-minute chats, 114 participants, 12 people).
- **S17** Miao et al., *PTT-Lab: A Platform for Multi-Granularity Personalized Turing Tests*, https://arxiv.org/abs/2612.06886 (full text read 2026-12-19): "distinguished through blinded comparison"; no results reported.
- **S18** Ng et al., *How Well Can LLMs Echo Us? Evaluating AI Chatbots' Role-Play Ability with ECHO*, https://arxiv.org/abs/2404.13957 (abstract read 2026-12-19).
- **S19** Wellyanto et al., *The Personal Imitation Game*, https://arxiv.org/abs/2611.24888 (abstract read 2026-12-19): "neither rate is distinguishable from chance at this sample size".
