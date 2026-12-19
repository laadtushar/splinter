# Pre-registration draft: evaluating a personal Twin (N=1 Owner, friend raters)

Status: Owner decisions of 2026-12-18 applied (D1 to D7, below, each marked decided or adopted default); Owner decisions of 2026-12-19 recorded as **Amendment 1**, **Amendment 1b**, **Amendment 1c** and **Amendment 1d** (below; 1c fixes how H2a is measured, 1d which claims it counts), which supersede D5's trial counts and A3's definition and fix which arm "Twin" names. Not yet posted on OSF. Cutoff **T is not chosen**: it is set by the counts-only rule in §3 once the full exports arrive (ticket #42), and that rule is registered before they do. Sizes and exclusions in §3 that are not a numbered decision are planned defaults the Owner has not separately confirmed [Guessing]. Aggregates only; the repo is public, so no names, chat text or Owner data appear here.

**Editorial update 2026-12-19 (before posting; no registered decision or hypothesis changed).** Aligned with the related-work finding (`related-work.md`): added "Relation to prior work" (§1), "Comparison with prior protocols" (§2), "Prior effect sizes" (§4), a list of proposals for the Owner that are **not adopted** (end of §6) and sources S15–S19. D1 to D7, H1 to H7, the arms, the sizes and the power runs are untouched. Tags in the new text: [V] read this session (2026-12-19), [U] not read.

## Amendment 1 (2026-12-19, Owner decisions, before posting)

Nothing is posted and no outcome exists, so this amends the draft rather than the registration. Tags: [V] checked this session (2026-12-19, later than the editorial update above), [U] not checked this session. Where the body still shows an old value it is marked "old → new (Amendment 1)". H1's statement, direction and α are **not changed**; what "Twin" means in H1 is (item 4). Power at the new allocation is in item 6 and §4.

**Owner decisions (seven).** Source for each: the Owner's answers of 2026-12-19; items 1 to 6 adopt items of "Proposed changes for the Owner" (§6), item 7 is a training-tool decision. Evidence for the proposals is in §2 and §4.

1. **Stranger contrast is two-sided.** In ITT, strangers selected the real reply least often (4% and 3%, against up to 13.5% and 31% for a system) [U this session; [V] in the earlier 2026-12-19 reading of ITT, S15]. A below-chance stranger accuracy is therefore a possible result, and a one-directional test would miss it. The contrast is named **H8** below (secondary); D5 had named it without an ID or a direction.
2. **Each forced-choice trial adds a 1–5 confidence rating.** Source: PTT-Lab collects it (S17). H1 stays on accuracy. Confidence is secondary: an ROC-style analysis (§5).
3. **Two exploratory covariates per Grantee**, texting frequency and prior AI-chat exposure, because IMPersona found them the only significant predictors of detection accuracy (S16). Exact wording and scales, copied from IMPersona's participant questionnaire (Table 2, appendix; read 2026-12-19) [V]:
   - *"How often do you text with the interviewer?"* In ours, "the interviewer" becomes "the Owner" [drafter's wording change]. 1 Never; 2 Once in a blue moon (seasons greetings); 3 Once/twice a month; 4 Once/twice a week; 5 Frequently: 5-10 times a week; 6 Between Frequently + All the time; 7 All the time. (Selection 1 to 7.)
   - *"How familiar are you with AI chat assistants (ChatGPT, Claude...)?"* 1 Never used or heard of them; 2 Have heard of them, seen how people use them; 3 Have tried it once or twice; 4 Use them occasionally; 5 Use them somewhat frequently; 6 Use them frequently in my workflow; 7 Use them frequently in my workflow and know how they work. (Selection 1 to 7.)
   - Asked once, before the first trial, of Grantees and strangers alike. IMPersona marks only the AI question mandatory; we make both required [drafter's choice, minor].
4. **A3 is redefined.** **A3 = the full Twin pipeline (retrieval, As-of filter, Self-model brief, style pool, claim checker) with the fine-tuned 4B open model generating: the EXP-001 winner (Qwen3-4B-Base on a tie) with the SFT style LoRA.** It replaces Opus 5.5 as A3's generator. Source: ITT's best systems combined LoRA with retrieval (hybrid beat parametric-only, which beat retrieval-only) (S15). Consequences:
   - **Offline generation.** A3's rating items are generated offline, on the Owner's laptop, for the frozen post-T prompts. The study needs no live serving of the 4B model. The retrieval and claim-checker stages run as on the production path.
   - **H1 now depends on training.** H1 waits on EXP-001 (not yet run) and the final SFT run, with seeds per `training-protocol.md` (§3: at least 5, three the floor). Which seed's adapter generates A3: the best pre-T validation seed (Amendment 1b, item 5). **Risk, stated plainly:** if EXP-001 or the SFT run slips or fails, rating is delayed (Amendment 1b, item 4); since Amendment 1b, every primary hypothesis waits on A3. Training-protocol estimates 25 to 35 GPU-hours on one laptop, "days of wall-clock time", all unmeasured [Guessing]. Timeline in §7.
   - **Training-data scope.** Per ADR 0001, ADR 0006 and `training-protocol.md` ("Who the weight-trained model serves"), the model whose outputs Grantees rate trains **only on Records every Grant may see (Vault excluded) and never on test-set items** (the frozen manifest and its retrieval-exchange neighbours, §3). Training reads `event_date < T` only (§3, point 4). The canary audit and the leakage audit of `training-protocol.md` run before any A3 output is shown to a rater.
   - **A3s is replaced by A3o** = the same pipeline with Opus 5.5 generating. A3o is the configuration friends chat with live (laadtushar/splinter#65), so the paper still measures the deployed Twin. **A3o keeps A3s's trial count (30 per Grantee).** *Adopted by the drafter, confirmed by the Owner in Amendment 1b:* A3s (Sonnet generating) no longer isolates generator size once A3 is a 4B model, so it was replaced, not kept.
   - **B1 to B3** were "A3 plus one ADR 0006 adapter". They now build on A3 as redefined: B1 (learned profile) and B2 (reranker) guide or pick among the 4B model's replies. **B3 (weight-level DPO/KTO) is no longer an independent adapter on a weight-free A3:** it is a second training stage on the same 4B model, on top of A3's SFT adapter (`training-protocol.md` §2), so it shares A3's training run and seed. ADR 0006 keeps a weight-trained adapter Owner-only until it beats the others, and B-arms are decisions only, so no Grantee rates a B3 output. No B-arm is made inapplicable.
5. **Ranking subtask.** On the 60 Owner-written opinion prompts (§3), raters see a shuffled pool of the real answer plus the A0, A2 and A3 replies and rank them; we report the share of times the real answer is ranked first, as ITT does (S15). Secondary, not confirmatory. (A3o is not in the pool, as decided.)
6. **Trials per Grantee.** A0 and A3 rise from **40 to 50** each; A1, A2 and A3o stay at 30 each. **Total about 190 per Grantee** (50 + 50 + 30 + 30 + 30), old about 170, plus the ranking subtask. D5 and every place that stated trial counts are updated. The draft states no session time in minutes anywhere; "two sessions" stays. Sessions will run longer, because each trial now has a confidence tap, there are 20 more trials and the ranking subtask is added; no duration estimate exists [Guessing].

7. **Adaption's AutoScientist may be used for training** (decided 2026-12-19; full rules in `training-protocol.md`, "Amendment 2026-12-19"). It stays inside FR-5.3: Adaption may receive only the Owner's own pseudonymised outgoing text. (a) EXP-001 and the recipe or hyperparameter search may run on AutoScientist with synthetic chats. (b) A secondary style SFT run may train on AutoScientist on Owner-only text: pairs of earlier Owner message(s) in the thread → the next Owner message, or a fixed neutral instruction → the Owner message; no Counterpart text, no Vault Records, no frozen test-set items or their exchange neighbours; data augmentation 0 domain and 0 general rows. (c) **The laptop SFT run remains primary and is fixed now, before any training, as the run that defines A3's LoRA.** The AutoScientist run is an exploratory comparison and is not part of H1. (d) DPO does not run there (its alignment runs need at least 12,000 preference pairs; we expect about 1,000). (e) The adapter is scored on our frozen test set, never on AutoScientist's win rate; the recipe search is a vendor black box and the paper says so. This narrows the earlier rule that real text trains only on the laptop; logged as a Deviation, dated 2026-12-19, by the Owner. Facts about AutoScientist were checked against Adaption's docs on 2026-12-19 by the coordinator, not by me [U].

**Power at the new allocation** [V: run this session; `preregistration/power_amendment1.py`, output `power_amendment1-output.txt`]. It reuses `power.py`'s simulator unchanged (rater logit SD .35, item SD .50, rater-level paired t, one-sided .05), k = 9, 5,000 simulations per cell, seed 20261219:

| Contrast | 50 trials/rater/arm (Amendment 1) | 40 (old, same run) |
|---|---|---|
| (a) planning, A0 .75 vs Twin .60 | **.912** (Monte Carlo SE .004) | .879 |
| (b) IMPersona-implied, .80 vs .68 | **.838** (SE .005) | .799 |

Both clear .80 at 50. The 40-trial figure for (b) is .799 here, against .81 in the earlier 1,500-simulation run (§4): at 40 it was borderline, which is the margin item 6 buys. H1's alpha and form are untouched. Caveat: A3 is now a different system (4B plus LoRA) from the one the planning accuracy .60 was set for; .60 is a planning value, not an estimate for it [Guessing].

## Amendment 1b (2026-12-19, Owner decisions on Amendment 1's open items, before posting)

1. **A3o confirmed.** The Owner confirmed Opus 5.5 generating (A3o) in place of A3s. A3o is no longer a drafter adoption. H7 stands as restated: A3o vs A3, two-sided.
2. **"Twin" is A3 in every hypothesis.** H1, H1b, H2a to H3c, H4, H5, H5b and H6 all name **A3** (the fine-tuned 4B model generating). A3o is the deployed configuration and enters only through H7 and as a descriptive comparison. This replaces the drafter's A3o default (§6, item 8). Consequence: every primary hypothesis (H1, H2a, H3a, H5) now waits on training, not only H1.
3. **Every rater does the ranking subtask**, Grantees and strangers. Results are reported per rater group (§5), so strangers give a ranking baseline for people who don't know the Owner. Stranger trial counts and session length are still unstated (§6, item 10).
4. **No fallback: rating waits for A3.** If EXP-001 or the final SFT run slips or fails, rating sessions are delayed until A3's addendum (§7, step 4b) is committed. No hypothesis is switched to another arm, and no rating happens on an interim model. If training cannot produce an A3 that passes the canary and leakage audits (`training-protocol.md` §6), that is a deviation under the deviations policy (§5), decided and dated before any rating.
5. **Which seed generates A3** (drafter's rule, adopted with this amendment; not an Owner decision): the seed whose adapter has the best pre-T validation score under `training-protocol.md` §3, recorded in the A3 addendum. It is never chosen on post-T data.

**Still open:** stranger trial counts and session length (§6, item 10), and the baseline generator for H6a (§6, item 8).

## Amendment 1c (2026-12-19, how H2a is measured, before posting)

Found while building the live claim check (laadtushar/splinter#72). As written, H2a's denominator was "factual claims" with no rule for who identifies them. Counted from the generator's own claim tags, the rate is self-reported: an ungrounded fact the generator does not tag is invisible. And under Amendment 1b "Twin" in H2a is A3, a 4B model trained on plain replies that tags nothing, so it would score 100% untagged by construction.

1. **H2a measures the ungrounded-fact rate** (Owner decision). Unit: a factual claim in the reply A3 gives to a frozen-set item. Numerator: claims that no Record in that item's evidence supports, where the evidence is every Record the pipeline retrieved and showed the generator for that item. Denominator: all factual claims. Opinions, tastes stated as opinions, jokes, greetings, questions and "I don't remember" statements are not factual claims. A3o's rate is reported descriptively, with the same instrument.
2. **The instrument is a blinded extractor and a judge** (Owner decision; the details are the drafter's).
   - The extractor is one Haiku 5.5 call per reply. It sees only the item's prompt message and the reply: never the evidence, any citation or tag, or which arm wrote the reply.
   - The judge is one Haiku 5.5 call per reply. It decides, claim by claim, whether the evidence supports the claim.
   - Prompts, schemas and model ids are frozen and recorded by sha256 in the A3 addendum (§7, step 4b), before any frozen-set reply is scored.
3. **The instrument is validated against people before it scores anything** (drafter's rule). It keeps §5's two-grader plan and moves it to validation.
   - The Owner and a second grader annotate a validation sample independently. The sample is 100 replies to pre-T development items, never frozen-set items: 50 from A3 and 50 from A3o. Annotators mark every factual claim and whether the evidence supports it, and disagreements are adjudicated.
   - Items with third-party text in the evidence go to the Owner only (§5); the second grader double-codes the rest. If fewer than 20 such items exist, the double-coded count is reported as a limitation.
   - Gate: extractor claim recall of at least .80 against the adjudicated claims, and Krippendorff's α of at least .667 between the judge and the adjudicated verdicts ("tentative" in §5's conventions). The validation also reports extractor precision and α between the two people.
   - If the gate fails, H2a is scored by the two human graders on the frozen set instead, with §5's 20% double-coded subsample. This fallback is decided now, so taking it is not a deviation.
4. **Interval: exact Clopper-Pearson, adjusted for clustering** (Owner chose Clopper-Pearson; the clustering adjustment is the drafter's). Claims cluster within replies, so H2a and H2b use the Korn-Graubard interval [S20]: Clopper-Pearson with the claim count replaced by the effective sample size n* = p̂(1−p̂) / v̂(p̂), where v̂ is the ratio-estimator variance with replies as clusters. n* is capped at n, and n* = n when p̂ is 0. This replaces the cluster bootstrap for H2a, because a bootstrap bound collapses to 0 when no ungrounded claim is found. The bootstrap is still reported as a sensitivity when at least 5 ungrounded claims are found.
5. **H2a's decision follows Holm, as §5 already requires** (drafter; this restates the registered family, no new choice). H2a is in the primary family of four. The confirmatory test is one-sided, with H0: rate ≥ .05. Its p-value is the binomial P(X ≤ n*·p̂ | n*, .05), consistent with the bound, and it enters Holm. The 95% upper bound in the hypothesis table is the unadjusted statement; the report also gives the bound at 1 − (Holm's level for H2a's step).
6. **Sample: every frozen-set item's A3 reply, no subsampling.** Target: at least 700 claims. At a design effect of 1.3 that gives about 540 effective claims, which has power .94 at Holm's first step (α .0125) if the true rate is 2%, and .64 if it is 3% (`preregistration/power_h2a.py`, exact; `power_h2a-output.txt`). If the frozen set yields fewer claims, the achieved power is reported. No items are added after unblinding.

D1's threshold (5%) and H2b's threshold (.90) are unchanged. The live claim check (§2) still runs on the deployed Twin; its self-tagged rate is an engineering metric, not H2a.

## Amendment 1d (2026-12-19, which claims H2a counts, before posting)

Owner decision of 2026-12-19, after a live probe of the Amendment 1c extractor on three synthetic replies (no Owner data). The extractor counted the writer's own states, plans and availability ("I'm knackered tonight", "can't make it this week", "I'll come next week") as factual claims. No Record can ever support such a claim, so every one scores as ungrounded: a reply whose only claim was "I'm knackered" scored 100%. Under that reading H2a would measure how chatty a reply is, not whether the Twin invents facts, and the Owner's own real replies would likely fail the 5% bound. [Certain: 3 synthetic replies, one run each; no rate is claimed from them]

1. **H2a counts world facts only** (Owner chose this). A factual claim is a statement about events, people, places, things or settled facts, past, present or scheduled, that would be true or false regardless of the reply. These are not factual claims for H2a:
   - the writer's own feelings, moods or physical state at the moment ("I'm tired");
   - intentions, plans, promises or decisions the writer makes in the reply ("I'll come next week");
   - the writer's availability, acceptance or refusal ("can't make it");
   - opinions, tastes and evaluations, even when phrased as fact ("the conference was great");
   - jokes, greetings, thanks, questions, and statements that the writer does not know or remember.

   Boundary rule: a reason that names an event, person or arrangement ("my sister is visiting until Sunday") is a factual claim; the refusal it explains is not.
2. **The annotators use the same definition** (drafter's rule, follows from item 1). The validation sample's annotation guide (Amendment 1c, item 3) lists item 1's exclusions, so extractor recall is measured against the definition H2a uses.
3. **Each reply is extracted once and the stored claims are scored** (drafter's rule). Claude 5.x models take no temperature, so extraction is not repeatable: in the probe, a second run on the same reply listed an opinion that the first run did not. The extractor runs once per reply, its claims are stored, and the judge, the validation and H2a all use the stored claims. No reply is re-extracted after its first run, except when a call fails outright, which is logged.
4. **The sample and power rule is unchanged.** Fewer claims per reply are expected. The 700-claim target and the "report achieved power" rule of Amendment 1c, item 6 stand. No items are added after unblinding.

The extractor prompt changes with item 1, and the A3 addendum records the new instrument sha256. D1's threshold (5%) is unchanged.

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

Arms are in §2. "Twin" means the full Twin on the production path (ADR 0001, 0004). **Amendment 1b:** in every hypothesis "Twin" is **A3** (the 4B fine-tuned model generating). A3o (Opus 5.5 generating, the deployed configuration) appears only in H7 (old, per Amendment 1: A3 in H1, H1b, H4 and A3o in H2a to H3c, H5 to H6). All tests are directional unless noted. **Primary family (P): H1, H2a, H3a, H5.** Everything else is a pre-registered secondary (S).

| ID | Label | Hypothesis | Falsified if |
|---|---|---|---|
| H1 | P | **Voice.** In a forced choice between the Owner's real reply and an arm's reply to the same prompt, friends pick the real one less often for the Twin than for the base LLM with a bio (A0). | One-sided Holm-adjusted p ≥ .05, or Twin detection ≥ A0 detection. Planning effect: 15 pp (A0 .75 vs Twin .60). Amendment 1: Twin = A3; 50 trials per arm; power .91 (§4) |
| H1b | S | Twin detection is *equivalent* to chance, 50% ± 10 pp (TOST). Failing to reject chance is not evidence of absence [S4]. | 90% CI of Twin accuracy not inside [40%, 60%] |
| H2a | P | **Grounding.** ~~The untagged-fact rate (factual claims with no cited Record ÷ factual claims)~~ **Amendment 1c:** the ungrounded-fact rate (factual claims, found by a blinded extractor, that no Record in the item's evidence supports ÷ factual claims; **Amendment 1d:** world facts only, not the writer's own states, plans, availability or opinions) of A3's replies on the frozen set has a 95% upper bound ≤ 5% (decision D1; Korn-Graubard interval, Holm-adjusted decision). | Upper bound > 5% |
| H2b | S | Claim-check precision (flagged claims that a human grader agrees are ungrounded) has a 95% lower bound ≥ .90 (Amendment 1c: Korn-Graubard interval). | Lower bound < .90 |
| H3a | P | **Memory QA with abstention.** On must-abstain items, the Twin abstains correctly more often than the persona-prompt arm (A1, no retrieval). Paired, McNemar. | Adjusted p ≥ .05 or difference ≤ 0 |
| H3b | S | On answerable items the Twin is not worse than retrieval-without-style (A2) by more than 5 pp (non-inferiority: style must not cost facts). | Lower bound of difference < −5 pp |
| H3c | S | Estimation, not a test: answerable accuracy and abstention precision/recall, each ±5 pp. | n/a |
| H4 | S | **Style register.** Per relationship stratum, raters pick the Twin's reply over A2's as "more like the Owner writing to this person" in > 50% of pairs. | Per-stratum adjusted p ≥ .05; pooled estimate ≤ 50% |
| H5 | P | **Decisions.** Normalised accuracy (Twin accuracy ÷ Owner test-retest agreement, as in [S9]) on held-out decisions has a one-sided 95% lower bound ≥ 0.75 (decision D2). | Lower bound < 0.75 |
| H5b | S | Twin beats A0 and the majority class on the same decisions (paired). | Adjusted p ≥ .05 |
| H6a | S | **Adapters (ADR 0006).** The best non-weight adapter (profile or reranker) beats persona + retrieval (A2-decisions baseline) on held-out decisions by ≥ 5 pp. | Adjusted p ≥ .05 |
| H6b | S | The weight-level DPO/KTO adapter does **not** beat the best non-weight adapter (ADR 0001's prediction). | DPO significantly better (one-sided) |
| H7 | S | ~~Opus 5.5 generation is detected less often than Sonnet 5.5.~~ **Restated (Amendment 1; A3s no longer exists), confirmed by the Owner (Amendment 1b):** A3o (Opus 5.5 generating) and A3 (fine-tuned 4B generating) differ in detection rate, **two-sided** (no direction is registered: no source says which is harder to detect). | Adjusted p ≥ .05 |
| H8 | S | **Familiarity (Amendment 1, item 1).** Stranger accuracy on A0 and on A3 differs from 50%, and differs from Grantees' accuracy on the same Owner-written opinion prompts; both **two-sided**. A stranger accuracy below 50% is a result, not a failed test. | Adjusted two-sided p ≥ .05. No power analysis (at least 6 strangers; §4) |

**D1 (H2a threshold), decided 2026-12-18.** An untagged-fact rate (since Amendment 1c, the ungrounded-fact rate) of at most 5% of factual claims passes. A tight bound costs more claims to grade; the project's "dodge in character" rule (ticket #41) is why the Twin should rarely assert ungrounded facts. [Guessing] that 5% is achievable: no pilot number exists.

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
| A3 | Full Twin (retrieval + As-of filter + Self-model brief + style pool + claim checker) with the **fine-tuned 4B open model generating**: the EXP-001 winner (Qwen3-4B-Base on a tie) with the SFT style LoRA. Generated offline on the Owner's laptop (old: Opus 5.5 generating; Amendment 1) |
| A3o | The same pipeline with Opus 5.5 generating: the configuration friends chat with live (laadtushar/splinter#65). Replaces A3s (A3 with Sonnet 5.5). 30 trials per Grantee, as A3s had. Adopted by the drafter (Amendment 1), confirmed by the Owner (Amendment 1b) |
| B1–B3 | A3 (as redefined) plus one ADR 0006 adapter: learned profile, inference-time reranker, weight-level DPO/KTO. Decisions only. B3 is a second training stage on A3's 4B model (Amendment 1) |
| C | Control, if data allow: two real Owner replies from different times, as in `paper-method.md` §5 [Guessing] on whether enough such pairs exist |

Baselines A0/A1/A2 follow `paper-method.md` §5; the A3 generator is trained, so "one sampled reply per item" holds for A3 with the adapter, seed and decoding fixed in an addendum before generation (§7); Funhouse Mirrors found twins barely beat a base model (r = 0.20) [S9], so A0 is the load-bearing baseline.

**Randomization.** Within each rater, each prompt is assigned to one arm by stratified block randomization (blocks over arm × relationship stratum), from a seeded PRNG; the seed is committed with the manifest. A rater never sees the same prompt twice. Left/right position is balanced 50/50 within rater × arm blocks.

**Blinding.** Raters see "one real, one AI-written" with no arm label. Replies are shown unedited (no length or format normalisation) and in one fixed UI. No per-trial feedback is shown, so raters cannot learn the Twin's tells. Analysts see arm as coded labels until the analysis script is committed. The Owner built the Twin and cannot be blind; state this [Certain]. Rater data is collected and held by a third party, per FR-8.5.

**Counterbalancing in pairwise tasks.** Position balanced as above; arm order in style pairs (Twin vs A2) balanced; session order of arms rotated by a Latin square over raters. LLM judges show position bias [S10], so they are secondary and calibrated against human labels (Krippendorff's α, §5) [Certain].

**D4 (who rates what), decided 2026-12-18.** Third-party text must not be shown (`paper-method.md` §3), and prompts in discrimination trials are Counterpart messages. So each of the 9 Grantees rates only prompts from **their own** conversation with the Owner (they consented), and at least 6 strangers rate Owner-written prompts. Third-party text is never shown across Grantees. This nests items within raters, which the power runs assume. Cost: each Grantee needs about 190 usable post-T exchanges (old: 170; Amendment 1) in their own conversation; a Grantee with fewer is reported as having fewer trials, and nothing is borrowed from another Grantee's conversation.

**D5 (raters), decided 2026-12-18; trial counts and the stranger test amended 2026-12-19 (Amendment 1).** Primary raters: the 9 Grantees, **about 190 trials each (old: 170)**: **50 each for A0 and A3 (old: 40 → 50)**, 30 each for A1, A2 and A3o (old A3s; same count), two sessions. Every forced-choice trial is followed by a 1–5 confidence rating, and each Grantee also does the ranking subtask (§3). Before the first trial each rater answers the two covariate questions (Amendment 1, item 3). Second group: at least 6 strangers on Owner-written prompts, for the familiarity contrast (FR-8.5), tested **two-sided** (H8); their trial counts were never stated and Amendment 1 does not set them [flagged]. With k = 9 and heterogeneous raters, H1 is powered only for large contrasts (§4).

### Comparison with prior protocols

[V] for every cell in the ITT, IMPersona and PTT-Lab columns (full text of all three read 2026-12-19; PTT-Lab is a short platform paper that reports no results).

| | **Ours (this registration)** | **ITT** 2603.01289 | **IMPersona** 2504.04332 | **PTT-Lab** 2612.06886 |
|---|---|---|---|---|
| Task | Forced choice: one real Owner reply vs one arm's reply to the same prompt, plus a 1–5 confidence rating per trial; ranking subtask on 60 opinion prompts (Amendment 1) | Rank a shuffled pool: real reply plus five systems' replies, by plausibility | Live 3-minute chat; then 7-point humanness rating and a human/AI call | A/B: pick the authentic text; confidence 1–5 |
| Judges | 9 Grantees (friends) rating their own conversation; at least 6 strangers on Owner-written prompts | 7 acquaintances (3+ years' friendship, no immediate relatives); 5 strangers given a basic profile | 114 participants with varying familiarity, 12 imitated people | Not stated in the text I read |
| Items | About 190 trials per Grantee (old 170; about 1,700 in all, old about 1,500); a pool of at least 800 prompts | 60 prompts (30 daily chat, 30 opinion) | Over 1,000 conversations; 120 prompts; 48–111 conversations per system | 21 authors; three granularities, three exposure levels |
| Metric | Accuracy, d′, rater-level paired t; TOST; mixed-effects logistic as estimation; confidence ROC; share ranked first on the ranking subtask (Amendment 1) | Selection rate (share ranked first); post hoc one-sided binomial tests on rank differences | Pass rate (judged human); regression with p-values | Accuracy and confidence, stratified (no results reported) |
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
| **Style pairwise** | Prompt = a real Counterpart message; reference = the Owner's real reply. Planned pool of ≥ 800 prompts overall, so each Grantee's own ~190 trials (old ~170; Amendment 1) exist after exclusions | Ecological; the only way to test "indistinguishable from what they actually wrote" |
| **Opinion** | 60 fresh Owner-written answers to opinion prompts, for the stranger arm, for human-vs-Twin discrimination and for the ranking subtask (real answer + A0, A2, A3 replies; Amendment 1) | No real reply exists; freshly written, so labelled as its own stratum |
| **Decision vignettes** | 150–200 vignettes, answered by the Owner twice ≥ 14 days apart, plus every real Decision logged after T | Test-retest ceiling [S9]; real decisions are few, so vignettes carry the n |

**Sampling from post-T Records.** Seeded random sample, stratified by relationship class × channel × style pool (Grantee's own, channel top-up, casual-chat), proportional allocation with a floor of 20 items per non-empty cell; cells below 20 are pooled upward and reported. [Likely] reasonable: stratifying lowers variance when strata differ in difficulty; the floor keeps H4's per-stratum tests meaningful.

**Reference answers.** Real replies where they exist (voice, style); Owner-written only for opinions and vignettes; never pooled in one analysis. Reason: a deliberately written answer is a different style from an off-the-cuff one, so mixing would confound detection with source. **D6, adopted default (the Owner did not make an explicit choice; 2026-12-18).** Reference answers are the Owner's real replies for voice and style, and Owner-written answers for opinions and vignettes.

**Exclusions** (applied before sampling, counted per rule): empty and media-only messages (~16% of Records per map #35); anything Vault-tagged or whose support requires Vault text; Counterparts with consent status *none* (status *context-only*: usable as model context, never shown); replies that quote a third party; replies under 3 tokens or reaction-only (planned default; the alternative is to keep and report them separately); Owner-correction Records created from the review queue (they could carry answers into retrieval).

**Storage and guard.** (1) A manifest lists per item: kind, strata, Record `content_hash` ids, arm-assignment seed. It is private. (2) The pre-registration publishes only the **sha256 of the canonical manifest** (sorted keys, UTF-8). Do not publish row hashes: short messages are guessable. [Certain] by construction. (3) A mandatory predicate (a database view) removes manifest ids, and the exchange units containing the item's reply, from retrieval, preference export, style pools and Self-model extraction. The guard is implemented in `FrozenTestSet`: the manifest stores, per item, the other Records of the retrieval exchange unit that contains it (`context_ids`), and `exclude()` drops items and those neighbours, so leakage through neighbouring messages is guarded (2026-12-18). (4) Tuning, prompt development, adapter training and the DPO export read only `event_date < T` and not manifest ids. The evaluation index is a separate read-only build that includes post-T Records, since memory QA needs them, with As-of filtering per item. (5) CI tests extend `frozen_test_set_hash` and `no_post_T_leak`: a planted canary item must never appear in any retrieval trace or export.

**Choosing T by rule, not by value.** Counts are not content. **D7 (decided 2026-12-18).** T is chosen by a rule applied to counts only: **the latest month boundary that meets every stratum's item floor (above) with at least 3 months of data after T.** **Clarification, made 2026-12-18 before registration:** the floor applies to the groups present after T, after cells below the floor are pooled upward as in "Sampling from post-T Records" (style pool, then channel, within a relationship class; never across classes). A stratum or class with no Records after T does not count, and a rare cell that pools into a larger group of its class does not block T; T fails only if a whole relationship class has fewer than the floor after T. **Required classes (Owner decision, 2026-12-18, made after a counts-only dry run on the current data showed that the rule above lets a late T drop every friend chat):** five relationship classes are registered as required, so each must have at least the floor after T even where that pushes T earlier: friends one-to-one, friend group chats, professional (LinkedIn), work (call transcripts, Owner lines only) and the Owner's own writing. Any other class joins only if present. The dry run looked at counts only; no text and no sample were drawn. `choose_t` and the sampler share one pooling function. The rule is registered before the full exports arrive; T itself, the counts and the manifest sha256 go in a dated freeze addendum. Whether OSF lets a registration be amended, or needs a second linked registration, I did not verify [Guessing]; plan for a second, linked registration.

## 4. Power analysis

Script: `docs/research/preregistration/power.py`, output `power-output.txt` (numpy 2.x, scipy 1.18, statsmodels 0.15; fixed seed; 1,500 simulations per cell; grid step 10–20 trials). **Amendment 1 (2026-12-19):** the allocation rose to 50 trials per rater per arm; `power_amendment1.py` (output `power_amendment1-output.txt`) reuses this simulator unchanged at 5,000 simulations per cell and seed 20261219. Results are in the table's last two arm-contrast rows and in the amendment section. The grid-minimum rows below are from the earlier run and are not rerun.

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
| | **Amendment 1:** A0 .75 vs Twin .60, at the fixed allocation | 50 trials/rater/arm, k=9, 5,000 sims | **power .912** (at 40: .879) |
| | **Amendment 1:** IMPersona-implied A0 .80 vs Twin .68 | same | **power .838** (at 40: .799) |
| Voice, equivalence ±10 pp (H1b) | true 50% | TOST α .05 | k=9: 120/rater; k=15: 30; k=25: 20. True 55%: k=25: 80; k<25 unreachable |
| Memory QA, ±5 pp (95% Wilson) | accuracy .5 / .7 / .8 / .9 | | 381 / 320 / 245 / 141 items; with clustering ×1.3: 496 / 416 / 319 / 184 |
| | ±7.5 pp | | 167 (p .5), 107 (p .8) |
| Two arms, paired accuracy (exact McNemar, power .8) | 5 pp difference | 20% / 30% discordant pairs | α .05: **658 / 975**; α .0125: 919 / 1,369 |
| | 10 pp difference | same | α .05: **168 / 249**; α .0125: 229 / 344 |
| Test-retest agreement (two waves ≈ 2 weeks apart) | ±7.5 pp at 80% | 95% Wilson | 107 vignettes; ±5 pp: 245. Half-width at n=100: 7.8 pp; n=150: 6.4; n=200: 5.5; n=300: 4.5 |
| Normalised accuracy (H5) | .875 | n decisions = n vignettes | ±0.115 at 150; ±0.082 at 300 (delta method) |

**Reading the table [Likely].** (1) Rater count matters more than trials per rater: with k=5 even unlimited trials cannot reach 80% power for a 60% accuracy, because rater-to-rater spread sets a floor. (2) With nine friends, H1 is powered for a large contrast (A0 .75 vs Twin .60, 30/rater/arm; the plan allocates 50, old 40: Amendment 1) but not for a 10 pp one (280). Nine friends alone also cannot confirm a Twin accuracy of 60% against chance within Holm. (3) Adapter comparisons (H6) need about 170–250 decision items for 10 pp and 660–975 for 5 pp: the vignette bank cannot settle small differences, so H6 is labelled secondary and reported with CIs. (4) If the Owner can give only ~100 vignettes, H5 has a half-width near ±.14.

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
- **Twin at .60** is at the optimistic end of what the best published systems reach (.64 to .69 from ITT's and IMPersona's best hybrids), and those fine-tuned 7B and 8B models on years of one person's chat. If A3 had no weight-level style layer, ITT's retrieval-only arms (proxy .75–.88 for acquaintances) suggested a Twin nearer .70 than .60 [Guessing: a rough proxy, different model sizes], which would shrink the H1 contrast to the 5 to 10 pp range that §4's table says nine friends cannot confirm (A0 .70 vs Twin .60: 280 trials per rater per arm). That risk was why proposal 5 was made. **Amendment 1 adopts it:** A3 now has the SFT style LoRA, as ITT's best systems did (their models were 7B and 8B; ours is 4B, so the match is partial) [Guessing that this moves the Twin toward .60]. The planning risk is reduced, not removed, and it is not a reason to change H1.
- **Power at the allocation of the earlier draft** (40 trials per rater per arm, k = 9): .90 for the planning contrast (A0 .75 vs Twin .60) and .81 for the IMPersona-implied contrast (.80 vs .68), one run of 1,500 simulations each; a rerun with 5,000 simulations gives .879 and .799. **Amendment 1 (50 trials per rater per arm, k = 9, 5,000 simulations, seed 20261219): .912 and .838**, so both contrasts are above .80 [V: `power_amendment1-output.txt`]. This is power for the simulated accuracies, which are planning values, not for A3 as now built.
- **Strangers** (ITT) rated the real reply lowest, so a below-chance stranger accuracy is plausible and a one-directional stranger test would miss it. Amendment 1 registers the stranger contrast two-sided (H8). No power analysis is run for it: at least 6 strangers is fewer than k=9, which already needs 280 trials per rater per arm for a 10 pp contrast, so H8 is reported with CIs [Likely].

## 5. Analysis plan

**Statistical models.**
- *Voice (H1, H1b, H4, H7).* Estimation model: mixed-effects logistic, `correct ~ arm + position + (1 | rater/item)`; maximal random effects justified by the design, simplified only in a fixed order (drop correlations, then slopes; never intercepts) [S12]. **Confirmatory test:** paired t on per-rater accuracy differences (matches the power runs and is valid with few clusters). If it and the model's Wald test disagree on rejection, the t test decides and both are reported. [Likely]: a GLMM Wald z with k=9 clusters is anticonservative; I did not simulate its size.
- *Stranger contrast (H8; Amendment 1).* Two-sided throughout. Per arm (A0, A3): strangers' per-rater accuracy against 50% (one-sample t on rater accuracies), and strangers against Grantees on the shared Owner-written opinion prompts (Welch t on rater accuracies). Accuracy below 50% is reported as a result in its own direction, with the share of strangers who chose the real reply less than half the time.
- *Confidence (secondary; Amendment 1).* After each choice the rater gives 1–5 confidence in that choice. Each trial becomes a signed score (confidence 1–5 for "real is on the left", the negative for "real is on the right", ranked into ten levels); sweeping the criterion over those levels gives a per-rater ROC and AUC per arm [Likely: standard 2AFC confidence ROC, not simulated here]. Report AUC for A0 and A3, their paired difference with a rater-level CI, and mean confidence on correct and incorrect trials. H1 stays on accuracy; confidence never replaces it.
- *Covariates (exploratory; Amendment 1).* Per rater, texting frequency (1–7) and AI familiarity (1–7) against per-rater accuracy: Spearman correlations with CIs, as IMPersona reported (S16). With k = 9 Grantees plus strangers these are descriptive; no p-value from them enters any family.
- *Ranking subtask (secondary; Amendment 1).* For each of the 60 opinion prompts a rater ranks the real answer and the A0, A2 and A3 replies. Report the share of prompts where the real answer is ranked first (chance .25 with four items), per rater group, with a cluster bootstrap over raters and prompts; also mean rank per arm. Pairwise tests on rank differences are exploratory, since ITT's post hoc binomial tests on pooled ranks are the weakness §2 notes.
- *Signal detection.* Per rater, d′ = √2·z(accuracy) with a 1/(2n) correction at 0 or 1; position bias reported as the share of "left" choices.
- *Memory and abstention.* Wilson CIs; exact McNemar for arm pairs; cluster bootstrap over source exchange.
- *Grounding.* **Amendment 1c:** H2a and H2b use the Korn-Graubard interval with replies as clusters; the two-grader plan below validates the blinded extractor and judge (and scores H2a only if they fail the gate). Original: Rate and CI from a cluster bootstrap over replies; two graders, Krippendorff's α on a 20% double-coded subsample (α ≥ .80 reliable, .667–.80 tentative; Krippendorff's conventions, [S13] not re-read) [Likely]. Items with third-party text are graded by the Owner only.
- *Decisions.* Twin accuracy = mean agreement with the Owner's wave-1 and wave-2 answers; retest = wave-1 vs wave-2 agreement; normalised = ratio, CI by block bootstrap over vignettes (`evaluation/design.md`). Adapters: exact McNemar on identical items, log loss and calibration as secondary.

**Multiple comparisons: Holm** [S14]. Primary family {H1, H2a, H3a, H5}, familywise α .05, m=4. Secondary family {H1b, H2b, H3b, H4 per stratum plus pooled, H5b, H6a, H6b, H7, H8, the confidence AUC contrast, and the ranking share ranked first (A3 vs A0 mean rank)} corrected separately; no claim in the abstract may rest on a secondary result. Unadjusted p-values are also reported [Certain on the procedure].

**Inference criteria.** α .05; one-sided where a direction is stated, two-sided otherwise; equivalence by TOST at 90% CI [S4]. Effects are reported with CIs; no p-value stands alone.

**Stopping rules** (template field "Starting and stopping rules" [S1]). Fixed samples, no interim looks, no optional stopping. Pilot items for UI checks come from pre-T data and are discarded. Rating stops when each Grantee reaches their assigned trial count (about 190; Amendment 1) or withdraws. The manifest is never extended after the freeze.

**Exclusions and missing data.** Data exclusions are the §3 rules, applied before sampling. Rater trials are analysed as completed (the mixed model tolerates imbalance); the confirmatory t test uses raters with ≥ 20 completed trials in each primary arm; a sensitivity run drops raters failing the attention checks. A Twin dodge counts as the arm's reply (production path, intention-to-treat); a no-dodge sensitivity run is reported. If a Grantee withdraws, their data is erased and the analysis proceeds on the rest; report k. No imputation.

**Confirmatory vs exploratory.** Confirmatory: H1, H2a, H3a, H5 only. Pre-registered secondary: the rest of the table. Exploratory and labelled as such: the texting-frequency and AI-familiarity covariates, the AutoScientist Owner-only style run (item 7), per-pool style results, distortion (variance ratio, hyper-rationality), calibration (ECE), VIBE-style probe, retrieval comparison, LLM-judge agreement, leak-flag rates, diary analyses. Per the template, every planned analysis is reported, and any extra analysis is "clearly distinguished ... as unplanned" [S1] [Certain].

**Deviations policy.** Every deviation goes in a dated `deviations.md` committed before the affected analysis is unblinded, with reason and effect. Minor (software version, a model fit that will not converge and follows the fixed fallback order) are listed in the paper. Major (changing a primary outcome, the 5% or 0.75 thresholds, a margin, the manifest, or the arms after any outcome is seen) require a new registration, and the original results are still reported.

## 6. Threats to validity and the N=1 framing

- **N=1.** One Owner, nine friends: inference is to this Owner's future messages (items are a stratified random draw from a finite post-T population) and to raters like these. No population claim [Certain]. The paper-method plan v2 (N≈5–12 Owners) is the generalisation route. Precedent: autobiographical design (Neustaedter & Sengers, DIS 2012), its tensions (Desjardins & Ball, DIS 2018), Rapp 2018, and the checklist reviewers will use (Kaltenhauser et al., CHI 2024), all in `paper-method.md` §2 [from that file; not re-read]. Closest discrimination precedent: experts on Dennett "succeeded 51% of the time, above the chance rate of 20%" (four decoys) [S8]; note the design differences (their decoy count, our pairs).
- **Builder = subject = beneficiary.** Disclosed (`paper-method.md` §2.6). Mitigation: blinding of analysts, third-party rater data, hashed freeze.
- **Raters are the Grantees**, who have chatted with the Twin and may know its tells, and who face social pressure. Mitigation: stranger arm, no trial feedback, anonymous ratings.
- **A3 depends on a trained model (Amendments 1 and 1b).** Every primary hypothesis waits on EXP-001 and the final SFT run; a slip delays rating rather than switching arms (Amendment 1b, item 4). A 4B model may also do worse than Opus on the decision and fact hypotheses (H3, H5) [Guessing]; that is the registered test, not a reason to swap arms after the fact. A LoRA trained on the Owner's replies to many Counterparts could reproduce their content: only Records every Grant may see are used, the canary and membership audits (`training-protocol.md` §6) gate it, and outputs rated by a Grantee come from that Grantee's own prompts (D4).
- **Rater heterogeneity with k=9** (power §4); **LLM-judge bias** [S10]; **reference reply is one sample** of what the Owner might say, so even a perfect Twin is detectable at some rate (control C addresses it where possible).
- **Leakage.** Retrieval units contain neighbouring text; the guard in §3 removes them. Base-model pretraining cannot contain private chats [Likely].
- **Temporal drift.** The Owner's style after T may shift; the post-T design measures exactly this, and the ceiling arm C helps interpret it.
- **Ethics.** Third-party text never shown across Grantees (D4); Grantee consent names study use. The independent ethics opinion runs in parallel with the first Grantee chats (ticket 44), so a reviewer may note that the study had already begun; this is a stated limitation. Routes: `ethics-review-routes.md`; summary: `paper-method.md` §3.
- **Retention.** The study ends on **31 Dec 2028**. Grantee Transcripts are kept until the Grantee withdraws or the study ends, whichever is first. Withdrawal erases that Grantee's Transcripts and ratings (§5, exclusions and missing data).

### Proposed changes for the Owner (open; items 1 to 6 of the earlier list were adopted in Amendment 1)

Each is a change to registered text or design that the Owner has not decided. Evidence is in §2 and §4. Numbers 1 to 6 are retired (adopted 2026-12-19: stranger two-sided, confidence, ranking, covariates, A3 with the LoRA, 50 trials); 7 keeps its number.

7. **Not recommended:** an IMPersona-style live blind chat. It needs the partner not to be disclosed as an AI, which conflicts with this study's disclosed design and consent.
8. **Resolved by Amendment 1b (A3 for all; seed rule adopted), except the H6a baseline generator.** Original text: **Which arm "Twin" means outside voice.** Amendment 1 changed A3's generator, but H2a, H2b, H3a to H3c, H5, H5b and H6 were written for the production-path Twin (Opus 5.5). Drafter's default: they use **A3o** (deployed configuration; their registered substance is unchanged); H1, H1b, H4 use A3. The alternative is A3 (4B) for all, which would likely lower H5 and H3 results [Guessing]. Also open: which seed's adapter generates A3 (proposal: the seed with best pre-T validation score, fixed in the addendum, never chosen on post-T data), and the baseline generator for H6a.
9. **Resolved by Amendment 1b (A3o vs A3, two-sided, kept).** Original text: **H7** (Opus vs Sonnet) lost its Sonnet arm. Drafter restated it as A3o vs A3, two-sided. The Owner may prefer to drop it.
10. **Stranger trial counts and session length (open).** Who ranks is resolved by Amendment 1b: every rater. Stranger trial counts and session length remain unstated.

## 7. Timeline

Dates are relative: T and the exports have no dates yet [Guessing]. **Amendment 1 changes steps 3, 4 and 5 and adds 4b.**

1. **Now:** D1 to D7 are recorded (2026-12-18) and Amendment 1 (2026-12-19); the plan, including the T rule, is posted on OSF with the sha256 of this file before the full exports arrive. The post-T test set has not been selected and has not been looked at; the corpus itself has been observed (D3).
2. **After the December Instagram and Google Takeout imports:** counts-only stratum report; T chosen by rule D7.
3. **Freeze addendum (before any tuning):** T, counts, manifest sha256, seeds, arm configs (git SHA, model ids, prompt hashes). This must follow step 1. Amendment 1: A3's adapter does not exist yet, so the addendum fixes the training recipe, the data rule (Records every Grant may see, Vault excluded, `event_date < T`, no manifest ids) and the laptop SFT run as the one that defines A3.
4. **Tuning and adapter training** on pre-T data only; every pipeline version scored on the same frozen set. **Amendment 1: EXP-001, then the final SFT run with its seeds, are now on H1's critical path; Amendment 1b puts them on every primary hypothesis's path** (training-protocol estimates days of laptop time).
4b. **A3 addendum (Amendment 1):** adapter sha256, base model revision, seed, decoding settings, written before any post-T prompt is generated. Then A3's items are generated offline on the Owner's laptop for the frozen prompts (A0, A1, A2, A3o are generated as before).
5. **Vignette wave 1; wave 2 at ≥ 14 days.** **Rating sessions** (about 190 trials per Grantee, confidence ratings, ranking subtask for every rater; no earlier than step 4b, and delayed, never re-armed, if 4b slips: Amendment 1b). **Analysis** after the script is committed; results then unblinded.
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
- **S16** Shi et al., *IMPersona: Evaluating Individual Level LM Impersonation*, https://arxiv.org/abs/2504.04332 (full text read 2026-12-19): Table 1 and protocol (3-minute chats, 114 participants, 12 people). Amendment 1: the participant questionnaire (Table 2, appendix) and Figure 4 text on texting frequency and AI experience were read again 2026-12-19 from the arXiv PDF [V].
- **S17** Miao et al., *PTT-Lab: A Platform for Multi-Granularity Personalized Turing Tests*, https://arxiv.org/abs/2612.06886 (full text read 2026-12-19): "distinguished through blinded comparison"; no results reported.
- **S18** Ng et al., *How Well Can LLMs Echo Us? Evaluating AI Chatbots' Role-Play Ability with ECHO*, https://arxiv.org/abs/2404.13957 (abstract read 2026-12-19).
- **S19** Wellyanto et al., *The Personal Imitation Game*, https://arxiv.org/abs/2611.24888 (abstract read 2026-12-19): "neither rate is distinguishable from chance at this sample size".
- **S20** Korn & Graubard, *Confidence intervals for proportions with small expected number of positive counts estimated from survey data*, Survey Methodology 24(2):193–201, 1998, https://www150.statcan.gc.ca/n1/en/catalogue/12-001-X19980024356 (abstract read 2026-12-19): "We propose a simple modification of the binomial intervals to be used in this situation"; the CDC NHANES tutorial (https://wwwn.cdc.gov/nchs/nhanes/tutorials/reliabilityofestimates.aspx, read 2026-12-19) describes it as Clopper-Pearson with the effective sample size substituted.
