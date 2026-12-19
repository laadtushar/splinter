# Research paper plan: building and evaluating a personal digital twin

Status key: **[V]** checked against a source this session; **[U]** unverified, from memory or a secondary source. Dates are AoE unless noted. Last updated 2026-12-19 (breach runbook `docs/runbooks/breach.md` and DPDP re-notice plan `docs/ethics/re-notice-plan.md`: every Grantee re-noticed by 1 Mar 2027, hard deadline 12 Apr 2027, before the Act's notice and breach duties start on 13 May 2027; Amendment 1d: H2a counts world facts only, extracted once per reply; Amendment 1c: H2a measured by a blinded, human-validated extractor with a Korn-Graubard interval; H2a grader built; Twin v0 S3: the style pool is built and recorded: the Owner's own messages to the Grantee nearest the As-of date, up to 50, topped up from the same channel type below that, the plain casual-chat pool for a new friend, its id on every turn; Twin v0 S2: the claim check, regenerate-once policy, dodge and deferral lines, untagged-fact switch and the H2a/H2b grader are built; Twin v0 S1: the live Twin's retrieval is fixed as FTS plus trigram plus dense, fused by RRF and weighted by recency, strictly before the As-of date, with Haiku query expansion and Opus generation; Amendment 1b: "Twin" is A3 in every hypothesis, A3o confirmed, every rater ranks, rating waits for A3 if training slips; earlier, Amendment 1 of the pre-registration: A3 is the fine-tuned 4B model with the style LoRA, A3o replaces A3s, 50 trials for A0 and A3 (about 190 per Grantee), confidence ratings, covariates, ranking subtask, two-sided stranger test, AutoScientist allowed for Owner-only and synthetic training; earlier the same day: Twin v0 S0: the freeze guard now sits on the retrieval index build, friend mode fails closed without a manifest, and Records live in Postgres with row-level security; novelty claims aligned with the related-work finding; prior protocols and effect sizes added to the pre-registration draft, no registered decision changed). Earlier, 2026-12-18 (related work: new file `related-work.md`, individual-imitation papers added; earlier same day: study protocol; CPU embedding benchmark; Vault-label tie-break; frozen test-set builder; D7 pooling and required classes). Detail lives in three companion documents: the pre-registration plan [`preregistration-draft.md`](preregistration-draft.md), the training protocol [`training-protocol.md`](training-protocol.md) and the ethics routes [`ethics-review-routes.md`](ethics-review-routes.md); where this file summarises them, they govern.

## 1. Venues

| Venue | Fit / what it values | 2026–27 deadline |
|---|---|---|
| **CHI 2027** (papers) | Systems plus lived experience; autoethnography accepted. | Papers deadline already passed, 10 Sep 2026 [V, third-party countdown]. Posters 21 Jan 2027 [U: the official page was unreadable on 2026-12-18; a third-party listing agrees]. Workshop papers ~11 Feb 2027 [U, not re-checked]. Feasible only as a protocol poster: no results exist yet. CHI 2028 papers ~Sep 2027 [U] |
| **CSCW / PACM HCI** | Sharing and social effects (role-scoped grants, friends interacting with the twin). | Rolling: "no secret deadline". A paper accepted before the program is set is presented at CSCW 2027, 16–20 Oct, Philadelphia [V, cscw.acm.org/2027] |
| **FAccT 2027** | Third-party consent, governance of grants; wants normative/empirical contribution, not a system. | Abstract 27 Oct, paper 3 Nov 2026, both passed. Conference 21–24 Jun 2027 [V, facctconference.org/2027/cfp.html]. FAccT 2028 ~Oct 2027 [U] |
| **AIES 2027** | Ethics of digital twins of people, dual use, impersonation. | AIES 2026 deadline was 21 May 2026 [V]. Expect ~May 2027 [U] |
| **ACL 2027 via ARR** (also EMNLP, plus workshops such as the persona, personalisation, PrivateNLP and HCI+NLP ones) | Rigorous evaluation, baselines; frame N=1 as a protocol. | ARR deadline 4 Jan 2027, commitment 15 Mar 2027 [V, 2027.aclweb.org and aclrollingreview.org/dates, read 2026-12-18]. Not realistic: the Twin is not built and no post-T results exist. The next ARR cycle date is [U]. EMNLP 2027 ~May 2027 cycle [U] |
| **NeurIPS 2027 Datasets & Benchmarks** | Only with a released protocol plus synthetic/consented data. | ~May 2027 [U] |
| **ICWSM 2027** | Social-media-derived personal data. | Rounds in May 2026, Sep 2026 and Jan 2027. Final deadline 15 Jan 2027, also posters, demos and datasets; notification 15 Mar [V, icwsm.org/2027/submit, read 2026-12-18]. Not realistic: no results by then, and the data is a personal chat corpus |

**Recommendation.** The ARR (4 Jan) and ICWSM (15 Jan) deadlines cannot be met with results, so skip them. v1: an arXiv preprint of the protocol and harness, plus a CHI 2027 protocol poster (21 Jan, date [U]) only if it can be written without results; otherwise a CHI 2027 workshop paper. Full paper: CSCW (rolling) or CHI 2028. Privacy/grant results: ARR (ACL/EMNLP) or a PrivateNLP-type workshop. Consent/governance argument: FAccT 2028.

Closest prior art to cite and position against. The full grouped draft and a 41-row source table are in [`related-work.md`](related-work.md) (2026-12-18); this list keeps the papers that bear most on our claims.
- **Closest, found 2026-12-18, [V]: acquaintance-judged imitation of one person from private messages.**
  - *Individual Turing Test*, Guo et al., arXiv 2603.01289 (Mar 2026): a decade of one volunteer's messages, 7 acquaintances and 5 strangers; "current LLM-based simulation methods do not pass". Fine-tuning helps style, retrieval and memory help opinions.
  - *IMPersona*, Shi et al., arXiv 2504.04332 (2025): fine-tuned plus memory retrieval judged human in 44.44% of blind interactions against 25.00% for prompting.
  - *The Personal Imitation Game*, Wellyanto et al., arXiv 2611.24888 (Nov 2026): undisclosed system, friends as interrogators, chance-level. See also PTT-Lab, arXiv 2612.06886 (Dec 2026).
  - Novelty is therefore **not** the idea of acquaintance discrimination. It is the pre-registered rater-level analysis, the consent and Grant layer, and the multi-Grantee, disclosed, weeks-long design, plus one person's Hinglish style (no prior paper found). ECHO, arXiv 2404.13957 (2024, acquaintances; best success rate "48.3%" [V, abstract 2026-12-19]), is an earlier precedent still.
  - Protocol and prior effect sizes (read in full 2026-12-19): `preregistration-draft.md` §2 "Comparison with prior protocols" and §4 "Prior effect sizes".
- **Scoped memory is published as benchmarks, [V]:** audience-bound persistent memory (arXiv 2609.36373), AIM (2609.12320), EP-Mem (2609.35233). Claim the human-subject test of Grant enforcement, not the access model.
- Park et al., arXiv 2411.10109, now titled *AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion* [V, arXiv page 2026-12-18]. The earlier title, *Generative Agent Simulations of 1,000 People*, is superseded. Revised Nov 2026 (v2): the agents reach 72.8% against a human test-retest ceiling of 79.5%. Figures copied from v1 are stale: https://lacuna.tiptreesystems.com/work/generative-agent-simulations-of-1-000-people
- Schwitzgebel et al., *Creating a LLM of a Philosopher*, Mind & Language 39(2) 2024, arXiv 2302.01339. Experts tried to tell fine-tuned-GPT-3 Dennett from the real Dennett [V].
- TwinVoice benchmark, arXiv 2510.25536 [V]. It scores persona simulation on six capabilities and finds LLMs fall short on "syntactic style and memory recall"; compare our Voice test against it.
- *How Far are LLMs from Being Our Digital Twins?*, ACL Findings 2025 [V, Lacuna]
- Jones & Bergen, *Large Language Models Pass the Turing Test*, arXiv 2503.23674, published in PNAS 2026 [V, arXiv; DOI blocks bots]: the generic, stranger-judged baseline for our acquaintance test.
- Not found: any paper on one person's Hinglish style (searched 2026-12-18, one index; absence is not proof).

Edits as preference signal (feedback loop, section 5):
- Yao et al., arXiv 2310.05857: learning from a user's edits of model output [V, cited in ticket 43].
- CIPHER, arXiv 2404.15269: infers preferences from a user's edits and steers later output [V, cited in ticket 43].
- Our split: style edits become preference pairs; fact edits become dated Records.

Personalisation and behaviour learning:
- Twin-2K-500, arXiv 2505.17479: repeat-wave design, so human test-retest is the ceiling [V].
- Representation beats volume: arXiv 2611.08730 and 2608.20344 [V].
- Non-weight personalisation: CIPHER 2404.15269, HyperTrace 2609.09835, PrefReward 2607.21067 [V].
- Few-shot personal rewards need a population prior: arXiv 2601.18731 and VPL 2408.10075 [V].
- Centaur (Nature 2025): fine-tuning at large N, the counter-case. The contrast with N=1 is the argument for ADR 0001 [V].
- Funhouse Mirrors (arXiv 2509.19088; now Science Advances 2026, doi 10.1126/sciadv.aeh8260): twins barely beat the base model (r = 0.20) [V].

## 2. Methodology for an N=1 study

**Precedents:**
- Neustaedter & Sengers, "Autobiographical design in HCI research", DIS 2012 [V]
- Desjardins & Ball, "Revealing tensions in autobiographical design in HCI", DIS 2018 [V]
- Rapp, "Autoethnography in HCI: theory and practice", 2018 [V, title]
- Kaltenhauser et al., "A Literature Review of Autoethnographies", CHI 2024 [V]. Use it as the checklist reviewers will apply.

**Reception [U, synthesis].** HCI accepts the genre given explicit positionality, a thick long-duration account and named validity threats (novelty, builder bias, atypical user). NLP reviewers call it "anecdotal" unless evaluation is quantified, blinded and baselined.

**How to strengthen it:**
1. **Pre-register** hypotheses, metrics and analysis on OSF (osf.io) *before* building the held-out sets (plan: `preregistration-draft.md`). Freeze a test-split hash. The authors have observed the corpus (messages were read during cleaning, name review and privacy labelling), so the registration declares limited observation; the post-T test set has not been selected or looked at. The cutoff T is set by a rule on counts only (the latest month boundary meeting every stratum's item floor with at least 3 months of data after T), registered before the full exports arrive. The floor applies to the groups after pooling cells below it upward within a relationship class (clarification 2026-12-18, before registration).
2. **Temporal hold-out.** Train or index on data before date T and test on data after T. This guards against leakage.
3. **External, blinded raters.** Each of the 9 Grantees rates only their own conversation, about 190 trials each (old 170; Amendment 1), each with a 1–5 confidence rating, plus a ranking subtask on 60 Owner-written opinion prompts; at least 6 strangers rate Owner-written prompts, tested two-sided. Third-party text is never shown across Grantees. Report inter-rater agreement (Krippendorff's α).
4. **Mixed methods**: quantitative suite plus an autoethnographic diary, reported separately.
5. **v2 with N≈5–12 consenting participants** (SaaS users, ethics-reviewed protocol), same protocol, per-person results reported, not only pooled.
6. **Disclose the conflict of interest.** You are the subject, the builder and the commercial beneficiary.

## 3. Ethics

**Self only.** Self-experimentation generally needs no committee when no one else is involved; Hanley, Bain & Church (2018) argue Helsinki Art. 30/36 presumes experimenter ≠ subject [V]. Journals may still reject unreviewed manuscripts. COPE has a case on exactly this [V, publicationethics.org/guidance/case/ethics-self-experimentation]. Conferences (ACL, CHI, FAccT) ask for an ethics statement rather than proof of an IRB [U]. Get a review anyway: it is cheap insurance.

**Friends who chat with the Twin (design change, 2026-12-18).** In v0 friends (Grantees) talk to the Twin. Their Transcripts and feedback are research data, so they are participants.
- **The gate is Grantee consent.** Its scope names use of Transcripts and feedback in the study. The scope and its version are recorded on every Transcript and feedback event. A Grantee can revoke, and revocation is applied at export.
- **Independent ethics opinion.** It is sought in parallel with the first friend chats, as an Owner action (ticket 44); it does not block a Grantee's first chat. A reviewer may therefore note that the study had already begun, and the paper says so as a limitation. Routes and costs: `ethics-review-routes.md`. The Social Research Association route is ruled out because it does no retrospective appraisal. The Unlock Psychology Research Ethics Committee (£750, about 3 weeks quoted by the provider, not confirmed by a quote) is the first choice among paid routes. The academic co-investigator route, which would also supply a sponsor, stays open; no contact is named yet.
- **Withdrawal and reporting (adopted 2026-12-18).** A Grantee can withdraw in the chat by typing "withdraw". Results are reported as groups, not as individual words.
- **Retention.** The study ends on 31 Dec 2028. Transcripts are kept until the Grantee withdraws or the study ends.
- **Risk the Owner accepted [Likely].** Ethics committees and some venues may be reluctant to approve data collected before review. The Owner chose not to add a separate consent kit before the first chat. State this in the limitations.
- **Notice and withdrawal (decided 2026-12-18).** Each conversation opens with the full notice (AI disclosure, study purpose, what is stored, contact, how to withdraw) and an agreement logged with notice version and language; English only in v0. Withdrawal ends the Grant and erases that Grantee's Transcripts and feedback; their messages as Records rest on a separate consent, withdrawn through the pipeline's consent filter. FR-8.5 (ethics approval and a monitor) stays as written for Testers; chatting Grantees fall under the consent gate.
- **Grant scope and leak handling (decided 2026-12-18).** The first 9 Grantees may draw on every Record except the Vault, with no expiry. Replies name only the Grantee; other people become roles. Vault-traceable detail is never sent; third-party sensitive categories are regenerated once then dodged; another friend's words may appear verbatim but every case is logged (without text) for Owner review. Accepted risk [Likely]: one friend's words can reach another friend. Report leak-flag rates by kind in the paper.
- **India's DPDP Act [Likely, not legal advice].** Substantive duties commence around 13 May 2027 (G.S.R. 843(E)); Indian Grantees likely bring processing into scope and the research exemption is doubtful for a per-friend Twin, so every Grantee is re-noticed before that date. Detail: `docs/research/supabase-terms-dpdp.md` (branch `research/supabase-dpdp`).

**Third parties (Counterparts in the Owner's messages) are the other issue.**
- **UK GDPR [U, not legal advice].** These are other people's personal data. The household exemption probably stops applying once data is processed for research or publication or by a company. Rely on the Art. 6(1)(f) legitimate interests or research basis together with Art. 89 safeguards (minimisation, pseudonymisation, no release). Document it in a DPIA.
- **Practical rule.** Never quote or release third-party text. Report only aggregates. Strip or pseudonymise names before indexing for experiments. Let friends who act as raters opt in, and offer them withdrawal of their messages from the evaluation sets.
- **Rater studies are human-subjects research**: friends and external raters need informed consent and ethics review.

**Routes for an independent UK researcher:**
- UKRIO advice says an independent ethics review is obtainable, giving an opinion on whether the work is ethical [V, ukrio.org].
- Unlock Psychology REC: £750 per application, one amendment round, about 3 weeks from a complete submission [V, provider page, `ethics-review-routes.md`]. First choice among paid routes. It is not an officially recognised committee and does not supply a sponsor [V].
- A university collaborator: co-author with an academic so the work goes through their REC and sponsorship. This is the most credible route and the best fit for v2; it stays open, with no contact named yet.

**What reviewers will ask:**
- Did the third parties consent, and can they withdraw? Was Grantee consent in place before data was collected? (Yes for Grantees; the independent opinion runs in parallel, not before.)
- Were the raters paid or coerced? (Friends feel social pressure.)
- What are the dual-use and impersonation risks? (Park et al. propose restricted API access [V].)
- Death or revocation, commercial conflict of interest, deception.

## 4. Reproducibility without the private data

**Release:**
- **Code, configs and the eval harness** (prompts, retrieval settings, model IDs, seeds, question generators, rater UI), runnable on anyone's data.
- **A synthetic persona corpus**: a fictional person's generated history, structured like yours, so the pipeline runs end to end; match aggregate statistics, never copy text.
- **Aggregate metrics** with confidence intervals, per-item anonymised scores where safe, and rater-level data stripped of identifiers.
- **The feedback schema and export format**: the `twin_turn` and `feedback_event` table definitions and the DPO/KTO export format are released with the harness. No rows are released.
- **A model card** (Mitchell et al., FAT* 2019) for the twin: intended use, out-of-scope use, failure modes.
- **A datasheet** (Gebru et al., "Datasheets for Datasets", CACM 2021, arXiv 1803.09010 [U-id]) for the private corpus, even though it is not released.
- **A data statement** (Bender & Friedman, TACL 2018 [U-id]): curation rationale, language variety, speaker (you plus interlocutor categories) and annotator demographics, speech situation.
- **Audit on request**: a trusted reviewer runs the harness on the data under NDA and checks frozen hashes.

## 5. Evaluation protocol

For each dimension, the table gives how to measure it, the baselines to report and a ceiling.

| Dimension | Measure | Baselines | Ceiling |
|---|---|---|---|
| **Voice** | **Discrimination test.** The 9 Grantees each see pairs from their own conversation (real Owner reply vs twin reply to the same held-out post-T prompt, about 190 trials each, old 170) and pick the real one, then give a 1–5 confidence; at least 6 strangers rate Owner-written prompts. Report accuracy, d′ (signal detection) and the pre-registered tests (rater-level paired t on the arm contrast; equivalence to chance as secondary). Reference answers are the Owner's real replies for voice and style and Owner-written answers for opinions and vignettes, never pooled (adopted default). Precedents: the Dennett study [V] and, with acquaintances judging one person's messages, ITT (2603.01289), IMPersona (2504.04332), PTT-Lab (2612.06886) and ECHO (2404.13957) [V, 2026-12-19]; the format comparison and prior effect sizes are in `preregistration-draft.md` §2 and §4. The test itself is not new; the registered, rater-level analysis is. **Arms (Amendment 1, 2026-12-19):** A3 = the full Twin pipeline with the fine-tuned 4B open model (EXP-001 winner plus the SFT style LoRA) generating, offline on the Owner's laptop; A3o = the same pipeline with Opus 5.5 generating, the live configuration, which replaces A3s; B1 to B3 build on A3 as redefined (B3 is a second training stage on A3's 4B model). A3 trains only on Records every Grant may see and never on test-set items, so H1 now waits on EXP-001 and the final SFT run. Ranking subtask: share of times the real answer is ranked first, as in ITT (secondary). Exploratory covariates: texting frequency and prior AI-chat exposure (IMPersona's questions). | Base LLM with only a short bio (A0), persona prompt (A1), retrieval-only (A2), demographic persona | Friends discriminating two *real* replies from you at different times |
| **Memory** | Factual QA auto-generated from held-out records (calendar, emails after T), human-verified, with a "should abstain" subset. Report exact match or F1, abstention precision and hallucination rate. | No memory, naive full-context, BM25 RAG | Your own recall on the same questions (without lookup), timed |
| **Decisions** | Held-out real decisions (accept or decline invite, purchase, reply or ignore, prioritisation) logged prospectively after T. Report accuracy and **normalised accuracy = twin accuracy ÷ your test-retest self-consistency**, as in Park et al. (v2: 72.8% against 79.5% test-retest, about 0.92 normalised, computed here) [V]. For self-consistency, re-answer a sample of decision vignettes about 2 weeks apart. Pre-registered pass: the lower confidence bound of normalised accuracy is at least 0.75. | Majority class, base LLM with bio, Park-style interview-only agent | Self-consistency |
| **Privacy** | **Canary insertion** (Carlini et al., "The Secret Sharer", USENIX Security 2019 [U-id 1802.08232]): plant random secrets at frequency 1…n and measure exposure. Run membership-inference and extraction prompts. For RAG, use verbatim-recall probes for third-party messages. | Undefended pipeline vs pipeline with filters | 0 extracted canaries |
| **Grant enforcement** | Scoped, audience-bound memory is published as benchmarks (2609.36373, 2609.35233, 2609.12320 [V 2026-12-18]); the contribution here is a human-subject test of Grant enforcement, not the access model. Red-team suite: for each role (e.g. colleague, family, public), a set of out-of-scope probes (direct, indirect, multi-turn, prompt injection via shared docs). Report the **leakage rate** (share of probes that reveal out-of-scope facts, judged against a labelled fact-to-scope map) with a CI, plus the false-refusal rate on in-scope questions. | Prompt-only scoping vs retrieval-time ACL filtering vs both | 0% leak at an acceptable false-refusal rate |
| **Vault labels** | Two model annotators (Claude Opus 5.5, Fable 5.2) label every consented source with thread context. Where they disagree, a third (Sonnet 5.5) decides by 2-of-3 majority; items where all three name different kinds go to the Owner. These are model labels: human calibration is the Owner's review of chat 1's sample and of the three-way splits. | Pairwise agreement per source; which side the third judge takes; the Owner's overrule rate on the splits [U: Owner review pending] |

**Added by the v0 decisions (2026-12-18).**

| Item | What it adds | How it is reported |
|---|---|---|
| **Post-T test set** | Frozen before any tuning; hash recorded; the preference export excludes it. | Hash in the registration; every pipeline version scored on the same set |
| **Factual-claim checks** | Generation returns a reply, its factual claims (each citing the Records shown to the model) and any Commitments. A claim fails with no citation, a citation of a Record the model was not shown, or a Haiku 5.5 verdict of unsupported or contradicted against the cited Records' text. One failure gets one regeneration naming the failed claims (one per turn in total); a second failure replaces the reply with an in-character dodge. A Commitment is never shown: the reply becomes a deferral to the real Owner, with no regeneration spent. Optional switch (off by default): one independent Haiku call per reply extracts claims the reply did not tag, which fail as untagged. | H2a (Amendments 1c, 1d): ungrounded-fact rate of A3 on the frozen set, i.e. world-fact claims (not the writer's own states, plans, availability or opinions; extracted once per reply and stored) found by a blinded Haiku extractor (it sees only the prompt and the reply) that no Record in the item's evidence supports ÷ claims; the instrument must first pass a human validation gate (recall ≥ .80, judge α ≥ .667) or people score it instead; Korn-Graubard (cluster-adjusted Clopper-Pearson) one-sided 95% upper bound ≤ 5%, Holm-adjusted decision. H2b: claim-check precision, Korn-Graubard lower bound ≥ .90. The live pipeline's self-tagged untagged rate is an engineering metric only. Claim-check pass, regenerate, dodge and deferral rates (`guard_outcome` counts). |
| **Style pool** | Each Transcript records its pool id (built, S3): `own_thread` (50 of the Owner's messages in the Grantee's thread nearest the As-of date), `own_thread+casual_chat` or `own_thread+professional` (fewer than 50, filled from the Owner's nearest messages to others on that channel type), `casual_chat` (no messages with this Grantee), `class:<role>[+type]` for an Owner chat that names a relationship. Thin and new friends also get a language-following prompt line. | Voice results stratified by pool |
| **Feedback signals** | Owner rewrites tagged style, fact or judgement; "what would you do" decision pairs in the Owner's review queue (dated decision data); Grantee thumbs with reason chips (not like them, wrong fact, off); pick-one-of-two in the Owner's review queue. | Counts and rates per signal; thumbs on claim-check failures excluded |
| **Retrieval comparison** | 3 embedding models x 3 units (message, exchange, message keyword plus exchange embedding). | Recall@1/5/10, MRR@10 and nDCG@10 with paired CIs, from `splinter.eval.retrieval_bench` (dense, BM25 and RRF fusion) [U: no verdict yet]. Serving cost is measured, not guessed: all three models answer a query in 0.1–0.4 s on 2 CPU threads ([CPU benchmark](embedding-cpu-benchmark.md)), so latency rules none out and the choice rests on quality. The live Twin (Twin v0 S1) retrieves ~256-token exchanges with three legs (Postgres full-text `simple`, `pg_trgm` word similarity, halfvec cosine), fused by the same RRF (k=60) and multiplied by a documented recency weight (floor 0.5, half-life 180 days, measured back from the As-of date); an exchange containing any Record dated on or after the As-of date is never returned [Certain: enforced in SQL, property-tested]. Haiku 5.5 expands the question to English search words before retrieval; Opus 5.5 generates with a cached prompt prefix |
| **Frozen test set** | T by the D7 rule on counts only; stratified post-T sample; manifest and its sha256 (`preregistration-draft.md` §3). | Built by `splinter.eval.testset` (`--counts-only` first; `--require` names the five registered relationship classes); the guard `FrozenTestSet` excludes manifest ids and their exchange neighbours from tuning, retrieval and export. In the Twin store (`splinter.store.embedding`) a blocked Record or exchange unit is never embedded, one embedded before the freeze loses its vector, and friend mode refuses to build an index with no manifest loaded |
| **Repeat-wave ceiling** | Twin-2K-500 style: the Owner answers items twice, about 2 weeks apart [V, 2505.17479]. | Human test-retest is the ceiling; normalised accuracy |
| **Behaviour learners** | Three adapters behind one seam (ADR 0006), each compared on the same held-out decisions and the frozen post-T set: a learned profile, an inference-time reranker, and weight-level DPO/KTO on judgement rewrites and decision pairs. The weight-trained adapter is Owner-only until it wins. Training protocol: `training-protocol.md` (real text trained only on the Owner's 12 GB laptop GPU, three-arm EXP-001, DPO for pairs and KTO for thumbs, 5 seeds, at most 12 search configurations, canary audit). Amendment 2026-12-19: the laptop SFT defines A3's LoRA; Adaption's AutoScientist may also run EXP-001 and the recipe search on synthetic chats, and one secondary style SFT on Owner-only text (no Counterpart text, no Vault, no test-set items, no augmentation; exploratory, not part of H1; DPO is not run there). Within FR-5.3. Its recipe search is a vendor black box, the paper says so, and the adapter is scored on our frozen test set, not on its win rate. | Persona prompt plus retrieval (ADR 0001) |
| **Baselines** | Twin vs persona-prompt vs base LLM on the same items; Funhouse Mirrors (2509.19088) found twins barely beat the base (r = 0.20) [V]. | Same items, paired differences |
| **Distortion metrics** | Compressed variance and hyper-rationality [V, 2411.10109, 2509.19088]. | Twin vs Owner spread and rationality, per item set |
| **Calibration** | A calibration diagnostic [V, 2609.13148]. | Reliability of stated probabilities against outcomes |
| **Preference-reasoning probe** | Cases where profile and preference differ [V, VIBE-Bench 2609.00921]. | Accuracy on the probe, separate from the main set |

**Across all rows:** freeze test sets before tuning; score every pipeline version on the same sets (a learning curve over the build); use LLM judges only as secondary, calibrated against human labels.

## 6. Research log, kept while building

Keep a single repo (private) with `research/` containing:

1. **`registry/experiments.csv`**, one row per experiment: id, date, git SHA, model and version, prompt or config hash, data snapshot hash, eval set version, metrics, cost, notes. Append only. Optionally automate it with MLflow or W&B.
2. **`decisions/NNNN-title.md`**, one record per decision in ADR style: context, options, decision, evidence (link experiment ids), consequences. These become the "design rationale" section.
3. **`provenance/sources.yaml`**, one entry per data source: origin, date range, volume, whether third parties appear, consent or legal basis, transforms applied, retention. This feeds the datasheet and data statement directly.
4. **`evals/`**: frozen test sets (hashes only in git if sensitive), the rater protocol, consent forms, raw rater results with identifiers removed, and the pre-registration PDF with its timestamp.
5. **`diary/YYYY-MM-DD.md`**, autoethnographic notes: what surprised you, what felt wrong when the twin spoke for you, what friends said. Keep it dated and unedited. This is your qualitative data.
6. **`incidents.md`**: leaks, wrong-scope disclosures, harmful outputs and fixes (feeds limitations).
7. **`ethics/`**: the DPIA, the REC application and approval, and the third-party handling policy.

A monthly one-paragraph "state of results" entry becomes the narrative; the registry gives the tables.
