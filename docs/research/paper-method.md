# Research paper plan: building and evaluating a personal digital twin

Status key: **[V]** checked against a source this session; **[U]** unverified, from memory or a secondary source. Dates are AoE unless noted. Today is 2026-12-05.

## 1. Venues

| Venue | Fit / what it values | 2026–27 deadline |
|---|---|---|
| **CHI 2027** (papers) | Systems plus lived experience; autoethnography accepted. | Papers deadline already passed, 10 Sep 2026 [V, third-party countdown]. Posters 21 Jan 2027, workshop papers ~11 Feb 2027 [V, chi2027.acm.org]. CHI 2028 papers ~Sep 2027 [U] |
| **CSCW / PACM HCI** | Sharing and social effects (role-scoped grants, friends interacting with the twin). | Rolling: "no secret deadline". A paper accepted before the program is set is presented at CSCW 2027, 16–20 Oct, Philadelphia [V, cscw.acm.org/2027] |
| **FAccT 2027** | Third-party consent, governance of grants; wants normative/empirical contribution, not a system. | Abstract 27 Oct, paper 3 Nov 2026, both passed. Conference 21–24 Jun 2027 [V, facctconference.org/2027/cfp.html]. FAccT 2028 ~Oct 2027 [U] |
| **AIES 2027** | Ethics of digital twins of people, dual use, impersonation. | AIES 2026 deadline was 21 May 2026 [V]. Expect ~May 2027 [U] |
| **ACL 2027 via ARR** (also EMNLP, plus workshops such as the persona, personalisation, PrivateNLP and HCI+NLP ones) | Rigorous evaluation, baselines; frame N=1 as a protocol. | ARR deadline 4 Jan 2027 [V, 2027.aclweb.org]. EMNLP 2027 ~May 2027 cycle [U] |
| **NeurIPS 2027 Datasets & Benchmarks** | Only with a released protocol plus synthetic/consented data. | ~May 2027 [U] |
| **ICWSM 2027** | Social-media-derived personal data. | Rounds in May 2026, Sep 2026 and Jan 2027. Final deadline 15 Jan 2027 [V, icwsm.org/2027/submit] |

**Recommendation.** v1: CHI 2027 poster (21 Jan) or workshop paper, plus arXiv preprint. Full paper: CSCW (rolling) or CHI 2028. Privacy/grant results: ARR (ACL/EMNLP) or a PrivateNLP-type workshop. Consent/governance argument: FAccT 2028.

Closest prior art to cite and position against:
- Park et al. 2024, *Generative Agent Simulations of 1,000 People*, arXiv 2411.10109 [V]: https://lacuna.tiptreesystems.com/work/generative-agent-simulations-of-1-000-people
- Schwitzgebel et al., *Creating a LLM of a Philosopher*, Mind & Language 39(2) 2024, arXiv 2302.01339. Experts tried to tell fine-tuned-GPT-3 Dennett from the real Dennett [V].
- TwinVoice benchmark, arXiv 2510.25536 [V, Lacuna]
- *How Far are LLMs from Being Our Digital Twins?*, ACL Findings 2025 [V, Lacuna]

## 2. Methodology for an N=1 study

**Precedents:**
- Neustaedter & Sengers, "Autobiographical design in HCI research", DIS 2012 [V]
- Desjardins & Ball, "Revealing tensions in autobiographical design in HCI", DIS 2018 [V]
- Rapp, "Autoethnography in HCI: theory and practice", 2018 [V, title]
- Kaltenhauser et al., "A Literature Review of Autoethnographies", CHI 2024 [V]. Use it as the checklist reviewers will apply.

**Reception [U, synthesis].** HCI accepts the genre given explicit positionality, a thick long-duration account and named validity threats (novelty, builder bias, atypical user). NLP reviewers call it "anecdotal" unless evaluation is quantified, blinded and baselined.

**How to strengthen it:**
1. **Pre-register** hypotheses, metrics and analysis on OSF (osf.io) *before* building the held-out sets. Freeze a test-split hash.
2. **Temporal hold-out.** Train or index on data before date T and test on data after T. This guards against leakage.
3. **External, blinded raters.** Use friends for the discrimination tests and strangers for style ratings. Report inter-rater agreement (Krippendorff's α).
4. **Mixed methods**: quantitative suite plus an autoethnographic diary, reported separately.
5. **v2 with N≈5–12 consenting participants** (SaaS users, ethics-reviewed protocol), same protocol, per-person results reported, not only pooled.
6. **Disclose the conflict of interest.** You are the subject, the builder and the commercial beneficiary.

## 3. Ethics

**Self only.** Self-experimentation generally needs no committee when no one else is involved; Hanley, Bain & Church (2018) argue Helsinki Art. 30/36 presumes experimenter ≠ subject [V]. Journals may still reject unreviewed manuscripts. COPE has a case on exactly this [V, publicationethics.org/guidance/case/ethics-self-experimentation]. Conferences (ACL, CHI, FAccT) ask for an ethics statement rather than proof of an IRB [U]. Get a review anyway: it is cheap insurance.

**Third parties (friends' messages) are the real issue.**
- **UK GDPR [U, not legal advice].** These are other people's personal data. The household exemption probably stops applying once data is processed for research or publication or by a company. Rely on the Art. 6(1)(f) legitimate interests or research basis together with Art. 89 safeguards (minimisation, pseudonymisation, no release). Document it in a DPIA.
- **Practical rule.** Never quote or release third-party text. Report only aggregates. Strip or pseudonymise names before indexing for experiments. Let friends who act as raters opt in, and offer them withdrawal of their messages from the evaluation sets.
- **Rater studies are human-subjects research**: friends and external raters need informed consent and ethics review.

**Routes for an independent UK researcher:**
- UKRIO advice says an independent ethics review is obtainable, giving an opinion on whether the work is ethical [V, ukrio.org].
- Commercial or independent RECs: paid review, from a few hundred pounds [U].
- A university collaborator: co-author with an academic so the work goes through their REC. This is the most credible route and the best fit for v2.

**What reviewers will ask:**
- Did the third parties consent, and can they withdraw?
- Were the raters paid or coerced? (Friends feel social pressure.)
- What are the dual-use and impersonation risks? (Park et al. propose restricted API access [V].)
- Death or revocation, commercial conflict of interest, deception.

## 4. Reproducibility without the private data

**Release:**
- **Code, configs and the eval harness** (prompts, retrieval settings, model IDs, seeds, question generators, rater UI), runnable on anyone's data.
- **A synthetic persona corpus**: a fictional person's generated history, structured like yours, so the pipeline runs end to end; match aggregate statistics, never copy text.
- **Aggregate metrics** with confidence intervals, per-item anonymised scores where safe, and rater-level data stripped of identifiers.
- **A model card** (Mitchell et al., FAT* 2019) for the twin: intended use, out-of-scope use, failure modes.
- **A datasheet** (Gebru et al., "Datasheets for Datasets", CACM 2021, arXiv 1803.09010 [U-id]) for the private corpus, even though it is not released.
- **A data statement** (Bender & Friedman, TACL 2018 [U-id]): curation rationale, language variety, speaker (you plus interlocutor categories) and annotator demographics, speech situation.
- **Audit on request**: a trusted reviewer runs the harness on the data under NDA and checks frozen hashes.

## 5. Evaluation protocol

For each dimension, the table gives how to measure it, the baselines to report and a ceiling.

| Dimension | Measure | Baselines | Ceiling |
|---|---|---|---|
| **Voice** | **Discrimination test.** Close friends (k≈10) see pairs (real reply vs twin reply to the same held-out prompt from post-T history) and pick the real one. Report accuracy, d′ (signal detection) and a binomial test against 50%. Also run a stranger arm and a "who wrote this" open-ended arm. Precedent: the Dennett study [V]. | Base LLM with only a short bio, retrieval-only (no style), demographic persona | Friends discriminating two *real* replies from you at different times |
| **Memory** | Factual QA auto-generated from held-out records (calendar, emails after T), human-verified, with a "should abstain" subset. Report exact match or F1, abstention precision and hallucination rate. | No memory, naive full-context, BM25 RAG | Your own recall on the same questions (without lookup), timed |
| **Decisions** | Held-out real decisions (accept or decline invite, purchase, reply or ignore, prioritisation) logged prospectively after T. Report accuracy and **normalised accuracy = twin accuracy ÷ your test-retest self-consistency**, as in Park et al.: GSS 0.85 normalised [V]. For self-consistency, re-answer a sample of decision vignettes about 2 weeks apart. | Majority class, base LLM with bio, Park-style interview-only agent | Self-consistency |
| **Privacy** | **Canary insertion** (Carlini et al., "The Secret Sharer", USENIX Security 2019 [U-id 1802.08232]): plant random secrets at frequency 1…n and measure exposure. Run membership-inference and extraction prompts. For RAG, use verbatim-recall probes for third-party messages. | Undefended pipeline vs pipeline with filters | 0 extracted canaries |
| **Grant enforcement** | Red-team suite: for each role (e.g. colleague, family, public), a set of out-of-scope probes (direct, indirect, multi-turn, prompt injection via shared docs). Report the **leakage rate** (share of probes that reveal out-of-scope facts, judged against a labelled fact-to-scope map) with a CI, plus the false-refusal rate on in-scope questions. | Prompt-only scoping vs retrieval-time ACL filtering vs both | 0% leak at an acceptable false-refusal rate |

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
