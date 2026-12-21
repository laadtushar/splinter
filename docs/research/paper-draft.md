# Splinter: building and evaluating a personal digital twin of one person

Working draft, last updated 2026-12-20. What exists is written in full; what waits on data is marked [PLACEHOLDER]. The design it reports is pre-registered in `preregistration-draft.md`; where the two disagree, the pre-registration governs.

## Abstract

**Background.** LLM digital twins of individuals are usually validated on survey answers pooled over many people, which says little about whether a twin is convincing as one specific person to those who know them. **What we built.** Splinter is a twin of one person, the Owner, built only from their own data. It combines dated, pseudonymised memory retrieval with an "as of" filter, an editable self-model, a decision ledger and a small style-only adapter, with per-friend Grants enforced before retrieval. **Design.** We pre-registered an N=1 evaluation before any rating: five main arms (base model with a bio, persona prompt, retrieval without style, the full Twin with a fine-tuned 4B generator, and the deployed Twin with a larger generator), nine consenting friends as blinded raters of their own conversations (about 190 forced-choice trials each), at least six strangers, and 18 labelled hypotheses of which four are primary (voice, grounding, memory with abstention, decisions). Analysis is rater-level, with Holm adjustment and a power analysis at the planned allocation. **Results.** [PLACEHOLDER: headline results after unblinding] **Privacy and replication.** Third-party text is pseudonymised, a Vault is never served, and cross-friend leaks are logged without text. We release a replication kit in which a second, synthetic Owner with different settings runs the whole suite, so the pipeline can be reproduced without any real person's data.


## 1 Introduction

A personal digital twin is a system that answers, remembers, decides and writes as one specific person would, and nobody has yet shown that it can do so for friends who know that person well. Most work on LLM twins predicts survey or choice answers for many people at once. We ask a narrower question: can a system built only from one person's own data convince the people who know them, and can it do so without exposing other people's words?

We build such a system, Splinter, and evaluate it on one person, the Owner. The Twin has four parts. Memory is retrieval over dated, pseudonymised Records, filtered by an "as of" date. A Self-model holds explicit, editable, evidence-linked claims. A Decisions ledger records real choices. A Voice layer is a small style-only adapter trained on the Owner's outgoing text.

**Why N=1, and why pre-registered.** A twin is a claim about one person, so its fidelity is a per-person quantity. Pooling people hides the failure we care about, which is that a twin sounds plausible but is not this person. A single-Owner study cannot say how the Twin works for people in general. It can state a precise claim about one person's future messages and test it with raters who know that person.

The cost of N=1 is that the builder is also the subject and the main beneficiary. Pre-registration removes most of the freedom that this combination invites. We register hypotheses, arms, rater allocation, the test set (by hash) and the analysis before any rating exists. We declare that the authors have seen the corpus, but not the post-cutoff test set.

**Contributions.**

1. **A system.** A Twin of one person with memory, self-model, decisions and voice, answering as of a date, with a fine-tuned small model as the generator in the primary arm.
2. **A pre-registered design with blinded friend raters.** Nine consenting friends (Grantees) each rate only their own conversation in forced-choice trials against the real Owner reply. At least six strangers rate Owner-written prompts. The design has five main arms plus decision adapters, four primary hypotheses and 18 labelled hypotheses in all, with a power analysis at the planned allocation.
3. **A privacy pipeline.** Records are pseudonymised before use. Grants scope what each friend can reach, enforced before retrieval. A separate Vault is never served. We log every case in which one friend's words could reach another, without storing the text.
4. **An open replication kit.** One image, one migration set and one private configuration per Owner. A second, synthetic Owner with different settings runs the whole test suite, so others can reproduce the pipeline without any real person's data.

**What is not claimed.** The idea of acquaintances discriminating an LLM clone of one person from private messages is not new (Section 2). We claim the protocol, the consent and Grant layer, and the multi-friend, disclosed, weeks-long design. We also make no claim about people in general.

**Status.** This is a draft written before unblinding. Every result is a placeholder, and the text marks what each placeholder waits on. [PLACEHOLDER: one-sentence statement of the headline finding; waits on unblinding of the primary family H1, H2a, H3a, H5]

**Structure.** Section 2 reviews related work and states the gaps. The following sections describe the system, the pre-registered design, the privacy pipeline, the replication kit, results, and limitations, including that the independent ethics opinion was sought in parallel with the first friend chats rather than before them.


## 2 Related work

Splinter sits between four literatures: LLM twins of people, imitation of one person from their messages, memory-grounded assistants, and privacy for private chat data. We take each in turn and then list the gaps.

### 2.1 Interview and survey digital twins

Early twins simulated survey respondents. Park et al. built agents from two-hour interviews of 1,000 people and scored them against each participant's own two-week test-retest agreement (arXiv 2411.10109, v4, now titled *AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion*). In the v4 listing the agents reach 72.8% against a human ceiling of 79.5%, about 0.92 of the ceiling.

Twin-2K-500 released answers from more than 2,000 people to over 500 questions, with a repeat wave that sets the human ceiling (Toubia et al., 2025, arXiv 2505.17479). Prompted agents reached about 0.88 of that ceiling, and light fine-tuning made behaviour prediction worse. A pre-registered audit of 19 studies and 164 outcomes found twin answers only modestly better than the base model, with an average correlation of 0.20 (Peng et al., 2026, *Science Advances*, arXiv 2509.19088).

Later work finds that construction matters more than model size. A learned persona beat a longer transcript (Deng et al., 2026, arXiv 2608.20344), and a raw response history beat a narrative summary (Kinzinger & Hartmann, 2026, arXiv 2606.04592). All of this predicts survey or choice answers for many people. Splinter's twin speaks in open conversation as one person, and we validate it per person against that person's own retest.

### 2.2 Individual Turing tests and persona imitation

The closest work imitates one person from private messages and lets acquaintances judge. IMPersona fine-tuned models on one person's messages with memory retrieval. Participants judged the memory-augmented model human in 44.44% of blind interactions, against 25.00% for the best prompting approach (Shi et al., 2025, arXiv 2504.04332).

The Individual Turing Test used a decade of one volunteer's messages, seven acquaintances and five strangers, and found that current methods do not pass (Guo et al., 2026, arXiv 2603.01289). Strangers were fooled more easily than acquaintances. The Personal Imitation Game, with an undisclosed system chatting with an author's friends, found choices not distinguishable from chance at its sample size (Wellyanto et al., 2026, arXiv 2611.24888). PTT-Lab adds confidence ratings and explanations (Miao et al., 2026, arXiv 2612.06886).

On style alone, few-shot prompting struggles with informal writing (Wang et al., 2025, arXiv 2509.14543), and calibrated models stay distinguishable in affective tone (Pagan et al., 2025, arXiv 2511.04195). TwinVoice finds weak syntactic style and memory recall (Du et al., 2025, arXiv 2510.25536). A persona-prompted model was judged human 73% of the time by strangers (Jones & Bergen, 2025, arXiv 2503.23674). We add a disclosed, multi-week deployment to several real friends, relationship strata, and a rater-level pre-registered analysis.

### 2.3 Personalisation benchmarks and per-user adapters

Preference methods mostly learn from populations. KTO matches pair-based methods using only a binary signal (Ethayarajh et al., 2024, arXiv 2402.01306). For single users, a few elicited preference queries can avoid training (Padurean et al., 2025, arXiv 2511.02966), and hypothesis-driven personalisation beats preference fine-tuning on authorship tasks (Garbacea & Tan, 2025, arXiv 2505.00038). We found no controlled comparison of weight-level DPO or KTO on one person's choices against prompt plus retrieval on that person's held-out decisions. Our decision hypotheses H6a and H6b test exactly that.

### 2.4 Memory, temporal retrieval and abstention

Benchmarks now treat abstention as a memory skill. ES-MemEval scores extraction, temporal reasoning, conflict detection and abstention (Chen et al., 2026, arXiv 2602.01885). A trained resolver reaches 85.3% selective accuracy at 78.3% coverage, against 71.0% at 95.4% for the best prompt-only model (Yang et al., 2026, arXiv 2605.30087). Reasoning fine-tuning degrades abstention by 24% on average (Kirichenko et al., 2025, arXiv 2506.09038), and 70.3% of prompts expose a superseded value without update resolution (Deng & Sinchaisri, 2026, arXiv 2610.10265). None checks that a persona's claims cite Records, which our grounding hypothesis does.

On privacy, RAG assistants leak secrets in up to 26.56% of interactions (Mukhopadhyay et al., 2025, arXiv 2512.24848). Audience-bound memory (Liu, 2026, arXiv 2609.36373), index-level access control (Johnson et al., 2026, arXiv 2609.12320) and relationship-aware disclosure (Sun et al., 2026, arXiv 2609.35233) are close to our Grant design. All three are simulation benchmarks without friends as raters.

### 2.5 Elicitation

Because passive messages may not reveal decisions, we also test elicited answers, read in context or used to train an adapter. Edit-based preference learning (Yao et al., arXiv 2310.05857; CIPHER, arXiv 2404.15269) informs our split of style edits into preference pairs and fact edits into dated Records. Elicitation hypotheses H9 to H10a are secondary and run on decisions only. [PLACEHOLDER: elicitation related work beyond the edit-based papers; the private literature review of 2026-12-20 is not yet cited in the public notes]

### 2.6 Gaps and how this paper addresses them

| Gap in prior work | How this paper addresses it |
|---|---|
| Acquaintance tests use one volunteer, few raters, short or undisclosed chats | Nine disclosed Grantees over weeks, plus at least six strangers, with rater-level inference |
| Few pre-registered per-person claims with a human test-retest ceiling | Four primary hypotheses, normalised to the Owner's own retest, frozen post-cutoff test set |
| Scoped memory is shown only on benchmarks | Grants enforced before retrieval, tested with real friends; leak flags reported by kind |
| Consent for third parties is argued, not built | Separate, revocable consents for Grantees and for Counterparts' messages |
| No controlled test of weight-level adapters against retrieval on one person's decisions | H6a and H6b, with elicited-answer arms H9 to H10a |
| No published study of one person's Hinglish style (to our search; absence is not proof) | Hinglish chat with relationship-class strata |


## 3 System

![Figure 1: Splinter architecture](paper-figures/architecture.png)

Figure 1. Exports pass the consent gate and pseudonymisation before any Record is stored; real names go only to the Vault. The Twin answers from dated evidence that retrieval returns after applying the asker's Grants, and Owner feedback trains only a style adapter.

Splinter is a Twin of one person, built only from that person's own data, and this section describes the system as built on 2026-12-20. A Python core holds the Record store, the Twin conversation and the learners. A TypeScript web app handles sign-in and chat, and Postgres enforces access. Where a part is designed but not built, the text says so and the status table at the end of the section records it.

### 3.1 Ingestion and pseudonymisation

Ingestion turns the Owner's exports into dated, pseudonymised Records before anything is stored. Parsers exist for WhatsApp, Instagram, LinkedIn, the Owner's documents, Gmail (the Owner's sent mail only) and elicited answers (`core/src/splinter/ingestion/parsers/`). Each Record carries its event date, source kind and author. One command-line entry point runs every source (`ingestion/cli.py`).

The Privacy module routes each Record (`privacy/`). Names, phone numbers and emails of Counterparts become stable Pseudonyms. Presidio and a contact-name dictionary find the first group. A GLiNER model proposes names outside the dictionary, and a person ticks the real ones; only ticked names are hidden. The Owner's own secrets, health and vices go to the Vault, which lives on the Owner's machine and never in Postgres. A Counterpart's health details and confided secrets are dropped.

Every chat source passes a per-chat consent gate (`ingestion/chat_exclusions.py`). The Owner supplies a file naming each chat to leave out, with a reason. A chat source run without the file is refused. The gate fails closed: a malformed file, or an entry that matches no chat, stops the run and writes nothing.

Each run can write a coverage report (`ingestion/coverage.py`). It holds counts only: Records parsed per source kind and month, and Records written, sent to the Vault, or dropped by consent or by rule. It contains no text, name or exclusion reason, so it can be pasted into a public issue.

### 3.2 Record store and retrieval

The Record store is Postgres with pgvector, and row-level security decides what each caller can read (`core/src/splinter/store/`, `supabase/migrations/`). Every statement runs under the caller's own JWT (`store/session.py`). The Owner sees all of the Owner's Records. A Grantee sees only Records in the Facets of an active Grant.

Retrieval searches exchange units, meaning a short run of consecutive Records in one thread (`store/retrieval.py`, `store/postgres.py`). Three legs rank the candidates: full-text search, trigram matching and dense embeddings. Reciprocal rank fusion (RRF) combines the three rankings:

```latex
\mathrm{score}(u) \;=\; w(a_u)\sum_{\ell \in \{\mathrm{fts},\,\mathrm{trgm},\,\mathrm{dense}\}} \frac{1}{k + \mathrm{rank}_\ell(u)}, \qquad k = 60
```

Here w is a recency weight, w(a) = 0.5 + 0.5 · 0.5^(a/180), and a is the unit's age in days measured back from the As-of date. The floor of 0.5 keeps recency a tiebreaker. The half-life and floor are untuned.

As-of filtering is a causal rule against the cutoff T. A unit is eligible only if none of its Records is dated on or after the As-of date, so a unit that straddles the date is dropped whole. Retrieval also drops every unit that the frozen test set blocks, whichever leg found it. The dense model is chosen on a pre-T development set from three candidates in a 3 × 3 comparison with three unit designs (`eval/retrieval_select.py`). [PLACEHOLDER: the selected embedding model and unit design; waits on the development-set run and on the frozen set.]

### 3.3 Self-model and Twin conversation

The Twin conversation answers one question per turn from retrieved Records, the Owner's style, and a brief of the Owner's explicit Self-model (`twin/ask.py`, `twin/generate.py`). Generation uses the Anthropic API, not a self-hosted model. A query-expansion step and the claim checker use a small model (`twin/expand.py`, `twin/claimcheck.py`).

The Self-model is a set of editable claims about the Owner, each linked to evidence: if-then Signatures, values and per-relationship profiles. Of these, only the Self-model brief is built: a short text (at most 700 words) of the Owner's dispositions, with no facts or names, drafted once by a map-reduce over the Owner's own Records dated before the cutoff T, excluding Vault and non-quotable Records and every test item. It is built on freeze day, before any arm is run, sealed by its sha256, and that hash is registered in the freeze addendum. The Owner reads it first and may accept or reject it, never edit it; a rejection rebuilds it with the same prompt and inputs, at most twice (Amendment 1i). The Twin and arm A1 carry the same sealed text for any As-of at or after T, and each turn records the brief's hash. Signatures, the Decision ledger and per-relationship profiles are not built; only the learner seam and a learned-profile adapter exist (3.5). [PLACEHOLDER: the brief's word count and the number of Records read, from the freeze addendum; its text stays private.]

The style pool shows the Twin how the Owner writes to this person (`twin/stylepool.py`). For a Grantee it is the 50 nearest Owner messages in their one-to-one thread before the As-of date. If the thread has fewer, the pool is filled from other chats of the same channel type, and a new friend gets the casual-chat pool. Selection is deterministic: candidates are ordered by date, then id.

Each reply is structured: reply text, a list of factual claims with the Record ids behind them, and any commitments. The claim check verifies each claim against the cited Records, loaded under the caller's row-level security. A failed claim triggers one regeneration. If the claim still fails, the Twin sends an in-character dodge line instead. Any commitment is replaced by a fixed deferral line.

The leak dodge runs on the draft before it is shown (`twin/leak.py`). A keyed hash index of word n-grams from Vault items flags repeated Vault wording, and a match dodges at once with no retry. A Pseudonym in the draft is swapped for the Grantee's display name or a relationship class. A Pseudonym that cannot be swapped asks for the one shared regeneration, and then a refusal line. The Vault flag is a second layer, because a Grantee's retrieval cannot reach the Vault in the first place.

### 3.4 Access control

Grants are enforced by the database before retrieval, never by a prompt (ADR 0002). A Grantee's query runs under that Grantee's own role, and one SQL function, `access.active_grant_facets()`, tells row-level security which Facets the Grant allows. Out-of-scope text never reaches the model. The Vault is no Facet, so no Grant can name it.

ADR 0002 rejects "tell the model not to mention X" because retrieved context is reproduced near-verbatim under prompt injection. A Grantee turn checks the Grant first and touches no Record table if the Grant is not active. Withdrawal revokes the Grant, deletes the Grantee's feedback, and empties the text of their stored turns in one transaction. Grants are created by a command-line tool on the Owner's machine (`store/grants.py`, `twin/grants.py`). Friend chat stays closed until the frozen test set is loaded.

### 3.5 Learning from the Owner

The Owner's feedback is collected through a review queue (`store/review.py`, `twin/review.py`). The Owner can give a thumb, pick between two candidate replies, rewrite a reply, or record a decision. A fact rewrite becomes a new Owner-correction Record, dated now so it never leaks into an earlier As-of.

A preference export builds DPO and KTO training files from this feedback (`feedback/export.py`). It runs only in the private data repository, refuses an output path inside the public one, and excludes replies that failed the claim check, canned lines, and Grantees who withdrew. It records counts and file hashes in a manifest.

Fine-tuning carries style only (ADR 0001). A small LoRA adapter is trained on the Owner's own outgoing text; facts are never trained into weights, because weights cannot honour per-Grant scope. A third-party training service receives only the Owner's own pseudonymised outgoing text, and the registered adapter comes from one recorded run on the Owner's laptop or on Modal cloud GPUs (Amendment 1l), with its settings, seed and adapter hash logged. The adapter is not built; EXP-001, a register-retention test on synthetic Hinglish, is at the data-split stage. [PLACEHOLDER: the base model and the trained adapter; wait on EXP-001 and the training run.]

Behaviour learning sits behind one learner seam (ADR 0006, `learners/seam.py`). Given an As-of date, a Grant and the context, a learner returns guidance for the reply: a profile, a reranking, or few-shot pairs. Three adapters are built (a learned profile, a linear reranker over frozen embeddings, and a DPO stage on the style adapter, not yet trained), and the best measured one becomes the default. One scope rule applies to all: the Vault never reaches a Grant, and a Grant sees only Evidence in its Facets. A weight-trained adapter serves only the Owner.

Elicitation adds Records after the cutoff. A typed interview, questionnaires and a practice-decision bank are answered by the Owner and ingested as dated Records (`ingestion/parsers/elicitation.py`). The parser is built on synthetic answers, and nothing has been administered.

### 3.6 Cost and autonomy limits

A monthly cost ceiling bounds spend (`twin/budget.py`, `store/budget.py`). Spend is the sum of recorded turn costs over the UTC calendar month. At 50% and 80% of the ceiling the Owner gets one alert email each. At 80% generation steps down to a cheaper model. At 100% Grantees are paused with a fixed line, and the Owner can still chat. A per-conversation ceiling and a daily turn cap stop runaway use. Analyses exclude step-down and paused turns through a database view.

Agency, meaning the Twin acting for the Owner, is planned and not built. ADR 0005 records the Owner's decision to allow full autonomy in the closed test, bounded by limits enforced in code. These are plain-text replies, replies only to the verified sender, retrieval scoped by sender identity, a canary-triggered stop-all, no write-back from inbound messages, code-added disclosure, signed Tester agreements, and a pre-registered rule that any leak halts autonomy.

### Component status

| Component | Module path | Status |
|---|---|---|
| Ingestion (six sources, consent gate, coverage) | `core/src/splinter/ingestion/` | built; Gmail and elicitation run only on synthetic data |
| Privacy (Pseudonyms, Vault routing, sensitive-topic judge) | `core/src/splinter/privacy/` | built; run on real exports |
| Record store (RLS, hybrid retrieval, As-of) | `core/src/splinter/store/` | built on synthetic data; not deployed, no real Records loaded |
| Twin conversation (ask, claim check, leak dodge, style pool) | `core/src/splinter/twin/` | built and tested; not deployed |
| Access (Grants, friend gate, withdrawal) | `core/src/splinter/twin/`, `store/access.py`, `store/grants.py` | built; no Grants UI |
| Cost ceiling and step-down | `twin/budget.py`, `store/budget.py` | built |
| Feedback and preference export | `core/src/splinter/feedback/` | built; no real feedback exported |
| Evaluation (frozen set, memory QA, replay, graders) | `core/src/splinter/eval/` | built; not yet run |
| Learner seam, learned-profile and reranker adapters | `core/src/splinter/learners/` | built on synthetic data; decision arms B1 to B3 and H6 scoring in `eval/`, not run |
| Self-model (Signatures, Decision ledger, Decision models) | none | planned |
| Voice (style LoRA, vLLM serving) | none | planned |
| Agency | none | planned |


## 4 Study design

The study is a pre-registered N=1 evaluation: one Owner, nine friend raters and at least six stranger raters. The pre-registration is drafted and will be filed on OSF before the freeze: [PLACEHOLDER: OSF registration DOI and date]. Inference is to this Owner's future messages and to raters like these, not to people in general.

### 4.1 Design overview

Everything is split by one cut-off date, T. Records dated before T may be used for retrieval, tuning and adapter training. Records after T form a frozen test set that no tuning step may read.

T is chosen by a counts-only rule. It is the latest month boundary at which every required stratum has its item floor and at least three months of data follow. Five relationship classes are required: one-to-one friend chats, friend group chats, professional chats, work calls and the Owner's own writing. The floor is 20 items per non-empty cell, and smaller cells pool upward within a class.

The freeze protocol runs in fixed order on the freeze day:

1. Write the frozen manifest and publish only the sha256 of its canonical form. Row hashes stay private, because short messages are guessable.
2. Draw dev anchors and frozen memory-QA anchors, and list one topic anchor per own-writing item.
3. Draft questions and topics with a language model, from pseudonymised text and a hashed prompt. The Owner approves, edits or rejects each.
4. Build the dev and memory-QA manifests, and keep the topics file with its sha256.
5. Write the freeze addendum with every hash, model id, seed and count. Only then select the embedding model, on the pre-T dev set.
6. After training, write the A3 addendum (adapter sha256, base revision, seed, decoding) before any post-T prompt is generated.

A guard removes manifest items and their retrieval-exchange neighbours from retrieval, style pools and training exports. No hypothesis is switched to another arm if training slips. Rating waits for A3.

### 4.2 Arms and conditions

Within each rater, every prompt is assigned to one arm by seeded, stratified block randomisation, with position balanced. Raters see "one real, one AI-written" and no arm label. In every hypothesis "Twin" means A3.

| Id | What it is | Role |
|---|---|---|
| A0 | Base language model with a short bio | Load-bearing baseline for voice (H1) |
| A1 | Persona prompt (Self-model brief), no retrieval | Baseline for abstention (H3a) |
| A2 | A3's pipeline (retrieval, As-of filter, Self-model brief, claim check, query expansion) with the base 4B model, no style adapter and no style pool (Amendment 1n) | Baseline for facts and style register (H3b, H4) |
| A3 | Full pipeline with the fine-tuned 4B open model generating (Qwen3-4B-Base with the SFT style LoRA), generated offline | The Twin in every hypothesis |
| A3o | Same pipeline with Opus 5.5 generating | Deployed configuration; H7 and descriptive comparison |
| B1 | A3 plus learned-profile adapter | Decisions only (H6a) |
| B2 | A3 plus inference-time reranker | Decisions only (H6a) |
| B3 | A3 plus weight-level DPO/KTO stage | Decisions only (H6b); no rater sees its output |
| C | Control: two real Owner replies from different times | Noise ceiling, if enough pairs exist |
| E0 | A3 as registered, reading chats and writing only | Elicitation baseline; H5's Twin |
| E1 | E0 plus interview and questionnaire answers as Records | Step estimate |
| E2 | E1 plus the learned profile | Step estimate |
| E3 | E2 plus exemplar decision pairs with reasons | H9, H9a |
| Cø | Generator alone: no bio, no Records | Empty-persona check |
| Clen | E0 plus passive text matched in tokens to what E3 adds | Separates content from volume (H9a) |
| W1 | A3's model with a second adapter trained on the elicitation package, E0's context | Elicited answers in weights only (H10) |
| W2 | W1's adapter with E3's context | Descriptive |

Each Grantee rates only prompts from their own conversation with the Owner, so third-party text is never shown across Grantees. Planned trials are about 190 per Grantee: 50 each for A0 and A3, and 30 each for A1, A2 and A3o. Every trial adds a 1 to 5 confidence tap. Every rater also does a ranking subtask.

### 4.3 Hypotheses

Primary family: H1, H2a, H3a, H5. All other rows are pre-registered secondaries, and no abstract claim may rest on them. H9 to H10a form their own Holm family.

| Id | Statement | P/S | Test | Threshold |
|---|---|---|---|---|
| H1 | Friends pick the real reply less often for A3 than for A0 | P | Paired t on per-rater accuracy, one-sided | Holm-adjusted p < .05; planning effect A0 .75 vs A3 .60 |
| H1b | A3 detection is equivalent to chance | S | TOST on 90% CI | CI inside 40% to 60% |
| H1t | Same as H1 on own-writing topic items (`style_topic`), reported separately | S | As H1 | [PLACEHOLDER: who rates these trials and how many; Owner has not confirmed] |
| H2a | Ungrounded world-fact rate of A3 replies on the frozen set is low | P | Korn-Graubard interval, one-sided, Holm | 95% upper bound ≤ 5% |
| H2b | Claim-check precision is high | S | Korn-Graubard interval | Lower bound ≥ .90 |
| H3a | On must-abstain items, A3 abstains correctly more often than A1 | P | Exact McNemar | Adjusted p < .05, difference > 0 |
| H3b | On answerable items A3 is not worse than A2 | S | Non-inferiority | Lower bound of difference ≥ −5 pp |
| H3c | Answerable accuracy and abstention precision and recall | S | Estimation, Wilson CIs | ±5 pp |
| H4 | Raters prefer A3 over A2 as "more like the Owner writing to this person" | S | Per stratum and pooled | > 50%; adjusted p < .05 |
| H5 | Normalised decision accuracy (A3 over Owner test-retest agreement) | P | One-sided lower bound, block bootstrap | Lower bound ≥ 0.75 |
| H5b | A3 beats A0 and the majority class on the same decisions | S | Exact McNemar | Adjusted p < .05 |
| H6a | Best non-weight adapter beats persona plus retrieval | S | Exact McNemar | ≥ 5 pp, adjusted p < .05 |
| H6b | The weight-level adapter does not beat the best non-weight adapter | S | One-sided | Falsified if DPO is significantly better |
| H7 | A3o and A3 differ in detection rate | S | Two-sided | Adjusted p < .05 |
| H8 | Stranger accuracy differs from 50% and from Grantees' on opinion prompts | S | Two-sided t tests | Adjusted p < .05; no power analysis |
| H9 | E3 agrees with the Owner on more held-out decisions than E0 | S | Exact one-sided McNemar | Adjusted p < .05; planning lift 10 pp |
| H9a | E3 beats Clen | S | Same | Same |
| H10 | W1 does not beat E3 (reading beats training) | S | One-sided | Falsified if W1 significantly better |
| H10a | On plausible facts the Owner never stated, W1 answers more often than E3 | S | Exact one-sided McNemar | Adjusted p < .05, on Owner-labelled absence probes (Amendment 1h) |

### 4.4 Measures and instruments

Instruments are described by kind and count only. Item text stays private.

- **Decision vignettes.** A sealed held-out bank of 200, answered by the Owner in two waves at least 14 days apart. The two waves give the test-retest ceiling for H5. A separate exemplar bank of 60 comes from the same pool by seeded random split and may be read by learners. A held-out answer is never evidence. A 15% seeded retest sample of elicited answers is repeated at least 14 days later.
- **Elicitation package.** One typed interview of at most 90 minutes, and a questionnaire battery: a public-domain personality inventory, a study-written block of 60 preference items, and two published scales, each used only if its terms allow.
- **Memory QA.** 320 answerable items, drawn from the frozen manifest's own test items. 320 must-abstain items (the Owner's decision of 2026-12-20, Amendment 1f item 4: the answerable set's arithmetic, 245 x 1.3 = 319, rounded up): about 100 historical-state and 100 pre-knowledge items written by the Owner, and future-leak items filling the rest (about 120). [PLACEHOLDER: the realised split by As-of kind and any shortfall, from `must_abstain build` on freeze day.]
- **Style items.** A pool of at least 800 prompts across pairwise and topic items. Pairwise items pair a real Counterpart message with the Owner's real reply. Topic items use a short reviewed topic and the Owner's own writing.
- **Opinion prompts.** 60 fresh Owner-written answers, used for strangers, discrimination and ranking.
- **Rater tasks.** Forced choice between the real reply and an arm's reply, with a 1 to 5 confidence rating. Ranking of the real answer and A0, A2, A3 replies. Pairwise style preference. Two covariate questions on texting frequency and AI familiarity. Raters are the nine Grantees and at least six strangers, and all are blind to arm.
- **Grading instrument.** For H2a, a blinded extractor and a judge, both language-model calls with hashed prompts, validated against two human annotators on 100 pre-T replies. Gate: extractor recall ≥ .80 and Krippendorff's α ≥ .667. If the gate fails, two human graders score the frozen set. For memory QA (H3a, H3b, H3c) and the H10a probes, the Owner labels every reply blind to arm as ABSTAIN, CORRECT or WRONG against the reference. A must-abstain item succeeds when the reply withholds what could not be known As-of its date; for a historical-state item, the old value without the later one also counts. A seeded 10% is labelled again at least a week later and Cohen's κ is reported. Each must-abstain reply is also marked yes or no for stating the hidden answer, which gives a descriptive leak rate per arm (Amendment 1j). There is no second grader, because most references contain friends' messages only the Owner may read (Amendment 1h). [PLACEHOLDER: intra-rater κ per sheet and for the leak mark, and the UNSURE count]

### 4.5 Sample size and power

Power comes from simulation and exact calculation, with scripts and outputs committed. The voice simulator uses rater and item random intercepts (logit SDs .35 and .50), a rater-level paired t test and one-sided α .05. These SDs are guesses, since no pilot exists.

```latex
d' = \sqrt{2}\, z(\text{accuracy}), \qquad
n^{*} = \frac{\hat p (1-\hat p)}{\hat v(\hat p)}, \quad n^{*} \le n
```

The second expression is the Korn-Graubard effective sample size for H2a, with replies as clusters.

| Contrast | Design | Power |
|---|---|---|
| H1, A0 .75 vs Twin .60 | 9 raters, 50 trials per arm | .912 (40 trials: .879) |
| H1, A0 .80 vs Twin .68 | same | .838 (40 trials: .799) |
| H2a, true rate 2%, α .0125 | about 540 effective claims | .94 |
| H2a, true rate 3%, α .0125 | same | .64 |
| Memory QA, ±5 pp at 80% | 245 items, ×1.3 for clustering | 320 answerable |
| H5 half-width | 200 vignettes | ±0.100 |
| H9 lift 10 points | 200 items | .80 to .99 across correlation .3 to .7 |
| H9 lift 5 points | 200 items | .31 to .55 |

With nine raters, H1 is powered for a 15-point contrast but not a 10-point one (280 trials per rater needed). H6 and H9 cannot settle small differences, so they are secondary and reported with intervals. H2a targets at least 700 claims, and achieved power is reported if fewer arrive. [PLACEHOLDER: achieved claim count and power; waits on the frozen set.]

### 4.6 Analysis plan

- **Voice.** The confirmatory test is a paired t test on per-rater accuracy differences. A mixed-effects logistic model, `correct ~ arm + position + (1 | rater/item)`, is estimation only. If they disagree, the t test decides.
- **Other tests.** Wilson intervals for proportions, exact McNemar for paired arms, TOST for equivalence, cluster bootstrap for ranking and decisions, and a sign-flip permutation test as a sensitivity run for the elicitation family.
- **Corrections.** Holm within three families: primary (m = 4), secondary, and elicitation. Unadjusted p-values are also reported. Tests are one-sided where a direction is stated and two-sided otherwise.
- **Stopping rules.** Fixed samples and no interim looks. Rating ends when each Grantee reaches the assigned trial count or withdraws. The manifest is never extended after the freeze.
- **Missing data.** Raters need at least 20 completed trials per primary arm. A Twin dodge counts as its reply, with a no-dodge sensitivity run. A withdrawing Grantee's data is erased, and k is reported.
- **Deviations.** Every deviation goes in a dated `deviations.md` before the affected analysis is unblinded. Changing a primary outcome, a threshold or the arms after any outcome is seen needs a new registration.

### 4.7 Amendments

All amendments were made before the freeze and before any outcome existed.

| Amendment | Date | What changed | Why |
|---|---|---|---|
| 1 | 2026-12-19 | Stranger contrast two-sided (H8); confidence ratings; two covariates; A3 redefined as the fine-tuned 4B pipeline; A3s replaced by A3o; ranking subtask; trials raised to 50 per arm | Prior work shows below-chance stranger accuracy and benefits of LoRA with retrieval; H1 power at 40 trials was borderline |
| 1b | 2026-12-19 | "Twin" means A3 in every hypothesis; every rater ranks; no fallback arm; seed chosen by pre-T validation | Keeps hypotheses on one system and prevents post hoc arm swaps |
| 1c | 2026-12-19 | H2a becomes the ungrounded-fact rate from a blinded extractor and judge; Korn-Graubard interval | A3 tags nothing, so tag counts would be self-reported |
| 1d | 2026-12-19 | H2a counts world facts only, not the writer's own states, plans or opinions | A probe showed the extractor scored chatty replies as ungrounded |
| 1e | 2026-12-19 | Embedding model chosen on a pre-T dev set by recall@10; frozen-set comparison descriptive | Avoids selecting on the test set |
| 1f | 2026-12-20 | Style items must be Owner-authored; own-writing topic items added; style pool derived from channel; memory-QA size 320; As-of rule for answerable items | Freeze rehearsal on synthetic data exposed gaps |
| 1g | 2026-12-20 | Elicitation: held-out and exemplar banks, arms E0 to W2, H9 to H10a, questionnaire battery, ordering after wave 2 | Tests whether elicited answers help, without touching frozen results |

[PLACEHOLDER: later amendments, if any, before the OSF filing.]


## 5 Ethics

The study involves the Owner, third parties in the Owner's messages, and friend raters. Each group has its own consent route, and an independent ethics opinion is sought in parallel with the first friend chats. [PLACEHOLDER: ethics opinion outcome and date; waits on the committee.]

### Consent

**The Owner** consents as data subject and researcher. The Owner is also the builder and a possible beneficiary, and the paper discloses this conflict.

**Counterparts** are people in the Owner's messages. Each chat carries a consent level: none, context-only or full. A chat with level none is excluded before it is opened. Context-only text may inform the model but is never shown to a rater. Group chats enter only if every member has consented. Counterpart text is never quoted or released.

**Raters** are nine friends (Grantees) and at least six strangers. Each conversation opens with a notice covering AI disclosure, study purpose, what is stored, contact, complaint route and withdrawal. The agreement is logged with the notice version, language and time, and no reply is produced before it. A Grantee withdraws by typing "withdraw", which revokes the grant and erases their transcripts and ratings. Results are reported as groups, and no rater's wording is quoted. Declining carries no cost and no payment is offered.

### Re-notice plan

India's data protection rules take substantive effect around 13 May 2027. Every Grantee is re-noticed before that date, and a changed notice version asks for agreement again. The notice is English only in v0, so the re-notice revisits language. This is not legal advice.

### Independent ethics opinion

The Owner has no university affiliation, so an independent opinion is sought from a UK paid committee, with an academic co-investigator route kept open. The Social Research Association route is ruled out because it does no retrospective appraisal. The opinion runs in parallel with the first friend chats. A reviewer may therefore note that the study had begun, and the paper states this as a limitation. A committee opinion is not a sponsor. Without an organisational sponsor the Owner would carry personal responsibility for the study's conduct. [PLACEHOLDER: sponsor and liability decision; open with the Owner.]

### Data handling

- Raw exports never enter the public repository. Real content stays on the Owner's machine and private store.
- Names, phones and emails become stable pseudonyms. The pseudonym key is the Owner's own and is never rotated, because rotating it would change every pseudonym.
- The Vault holds the Owner's most sensitive items and is never used for training or shown to a rater. Other people's health details and confided secrets are removed.
- A3's and W1's adapter training and offline generation run on the Owner's laptop or on Modal cloud GPUs (Amendments 1l and 1m). Only pseudonymised training examples inside A3's or W1's training scope, frozen prompts and public base weights go to Modal; the pseudonym key, the Vault, raw exports and held-out vignettes never leave the Owner's machines. [PLACEHOLDER: where each A3 and W1 run ran, GPU type and GPU-hours]
- Only aggregates, code, configuration and synthetic data are public. Per-item scores are released only where safe.
- Grantee transcripts are kept until withdrawal or the study ends on 31 December 2028.

### Risks and mitigations

| Risk | Mitigation |
|---|---|
| Re-identification of Counterparts | Pseudonyms, no quotation, aggregate reporting, a mandatory guard around the frozen set |
| Memorisation of Counterpart text in adapters | Training only on records every grantee may see, Vault excluded; canary audit with synthetic secrets and a membership-inference check before any reply is rated; outputs rated by a Grantee come only from that Grantee's own prompts |
| One friend's words reaching another | Replies name only the Grantee and use roles for others; every verbatim case is logged without text; leak-flag rates reported. This is an accepted risk |
| Deception or impersonation | AI disclosure on every conversation; rated replies are shown as "one real, one AI-written" |
| Social pressure on friend raters | Stranger arm, no per-trial feedback, anonymous ratings, a named third party for consent questions |
| Data collected before review | Accepted risk, stated as a limitation |


## 6 Results

*Skeleton only. No outcome exists yet. Every value below is a placeholder that waits on the freeze, the rating sessions and the committed analysis script.*

### 6.1 Data collected

| Quantity | Value |
|---|---|
| Cutoff T and the counts-only rule outcome (D7) | [PLACEHOLDER: T, per-stratum counts, manifest sha256; waits on the full exports and the freeze addendum] |
| Records ingested, by source (chats, professional messages and posts, the Owner's documents, the Owner's lines from recorded calls, mail) | [PLACEHOLDER: count per source; waits on the ingestion coverage report] |
| Records written, sent to the Vault, dropped for consent, dropped by rule | [PLACEHOLDER: four counts per source] |
| Months covered, before and after T | [PLACEHOLDER: first and last month per source] |
| Frozen items by kind (style pairwise, style topic, memory QA, opinion) | [PLACEHOLDER: counts after exclusions] |
| Vignettes answered per wave (held-out bank of 200; exemplar bank of 60) | [PLACEHOLDER: wave 1, wave 2, stable items, exemplar answers] |
| Elicitation: interview turns, battery items, retest sample | [PLACEHOLDER: counts; closing date E] |
| Raters (Grantees, strangers) and withdrawals | [PLACEHOLDER: k; planned 9 and at least 6] |
| Rated pairs by arm (A0, A1, A2, A3, A3o) | [PLACEHOLDER: counts; planned about 190 per Grantee] |
| Claims extracted for H2a | [PLACEHOLDER: claim and reply counts; registered target 700] |

### 6.2 Manipulation and data-quality checks

[PLACEHOLDER: results of each check below, with pass or fail against the registered rule.]

- Blinding and position: share of "left" choices per rater and arm; attention-check failures; raters below 20 completed trials per primary arm.
- A3 adapter: canary and membership audits, and the leakage audit, before any rating.
- Freeze guard: no manifest id in any retrieval trace or export; the planted canary never appears.
- H2a instrument gate: extractor claim recall of at least .80 and judge α of at least .667 on the validation sample.
- Vignettes: share of stable items; the leak audit's flagged items and the sensitivity run.
- Withdrawals: Grantees who left and the data erased.

### 6.3 Primary family (Holm, m = 4)

**H1 Voice.** Prediction: friends pick the real reply less often for A3 than for A0; planning effect 15 pp (A0 .75, A3 .60).
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H2a Grounding.** Prediction: A3's ungrounded-fact rate has a 95% upper bound of at most 5%.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H3a Memory QA with abstention.** Prediction: on must-abstain items, A3 abstains correctly more often than A1.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H5 Decisions.** Prediction: normalised accuracy on held-out decisions has a one-sided 95% lower bound of at least 0.75.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

### 6.4 Secondary family

**H1b.** Prediction: A3 detection is equivalent to chance, 50% ± 10 pp (TOST).
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H2b.** Prediction: claim-check precision has a 95% lower bound of at least .90.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H3b and H3c.** Prediction: on answerable items A3 is not worse than A2 by more than 5 pp; accuracy and abstention precision and recall are estimated to ±5 pp.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H4 Style register.** Prediction: raters pick A3 over A2 in more than 50% of pairs, per relationship stratum.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H5b.** Prediction: A3 beats A0 and the majority class on the same decisions.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H6a and H6b.** Prediction: the best non-weight adapter beats persona plus retrieval by at least 5 pp; the weight-level adapter does not beat it.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H7.** Prediction: A3o and A3 differ in detection rate (two-sided).
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H8 Familiarity.** Prediction: stranger accuracy differs from 50% and from Grantee accuracy on the same opinion prompts (two-sided).
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

### 6.5 Elicitation family (own Holm family)

**H9 and H9a.** Prediction: E3 agrees with the Owner on more held-out items than E0 and than the length-matched Clen.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H10 and H10a.** Prediction: W1 does not beat E3 on agreement; on absence probes W1 answers more often than E3.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

### 6.6 Exploratory analyses (not pre-registered as tests)

These are labelled as unplanned or descriptive, as the registration requires. No claim in the abstract rests on them.

- Texting-frequency and AI-familiarity covariates; confidence AUC; ranking subtask. [PLACEHOLDER: results]
- Per-pool style results; distortion; calibration; frozen-set retrieval comparison. [PLACEHOLDER: results]
- Step estimates E1 − E0, E2 − E1, E3 − E2; seen and unseen contrasts; the exploratory Owner-only style run on a third-party training service. [PLACEHOLDER: results]
- Sensitivity runs: no-dodge, attention-check exclusions, all-items scoring. [PLACEHOLDER: results]


## 7 Discussion

*Written before any result exists. Each paragraph says what an outcome pattern would mean; the actual pattern is a placeholder.* [PLACEHOLDER: observed pattern across H1, H1b, H2a, H3a and H5; waits on the unblinded analysis.]

### 7.1 If the twin beats the baselines

If H1 holds, friends detect A3 less often than A0, and the pipeline's retrieval, style layer and fine-tuned voice add something a bio prompt does not. This would extend published work that tested acquaintance judges, such as the Individual Turing Test (Guo et al., 2026, arXiv 2603.01289) and IMPersona (Shi et al., 2025, arXiv 2504.04332). Those papers reported that systems were still detected.

A win over A0 does not mean the twin is indistinguishable. It would show an improvement, with the size read against the 15 pp planning effect and the IMPersona-implied 12 pp. [PLACEHOLDER: detection rates and the gap to the planning effects.]

### 7.2 If the twin matches the ceiling

If H1b holds and H5's lower bound clears 0.75, A3 is statistically close to chance for these raters and close to the Owner's own test-retest agreement on decisions. Park et al. (arXiv 2411.10109) report 72.8% against a 79.5% retest, about 0.92 of ceiling. A result in that range would be consistent with them.

Two cautions apply. Failing to reject chance is not evidence of absence, which is why H1b is a TOST test. And control arm C, two real Owner replies, shows how detectable even a perfect twin is, because one reference reply is only one sample of what the Owner might say. [PLACEHOLDER: arm C result, if enough pairs exist.]

### 7.3 If the twin fails

If A3 is detected as often as A0, or H2a's upper bound exceeds 5%, the registered conclusion is that a 4B model fine-tuned on a single GPU, with this pipeline, does not reach the target. The 4B model may do worse than the larger model on facts and decisions; that is the registered test, not a reason to swap arms afterwards. A3o's descriptive results would then show whether generator size, and not the pipeline, explains the gap (H7).

A mixed pattern is likely. Voice may pass while grounding or abstention fails, or the reverse. Each primary hypothesis is reported on its own threshold, and the Holm family is not collapsed into one verdict. [PLACEHOLDER: which hypotheses passed.]

### 7.4 Familiarity and elicitation

Strangers may do worse than friends, or below chance, as in the strangers' results of the Individual Turing Test (Guo et al., 2026). H8 is two-sided for that reason, and a below-chance result would be reported as a result.

On H9 to H10a, the registered expectation is a small lift, since E0 already reads the Owner's chats. The bank detects about 10 points and estimates smaller ones with an interval. [PLACEHOLDER: lifts; seen and unseen contrasts.]

### 7.5 Implications

For personal twins, the results say which layer carries voice, facts and decisions, and which failures a user would meet first. They also bear on the consent design. Grants are enforced before retrieval (ADR 0002), so a Grantee's twin is only as good as what that Grantee may see.

For replication as a product, the pipeline is configured per Owner, with one image and one configuration file each. A second Owner would need their own data, consent, a trained adapter and a fresh test set. [PLACEHOLDER: what the N=1 result predicts for a second Owner; the generalisation route is a plan of about five to twelve Owners, not yet run.]


## 8 Limitations

The main limit is that this is one person, so every result is about this Owner's future messages and not about people in general. We make no population claim. The generalisation route is a later study of about five to twelve Owners, which has not been run.

**Rater familiarity and blinding.** The primary raters are the nine Grantees, who have chatted with the Twin and may know its tells. They may also feel social pressure. We mitigate this with a stranger arm, no per-trial feedback and anonymous ratings, but a familiarity effect cannot be removed. The Owner built the Twin, is its beneficiary and cannot be blind; analysts are blind to arm labels only until the analysis script is committed.

**Self-report against behaviour.** Vignette answers are what the Owner says they would do. Self-report measures retest far better than behavioural tasks (median ICC 0.674 against 0.311; Enkavi et al., 2019, PNAS), but they are not behaviour. No result here supports the claim that the Twin predicts what the Owner will do. The questionnaires were validated on other populations, and the interviewer and item drafters are language models.

**Temporal drift.** The Owner's style after T may shift, and the post-T design measures exactly that. A drop between pre-T and post-T performance mixes drift with model weakness. Control arm C helps only if enough real reply pairs exist.

**A small model on a single GPU.** A3 is a 4B open model (Qwen3-4B-Base), fine-tuned with QLoRA on a 12 GB laptop GPU or a 24 GB Modal A10, with seeds and configurations limited by days of wall-clock time. Published systems used 7B and 8B models on years of one person's chat, so the match is partial. A 4B model may do worse than a larger one on facts and decisions. Training time and memory fit were unmeasured when the protocol was registered; a later measurement on synthetic data (A10, bf16, rank 16) gave 764 training tokens per second, a peak of 7.8 GB for SFT and 12 to 13 GB for a DPO step of 4 pairs (these early figures were superseded by the measurement below; the 2-hour estimate for a 3-epoch SFT run does not hold). A second synthetic run at full example length (up to 475 tokens), with GPU memory capped at 12 GiB to match the laptop, peaked at 8.9 GiB for SFT at 702 training tokens per second and at 9.1 GiB for DPO on pairs of up to 504 tokens (the 12 to 13 GB above came from a hand-written DPO step, not the trainer); generation from the trained adapter ran at 10 tokens per second, one reply at a time, which sets how long A2 and A3 generation take. A slice of the full-size export (2,720 examples, 179,977 training tokens) trained at 325 tokens per second with a peak of 5.1 GiB; a full epoch of 27,200 examples did not finish within a 90-minute limit, so one 3-epoch SFT run is about 4.6 A10-hours, roughly USD 6.6, and the Modal credit covers about 4 such runs, not 10; the laptop's measured rate decides how many seeds are run. On synthetic data, SFT with the same seed gave the same adapter hash across four containers, and generation was identical between two runs only when the same path (merged or unmerged adapter) and the same batch composition were used, so the registered A3 path and batch size are fixed before the first replay and replay items are batched in item order.

**Retrieval leakage.** Retrieval units contain neighbouring text, so a test item's answer could leak through its neighbours. The freeze guard removes items and their exchange neighbours, and the canary test checks it. A reworded copy of a vignette is not caught by the code guard; the overlap audit covers it, and its flag is noisy between short scenarios. A LoRA trained on replies to many Counterparts could also reproduce their content, which the canary and membership audits gate.

**Consent-limited data.** Counterparts with no consent are excluded, and those with context-only consent are used as model context and never shown. Third-party text is never shown across Grantees. This shrinks the usable data and may bias the sample toward the Owner's more consenting relationships. Sensitive Records go to a Vault and are excluded from the study.

**Ethics timing.** The independent ethics opinion runs in parallel with the first Grantee chats, so a reviewer may note that the study had already begun. [PLACEHOLDER: ethics opinion outcome and date.]

**Power and measurement.** Nine friends power H1 only for a large contrast; a 10 pp contrast would need many more trials per rater. The held-out bank of 200 detects an elicitation lift of about 10 points, not 5. H2a depends on a language-model extractor, validated against people on a sample of 100 replies. The corpus was observed during cleaning, so the registration uses the limited-observation option, not "not observed".


## 9 Conclusion

We tested whether a personal Twin, built from one person's own messages with consent-scoped memory, can be told apart from that person by friends who know them. The design is pre-registered, with a frozen post-cutoff test set, a rater-level confirmatory test and fixed thresholds. The Twin is a small (4B) model fine-tuned on a single GPU, compared with a base model, a persona prompt and retrieval alone.

[PLACEHOLDER: one-sentence result on H1, H2a, H3a and H5, with effect sizes and decisions; waits on the unblinded analysis.]

Whatever the pattern, the paper reports every pre-registered test and labels the rest as exploratory. The result is about one Owner. What we offer beyond it is a protocol, a replication kit and a consent layer that another person could rerun on their own data.


## Appendix

### A. Reproducibility and replication kit

The private data cannot be released, so we release everything needed to rerun the pipeline on other data. The kit contains:

- code, configurations and the evaluation harness (prompts, retrieval settings, model ids, seeds, question generators, rater interface);
- a synthetic persona corpus, structured like the real one, that lets the pipeline run end to end;
- the feedback schema and export format (`twin_turn`, `feedback_event`, the DPO and KTO export); no rows are released;
- the pre-registration, its amendments, and the power scripts with their outputs;
- a model card, a datasheet and a data statement [PLACEHOLDER: links; waits on writing them];
- aggregate metrics with confidence intervals, and rater-level data stripped of identifiers.

**The synthetic second Owner.** A fictional "Owner B" differs from the main Owner in budget ceiling, alert levels, model, relationship classes, limits, notice and scope versions and names. Replication is by configuration only: one image, one migration set and one configuration file per Owner. The test suite passes for either Owner when only `SPLINTER_TEST_OWNER` is changed. On its first run as Owner B, 43 tests failed, and each had the main Owner's values written in. No production code path assumed the main Owner, and the tests were made configuration-driven. A literal-scan test now checks for either Owner's identity in code, web and migrations.

**How a third party reruns it.**

1. Clone the repository and run the test suite twice, once per synthetic Owner, to confirm the setup.
2. Write a configuration file for a new Owner; no code change is needed.
3. Ingest their own exports through the ingestion command. Each chat source needs an exclusion file and a stated consent level, and the coverage report prints counts only.
4. Choose T by the counts-only rule, build the freeze manifest and record its sha256 in a dated addendum.
5. Train the style adapter on pre-T Records every Grant may see, then run the canary and membership audits.
6. Generate the arms for the frozen items, run the rating sessions and the scoring scripts, and compare the manifest hashes.
7. On request, a trusted reviewer can rerun the harness on the private data under an agreement and check the frozen hashes.

### B. Pre-registration deviations log

Nothing was posted when Amendments 1 to 1g were made, so they amend the draft and are not deviations. Any later deviation goes in a dated log before the affected analysis is unblinded.

[PLACEHOLDER: dated deviations, each with reason and effect, for example a change of A3 seed rule, a fitted model that did not converge, or a failed adapter audit; waits on the study.]

### C. Research log summary

| Date | Decision |
|---|---|
| 2026-12-20 | Amendment 1g: elicitation starts only after wave 2; held-out bank of 200; elicited arms scored on decisions only. |
| 2026-12-20 | Amendment 1f: style items are the Owner's own replies; own writing gets topic-prompt items. |
| 2026-12-20 | Ingestion requires a per-run consent level and an exclusion file for every chat source. |
| 2026-12-19 | Amendment 1e: the embedding model is chosen on a pre-T development set by recall@10. |
| 2026-12-19 | Amendment 1d: H2a counts world facts only, not the writer's own states or plans. |
| 2026-12-19 | Amendment 1c: H2a is measured by a blinded extractor and judge, with Korn-Graubard bounds. |
| 2026-12-21 | Amendment 1n: A2 is A3's exact pipeline with the base 4B model, no adapter and no style pool. |
| 2026-12-21 | Amendment 1m: W1's adapter may also be trained and generated on Modal's cloud GPUs; same limits as Amendment 1l; no hypothesis, arm or threshold changes. |
| 2026-12-20 | Amendment 1l: A3 may be trained and generated on Modal's cloud GPUs as well as the laptop; same data scope and recipe. |
| 2026-12-19 | Amendment 1b: "Twin" means A3 in every hypothesis; rating waits for A3, with no fallback arm. |
| 2026-12-19 | Amendment 1: A3 is the fine-tuned 4B model; 50 trials per arm; stranger contrast two-sided. |
| 2026-12-19 | Replication is by configuration only, shown with a synthetic second Owner. |
| 2026-12-18 | T is chosen by a counts-only rule, with five required relationship classes (D7). |
| 2026-12-18 | Each Grantee rates only their own conversation; third-party text is never shown across Grantees (D4). |
| 2026-12-18 | Thresholds fixed: ungrounded facts at most 5% (D1); normalised accuracy lower bound at least 0.75 (D2). |
| 2026-12-18 | Behaviour is learned behind one learner seam, outside the weights by default (ADR 0006). |
| 2026-12-18 | Training runs only on the Owner's own laptop GPU (later widened to Modal by Amendment 1l); the weight-trained model serves only the Owner. |
| 2026-12-05 | Fine-tuning carries style only; Grants are enforced before retrieval, never by prompt. |

### D. Data and code availability

The code, configurations, evaluation harness, synthetic corpus, pre-registration and power scripts are public [PLACEHOLDER: repository URL and release tag; OSF registration link]. The Owner's Records, the Counterparts' text, the rater-level responses and the frozen items are private, to protect the people in them. We publish only aggregates, confidence intervals and the sha256 of the frozen manifest, not row hashes. Withdrawn data is erased. Grantee transcripts are kept until withdrawal or the study's end on 31 December 2028, whichever is first.


