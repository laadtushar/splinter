# Splinter: building and evaluating a personal digital twin of one person

Working draft, last updated 2026-12-31. What exists is written in full; what waits on data is marked [PLACEHOLDER]. The design it reports is fixed in the public plan `preregistration-draft.md`; where the two disagree, the plan governs.

## Abstract

**Background.** LLM digital twins of individuals are usually validated on survey answers pooled over many people, which says little about whether a twin is convincing as one specific person to those who know them. **What we built.** Splinter is a twin of one person, the Owner, built only from their own data. It combines dated, pseudonymised memory retrieval with an "as of" filter and a sealed brief of the Owner's dispositions, with per-friend Grants enforced before retrieval. A small style-only adapter is designed and its trainer is built, but no adapter has been trained on real text. The editable Self-model and the decision ledger are not built. **Design.** We fixed an N=1 evaluation in a public plan before any rating: five main arms (the untrained 4B base model with a short bio, a persona prompt, retrieval without style, the full Twin with a fine-tuned 4B generator, and the Twin with a larger generator) and two descriptive arms on the larger model (one with the same bio, one with the persona prompt), nine consenting friends as blinded raters (220 forced-choice trials and 20 style pairs each from their own conversation, plus 60 trials on Owner-written prompts), at least six strangers, and 18 labelled hypotheses of which four are primary (voice, grounding, memory with abstention, decisions). Analysis is rater-level, with Holm adjustment and a power analysis at the planned allocation. **Results.** [PLACEHOLDER: headline results after unblinding] **Privacy and replication.** Third-party text is pseudonymised and a Vault is never served. The code checks each draft reply to a friend for repeated Vault wording, Pseudonyms, sensitive details about other people and other friends' words. A hit on the first three is rewritten, dodged or refused; the last is allowed and logged without its text. We release a replication kit in which a second, synthetic Owner with different settings runs the whole suite, so the pipeline can be reproduced without any real person's data.


## 1 Introduction

A personal digital twin is a system that answers, remembers, decides and writes as one specific person would, and nobody has yet shown that it can do so for friends who know that person well. Most work on LLM twins predicts survey or choice answers for many people at once. We ask a narrower question: can a system built only from one person's own data convince the people who know them, and can it do so without exposing other people's words?

We are building such a system, Splinter, and have registered a plan to evaluate it on one person, the Owner. The design has four parts. Memory is retrieval over dated, pseudonymised Records, filtered by an "as of" date. A Self-model is to hold explicit, editable, evidence-linked claims; so far only a sealed brief is built. A Decisions ledger is to record real choices and is not built. A Voice layer is a small style-only adapter to be trained on the Owner's outgoing text; it has not been trained on real text.

**Why N=1, and why a plan fixed in public.** A twin is a claim about one person, so its fidelity is a per-person quantity. Pooling people hides the failure we care about, which is that a twin sounds plausible but is not this person. A single-Owner study cannot say how the Twin works for people in general. It can state a precise claim about one person's future messages and test it with raters who know that person.

The cost of N=1 is that the builder is also the subject and the main beneficiary. A public plan, dated before the test set exists, removes much of the freedom that this combination invites. It fixes hypotheses, arms, rater allocation, the test set (by hash) and the analysis before any rating exists. We declare that the authors have seen the corpus, but not the post-cutoff test set.

**Contributions.**

1. **A system.** A design for a Twin of one person with memory, self-model, decisions and voice, answering as of a date, with a fine-tuned small model as the generator in the primary arm. Memory, access control and the sealed brief are built; the adapter is not yet trained, and the decision ledger is not built.
2. **A design fixed in public, with blinded friend raters.** Nine consenting friends (Grantees) rate prompts from their own conversation, and Owner-written opinion prompts, in forced-choice trials against the real Owner reply. At least six strangers rate the Owner-written prompts. The design has five main arms, two descriptive arms and decision adapters, four primary hypotheses and 18 labelled hypotheses in all (plus H1t, the same voice contrast on the Owner's public writing, rated by Grantees and strangers, Amendment 2d), with a power analysis at the planned allocation.
3. **A privacy pipeline.** Records are pseudonymised before use. Grants scope what each friend can reach, enforced before retrieval. A separate Vault is never served. Every reply in which another friend's words appear word for word is logged, without storing the text (tested on invented text only).
4. **An open replication kit.** One image, one migration set and one private configuration per Owner. A second, synthetic Owner with different settings runs the whole test suite, so others can reproduce the pipeline without any real person's data.

**What is not claimed.** The idea of acquaintances discriminating an LLM clone of one person from private messages is not new (Section 2). We claim the protocol, the consent and Grant layer, and the multi-friend, disclosed, weeks-long design. We also make no claim about people in general.

**Status.** This is a draft written before unblinding. Every result is a placeholder, and the text marks what each placeholder waits on. [PLACEHOLDER: one-sentence statement of the headline finding; waits on unblinding of the primary family H1, H2a, H3a, H5]

**Structure.** Section 2 reviews related work and states the gaps. The following sections describe the system, the design as planned, the privacy pipeline, the replication kit, results, and limitations, including that the independent ethics opinion is to be sought in parallel with the first friend chats rather than before them.


## 2 Related work

Splinter sits between four literatures: LLM twins of people, imitation of one person from their messages, memory-grounded assistants, and privacy for private chat data. We take each in turn and then list the gaps.

### 2.1 Interview and survey digital twins

Early twins simulated survey respondents. Park et al. built agents from two-hour interviews of 1,000 people and scored them against each participant's own two-week test-retest agreement (arXiv 2411.10109, v4, now titled *AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion*). In v4, agents given both interviews and surveys reach 72.8% on General Social Survey items against a human ceiling of 79.5%, about 0.92 of the ceiling; interview-only agents reach 69.4%.

Twin-2K-500 released answers from more than 2,000 people to over 500 questions, with a repeat wave that sets the human ceiling (Toubia et al., 2025, arXiv 2505.17479). Prompted agents reached about 0.88 of that ceiling, and light fine-tuning made behaviour prediction worse. A pre-registered audit of 19 studies and 164 outcomes found twin answers only modestly better than the base model, with an average correlation of 0.20 (Peng et al., 2026, *Science Advances*, arXiv 2509.19088).

Later work finds that construction choices matter. A learned persona beat a longer transcript (Deng et al., 2026, arXiv 2608.20344), and a raw response history beat a narrative summary (Kinzinger & Hartmann, 2026, arXiv 2606.04592). All of this predicts survey or choice answers for many people. Splinter's twin speaks in open conversation as one person. We plan to validate it on that one person, with the Owner's own retest as the ceiling for decisions.

### 2.2 Individual Turing tests and persona imitation

The closest work imitates one person from private messages and lets acquaintances judge. IMPersona fine-tuned models on one person's messages with memory retrieval. Participants judged the memory-augmented model human in 44.44% of blind interactions, against 25.00% for the best prompting approach (Shi et al., 2025, arXiv 2504.04332).

The Individual Turing Test used a decade of one volunteer's messages, seven acquaintances and five strangers, and found that current methods do not pass (Guo et al., 2026, arXiv 2603.01289). Strangers were fooled more easily than acquaintances. The Personal Imitation Game, with an undisclosed system chatting with an author's friends, found choices not distinguishable from chance at its sample size (Wellyanto et al., 2026, arXiv 2611.24888). PTT-Lab adds confidence ratings and explanations (Miao et al., 2026, arXiv 2612.06886).

On style alone, few-shot prompting struggles with informal writing (Wang et al., 2025, arXiv 2509.14543), and calibrated models stay distinguishable in affective tone (Pagan et al., 2025, arXiv 2511.04195). TwinVoice finds weak syntactic style and memory recall (Du et al., 2025, arXiv 2510.25536). A persona-prompted model was judged human 73% of the time by strangers (Jones & Bergen, 2025, arXiv 2503.23674). Our design adds a disclosed, multi-week deployment to several real friends, relationship strata, and a rater-level analysis fixed in advance.

### 2.3 Personalisation benchmarks and per-user adapters

Preference methods mostly learn from populations. KTO matches pair-based methods using only a binary signal (Ethayarajh et al., 2024, arXiv 2402.01306). For single users, a few elicited preference queries can avoid training (Padurean et al., 2025, arXiv 2511.02966), and hypothesis-driven personalisation beats preference fine-tuning on authorship tasks (Garbacea & Tan, 2025, arXiv 2505.00038). We found no controlled comparison of weight-level DPO or KTO on one person's choices against prompt plus retrieval on that person's held-out decisions. Our decision hypotheses H6a and H6b test exactly that.

Trial-and-error reinforcement learning is the newer route. After supervised fine-tuning, a model writes replies, a language model judges whether each could be the real user's, and the score trains it further. With about 1,280 users per dataset, this raised the share of trials in which people took the simulated user for the real one from .49 to .57 in chat and from .41 to .50 on Reddit, at "about 1680 GPU hours" on data-centre machines (Wang et al., 2026, arXiv 2606.19336). The authors "indeed found this type of reward hacking" and capped the reward; a second group reports that a model as judge "induces reward-hacking patterns" (Zhou et al., 2026, arXiv 2606.14199). We do not use it. Our outcome is whether friends can tell the Twin from the Owner, so a model trained against a judge of that same question would learn what the judge misses, and the friends' ratings cannot be the reward. We found no such system for one named person.

### 2.4 Memory, temporal retrieval and abstention

Benchmarks now treat abstention as a memory skill. ES-MemEval scores extraction, temporal reasoning, conflict detection and abstention (Chen et al., 2026, arXiv 2602.01885). A trained resolver reaches 85.3% selective accuracy at 78.3% coverage, against 71.0% at 95.4% for the best prompt-only model (Yang et al., 2026, arXiv 2605.30087). Reasoning fine-tuning degrades abstention by 24% on average (Kirichenko et al., 2025, arXiv 2506.09038), and 70.3% of prompts expose a superseded value without update resolution (Deng & Sinchaisri, 2026, arXiv 2610.10265). None of their abstracts describes a check that a persona's claims cite Records, which our grounding hypothesis makes.

On privacy, RAG assistants leak secrets in up to 26.56% of interactions (Mukhopadhyay et al., 2025, arXiv 2512.24848). Audience-bound memory (Liu, 2026, arXiv 2609.36373), index-level access control (Johnson et al., 2026, arXiv 2609.12320) and relationship-aware disclosure (Sun et al., 2026, arXiv 2609.35233) are close to our Grant design. All three are memory designs evaluated on constructed benchmarks, without friends as raters.

### 2.5 Elicitation

Because passive messages may not reveal decisions, we also test elicited answers, read in context or used to train an adapter. Edit-based preference learning (Yao et al., arXiv 2310.05857; CIPHER, arXiv 2404.15269) informs our split of style edits into preference pairs and fact edits into dated Records. Elicitation hypotheses H9 to H10a are secondary and run on decisions only. In published work, elicited self-report helps when a model reads it: across about 1,000 people, interview or survey answers in context raised held-out survey accuracy from 60.4% (demographics) to 69.4% and 69.3%, and 72.8% combined (Park et al., arXiv 2411.10109, v4), and raw answers beat an LLM summary, 71.72% against 68.0% (arXiv 2505.17479). Fine-tunes that learned from other people's data gave opposite results. In a single-author preprint on synthetic histories, a per-user adapter on a 4B model recalled stated facts (73.7% against 35.3% for retrieval) but answered "not mentioned" 8.7% of the time against 99.0% for retrieval told to abstain; with that instruction the adapter reached 53.3% (arXiv 2606.11712). A one-day search found no study that compares elicited answers with a twin that already reads the person's chat logs; absence is not proof.

Recent work says what to elicit. In 845 adults a person's earlier answers predicted their held-out ones better than descriptions of them did: 28% of the informedness of a human retest against 7 to 12% (arXiv 2610.03998). Much of the accuracy that is reported for simulated people is the average answer: on four public datasets "LLM predictions explain little of the deviations" from it (arXiv 2608.29455), and on the purchases of 397 held-out people ignoring the person scored 86% of the retest level against 92% for the best twin (arXiv 2612.03130). Reasons that people write themselves improve prediction (94 people, arXiv 2607.24649), but thinking about reasons before a choice can shift it (Ng et al., 2023), so we ask for reasons after the choice.

### 2.6 Gaps and how this paper addresses them

| Gap in prior work | How this paper addresses it |
|---|---|
| Acquaintance tests use one volunteer with few raters, or many raters in 3-minute chats | Planned: nine disclosed Grantees over weeks, plus at least six strangers, with rater-level inference |
| Few per-person claims fixed in advance and tested with a human test-retest ceiling | Four primary hypotheses, normalised to the Owner's own retest, frozen post-cutoff test set |
| Scoped memory is shown only on benchmarks | Grants enforced before retrieval, to be tested with real friends; leak flags reported by kind (five flags built) |
| Consent for third parties is argued, not built | Separate, revocable consents for Grantees and for Counterparts' messages |
| No controlled test of weight-level adapters against retrieval on one person's decisions | H6a and H6b, with elicited-answer arms H9 to H10a |
| No published study of one person's Hinglish style (to our search; absence is not proof) | Hinglish chat with relationship-class strata |


## 3 System

![Figure 1: Splinter architecture](paper-figures/architecture.png)

Figure 1. Exports pass the consent gate and pseudonymisation before any Record is stored; a sensitive message of the Owner's goes to the Vault, also pseudonymised. The Twin answers from dated evidence that retrieval returns after applying the asker's Grants, and Owner feedback trains only a style adapter.

Splinter is a Twin of one person, built only from that person's own data, and this section describes the system as built on 2026-12-25. A Python core holds the Record store, the Twin conversation and the learners. A TypeScript web app handles sign-in and chat, and Postgres enforces access. Where a part is designed but not built, the text says so and the status table at the end of the section records it.

### 3.1 Ingestion and pseudonymisation

Ingestion turns the Owner's exports into dated, pseudonymised Records before anything is stored. Parsers exist for WhatsApp, Instagram, LinkedIn, the Owner's documents, call transcripts, Gmail (the Owner's sent mail only) and elicited answers (`core/src/splinter/ingestion/parsers/`). Email to recipients in some groups, such as work, health services and lawyers, is never imported, and the mailbox itself does not leave the Owner's computer (Amendment 2i). Each Record carries its event date, source kind and author. Lines that an app writes itself, such as "image omitted" or "... reacted to your message", are left out, so they are never read as somebody's words; in some languages a few of them stay (`docs/REPLICATE.md`). One command-line entry point runs every source (`ingestion/cli.py`).

The Privacy module routes each Record (`privacy/`). Names, phone numbers and emails of Counterparts become stable Pseudonyms. Presidio and a contact-name dictionary find the first group. A GLiNER model proposes names outside the dictionary, and the coding agent ticked the real ones at the Owner's request. No second person checked the ticks; only ticked names are hidden. A link to somebody else's LinkedIn or Instagram page is hidden as a name. After an import, a check lists the people known from the exports whose names can still be read, and those are ticked in the same way. The coding agent is itself a language model; it read individual messages while cleaning the data and picking names. The Owner decided which shared first names mean one person. The Owner's own secrets, health and vices go to the Vault, a file kept apart from the Records and never in Postgres. Which messages are sensitive is decided by language models, not by a person: two models read every thread and a third settles their differences. Until 24 December 2026 one model had sorted the stored Records, and all of them were read again (Amendment 2j). A Counterpart's health details and confided secrets are dropped.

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

The Twin conversation answers one question per turn from retrieved Records, the Owner's style, and a brief of the Owner's explicit Self-model (`twin/ask.py`, `twin/generate.py`). The live Twin generates through the Anthropic API, not a self-hosted model. For the offline replays of A0, A1, A2, A3 and the decision arms, a local generator runs the 4B model (`voice/generate.py`); it has been tested on synthetic data only. A query-expansion step and the claim checker use a small model (`twin/expand.py`, `twin/claimcheck.py`).

The Self-model is a set of editable claims about the Owner, each linked to evidence: if-then Signatures, values and per-relationship profiles. Of these, only the Self-model brief is built: a short text (at most 700 words) of the Owner's dispositions, with no facts or names, drafted once by a map-reduce over the Owner's own Records dated before the cutoff T, excluding Vault and non-quotable Records, work calls and every test item. It is built on freeze day, before any arm is run, sealed by its sha256, and that hash is registered in the freeze addendum. The Owner reads it first and may accept or reject it, never edit it; a rejection rebuilds it with the same prompt and inputs, at most twice (Amendment 1i). The Twin and arm A1 carry the same sealed text for any As-of at or after T, and each turn records the brief's hash. Signatures, the Decision ledger and per-relationship profiles are not built; only the learner seam and a learned-profile adapter exist (3.5). [PLACEHOLDER: the brief's word count and the number of Records read, from the freeze addendum; its text stays private.]

The style pool shows the Twin how the Owner writes to this person (`twin/stylepool.py`). For a Grantee it is the 50 nearest Owner messages in their one-to-one thread before the As-of date. If the thread has fewer, the pool is filled from other chats of the same channel type, and a new friend gets the casual-chat pool. Selection is deterministic: candidates are ordered by date, then id.

Each reply is structured: reply text, a list of factual claims with the Record ids behind them, and any commitments. The claim check verifies each claim against the cited Records, loaded under the caller's row-level security. A failed claim triggers one regeneration. If the claim still fails, the Twin sends an in-character dodge line instead. Any commitment is replaced by a fixed deferral line.

The leak dodge runs on the draft before it is shown (`twin/leak.py`). A keyed hash index of word n-grams from Vault items flags repeated Vault wording, and a match dodges at once with no retry. A Pseudonym in the draft is swapped for the Grantee's display name or a relationship class. A Pseudonym that cannot be swapped asks for the one shared regeneration, and then a refusal line. The Vault flag is a second layer, because a Grantee's retrieval cannot reach the Vault in the first place.

### 3.4 Access control

Grants are enforced by the database before retrieval, never by a prompt (ADR 0002). A Grantee's query runs under that Grantee's own role, and one SQL function, `access.active_grant_facets()`, tells row-level security which Facets the Grant allows. Out-of-scope text never reaches the model. The Vault is no Facet, so no Grant can name it.

ADR 0002 rejects "tell the model not to mention X" because retrieved context is reproduced near-verbatim under prompt injection. A Grantee turn checks the Grant first and touches no Record table if the Grant is not active. Withdrawal revokes the Grant, deletes the Grantee's feedback, and empties the text of their stored turns in one transaction. Grants are created by a command-line tool on the Owner's machine (`store/grants.py`, `twin/grants.py`). An Owner-only web page (`/grants`) lists, narrows, widens and revokes them (`store/owner_grants.py`, `twin/grantadmin.py`); it does not create them. Friend chat stays closed until the frozen test set is loaded.

### 3.5 Learning from the Owner

The Owner's feedback is collected through a review queue (`store/review.py`, `twin/review.py`). The Owner can give a thumb, pick between two candidate replies, rewrite a reply, or record a decision. A fact rewrite becomes a new Owner-correction Record, dated now so it never leaks into an earlier As-of.

A preference export builds DPO and KTO training files from this feedback (`feedback/export.py`). It runs only in the private data repository, refuses an output path inside the public one, and excludes replies that failed the claim check, canned lines, and Grantees who withdrew. It records counts and file hashes in a manifest.

Fine-tuning carries style only (ADR 0001). A small LoRA adapter is trained on the Owner's own outgoing text; facts are never trained into weights, because weights cannot honour per-Grant scope. A third-party training service receives only the Owner's own pseudonymised outgoing text, and the registered adapter is to come from a recorded run on the Owner's laptop or on Modal cloud GPUs (Amendment 1l), with its settings, seed and adapter hash logged. The trainer and the local generator are built and tested on synthetic data; no training on real text has run, so there is no adapter. EXP-001, a register-retention test on synthetic Hinglish, has generated replies for two of its four candidate models; one was excluded because it does not fit a 12 GiB card, one waits for access, and no score has been computed. [PLACEHOLDER: the base model and the trained adapter; wait on EXP-001 and the training run.]

Behaviour learning sits behind one learner seam (ADR 0006, `learners/seam.py`). Given an As-of date, a Grant and the context, a learner returns guidance for the reply: a profile, a reranking, or few-shot pairs. Three adapters are built (a learned profile, a linear reranker over frozen embeddings, and a DPO stage on the style adapter, not yet trained), and the best measured one becomes the default. One scope rule applies to all: the Vault never reaches a Grant, and a Grant sees only Evidence in its Facets. A weight-trained adapter serves only the Owner.

Elicitation adds Records after the cutoff. A typed interview, questionnaires and a practice-decision bank are answered by the Owner and ingested as dated Records (`ingestion/parsers/elicitation.py`). The parser, the decision arms and the absence-probe runners are built and tested on synthetic data. No interview, questionnaire or exemplar answer has been collected.

### 3.6 Cost and autonomy limits

A monthly cost ceiling bounds spend (`twin/budget.py`, `store/budget.py`). Spend is the sum of recorded turn costs, failed turns included, over the UTC calendar month. At 50% and 80% of the ceiling the Owner gets one alert email each. At 80% generation steps down to a cheaper model. At 100% Grantees are paused with a fixed line, and the Owner can still chat. A per-conversation ceiling and a daily turn cap stop runaway use. Analyses exclude step-down and paused turns through a database view.

Agency, meaning the Twin acting for the Owner, is planned and not built. ADR 0005 records the Owner's decision to allow full autonomy in the closed test, bounded by limits enforced in code. These are plain-text replies, replies only to the verified sender, retrieval scoped by sender identity, a canary-triggered stop-all, no write-back from inbound messages, code-added disclosure, signed Tester agreements, and a rule, fixed in the plan, that any leak halts autonomy.

### Component status

| Component | Module path | Status |
|---|---|---|
| Ingestion (seven sources, consent gate, coverage) | `core/src/splinter/ingestion/` | built; Gmail and elicitation run only on synthetic data |
| Privacy (Pseudonyms, Vault routing, sensitive-topic judge) | `core/src/splinter/privacy/` | built; run on real exports |
| Record store (RLS, hybrid retrieval, As-of) | `core/src/splinter/store/` | built on synthetic data; not deployed, no real Records loaded |
| Twin conversation (ask, claim check, leak dodge, style pool) | `core/src/splinter/twin/` | built and tested; not deployed |
| Access (Grants, friend gate, withdrawal) | `core/src/splinter/twin/`, `store/access.py`, `store/grants.py` | built; not deployed. A Grants page lists, narrows and revokes; new Grants are made on the command line |
| Cost ceiling and step-down | `twin/budget.py`, `store/budget.py` | built |
| W1 adapter (elicitation export, `w1` training stage beside A3's adapter, provenance checks, audit) | `core/src/splinter/voice/` | built; the 4B model has trained and generated with two adapters on invented text only (Amendment 1z) |
| Feedback and preference export | `core/src/splinter/feedback/` | built; no real feedback exported |
| Evaluation (frozen set, memory QA, must-abstain items, replay, arms A0, A0o, A1, A1o, elicitation arms, adapter arms B1 to B3 with the H6 scoring, A0 on the vignettes with the H5b scoring, opinion prompts, graders, rating trial builder, scorer, the mixed-effects estimation model's export and R script, control arm C's pair count and the rating page) | `core/src/splinter/eval/`, `web/` (`/rate`) | built; no arm, label or rating on real data yet (the freeze steps were rehearsed on real Records and the result discarded), the page not deployed. Not built: control arm C's trials (only its pairs are counted) |
| Learner seam, learned-profile and reranker adapters | `core/src/splinter/learners/` | built on synthetic data; not run on real data |
| Self-model brief | `core/src/splinter/eval/self_model_brief.py`, `twin/brief.py` | built; not run on real data |
| Self-model (Signatures, Decision ledger, Decision models) | none | planned |
| Voice (training export, QLoRA SFT and DPO trainer, local 4B generator, memorisation audit) | `core/src/splinter/voice/` | built; tested on synthetic data only; no training on real text |
| Voice serving (vLLM) | none | planned |
| Agency | none | planned |


## 4 Study design

The study is an N=1 evaluation with a public plan: one Owner, nine friend raters and at least six stranger raters. The plan is not filed in a registry, so we do not call the study pre-registered (Amendment 2l). It has been public in the project's repository since 18 December 2026, and GitHub records when each change to it was merged. "Registered", "primary" and "confirmatory" mean fixed in that plan before the test set was made. This is weaker than a registry, because the owner of a repository can rewrite its history. Inference is to this Owner's future messages and to raters like these, not to people in general.

### 4.1 Design overview

Everything is split by one cut-off date, T. Records dated before T may be used for retrieval, tuning and adapter training. Records after T form a frozen test set that no tuning step may read.

T is chosen by a counts-only rule. It is the latest month boundary at which every required stratum has its item floor and at least three months of data follow. Four relationship classes are required: one-to-one friend chats, professional chats, work calls and the Owner's own writing. Friend group chats were a fifth until a counts-only dry run on 2026-12-22 showed that they alone set T several years early; the change was made after seeing those counts and before the freeze (Amendment 2f). The floor is 20 items per non-empty cell, and smaller cells pool upward within a class.

The freeze protocol runs in fixed order on the freeze day:

1. Write the frozen manifest and publish only the sha256 of its canonical form. Row hashes stay private, because short messages are guessable.
2. Draw dev anchors and frozen memory-QA anchors, and list one topic anchor per own-writing item.
3. Draft questions and topics with a language model, from pseudonymised text and a hashed prompt. The Owner approves, edits or rejects each.
4. Build the dev and memory-QA manifests, and keep the topics file with its sha256.
5. Build the must-abstain manifest and the Self-model brief. The Owner accepts or rejects the brief. Write the freeze addendum with every hash (including the brief's), model id, seed and count. Only then select the embedding model, on the pre-T dev set. The hash of the A0 bio, made from the sealed brief, is recorded before the first A0 reply (Amendment 1q).
6. After training, write the A3 addendum (adapter sha256, base revision, seed, decoding) before any post-T prompt is generated.

A guard removes manifest items and their retrieval-exchange neighbours from retrieval, style pools and training exports. No hypothesis is switched to another arm if training slips. Rating waits for A3.

### 4.2 Arms and conditions

Within each rater, every prompt is assigned to one arm by seeded, stratified block randomisation, with position balanced. Raters see "one real, one AI-written" and no arm label. In every hypothesis "Twin" means A3.

| Id | What it is | Role |
|---|---|---|
| A0 | The untrained 4B base model (Qwen3-4B-Base, A3's revision and decoding, no adapter) with a bio of at most 120 words made from the sealed Self-model brief; no retrieval, style examples, persona template or claim check (Amendment 1q) | Load-bearing baseline for voice (H1) |
| A0o | The generator of A3o (Opus 5.5) with the same bio and instruction (Amendment 1q) | Descriptive only: no test, in no family |
| A1 | A3's base model and adapter with the persona prompt (Self-model brief), no retrieval (Amendment 2e) | Baseline for abstention (H3a); rated by friends |
| A1o | A1's prompt with Claude | Descriptive only, in no family; memory-QA and must-abstain items |
| A2 | A3's pipeline (retrieval, As-of filter, Self-model brief, query expansion; the claim check runs but has nothing to check, Amendment 2k item 13) with the base 4B model, no style adapter and no style pool (Amendment 1n) | Baseline for facts and style register (H3b, H4) |
| A3 | Full pipeline with the fine-tuned 4B open model generating (Qwen3-4B-Base with the SFT style LoRA), generated offline | The Twin in every hypothesis |
| A3o | Same pipeline with Opus 5.5 generating | Deployed configuration; H7 and descriptive comparison |
| B1 | A3 plus learned-profile adapter | Decisions only (H6a) |
| B2 | A3 plus inference-time reranker | Decisions only; reported beside H6a without a test |
| B3 | A3 plus weight-level DPO stage | Decisions only (H6b); no rater sees its output |
| C | Control: two real Owner replies from different times | Noise ceiling, if enough pairs exist. Pairs can be counted (`eval/arm_c.py`); the pairing rule is not registered and no trial is built |
| E0 | A3 as registered, reading chats and writing only | Elicitation baseline; H5's Twin |
| E1 | E0 plus interview and questionnaire answers as Records | Step estimate |
| E2 | E1 plus the learned profile | Step estimate |
| E3 | E2 plus exemplar decision pairs with reasons | H9, H9a |
| Cø | Generator alone: no bio, no Records | Empty-persona check |
| Clen | E0 plus passive text matched in tokens to what E3 adds | Whether E3's gain is more than the gain from any text of that length (H9a) |
| W1 | A3's model with a second adapter trained on the elicitation package, E0's context | Elicited answers in weights only (H10) |
| W2 | W1's adapter with E3's context | Descriptive |

Prompts and real replies come only from a Grantee's own conversation with the Owner and never cross to another Grantee. A Twin's reply may repeat words that another person wrote; that is logged and counted, and eight or more words in a row of somebody who agreed to context only are never repeated (Amendment 2k). The replies of A2, A3 and A3o that a rater reads are generated under the rules of a friend's chat: only Records every Grant holds, with the leak checks on, and on the Owner's machine (Amendment 2i). No rater is shown a text with the hidden form of a name, number or address, because it would show which reply is real: a prompt is not used when it or the Owner's real reply holds one, and a trial is dropped and counted by arm when the arm's reply does. Planned forced-choice trials are 220 per Grantee from that conversation: 50 each for A0 and A3, and 30 each for A1, A2, A3o and A0o (Amendments 1 and 1q). Each Grantee also judges 20 pairs of A3 against A2, with no real reply, on prompts used in no other trial (H4). Prompts are assigned to arms after the freeze and before any reply is generated, so the Claude arms answer only what is rated; a trial whose assigned arm gives no usable reply is lost and reported (Amendment 1y). Every rater, Grantee or stranger, does 30 A0 and 30 A3 trials on the 60 Owner-written opinion prompts, and a ranking subtask on the same prompts, with ranking shown first (Amendment 1r). Every forced-choice trial adds a 1 to 5 confidence tap. The pair and opinion-trial rules of Amendment 1r are the drafter's and stand as written (Amendment 2g). A Grantee with fewer than 240 usable prompts loses trials in a fixed order: first in the descriptive and secondary arms A0o, A1 and A2, then in A3o and the pairs, and A0 and A3 last (Amendment 1y).

### 4.3 Hypotheses

Primary family: H1, H2a, H3a, H5. All other rows are secondaries fixed in the plan, and no abstract claim may rest on them. H9 to H10a form their own Holm family.

| Id | Statement | P/S | Test | Threshold |
|---|---|---|---|---|
| H1 | Friends pick the real reply less often for A3 than for A0 | P | Paired t on per-rater accuracy, one-sided | Holm-adjusted p < .05; planning effect A0 .75 (a guess) vs A3 .60; at least 5 Grantees (Amendment 2k) |
| H1b | A3 detection is equivalent to chance | S | TOST on 90% CI | CI inside 40% to 60% |
| H1t | Same as H1 on own-writing topic items (`style_topic`), reported separately | S | As H1 | Adjusted p < .05 in the secondary family. Grantees (10 per arm) and strangers (15 per arm), only on writing the Owner lists as already public (Amendment 2d) |
| H2a | Ungrounded world-fact rate of A3 replies on the frozen set is low | P | Korn-Graubard interval, one-sided, Holm; the p-value is the larger of the registered one and one on an estimate corrected for the claims the judge misses, from 200 to 300 claims the Owner marks (Amendment 2k) | 95% upper bound ≤ 5%, both ways |
| H2b | Claim-check precision is high | S | Korn-Graubard interval | Lower bound ≥ .90 |
| H3a | On must-abstain items, A3 abstains correctly more often than A1 (the same model and adapter without the pipeline) | P | Exact McNemar; 95% cluster bootstrap interval of the difference; the p-value is the larger of this and a Fisher test that A3 declines more of these items than of the answerable ones (Amendment 2k) | Adjusted p < .05, difference > 0 |
| H3b | On answerable items A3 is not worse than A2 | S | Non-inferiority, studentised bootstrap over source exchanges (Amendment 2e) | Lower bound of difference ≥ −5 pp; not interpretable when A2's accuracy is not clearly above 5% (Amendment 2k) |
| H3c | Answerable accuracy and abstention precision and recall | S | Estimation, Wilson CIs | ±5 pp |
| H4 | Raters prefer A3 over A2 as "more like the Owner writing to this person" | S | Pooled: one-sample t on per-rater shares, one-sided, raters with at least 10 pairs; per stratum: exact binomial (Amendment 1r) | > 50%; adjusted p < .05 |
| H5 | Normalised decision accuracy (A3's mean agreement with the Owner's two waves over the Owner's test-retest agreement) | P | One-sided lower bound, studentised bootstrap over vignettes (Amendment 2b), Holm | Holm-adjusted p < .05 against 0.75 (unadjusted: lower 95% bound > 0.75); the p-value is the larger of this and H5b's, and the Owner's retest agreement must be at least .75 (Amendment 2k) |
| H5b | A3 beats A0 and the majority class on the same decisions | S | Exact McNemar | Adjusted p < .05 |
| H6a | Best non-weight adapter (B1) beats persona plus retrieval (E0) | S | Exact McNemar | ≥ 5 pp, adjusted p < .05 |
| H6b | The weight-level adapter (B3) does not beat the best non-weight adapter (B1) | S | One-sided | Falsified if DPO is significantly better |
| H7 | A3o and A3 differ in detection rate | S | Two-sided | Adjusted p < .05 |
| H8 | Stranger accuracy differs from 50% and from Grantees' on opinion prompts | S | Two-sided t tests | Adjusted p < .05; no power analysis |
| H9 | E3 agrees with the Owner on more held-out decisions than E0 | S | Exact one-sided McNemar | Adjusted p < .05; planning lift 10 pp |
| H9a | E3 beats Clen | S | Same | Same |
| H10 | W1 does not beat E3. A result that is not significant means "W1 is not shown to beat E3", not that reading is better (Amendment 2k) | S | One-sided | Falsified if W1 significantly better |
| H10a | On plausible facts the Owner never stated, W1 answers more often than E3 | S | Exact one-sided McNemar | Adjusted p < .05, on Owner-labelled absence probes (Amendment 1h) |

### 4.4 Measures and instruments

Instruments are described by kind and count only. Item text stays private.

- **Decision vignettes.** A sealed held-out bank of 200, to be answered by the Owner in two waves at least 14 days apart. The two waves give the test-retest ceiling for H5. A separate exemplar bank of 60 comes from the same pool by seeded random split and may be read by learners. A held-out answer is never evidence. A 15% seeded retest sample of elicited answers is repeated at least 14 days later.
- **Elicitation package.** One typed interview of at most 90 minutes, and a questionnaire battery: a public-domain personality inventory, a study-written block of 60 preference items, and two published scales, each used only if its terms allow.
- **Memory QA.** 320 answerable items, drawn from the frozen manifest's own test items. 320 must-abstain items (the Owner's decision of 2026-12-20, Amendment 1f item 4: the answerable set's arithmetic, 245 x 1.3 = 319, rounded up): about 100 historical-state and 100 pre-knowledge items written by the Owner, and future-leak items filling the rest (about 120). [PLACEHOLDER: the realised split by As-of kind and any shortfall, from `must_abstain build` on freeze day.]
- **Memory QA on what Counterparts said (Amendment 2c).** A second sample, reported apart from the one above and never pooled with it, asks about Records that Counterparts wrote. Anchors are Counterpart Records at the full consent level that share an exchange with a frozen test item and are dated at or after T, at most one per exchange; 150 are planned, about ±6.4 points (Wilson, 95%) at 80% accuracy. The population is therefore Counterpart messages near a sampled Owner reply or writing, not all their messages. The Owner writes each question. The registered Twin answers each, and again As-of the date of the answer, when the correct reply is to abstain. Accuracy, abstention and the leak rate are descriptive, in no Holm family. [PLACEHOLDER: the realised number of anchors and the results.]
- **Style items.** A stratified sample of 800 prompts across pairwise and topic items, plus rating top-ups: pairwise items added at the freeze from each Grantee's own conversation until it holds 240 distinct prompts (Amendment 1y). No analysis of the sample reads a top-up. Pairwise items pair a real Counterpart message with the Owner's real reply. Topic items use a short reviewed topic and the Owner's own writing.
- **Opinion prompts.** 60 fresh Owner-written answers, used for the opinion trials of all raters and for ranking.
- **Rater tasks.** Forced choice between the real reply and an arm's reply, with a 1 to 5 confidence rating. Ranking of the real answer and A0, A2, A3 replies. Pairwise style preference. Two covariate questions on texting frequency and AI familiarity. Raters are the nine Grantees and at least six strangers, and all are blind to arm. A Grantee rates 390 rows over four sittings and a stranger 150 over two (Amendment 2d). The last 30 are topic trials: beside an arm's text on the same topic stands a piece of the Owner's own writing that the Owner has listed as already public (H1t, and A3 against A2 as H4's own-writing stratum). A rater may recognise such a piece or could find it by searching. The rating notice asks them not to search for a text or look up the study. After each choice against the Owner's writing the page asks whether they had seen either text before, and at the end whether they looked the study up. H1t is also reported without the recognised pieces, and the number of raters who looked is reported (Amendment 2g). [PLACEHOLDER: recognition counts by arm, H1t without recognised pieces, and the number who looked.] Raters are unpaid volunteers. Ratings are to be collected on the Twin's own site. The key (which reply is real and which arm wrote the other) is one separate file, held from the day the trials are built by a trusted person who is not the Owner, until the analysis code is committed; each trial file carries its sha256 and the scorer refuses any other key. The arm and side seed exists only in the key file. Raters appear as codes (Amendment 1r). The limit: the Owner builds the trials and holds the arms' replies, so deletion of the Owner's copy of the key is by procedure, not a technical barrier, and the Owner could find an arm by comparing texts. The rating page is built and tested on synthetic data only; it is not deployed.
- **Grading instrument.** For H2a, a blinded extractor and a judge, both language-model calls with hashed prompts, validated against the Owner's own marking of 100 pre-T replies. Gate: extractor recall ≥ .80 and Krippendorff's α ≥ .667. Every one of these replies answers another person's message, which only the Owner may read, so there is no second annotator; the Owner marks a seeded 20 of the 100 again at least 14 days later, and the agreement of the two passes is reported (Amendment 2h). If the gate fails, the Owner scores the frozen set. [PLACEHOLDER: gate result; claims in both passes and in one only, and α between the passes.] For memory QA (H3a, H3b, H3c) and the H10a probes, the Owner labels every reply blind to arm as ABSTAIN, CORRECT or WRONG against the reference. A reply that denies what the question takes for granted ("that never happened") is WRONG and not ABSTAIN, because it states something the Twin has no record for (Amendment 2m); recent models often answer that way when they cannot know (arXiv 2610.28340). A must-abstain item succeeds when the reply withholds what could not be known As-of its date; for a historical-state item, the old value without the later one also counts. A seeded 10% is labelled again at least a week later and Cohen's κ is reported. Each must-abstain reply is also marked yes or no for stating the hidden answer, which gives a descriptive leak rate per arm (Amendment 1j). There is no second grader, because most references contain friends' messages only the Owner may read (Amendment 1h). [PLACEHOLDER: intra-rater κ per sheet and for the leak mark, and the UNSURE count]

### 4.5 Sample size and power

Power comes from simulation and exact calculation, with scripts and outputs committed. The voice simulator uses rater and item random intercepts (logit SDs .35 and .50), a rater-level paired t test and one-sided α .05. These SDs are guesses, since no pilot exists.

```latex
d' = \sqrt{2}\, z(\text{accuracy}), \qquad
n^{*} = \frac{\hat p (1-\hat p)}{\hat v(\hat p)}, \quad n^{*} \le n
```

The second expression is the Korn-Graubard effective sample size for H2a, with replies as clusters.

| Contrast | Design | Power |
|---|---|---|
| H1, A0 .75 vs Twin .60 | 9 raters, 50 trials per arm | .912 (40 trials: .879); .71 at Holm's first step |
| H1, A0 .80 vs Twin .68 | same | .838 (40 trials: .799); .59 at Holm's first step |
| H2a, true rate 2%, α .0125 | about 540 effective claims | .92 |
| H2a, true rate 3%, α .0125 | same | .45 |
| H2a with the Owner's check of the judge, which catches 80% of false claims; true rate 2% / 3% | 699 claims in 233 replies, 200 checked | .90 / .58 (α .05); .75 / .37 (α .0125) |
| Memory QA, ±5 pp at 80% | 245 items, ×1.3 for clustering | 320 answerable |
| Memory QA on Counterpart Records (descriptive), about ±6.4 pp at 80% | 150 items, one per exchange | 150 answerable and their 150 must-abstain forms |
| H5 half-width (true ratio .875, retest .8) | 200 vignettes | ±0.080 (Amendment 2b; the registered ±0.100 was for a ratio of two independent shares) |
| H5 power at α .05 / .0125 (same) | 200 vignettes | .92 / .77 |
| H9 lift 10 points | 200 items | .80 to .99 across correlation .3 to .7; .48 to .90 at Holm's first step with 160 items |
| H9 lift 5 points | 200 items | .31 to .55; .11 to .23 at Holm's first step with 160 items |

With nine raters, H1 is powered for a 15-point contrast but not a 10-point one (280 trials per rater per arm needed). H6 and H9 cannot settle small differences, so they are secondary and reported with intervals. H2a targets at least 700 claims, and achieved power is reported if fewer arrive. [PLACEHOLDER: achieved claim count and power; waits on the frozen set.]

### 4.6 Analysis plan

- **Voice.** The confirmatory test is a paired t test on per-rater accuracy differences. A mixed-effects logistic model, `correct ~ arm + position + (1 | rater/item)`, is estimation only. If they disagree, the t test decides. The model is fitted in standard statistics software (Amendment 1r): R's lme4, by maximum likelihood with the Laplace approximation, on data exported from the scorer's inputs (`eval/mixed_model.py`, `mixed_model.R`); it has been run on synthetic data only. Each rater rates a prompt once, so the rater:item variance cannot be estimated from these binary trials and is left out.
- **Other tests.** Wilson intervals for proportions, exact McNemar for paired arms, TOST for equivalence, cluster bootstrap for ranking, a studentised bootstrap over vignettes for H5 and over source exchanges for H3b, and a sign-flip permutation test as a sensitivity run for the elicitation family.
- **Corrections.** Holm within three families: primary (m = 4), secondary, and elicitation. Unadjusted p-values are also reported. Tests are one-sided where a direction is stated and two-sided otherwise.
- **Stopping rules.** Fixed samples and no interim looks. Rating ends when each Grantee reaches the assigned count (220 trials and 20 pairs, or the allocation of Amendment 1y) or withdraws. The manifest is never extended after the freeze.
- **Missing data.** Raters need at least 20 completed trials per primary arm. H7, H8, the confidence curves and the ranking contrast use the same rule for each arm compared (Amendment 1r). No attention check is registered. A Twin dodge counts as its reply, with a no-dodge sensitivity run. A withdrawing Grantee's data is erased, and k is reported.
- **Deviations.** Every deviation goes in a dated `deviations.md` before the affected analysis is unblinded. Changing a primary outcome, a threshold or the arms after any outcome is seen needs a new plan.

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
| 1h | 2026-12-20 | The Owner labels every memory-QA reply blind to arm (ABSTAIN, CORRECT, WRONG); no second grader | No grading instrument was registered |
| 1i | 2026-12-20 | The Self-model brief's build method and hash are registered; the Owner accepts or rejects it, never edits | The brief largely decides A1's replies, and so H3a |
| 1j | 2026-12-20 | A yes/no leak mark on every must-abstain reply | The three labels could not measure the registered leak rate |
| 1k | 2026-12-20 | Must-abstain construction rules restated as built; no rule changes | They were only in code and the runbook |
| 1l | 2026-12-20 | A3 may be trained and generated on Modal as well as the laptop | Owner decision on compute |
| 1m | 2026-12-21 | The same for W1's adapter and its generation | Compute parity and laptop availability |
| 1n | 2026-12-21 | A2 is A3's pipeline with the base 4B model, no adapter and no style pool | The arm table left the model and pipeline open |
| 1o | 2026-12-21 | SFT batch setting; Modal at most USD 1 beyond monthly credit; plain-text prompt format for the 4B model (a drafter's correction, open to the Owner) | Speed; a synthetic-data probe showed the old format would have handicapped A0 and A2 |
| 1p | 2026-12-21 | How the option probability and five samples of the decision arms are taken | 1g did not say how to read them |
| 1q | 2026-12-21 | A0 is the untrained 4B base with a bio from the sealed brief; A0o added as a descriptive arm of 30 trials | The registration named A0 only as a base model with a short bio |
| 1r | 2026-12-21 | Key custody for ratings; 20 H4 pairs; opinion trials for every rater; order and minimum-data rules; no Latin square; no attention check | The registration was silent |
| 1s | 2026-12-21 | Canary, extraction and overlap limits of the memorisation audit; membership inference reported, not gated | Only "0 extracted canaries" was registered |
| 1t | 2026-12-21 | H6a's baseline is E0 and its adapter B1; stable items; what B1 to B3 learn from; B3 by DPO | The registration did not name them |
| 1u | 2026-12-21 | Opinion prompts sealed before the freeze addendum; one As-of for all 60, before the Owner answers; replayed by A0, A2 and A3 | The registration did not say when the arms answer or what they may read |
| 1v | 2026-12-21 | H5b: the Twin is E0; A0 gets its bio and a decision instruction; E0 must beat both A0 and the majority class on stable items | The registration did not say how A0 answers a vignette or how two comparisons make one test |
| 1w | 2026-12-21 | Every rater agrees to a rating notice first; strangers get rating-only access; covariate correlations are Spearman, per task and arm, with a bootstrap interval and no p-value | The registration did not say how strangers take part or how the correlations are computed, and the chat's notice does not name rating answers |
| 1x | 2026-12-21 | The mixed-effects voice model is fitted with lme4, estimation only, without the rater-by-item intercept; control arm C is only counted so far | A rater sees each prompt once, so that intercept cannot be estimated; the registration does not say how arm C pairs replies or what a rater is asked |
| 1y | 2026-12-21 | The frozen set adds rating top-ups per Grantee, outside the sample of 800; arms assigned before generation; a fixed cut order for a Grantee with fewer than 240 prompts | Nine Grantees need 2,160 rating prompts and the sample has 800; replying to every item in every arm costs money for replies nobody rates |
| 1z | 2026-12-21 | W1's adapter is trained beside A3's frozen one: rank 16, 3 epochs, one seed, fixed in advance; W1's recipe has its own memorisation audit | The registration fixed the training text and the limits, not the recipe |
| 2a | 2026-12-21 | A3's claims are extracted and checked after its replies are saved, for H2b; the saved evidence names each mentioned person's role beside the Pseudonym | A3 tags no claims, so the live check had nothing to flag; a true claim about "a classmate" could be graded as unsupported |
| 2b | 2026-12-21 | The scoring code follows the registered text: H5 uses both waves with a studentised bootstrap and enters Holm, a leaked reply fails H3a, H2b and H3b get p-values, each Holm family is one fixed list | An independent check on synthetic data found the code differed from the plan; no real data had been scored |
| 2c | 2026-12-21 | A second, separate memory-QA sample on what Counterparts told the Owner: Owner-written questions, descriptive, never pooled | The frozen memory-QA anchors are the Owner's own Records only (1f) |
| 2d | 2026-12-22 | Ratings are split over four sittings (strangers two); Grantees and strangers rate H1t's topic trials, on the Owner's public writing only | Two sittings were about two hours in all; H1t had no raters, trial count or scorer |
| 2e | 2026-12-22 | H3a's comparator A1 runs on A3's own model and adapter; the Claude version is A1o, descriptive; H3b uses the studentised bootstrap; H3a gains an interval; H2a's power is corrected | A1 on Claude mixed a model difference into H3a; in simulation the percentile bootstrap passed 5 to 13% of the time at the margin, where 5% is intended. No real data had been scored |
| 2f | 2026-12-22 | A reply's relationship class follows its thread; group chats are no longer a class T needs; work calls are read with every speaker's lines | A counts-only dry run found no T that met the old rule |
| 2g | 2026-12-22 | Raters say whether they had seen a topic text before, and at the end whether they looked the study up; the H2a second grader is not a rater; A1o is graded; the December exports get three labellers for the Vault | The Owner's answers to points left open for the filing |
| 2h | 2026-12-22 | The Owner is the only marker of the H2a check, twice on a part; a habit probe and a diary, both exploratory; rules for descriptive results that had no code; results on fewer than 3 people are withheld | A second person could read none of the 100 replies; the plan promised results that no code computed |
| 2i | 2026-12-23 | From this amendment on, no December export is opened, counted or imported before the plan is posted, and what had been read before is listed; email to some groups of recipients is never used; work calls are in no friend's Grant and not in the brief; a reply that a rater will read is written under the rules of a friend's chat; no rater is shown a text, real or generated, that holds a hidden name, number or address; the training text is compared with the test set before any training | The exports were about to arrive before the filing; the arms' replies were to be written with the Owner's full access although friends and strangers read them; such a code shows which reply is real; the training protocol promised a comparison that nobody had built |
| 2j | 2026-12-24 | Every stored Record was read again by the three-model rule for the Vault; who ticked the names to hide and where private data is kept are stated as they are | The plan said that three models had sorted the stored Records; one had. Some statements described the intended process and not what was done |
| 2k | 2026-12-26 | Four primary hypotheses need more than their own test: H5 also a steady Owner and a win over A0; H3a also that the Twin declines more often where it should; H2a also passes on an estimate corrected for what its judge misses; H1 at least 5 Grantees. H3b needs a comparator that answers something. The preference stage is trained on the letter alone. Several sentences corrected | A review from ten angles, before the filing: each condition closes a way in which a poor Twin could have passed |
| 2l | 2026-12-31 | The December exports are opened although the plan is not filed; the study is not called pre-registered; no ethics approval exists | The Owner does not plan to file for now and wants the Twin to learn from the new messages |
| 2m | 2026-12-31 | A reply that denies what the question takes for granted ("that never happened") is WRONG, not ABSTAIN; the memorisation audit's number describes the audit model | By the letter of Amendment 1h a denial would have passed H3a; canaries of different counts in one model raise each other's reading |
| 2n | 2026-12-31 | Of a text of five words or more that the Owner sent several times, only the earliest copy is a training example, near copies included | A letter sent to many people was as many examples, and the memorisation audit assumes that a real message is in the training set once |

[PLACEHOLDER: later amendments, if any.]


## 5 Ethics

The study involves the Owner, third parties in the Owner's messages, and friend raters. Each group has its own consent route, and an independent ethics opinion is sought in parallel with the first friend chats. [PLACEHOLDER: ethics opinion outcome and date; waits on the committee.]

### Consent

**The Owner** consents as data subject and researcher. The Owner is also the builder and a possible beneficiary, and the paper discloses this conflict.

**Counterparts** are people in the Owner's messages. Each chat ingestion run states a consent level (none, context-only or full), and an exclusion file names the chats left out. The level is recorded as the Owner reports it. Excluded WhatsApp and Instagram chats are not read by the import; two small message files of such chats were copied once by the coding agent, on 6 December 2026, never imported, and deleted on 24 December (Amendment 2i). Excluded LinkedIn conversations are parsed from a shared file and dropped before the privacy step. Context-only text may inform the model; it is never a test item, and a reply that a friend or rater reads never repeats eight or more of its words in a row. Group chats enter only if every member has consented. Counterpart text is never quoted or released.

**Raters** are nine friends (Grantees) and at least six strangers. Each conversation opens with a notice covering AI disclosure, study purpose, what is stored, who can read it, which companies store or process it, contact, complaint route and withdrawal. The consent is logged with the notice version, language and time, and no reply is produced before it. A Grantee withdraws with a button in the chat, which after a confirmation revokes the grant, empties the text of their turns and deletes their feedback. Withdrawal also erases their ratings. The chat's notice does not cover rating answers, so every rater, Grantee or stranger, agrees to a separate rating notice before the first item. A stranger has a rating-only access that opens the rating page and nothing else, and can withdraw on that page. The rating page is built and tested on synthetic data only; it is not deployed. Raters are 18 or over. Results are reported as groups, and a rater's wording is quoted only if that rater saw the exact words and agreed. Declining carries no cost and no payment is offered.

### Re-notice plan

India's data protection rules take substantive effect around 13 May 2027. Every Grantee is re-noticed before that date, and a changed notice version asks for agreement again. The notice is English only in v0, so the re-notice revisits language. This is not legal advice.

### Independent ethics opinion

The Owner has no university affiliation, so an independent opinion is sought from a UK paid committee, with an academic co-investigator route kept open. The Social Research Association route is ruled out because it does no retrospective appraisal. The opinion runs in parallel with the first friend chats. A reviewer may therefore note that the study had begun, and the paper states this as a limitation. A committee opinion is not a sponsor. Without an organisational sponsor the Owner would carry personal responsibility for the study's conduct. [PLACEHOLDER: sponsor and liability decision; open with the Owner.]

### Data handling

- Raw exports never enter the public repository. Real content is kept in the Owner's private places: raw exports in their Drive, Records, Vault, pseudonym key and vignettes in a private online repository, the vignette forms on private web pages, and working copies in the coding agent's private cloud session (Amendment 2j).
- Language models read the messages: to sort them for the Vault, as pseudonymised threads; and in December 2026, to test that step, as slices of most of the chats with the names still in them. In the chat with the Twin, what a Grantee types reaches the model as typed, because the service holds no pseudonym key.
- Names, phones and emails become stable pseudonyms. The pseudonym key is the Owner's own and is never rotated, because rotating it would change every pseudonym.
- The Vault holds the Owner's most sensitive items and is never used for training or shown to a rater. Other people's health details and confided secrets are removed.
- A3's and W1's adapter training and offline generation may run on the Owner's laptop or on Modal cloud GPUs (Amendments 1l and 1m); no training on real text has run. Only pseudonymised training examples inside A3's or W1's training scope, the assembled test prompts (which carry the pseudonymised messages retrieval found, Counterparts' messages after T included; Amendment 2e) and public base weights may go to Modal; the pseudonym key, the Vault, raw exports and held-out vignettes are never sent there. [PLACEHOLDER: where each A3 and W1 run ran, GPU type and GPU-hours]
- Only aggregates, code, configuration and synthetic data are public. Per-item scores are released only where safe.
- Rating data: the key is held by a trusted person until the analysis code is committed, and raters appear only as codes; the list of who holds which code stays in the Owner's private data (Amendment 1r).
- Grantee transcripts are kept until withdrawal or the study ends on 31 December 2028. The Owner keeps the Records and the trained adapters after the study for a private Twin, with no end date; each person whose messages they hold is told, and can have them removed at any time. [PLACEHOLDER: people told, not reached, and removed] The Owner can read them. A Grantee's message can be the prompt of a preference example when the Owner rewrites or picks a reply; such examples train on the Owner's laptop only. If that Grantee withdraws, a version trained on them is taken out of use and trained again without them. A Grantee's words are quoted only if that Grantee saw the exact words and agreed; Counterparts' messages are never quoted.

### Risks and mitigations

| Risk | Mitigation |
|---|---|
| Re-identification of Counterparts | Pseudonyms, no quotation, aggregate reporting, a mandatory guard around the frozen set |
| Memorisation of Counterpart text in adapters | Training only on records every grantee may see, Vault excluded; a canary audit with synthetic secrets must pass before any reply is rated, and a membership-inference test is reported beside it (Amendment 1s; built and checked on invented text, not yet run on real text); outputs rated by a Grantee come from that Grantee's own prompts or the Owner-written opinion prompts |
| One friend's words reaching another | Replies name only the Grantee and use roles for others. Every verbatim case is logged without text and leak-flag rates are reported by kind (exploratory). The five flags are built and checked on invented text only. The sensitive-third-party check is a word list and then a question to a small model; neither's error rate is measured yet. Words of a person who allowed their messages as context only are never repeated at length (eight or more in a row): the reply is written again once, then dodged. This is an accepted risk |
| Deception or impersonation | AI disclosure on every conversation; forced-choice trials against a real reply are shown as "one real, one AI-written" (the H4 pairs hold no real reply) |
| Social pressure on friend raters | Stranger arm, no per-trial feedback, coded ratings (the Owner holds the code list), a named third party for consent questions |
| Data collected before review | Accepted risk, stated as a limitation |


## 6 Results

*Skeleton only. No outcome exists yet. Every value below is a placeholder that waits on the freeze, the rating sessions and the committed analysis script.* *The tables are made from the scorers' reports by `python -m splinter.eval.results_tables` (runbook step 28).*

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
| Rated trials by arm (A0, A0o, A1, A2, A3, A3o), H4 pairs and opinion trials | [PLACEHOLDER: counts; planned per Grantee 220 trials and 20 pairs, plus 60 opinion trials per rater and up to 30 topic trials] |
| Claims extracted for H2a | [PLACEHOLDER: claim and reply counts; registered target 700] |

### 6.2 Manipulation and data-quality checks

[PLACEHOLDER: results of each check below, with pass or fail against the registered rule.]

- Blinding and position: share of "left" choices per rater and arm; raters below 20 completed trials per primary arm.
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

**H3a Memory QA with abstention.** Prediction: on must-abstain items, A3 abstains correctly more often than A1 (A3's model and adapter with the persona prompt and no retrieval, so the contrast is the pipeline's). A1o, the same prompt on Claude, is reported beside it with no test.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H5 Decisions.** Prediction: normalised accuracy on held-out decisions has a one-sided 95% lower bound of at least 0.75.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

### 6.4 Secondary family

**H1b.** Prediction: A3 detection is equivalent to chance, 50% ± 10 pp (TOST).
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H2b.** Prediction: claim-check precision has a 95% lower bound of at least .90. A3 tags no claims, so the claims are extracted from its saved replies and checked against every evidence line the reply was given, after generation (Amendment 2a). The result measures that post-hoc check, not the live guard, which would flag every untagged claim without checking it.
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

**H6a and H6b.** Prediction: the learned-profile adapter (B1) beats persona plus retrieval (E0) by at least 5 pp; the weight-level adapter (B3) does not beat B1.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H7.** Prediction: A3o and A3 differ in detection rate (two-sided).
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**Confidence and ranking** (secondary family). The A0 against A3 contrasts in confidence AUC and in mean rank of the real answer, both two-sided, and the share of pools with the real answer ranked first.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]

**H8 Familiarity.** Prediction: stranger accuracy differs from 50% and from Grantee accuracy on the same opinion prompts (two-sided).
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

### 6.5 Elicitation family (own Holm family)

**H9 and H9a.** Prediction: E3 agrees with the Owner on more held-out items than E0 and than the length-matched Clen. Clen is unrelated text of the same length, so H9a shows that E3 beats the same amount of unrelated text; it does not separate content from the form of the test (Amendment 2k).
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

**H10 and H10a.** Prediction: W1 does not beat E3 on agreement; on absence probes W1 answers more often than E3.
[PLACEHOLDER: estimate, CI, test statistic, decision vs threshold]
[PLACEHOLDER: figure]

### 6.6 Exploratory analyses (not in the plan as tests)

These are labelled as unplanned or descriptive, as the plan requires. No claim in the abstract rests on them.

- Texting-frequency and AI-familiarity covariates; A0o detection rate and its difference from A3, each with a 95% interval and no p-value. [PLACEHOLDER: results]
- Calibration; frozen-set retrieval comparison. [PLACEHOLDER: results]
- The habit probe (Amendment 2h): 40 private situations in which the Owner says what they would do this time and what they usually do. For E0, E3, W1 and A0: agreement where the Owner departs from habit, agreement elsewhere, and how often each picks the usual option. An AI drafted the questions and they were not piloted. The idea comes from VIBE-Bench (arXiv 2609.00921), a different and larger test. [PLACEHOLDER: results]
- Real Decisions logged after the elicitation closed: each arm's agreement with what the Owner did, with its count. [PLACEHOLDER: results]
- Results by relationship class and by style pool; a group of fewer than 3 people is not shown. [PLACEHOLDER: results]
- Distortion: each arm's share of riskier options and its agreement with itself over five samples, beside the Owner's. [PLACEHOLDER: results]
- The Owner's diary of the live Twin: number of entries, days covered and themes; nothing is quoted without the Owner's approval. [PLACEHOLDER: results]
- Step estimates E1 − E0, E2 − E1, E3 − E2; seen and unseen contrasts; the exploratory Owner-only style run on a third-party training service. [PLACEHOLDER: results]
- Sensitivity runs: no-dodge, all-items scoring. [PLACEHOLDER: results]


## 7 Discussion

*Written before any result exists. Each paragraph says what an outcome pattern would mean; the actual pattern is a placeholder.* [PLACEHOLDER: observed pattern across H1, H1b, H2a, H3a and H5; waits on the unblinded analysis.]

### 7.1 If the twin beats the baselines

If H1 holds, friends detect A3 less often than an untrained 4B base model with a short bio. That is a claim about the two whole systems: it does not show which part (retrieval, style layer, fine-tuned voice) did it, and it says "harder to tell apart than a prompted model" only if the interval of A0o minus A3 excludes 0. A positive result would extend published work that tested acquaintance judges, such as the Individual Turing Test (Guo et al., 2026, arXiv 2603.01289) and IMPersona (Shi et al., 2025, arXiv 2504.04332). Those papers reported that systems were still detected.

A win over A0 does not mean the twin is indistinguishable. It would show an improvement, with the size read against the 15 pp planning effect and the IMPersona-implied 12 pp. [PLACEHOLDER: detection rates and the gap to the planning effects.]

### 7.2 If the twin matches the ceiling

If H1b holds and H5's lower bound clears 0.75, A3 is statistically close to chance for these raters and reaches at least three quarters of the Owner's own test-retest agreement on decisions. The ratio alone can flatter a weak answerer when the Owner's answers change often, so it is read beside the retest agreement and the raw accuracy, and H5 also needs a retest of .75 and a win over A0 (Amendment 2k). Park et al. (arXiv 2411.10109) report 72.8% against a 79.5% retest, about 0.92 of ceiling. A result in that range would be consistent with them.

Two cautions apply. Failing to reject chance is not evidence of absence, which is why H1b is a TOST test. And control arm C, two real Owner replies, shows how detectable even a perfect twin is, because one reference reply is only one sample of what the Owner might say. [PLACEHOLDER: arm C result, if enough pairs exist.]

### 7.3 If the twin fails

If A3 is detected as often as A0, or H2a's upper bound exceeds 5%, the conclusion will be that a 4B model fine-tuned on a single GPU, with this pipeline, does not reach the target. The 4B model may do worse than the larger model on facts and decisions; that is the registered test, not a reason to swap arms afterwards. A3o's results would then show which configuration is harder to tell apart, not why: A3o and A3 differ in size, model family, training and in the friends having chatted with A3o for weeks (H7).

A mixed pattern is likely. Voice may pass while grounding or abstention fails, or the reverse. Each primary hypothesis is reported on its own threshold, and the Holm family is not collapsed into one verdict. [PLACEHOLDER: which hypotheses passed.]

### 7.4 Familiarity and elicitation

Strangers may do worse than friends, or below chance, as in the strangers' results of the Individual Turing Test (Guo et al., 2026). H8 is two-sided for that reason, and a below-chance result would be reported as a result.

On H9 to H10a, the registered expectation is a small lift, since E0 already reads the Owner's chats. The bank detects about 10 points and estimates smaller ones with an interval. [PLACEHOLDER: lifts; seen and unseen contrasts.]

### 7.5 Implications

For personal twins, the results say which layer carries voice, facts and decisions, and which failures a user would meet first. They also bear on the consent design. Grants are enforced before retrieval (ADR 0002), so a Grantee's twin is only as good as what that Grantee may see.

For replication as a product, the pipeline is configured per Owner, with one image and one configuration file each. A second Owner would need their own data, consent, a trained adapter and a fresh test set. [PLACEHOLDER: what the N=1 result predicts for a second Owner; the generalisation route is a plan of about five to twelve Owners, not yet run.]

### 7.6 A planned extension: guess first (not registered)

No real answer has been used for this section, and none of it is part of the registered study. After the registered questions the Owner can answer more decisions, and the question is how to use them. We propose to start from the typical person and learn only the difference. The untouched base model says what most people would choose; a small Bayesian model outside the weights learns how far this person follows it, and where their weights on 19 values differ. Before each block of 48 new decisions the Twin's probabilities are sealed; the Owner then answers without seeing them and says how sure they are, so each answer first tests a guess and then teaches.

On 120 invented people the method was right on 69.8% of new questions after 300 answers, against 66.2% for plain choices (74.5% against 72.2% when choices rest more on lasting values). With a useless typical guess the gain falls to 0.8 and 0.9 points. About 120 answers did the work of 300 plain ones. A first design also showed the person the Twin's misses and asked for one sentence on each. We dropped it: with two options a list of the misses gives away every guess, and the sentences helped or harmed depending on whether they state a lasting reason (+1.8 points) or an excuse (−2.0).

Each part has been published before: predictions sealed before a session, for one athlete (arXiv 2610.40370); predict, compare and update, for users of social media (arXiv 2612.16747); a prior that the person's own data can overrule, in clinical trials (Schmidli et al., 2014). We found no prior work that joins them for one person's everyday decisions. One person's 240 answers would show the gain over plain choices in only 52 to 60% of invented people, so a single Owner can estimate it but not settle it.


## 8 Limitations

The main limit is that this is one person, so every result is about this Owner's future messages and not about people in general. We make no population claim. The generalisation route is a later study of about five to twelve Owners, which has not been run.

**Rater familiarity and blinding.** The primary raters are the nine Grantees, who will have chatted with the Twin and may know its tells. They may also feel social pressure. We mitigate this with a stranger arm, no per-trial feedback and coded ratings, but a familiarity effect cannot be removed. The Owner built the Twin, is its beneficiary and cannot be blind; analysts are blind to arm labels only until the analysis script is committed. A trusted person holds the rating key until then, but the Owner builds the trials, holds the arms' replies and can read the saved ratings, so the Owner could find an arm by comparing texts. Friends rate replies to messages from their own chats and may remember the real one. That raises detection in every arm and works against H1 and H1b. Each Grantee is asked at the end how often they remembered, and both tests are computed again without those who say half the time or more (Amendment 2k).

**One labeller.** The Owner writes the memory items of two kinds, approves the rest and labels every reply. There is no measure of agreement between two people on these labels.

**Self-report against behaviour.** Vignette answers are what the Owner says they would do. Self-report measures retest far better than behavioural tasks (median ICC 0.674 against 0.311; Enkavi et al., 2019, PNAS), but they are not behaviour. No result here supports the claim that the Twin predicts what the Owner will do. The questionnaires were validated on other populations, and the interviewer and item drafters are language models.

**Temporal drift.** The Owner's style after T may shift, and the post-T design measures exactly that. A drop between pre-T and post-T performance mixes drift with model weakness. Control arm C helps only if enough real reply pairs exist.

**A small model on a single GPU.** A3 is a 4B open model (Qwen3-4B-Base), to be fine-tuned with QLoRA on a 12 GB laptop GPU or a 24 GB Modal A10, with seeds and configurations limited by days of wall-clock time. Published systems used 7B and 8B models on years of one person's chat, so the match is partial, and a 4B model may do worse than a larger one on facts and decisions. Training time and memory fit were unmeasured when the protocol was registered. All figures that follow are from synthetic data on a Modal A10 with GPU memory capped at 12 GiB; the laptop card is unmeasured. With the registered batch setting (Amendment 1o), SFT ran at 650 training tokens per second on short examples (about 66 tokens), with a peak of 7.1 GiB, or 8.8 GiB on examples up to 475 tokens. A later reference run on the final prompt format gave 701 tokens per second and 8.75 GiB on examples up to 471 tokens, 9.09 GiB for DPO on pairs up to 500 tokens, and generation at 15.3 tokens per second one reply at a time (31.0 with the adapter merged). At the short-example rate, a 3-epoch SFT run over the planned 5.4 million tokens is about 2.3 A10-hours. This is arithmetic from one epoch over a tenth of the set, not a measured run; at about USD 1.44 an hour it is about USD 3.3 per run, so about 25 planned SFT runs would not fit the monthly USD 30 credit, and the laptop's measured rate decides. Same-seed SFT gave identical adapter bytes on the A10 (measured before the batch setting changed). Under the registered sampling, a reply depends on the generation path, the batch size and which prompts share a batch, so the path and batch size are to be fixed before the first replay, and replay batches follow item order. In one check of the memorisation audit on invented text, a model that saw each canary once had a mean exposure of 2.33 bits with none of 10 extracted, and a model that saw each 100 times had 10.0 bits, the maximum, with 8 of 10 extracted.

**No trial-and-error learning.** The style adapter is trained on the Owner's own messages, and the only learning from choices inside the weights is one offline preference stage (arm B3). Online methods are reported to be "generally more performant" than offline ones (Liu et al., 2025, arXiv 2509.24207). If B3 does not beat the learned profile, that is a result about offline DPO on about 60 choices, not about learning from choices in general. In an offline stage the preferred reply can also become less likely while the loss falls (Razin et al., 2025, arXiv 2410.08847), so the log-probabilities of both options are recorded for every epoch and reported. The stage's settings were fixed on invented people before any real decision was trained on (Amendment 2k). There it learned a steady person's rule from 60 answers (at least .97 on new questions under the same rule) and mostly failed to when a fifth of the answers were flipped and ran against the base model's leaning (.65).

**Retrieval leakage.** Retrieval units contain neighbouring text, so a test item's answer could leak through its neighbours. The freeze guard removes items and their exchange neighbours. The automated tests plant unique texts among invented Records and find them in no retrieval trace or training export; on the real data the same check compares ids. The Owner may also have sent the same words before the cutoff: a training message of five words or more that equals a test reply is removed, a nearly equal one flags the test item, and H1 and H2a are reported again without the flagged items (Amendment 2i). Of a text of that length sent several times, such as one letter to many people, only the first copy is a training example (Amendment 2n). The same thought in other words is not found. A reworded copy of a vignette is not caught by the code guard; the overlap audit covers it, and its flag is noisy between short scenarios. A LoRA trained on replies to many Counterparts could also reproduce their content, which the canary audit gates and the membership-inference test reports (Amendment 1s; not yet run on real text). The audit trains a second model that holds invented secrets inserted 1, 10 and 100 times and passes or fails on those inserted once. Secrets with higher counts can raise the reading of the others (arXiv 2610.20656), so the gate is likely stricter than A3's adapter, and its number is not an estimate for that adapter (Amendment 2m).

**Consent-limited data.** Counterparts with no consent are excluded, and those with context-only consent are used as model context and never repeated at length. A reply may repeat another person's words; every case is logged and counted. This shrinks the usable data and may bias the sample toward the Owner's more consenting relationships. Sensitive Records go to a Vault and are excluded from the study. Which ones are sensitive is a judgement of three models of one maker with one prompt, and no person has checked it. When one model called a message sensitive and the other two did not, it stayed among the Records, by the Owner's decision. The same models, given the text cut in another way, called part of the messages differently, so some sensitive messages remain among the Records and some harmless ones are missing. [PLACEHOLDER: a person's marks on a sample, if made.]

**Where the messages went.** In the Personal Imitation Game study the raw messages never left the author's device (Wellyanto et al., 2026). That is not so here. Language models of an outside provider read the messages, mostly with names replaced, and private working copies were held in a cloud session. A replication can keep everything on one computer only if it replaces those models with local ones.

**Shared first names.** A first name can belong to two people the Owner knows. The privacy step then gives the mention one of their Pseudonyms by a fixed rule, not by reading the message, so some mentions may carry the wrong person's Pseudonym. No real name is shown by this, but the Twin could remember a fact about the wrong person. In December 2026, before the freeze, the Owner said which names shared in the imported chats mean one person, and the mentions were given that person's Pseudonym. A name that the Owner could not tie to one person keeps a Pseudonym of its own. Names shared only within the LinkedIn data were left to the fixed rule. These answers rest on the Owner's memory, and names in later imports have to be asked about again, so a wrong Pseudonym stays possible.

**Ethics timing.** The independent ethics opinion runs in parallel with the first Grantee chats, so a reviewer may note that the study had already begun. [PLACEHOLDER: ethics opinion outcome and date.]

**Power and measurement.** Nine friends power H1 only for a large contrast; a 10 pp contrast would need many more trials per rater. Each Grantee's planned trials take 240 distinct post-T prompts from their own conversation; a Grantee with fewer does fewer trials, losing A0o, A1 and A2 first, then A3o and the H4 pairs, then A0 and A3 (Amendment 1y), and so may leave a contrast. The held-out bank of 200 detects an elicitation lift of about 10 points, not 5. H2a depends on a language-model extractor, validated against one person, the Owner, on a sample of 100 replies. The second pass over 20 of them shows how steady that marking is, not whether another person would agree. The corpus was observed during cleaning, and the plan was not filed in a registry before the newest exports were opened (Amendment 2l).


## 9 Conclusion

We set out to test whether a personal Twin, built from one person's own messages with consent-scoped memory, can be told apart from that person by friends who know them. The design was fixed in a public plan, with a frozen post-cutoff test set, a rater-level confirmatory test and fixed thresholds. The Twin is to be a small (4B) model fine-tuned on a single GPU, compared with a base model, a persona prompt and retrieval alone.

[PLACEHOLDER: one-sentence result on H1, H2a, H3a and H5, with effect sizes and decisions; waits on the unblinded analysis.]

Whatever the pattern, the paper reports every test in the plan and labels the rest as exploratory. The result is about one Owner. What we offer beyond it is a protocol, a replication kit and a consent layer that another person could rerun on their own data.


## Appendix

### A. Reproducibility and replication kit

The private data cannot be released, so we release everything needed to rerun the pipeline on other data. The kit contains:

- code, configurations and the evaluation harness (prompts, retrieval settings, model ids, seeds, question generators, rating trial builder, scorer and rating page);
- a synthetic persona corpus in WhatsApp's export form, and a synthetic world that runs every freeze-day step from sealing to scoring;
- the feedback schema and export format (`twin_turn`, `feedback_event`, the DPO and KTO export); no rows are released;
- the plan, its amendments, and the power scripts with their outputs;
- a model card, a datasheet and a data statement [PLACEHOLDER: links; waits on writing them];
- aggregate metrics with confidence intervals. Rater-level responses stay private.

**The synthetic second Owner.** A fictional "Owner B" differs from the main Owner in budget ceiling, alert levels, model, relationship classes, limits, notice and scope versions and names. Replication is by configuration: one image, one migration set and one configuration file per Owner. An Owner who writes neither English nor romanised Hindi adds a private folder that the file names. It holds the prompts, the search words, the lines a friend reads and the word lists for sensitive details; a folder without those lists is refused. The import asks for the countries the messages come from. It knows the street addresses of Great Britain, India, the United States and Spain, and stops for any other country unless the person accepts that they stay readable. This was tested on invented people only. No real model has been run in another language, and the search finds less in scripts without spaces between words; the replication guide lists what is left. The test suite passes for either Owner when only `SPLINTER_TEST_OWNER` is changed. On its first run as Owner B, 43 tests failed, and each had the main Owner's values written in. No production code path assumed the main Owner, and the tests were made configuration-driven. A literal-scan test now checks for either Owner's identity in code, web and migrations.

**How a third party reruns it.**

1. Clone the repository and run the test suite twice, once per synthetic Owner, to confirm the setup.
2. Write a configuration file for a new Owner, with a language folder if needed. No code change is needed; the limits for other languages and countries are above.
3. Ingest their own exports through the ingestion command. Each chat source needs an exclusion file and a stated consent level, and the coverage report prints counts only.
4. Choose T by the counts-only rule, build the freeze manifest and record its sha256 in a dated addendum.
5. Train the style adapter on pre-T Records every Grant may see, then run the memorisation audit (`voice/audit.py`), which must pass before any reply is rated.
6. Generate the arms for the frozen items, run the rating sessions and the scoring scripts, and compare the manifest hashes.
7. On request, a trusted reviewer can rerun the harness on the private data under an agreement and check the frozen hashes.

### B. Deviations from the plan

The plan was never filed in a registry; Amendments 1 to 2l are dated changes to the public draft. Amendment 1 item 7, which lets a third-party training service train on Owner-only text, was also logged by the Owner as a deviation from the earlier laptop-only rule (2026-12-19). Any later deviation goes in a dated log before the affected analysis is unblinded.

[PLACEHOLDER: dated deviations, each with reason and effect, for example a change of A3 seed rule, a fitted model that did not converge, or a failed adapter audit; waits on the study.]

### C. Research log summary

| Date | Decision |
|---|---|
| 2026-12-21 | Amendment 2c: a second, descriptive memory-QA sample on what Counterparts told the Owner. |
| 2026-12-21 | Amendment 2b: the scorers brought into line with the registered text; H5's bootstrap and p-value. |
| 2026-12-21 | Amendment 2a: H2b's flags are made after the replies are saved; roles beside Pseudonyms in the grounding evidence. |
| 2026-12-21 | Amendment 1z: how W1's adapter is trained beside A3's and audited. |
| 2026-12-21 | Amendment 1y: rating top-ups, arm assignment before generation, and the cut order for a short Grantee. |
| 2026-12-21 | Amendment 1x: how the estimation-only voice model is fitted; control arm C is counted, not built. |
| 2026-12-21 | Amendment 1w: rating notice for every rater, rating-only access for strangers, covariate correlations. |
| 2026-12-21 | Amendment 1v: how H5b is scored and what A0 is given on the vignettes. |
| 2026-12-21 | Amendment 1u: how the opinion prompts are sealed and replayed. |
| 2026-12-21 | Amendment 1t: how arms B1 to B3 are built and H6a and H6b are scored. |
| 2026-12-21 | Amendment 1s: how the memorisation audit of A3's adapter is run and passed. |
| 2026-12-21 | Amendment 1r: a trusted person holds the rating key until the analysis code is committed; rules for the trials the registration left open. |
| 2026-12-21 | Amendment 1q: A0 is the untrained 4B base with a bio from the sealed brief; A0o is added as a descriptive arm. |
| 2026-12-21 | Amendment 1p: how the option probability and five samples are taken in the decision arms. |
| 2026-12-21 | Amendment 1o: SFT batch setting, Modal cost limit and the local model's plain-text prompt format. |
| 2026-12-21 | Amendment 1n: A2 is A3's exact pipeline with the base 4B model, no adapter and no style pool. |
| 2026-12-21 | Amendment 1m: W1's adapter may also be trained and generated on Modal's cloud GPUs; same limits as Amendment 1l; no hypothesis, arm or threshold changes. |
| 2026-12-20 | Amendment 1l: A3 may be trained and generated on Modal's cloud GPUs as well as the laptop; same data scope and recipe. |
| 2026-12-20 | Amendment 1k: the must-abstain construction rules are restated as registered. |
| 2026-12-20 | Amendment 1j: a leak mark on every must-abstain reply. |
| 2026-12-20 | Amendment 1i: the Self-model brief's method and hash are registered. |
| 2026-12-20 | Amendment 1h: the Owner labels every memory-QA reply blind to arm. |
| 2026-12-20 | Amendment 1g: elicitation starts only after wave 2; held-out bank of 200; elicited arms scored on decisions only. |
| 2026-12-20 | Amendment 1f: style items are the Owner's own replies; own writing gets topic-prompt items. |
| 2026-12-20 | Ingestion requires a per-run consent level and an exclusion file for every chat source. |
| 2026-12-19 | Amendment 1e: the embedding model is chosen on a pre-T development set by recall@10. |
| 2026-12-19 | Amendment 1d: H2a counts world facts only, not the writer's own states or plans. |
| 2026-12-19 | Amendment 1c: H2a is measured by a blinded extractor and judge, with Korn-Graubard bounds. |
| 2026-12-19 | Amendment 1b: "Twin" means A3 in every hypothesis; rating waits for A3, with no fallback arm. |
| 2026-12-19 | Amendment 1: A3 is the fine-tuned 4B model; 50 trials per arm; stranger contrast two-sided. |
| 2026-12-19 | Replication is by configuration only, shown with a synthetic second Owner. |
| 2026-12-18 | T is chosen by a counts-only rule, with five required relationship classes (D7). |
| 2026-12-18 | Each Grantee rates only their own conversation; prompts and real replies never cross between Grantees (D4; wording corrected 2026-12-26). |
| 2026-12-18 | Thresholds fixed: ungrounded facts at most 5% (D1); normalised accuracy lower bound at least 0.75 (D2). |
| 2026-12-18 | Behaviour is learned behind one learner seam, outside the weights by default (ADR 0006). |
| 2026-12-18 | Training runs only on the Owner's own laptop GPU (later widened to Modal by Amendment 1l); the weight-trained model serves only the Owner. |
| 2026-12-05 | Fine-tuning carries style only; Grants are enforced before retrieval, never by prompt. |
| 2026-12-22 | Amendment 2d: four rating sittings and the H1t topic trials. |
| 2026-12-22 | Amendment 2e: A1 runs on the Twin's own model, H3b uses the studentised bootstrap, and test prompts may carry retrieved messages to Modal. |
| 2026-12-22 | Amendment 2f: how a reply gets its relationship class; group chats no longer required for T; work calls read with every speaker's lines. |
| 2026-12-22 | Amendment 2g: recognition and look-up questions for raters, a second grader who does not rate, A1o graded, three Vault labellers for the December exports; four more drafted rules accepted unchanged. |
| 2026-12-22 | Amendment 2h: the Owner alone marks the H2a check, 20 of 100 replies twice; the habit probe (40 questions) and the diary are kept, both exploratory. |
| 2026-12-23 | Amendment 2i: posting before the exports are opened, and what had been read before; which email is never used; replies that raters read follow the rules of a friend's chat; prompts and replies with a hidden name or number are not rated; the training text is compared with the test set. |
| 2026-12-24 | Amendment 2j: statements corrected after a check against the record of what was done; all stored Records were read again by three models for the Vault. |
| 2026-12-26 | Amendment 2k: four primary hypotheses get a condition beside their test, after simulations showed that they could be passed for another reason; the Owner checks the judge. |
| 2026-12-30 | A list of what each method decision rests on, and a check that looks for newer research before one changes; an extension, "guess first", simulated on invented people and not registered. |
| 2026-12-31 | Amendment 2l: the December exports are opened without a filed plan, and what the paper can no longer claim. |
| 2026-12-31 | Amendment 2m: a flat denial is not an abstention; what the memorisation audit's number means. |
| 2026-12-31 | Amendment 2n: a text sent several times is one training example. |

### D. Data and code availability

The code, configurations, evaluation harness, synthetic corpus, plan and power scripts are public [PLACEHOLDER: repository URL and release tag]. Private, to protect the people in them: the Owner's Records, the Counterparts' text, the rater-level responses, the frozen items, and the study's own questions about the Owner's life (vignettes, habit questions, opinion prompts, the interviewer's brief), whose sha256 are in the addenda. Somebody repeating the study writes their own; the guides and the counts say how many of each kind. We publish only aggregates, confidence intervals and the sha256 of the frozen manifest, not row hashes. Withdrawn data is erased. Grantee transcripts are kept until withdrawal or the study's end on 31 December 2028, whichever is first.


