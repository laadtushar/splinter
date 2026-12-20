# Design adoptions from an earlier profiling codebase — 2026-12-06

What Splinter takes from a private, earlier consumer app that profiled its users from
interviews and connected accounts, and what it refuses. The source is not public; each
idea below is stated on its own terms and mapped to Splinter's design. Tags: [Certain]
read in that codebase's source; [Likely] inferred.

## Adopt, ranked by value

1. **Store observations; compute confidence at read time, As-of a date.** One append-only
   `claim_observation` row per extraction (claim key, value, weight, evidence Record ids,
   Event date of the newest Record, source kind, prompt hash, model). One pure
   `posterior(observations, as_of)` treats a 0–1 claim as a Beta posterior over weighted
   observations, drops anything dated after `as_of`, and weights by source kind times the
   floor-plus-decay kernel `(1−c)+c·s^Δt` measured from `as_of`. Its credible interval is the
   claim's confidence (FR-3.5, FR-3.6; `self-model/tests.md`: `materialise_as_of`,
   `recency_kernel`, `confidence_present`). Refused: decay measured from the wall clock
   (it leaks the future into backtests) and several estimators for one quantity; the source
   ran three that disagreed, one updated in place [Certain].
2. **Shadow mode in the Owner-only baseline.** Run `decide_action` on each real incoming
   item without sending; store the prediction, confidence and model versions; when the Owner
   acts, log the real action as a Decision (`source='logged'`) linked to the prediction.
   This collects held-out post-T Decisions, calibration data and an Agency dry run with no
   Tester exposed (FR-3.4, FR-7.4, FR-8.5). The label is what the Owner did, never
   engagement such as dwell time.
3. **Three-pass extraction that may return null.** Pass 1: language-neutral statistics only
   (message length, reply latency, question rate, share of Roman Hinglish, Devanagari and
   English, initiation ratio); no English word lists, which catch ~18% of sensitive
   messages in Hinglish chat (RESEARCH_LOG, 2026-12-06). Pass 2: a schema-bound model with a
   nullable score per dimension; evidence is Record ids plus a verbatim span, and code checks
   the span occurs in those Records, dropping any claim without one. Pass 3: idea 1. The
   source's schema said "default all dimensions to 0.5 if evidence is weak" against its own
   spec [Certain]: that invents the under-individuated twin `evaluation/design.md` tests for.
4. **Aim the interview at the least-certain claims (FR-3.2).** Build each session from the
   lowest-confidence Signatures and extracted-but-unconfirmed Decisions; ask about a dated
   Decision from the Records to record `stated_reasons` beside the `revealed_drivers`. Keep a
   trade-off phase (it yields Decision-shaped data). Interview and questionnaire answers get source kind
   `elicitation` (built 2026-12-20) and their own weight.
5. **Keep stated and revealed side by side.** Extend the split the Self-model already makes
   (DOSPERT vs observed risk) to values and preferences, with a gap score per pair. The brief
   states both ("says X; tends to do Y"); Evaluation tests which one predicts Decisions.
   Refused: blending them into one number, which hides the gap that is the signal.
6. **Style statistics per Counterpart.** For each Pseudonym and time window, the Owner's
   reply latency, message length, bursts, question and emoji rates, code-mixing index and
   initiation ratio, stored as dated relationship facts. They feed the register selector
   (FR-4.2) and a language-independent style check of the Twin against the Owner's real
   replies to that Counterpart (FR-8.2).
7. **Version every extractor.** Prompts are files in the repo; every `claim_observation` and
   Decision candidate stores `sha256(prompt)` and the model id; a pre-registered experiment
   pins its hashes (FR-8.3). Refused: prompts editable in a live database.
8. **Consent as an append-only log naming the wording shown.** Rows
   `(pseudonym, status, wording_version, collected_by, at)`; `consent_changed` events derive
   from them, so a third-party collector (FR-8.5) leaves a record of what each Counterpart
   agreed to. Any keyed identifier uses HMAC-SHA256, not `sha256(value + key)`.
9. **Fit the source weights.** Pre-register a prior weight per source kind (own outgoing
   message, interview, questionnaire, logged Decision, extracted Decision), then fit them
   against post-T Decision accuracy. The source's weights were never fitted [Certain]. An
   Owner edit stays outside the evidence: it has its own held-out check.
10. **Patterns, never content, for people at Consent status `none`.** From such a Counterpart's
    mail, ingest metadata only (timestamps, thread depth, the Owner's reply latency), enforced
    by a test on parser output. Connect one source at a time, each shown with a sample of what
    will be extracted.
11. **Fail closed.** A `leak_check` or judge error blocks the send; a materialisation error
    raises and never yields an empty brief. The source's moderation logged blocks without
    enforcing them, and its graph reads returned empty maps on error, silently zeroing
    profiles [Certain].
12. **Agency channels (when the first adapter is built).** One state machine owns a
    channel's status (pending, active, expired, revoked, failed) and logs each transition;
    OAuth tokens are encrypted at rest with AES-256-GCM carrying a key id so keys can rotate.

## Refused

- **Overwrite-style memory.** It contradicts append-only, never-deleted Facts and loses
  answers under causal evaluation (`record-store/design.md`).
- **A separate graph database of running scores.** Edges without Event dates or Record ids
  cannot be materialised As-of a date, and a store outside Postgres RLS breaks ADR 0002.
- **One profile embedding per person.** Splinter embeds Record chunks under RLS.
- **Audio prosody features.** The Voice model is text style only; a cloned audio voice
  falls under the deepfake rules in `legal-pii.md`.
- **Fit-between-two-people dimensions and outcome-trained weights.** They need many users;
  Splinter is N=1 and uses CAPS Signatures.

## Privacy anti-patterns observed there, and Splinter's rule against each

| Observed [Certain unless marked] | Splinter's rule |
|---|---|
| Full mail bodies, sent and received, joined with other account data into one text for model extraction, unpseudonymised, against its own headers-only spec | Pseudonymise before any model sees text (FR-2.1); consent per Counterpart (FR-2.2) |
| Consent recorded per account holder and purpose; none from the people in the data [Likely] | A Consent status per Counterpart |
| Inferences kept from the user, with no place to see or correct them [Likely] | Every Self-model claim visible and editable by the Owner (FR-3.1) |
| Sensitive fields encrypted per field inside the main tables under one app key | The Vault: a separate schema, its own key, no Grantee privilege |
| Admin pages that read every profile | Operator reads the Vault only while Owner and operator are one person; revisit before v2 |
| Deletion spread over a dozen stores | One path, `delete_by_pseudonym`, inside the consent transaction |
| Gates that fail open; traits defaulted to a middle score | Leak check fails closed; no claim exists without evidence |
| Third parties scored from the user's stories about them | Claims tagged about-the-Owner or about-the-Counterpart; confided content about others removed (FR-2.3) |
