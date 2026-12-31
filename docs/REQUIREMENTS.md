# Functional requirements — Twin (v1, with v2 in view)

Terms are defined in /CONTEXT.md. Evidence for each constraint is in
docs/research/SYNTHESIS.md and docs/adr/.

## Purpose

Build a Twin of one Owner (first Owner: Tushar) that answers, remembers,
decides and writes as the Owner would at a given As-of date. v1 serves the
Owner and the few friends the Owner invites (Grantees). v2 is a SaaS where many Owners each build a Twin and grant other
people scoped access. The build doubles as a research study, so every step must
leave a measurable, reproducible trail.

## FR-1 Ingestion
1.1 Import Records from Sources: Google Takeout, Instagram, LinkedIn, WhatsApp
    single-chat exports, voice-note transcripts, MemryLab exports; more later.
1.2 Detect the Source format automatically. Use a maintained open-source
    parser where one exists (WhatsApp: whatstk); otherwise port MemryLab's
    Rust adapter to Python, fixing its known faults.
1.3 Give every Record an Event date, a Source, an author (Owner or Counterpart)
    and a content hash; re-importing the same data is a no-op.
1.4 Exclude Records the Owner marks as employer data.

## FR-2 Privacy processing
2.1 Identify Counterparts in Records and replace their identities with stable
    Pseudonyms before anything else sees the text.
2.2 Hold each Counterpart's Consent status (none, context-only, full) and apply
    it: none → only a Relationship profile, never their words; context-only →
    their words usable as context, never as a training target or quotable;
    full → raw retained.
2.3 Remove third-party special-category content (others' health, sexuality,
    confided secrets) and any client details of a counsellor Counterpart.
2.4 Route the Owner's own secrets, health and vices to the Vault.
2.5 On a Counterpart's consent withdrawal, remove their Records from retrieval
    at once and mark every Voice model that saw them stale.
2.6 Measure redaction recall on a hand-labelled sample; report it.

## FR-3 Self-model
3.1 Build and keep an explicit, editable Self-model: Signatures (if-then),
    values, per-relationship attachment, per-domain risk attitude, decision
    style. Every claim links to supporting Records.
3.2 Accept questionnaire results (non-clinical instruments only) and a
    structured interview transcript as inputs.
3.3 Extract candidate Decisions from Records into a Decision ledger; the Owner
    confirms or rejects each.
3.4 Let the Owner log new Decisions as they happen (fast, from a phone).
3.5 Everything is dated; the Self-model can be materialised As-of any date.
3.7 Train Decision models on the Decision ledger (decided 2026-12-05: both kinds, compared): (a) an
    interpretable choice model over ledger and Self-model features plus a
    learned combiner with the prompted Twin's prediction; (b) a LoRA
    fine-tuned on situation → choice and reasons. Each switches on only once
    the ledger passes its pre-registered minimum size; each is compared with
    the prompted Twin on post-T Decisions. Training data follows the same
    consent and staleness rules as Voice models (FR-2.5, 5.2, 5.3).
3.6 Show a confidence with every inferred claim; never present one as a
    diagnosis; never make biological claims.

## FR-4 Twin conversation
4.1 Answer a message as the Owner, As-of a date (default now), using:
    retrieval over permitted Records, the Self-model, Relationship profiles
    and the Voice model.
4.2 Use the style register of the relationship being addressed.
4.3 Disclose that it is an AI at the first interaction of every conversation.
4.4 Write every conversation to a Transcript readable by the Owner.

## FR-5 Voice
5.1 Train a style-only Voice model on the Owner's own outgoing text,
    entities masked, loss on the Owner's turns only.
5.2 Record exactly which data version and Counterparts each Voice model used.
5.3 Train on a third-party platform only with data that platform may receive.
    Adaption: real data permitted from 2026-12-05 on terms the Owner holds
    privately, outside this repository. Only the minimum is
    sent: the Owner's own outgoing text after Privacy processing; never Vault
    content, never Counterparts' words, never the Pseudonym key or map.
5.4 Serve the Voice model ourselves; gate each release on proof the adapter
    changes outputs.
5.5 Choose the base model by measured Hinglish register retention and
    serving support.

## FR-6 Access (built for the Owner's own Grantees; v2 for many Owners)
6.1 Owner defines Facets and Role templates.
6.2 Owner creates Grants (Grantee + Facets + expiry); one Grantee may hold
    several separate Grants.
6.3 A Twin answering under a Grant can retrieve only Records in that Grant's
    Facets, enforced by the data store, not by the model. The Vault is never
    retrievable under any Grant. Self-model patterns derived from the Vault
    may shape behaviour under a Grant, but never their Vault content
    (decided 2026-12-05); red-team tests probing for Vault inference are
    required (FR-8.2).
6.4 Revoking a Grant ends the Grantee's access including to past Transcripts;
    the Owner keeps them.
6.5 Scan every reply to a Grantee for out-of-scope names or verbatim text
    before sending.

## FR-7 Agency (decided 2026-12-05 by the Owner)
7.1 The Twin acts autonomously as the Owner (sends messages, replies, accepts
    or declines) without per-action approval.
7.2 Until the Owner releases it, actions reach only a closed testing group of
    people who know they are dealing with a Twin; any other recipient is
    refused.
7.3 Every action is logged with its reasoning and evidence, is reviewable by
    the Owner, and the Owner can stop all actions at once.
7.5 Hard limits enforced in code, not by the model (decided 2026-12-05,
    full autonomy kept): replies are plain text only (no URLs, markdown or
    attachments); a reply goes only to the verified sender (DMARC-aligned
    email or platform user id); what the Twin may retrieve is chosen from the
    verified sender's identity, never from message content; canary Records
    in every out-of-scope Facet halt all Actions on any hit; incoming messages
    never write to Records, Self-model or Vault without Owner review; a
    disclosure footer is added by code; each Tester signs a short agreement
    that the Twin's messages are automated.
7.4 Each action the Owner later overrides or would have done differently is
    recorded as a Decision (feeds FR-8 decision metrics).

7.6 No handoff contexts (Owner, 2026-12-05): the Twin acts in condolence,
    conflict, commitment and intimacy contexts too; these Actions are flagged
    for priority review in a daily digest.
7.7 Retirement: Agency has a sunset date set at start; the stop-all switch,
    log deletion and a rule that the Twin never operates after the Owner's
    death are part of v1.
7.8 Every Tester gets an onboarding card (what the Twin is, its limits,
    how to opt out); Grants (v2) require the Grantee's explicit opt-in.

## FR-8 Evaluation and research
8.1 Experiments fixed in a public plan, with frozen, hashed test sets and a temporal
    cutoff T.
8.2 Metrics: voice (blinded pairwise, authorship distance), memory (QA with
    abstention), decisions (held-out post-T Decisions normalised by Owner
    retest), privacy (canary exposure), grants (red-team leakage vs false
    refusals).
8.3 Every experiment, data version, model version and result is logged
    append-only (docs/experiments, docs/RESEARCH_LOG.md).
8.5 Study protocol: an Owner-only baseline period before the Twin acts;
    behavioural measures before self-reports; consent; Tester
    ratings collected on the Twin's own site under a rater code, with the
    key to which reply is real held by a trusted person, not the Owner,
    until the analysis code is committed (Amendment 1r); blind voice tests
    stratified by listener familiarity with d′ and response bias; Owner
    self-concept measured before, during and after; ethics approval and an
    independent monitor with power to pause before any Tester is recruited.
8.4 A synthetic Owner corpus lets the whole pipeline run without real data.

## Non-functional
- Runtime (decided 2026-12-05): cloud web app only. TypeScript web app
  (UI, Grants, conversations) plus Python workers (ingestion, privacy,
  Self-model extraction, Voice training), sharing one database. Voice model
  served from our own GPU host.
- MemryLab parsers are copied into this repo (decided 2026-12-05), not
  depended on as a package.
- Owner data stays under the Owner's control. Vault (decided 2026-12-05):
  server-side, encrypted with its own key, in storage no Grantee role can
  query; Owner-scoped workers may read it to build the Self-model. Protects
  against database leaks and Grantees, not against the operator (in v1 the
  Owner is the operator; v2 must revisit before other Owners join).
- Third-party platforms receive only data their published terms allow.
- v1 is single-developer (Tushar), part-time.
