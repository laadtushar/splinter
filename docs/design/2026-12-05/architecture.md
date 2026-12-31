# Architecture Overview

> **Status (2026-12-21):** Built so far (core/src/splinter/**, supabase/migrations/**): Ingestion, Privacy `process`, the Record store (`records.*`), Access (`access.*` grants, consent records, sign-in hook, Owner CLI), Twin conversation (`/v1/ask`, `/v1/feedback`, `/v1/withdraw`, `/v1/review/*`, `/v1/grants/*`, `/v1/rating/*`, `/healthz`), the rating page for the study's raters, with rating-only Grants for strangers (`access.grant.kind`, `twin.rating_*`, web `/rate`), the learner seam (ADR 0006, with the learned-profile and reranker adapters and the decision arms B1 to B3) and parts of Evaluation. Voice exists offline only: training export, trainer, generator and memorisation audit. Not built: the Self-model beyond its sealed brief, Agency, Voice serving, Facts/Episodes, the Vault as a store. The text below is the 2026-12-05 design except where marked "Now:".

## Functional Requirements Summary
Splinter builds a Twin of one Owner from their own data and answers, decides and writes as the Owner would As-of a date (docs/REQUIREMENTS.md FR-1…FR-8). v1: one Owner, cloud web app, closed testing group of Testers receiving autonomous Actions. v2: many Owners granting scoped access to Grantees. Every step feeds a research study with a public plan.

## Module Map
| Module | One line | Subdomain | Deployment unit |
|---|---|---|---|
| Ingestion | Parses exports into dated RawRecords (MemryLab parsers ported) | Supporting | Pipeline (Python batch). Now: `python -m splinter.ingestion` (core/src/splinter/ingestion/cli.py) |
| Privacy processing | Pseudonyms, Consent status, special-category removal, Vault routing, consent events | Supporting | Pipeline (Python batch) |
| Record store | Pseudonymised Records, Facets, As-of retrieval under RLS | Core | Twin core (Python service) + Supabase |
| Self-model | Evidence-linked Signatures, Relationship profiles, Decision ledger, As-of materialisation, briefs | Core | Twin core (only the sealed brief is built; behaviour guidance is the learner seam, ADR 0006) |
| Twin conversation | Answers and Action decisions, disclosure, leak scan, Transcripts | Core | Twin core |
| Evaluation | Experiments fixed in a public plan, on the production code path | Core | Twin core package, run offline |
| Access | Grants, consent records, `active_grant_facets()`, sign-in token hook; Facets are labels on Records and Role templates are not built | Core | SQL functions + Owner CLI (Python, `python -m splinter.twin.grants`) |
| Agency | Channel adapters, Tester allowlist, Action log, stop-all | Supporting | Web (TypeScript, Vercel) (not built) |
| Voice | Style LoRA training and serving | Generic | Voice server (GPU, vLLM) (not built). Now: offline LoRA training and generation on the Owner's laptop GPU or on Modal (Amendment 1l); no serving host |

## How the Modules Work Together
**Import.** Web → `staging.import` row → Ingestion `ingest(import_id)` → `staging.raw_record` → Privacy `process(import_id)` → Record store `write_records`, `vault.put`, `relationship_fact`, events. Contracts: staging tables (model, accepted: low volatility, same worker), RecordIn. Now: the Owner runs `python -m splinter.ingestion`; `ingest(path, …)` parses an export into RawRecords, Privacy `process(records, …)` pseudonymises them and calls `write` for Records and `vault` for Vault items, and `PostgresRecordStore.write_records` stores the Records. There is no staging table or import queue yet.

**Owner or Grantee asks.** Web → `POST /v1/ask` with the caller's JWT → Twin conversation builds `Caller` → Record store `retrieve(caller, …)` (RLS via `access.allowed_facets()`) + Self-model `brief(caller, …)` → Voice server (OpenAI-compatible) → Record store `leak_check` → Transcript. Contracts: versioned HTTP; in-process model coupling inside Twin core; SQL function contract to Access. Now: Web → `POST /v1/ask` with the caller's JWT → Twin conversation builds the `Caller` → Record store `retrieve(caller, …)` (RLS via `access.active_grant_facets()`) → generation by Claude Opus 5.5 over the Anthropic API (twin/generate.py) with learner-seam guidance → name swap, Vault hash index, the checks for sensitive details about others (word lists, then a Haiku call for a friend's or rater's reply) and for other friends' words, and the claim check in Twin core (twin/leak.py, twin/claimcheck.py) → one `twin.twin_turn` row. There is no Self-model `brief`, Voice server or Record store `leak_check`.

**Autonomous Action.** Channel → Agency → `privacy.pseudonym_for` → Tester check → `POST /v1/decide-action` → stop-switch check → `privacy.address_for` → send → Action log. Owner override → `POST /v1/decisions`. Now: not built; there is no Agency module, `/v1/decide-action` or `/v1/decisions` route.

**Consent withdrawal.** Owner sets consent in Web → Privacy calls Record store `delete_by_pseudonym` in the same transaction (single delete path), emits `consent_withdrawn` → Voice marks models whose manifest lists the Pseudonym stale → retrain. Now: counterpart consent is an input to each `process` run (a re-run with consent `none` drops that person's new Records); `delete_by_pseudonym`, consent events and Voice staleness are not built. A Grantee's own withdrawal is `access.withdraw_grant()`, which revokes the Grant and empties their turns.

**Experiment.** Evaluation registers (hash, cutoff T) → calls Twin conversation / Self-model / Record store in-process with As-of T and a read-only identity → writes `eval.result`, docs/experiments, RESEARCH_LOG. Now: there is no `eval` schema; results are written as files next to the frozen manifest, then docs/experiments and RESEARCH_LOG.

## Coupling Assessment
> Now: the built code was reviewed on 2026-12-23 ([modularity review](../../modularity-review/2026-12-23/modularity-review.md)) and again on 2026-12-31 ([second review](../../modularity-review/2026-12-31/modularity-review.md)). The four rows marked "Now" at the end of the table come from them.

| Integration | Strength | Distance | Volatility | Balanced? |
|---|---|---|---|---|
| Web → Twin core (`/v1/ask`, `/v1/feedback`, `/v1/withdraw`, `/v1/review/*`, `/v1/grants/*`, `/v1/rating/*`; `/v1/decide-action` and `/v1/decisions` are not built) | Contract | High | High | Yes |
| Twin conversation ↔ Self-model ↔ Record store | Model, in-process | Low | High | Yes (cohesion) |
| Access → Record store (RLS) | Contract (`active_grant_facets()` only; was `allowed_facets()`) | Medium | High | Yes, after rebalancing |
| Ingestion → Privacy | Model (staging) | Low | Low | Yes (low volatility) |
| Privacy → Record store | Model (RecordIn) | Medium | Low | Yes (low volatility) |
| Privacy → Vault; Self-model → Vault | Contract | Medium | Low / High | Yes |
| Privacy → Voice (consent) | Contract (event + manifest) | High | Low | Yes, after making it explicit |
| Agency → Privacy (resolvers) | Contract | Medium | Low | Yes |
| Twin core → Voice server | Contract (OpenAI-compatible) | High | Generic | Yes |
| Evaluation → Twin core modules | Functional, in-process | Low | High | Yes |
| Twin conversation → Record store (`leak_check`) | Contract (flags only) | Low | High | Yes, after review (was intrusive: needed a privileged connection). Now: no `leak_check` exists; the leak scan runs in-process in Twin conversation (`twin/leak.py`) and the Record store is not involved. |
| Web → Transcripts (table via RLS) | Model | Medium | Medium | Minor imbalance (see risks). Now: the web reaches Transcripts only through the Twin API (`/v1/ask`, `/v1/review/*`), with no direct table read; the tables are `twin.conversation` and `twin.twin_turn`. |
| Now: private import script → Ingestion, Privacy (the same import steps written twice, in two repositories) | Functional | High | High until the December imports are done | No: the two name conversations differently, so message ids differ |
| Now: Twin core → Evaluation (`FrozenTestSet`, and the search code in `eval/retrieval_bench.py`) | Functional and model | Low until the study closes | High | Not for long: the product depends on the study |
| Now: Web → Twin core reply shapes (typed again by hand in `web/lib/twin-api.ts`) | Contract, checked since 2026-12-23: the service's tests save one real reply per shape and the web tests read them (`web/__tests__/service-replies.json`) | High | High | Yes |
| Now: message cleaning (parsers, name lists) → the sealed test set, the live database and trained models (a Record's id is a hash of its cleaned text) | Functional, implicit | High | High | No, but contained: a better cleaning gives a sealed item a new id, which its guard does not know. `store/sealed.py` makes the loader, `prune`, the embedding job, the replays, the exports and the live service refuse to run when a sealed id is missing (built 2026-12-31) |

The decisive choice is co-locating the three most volatile, most knowledge-sharing core modules in one Python service (ADR 0004). Everything that crosses a language or deployment line is a contract.

## Design Decisions and Trade-offs
1. **Twin conversation in Python next to Self-model** (ADR 0004). Alternative: in the TS web app. Rejected because prompt assembly needs the Self-model's structure (model strength) and both are core (high volatility): across a language boundary that is a distributed monolith. Bonus: Evaluation runs the exact production path.
2. **Grants enforced by the database, as the caller's identity** (ADR 0002). The `Caller` type makes the service-role path unreachable from retrieval and briefs. Now: no code under twin/ or store/ names the service role; there is no Self-model `brief`.
3. **Access publishes one function, not tables.** Record store knows only Facet ids.
4. **Vault server-side encrypted**, operator-readable; acceptable while Owner = operator. Now: the Vault is kept outside Postgres (a JSONL file written by the ingestion CLI, `--vault-out`); the Twin core sees only a keyed 5-gram hash index of it (`SPLINTER_VAULT_INDEX`, twin/leak.py).
5. **Vault-derived patterns allowed under Grants, content never** (Owner decision). Cost: inference attacks are in scope; Owner-approved grant-safe wording per claim.
6. **Testers separate from Grantees.** Agency can be tested without creating Grants.
7. **Identity folded into Access** (pass-through over Supabase Auth).
8. **Floor-plus-decay recency kernels** replace pure exponential decay (research/consciousness.md).

## Unresolved Risks
- **Now: the live service under failure.** Load, limits, recovery, growth past one Owner, and six gaps, all closed in code on 2026-12-23: [live service design](../2026-12-23/live-service.md).
- **Web reads Transcripts directly (minor imbalance).** Now: the web already goes through the Twin API only. Revisit if the Transcript schema changes more than twice, or in v2 when Grantee UI grows; move behind `/v1/transcripts`.
- **Vault operator-readable.** Revisit before a second Owner joins (v2): browser-side encryption or per-Owner keys in a KMS.
- **Vault inference under Grants.** Release gate on the red-team leakage rate; fall back to "never under a Grant" if the rate cannot be pushed below threshold.
- **Voice serving stack** (Qwen3.5 LoRA bugs). Contained by the OpenAI-compatible contract; release gated on PEFT output diff.
- **Name collision** ("Splinter"). Trademark search before public launch.
- **Kernel parameters** are guesses until fitted on Owner data.
