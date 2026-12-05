# Architecture Overview

## Functional Requirements Summary
Splinter builds a Twin of one Owner from their own data and answers, decides and writes as the Owner would As-of a date (docs/REQUIREMENTS.md FR-1…FR-8). v1: one Owner, cloud web app, closed testing group of Testers receiving autonomous Actions. v2: many Owners granting scoped access to Grantees. Every step feeds a pre-registered research study.

## Module Map
| Module | One line | Subdomain | Deployment unit |
|---|---|---|---|
| Ingestion | Parses exports into dated RawRecords (MemryLab parsers ported) | Supporting | Pipeline (Python batch) |
| Privacy processing | Pseudonyms, Consent status, special-category removal, Vault routing, consent events | Supporting | Pipeline (Python batch) |
| Record store | Pseudonymised Records, Facets, As-of retrieval under RLS | Core | Twin core (Python service) + Supabase |
| Self-model | Evidence-linked Signatures, Relationship profiles, Decision ledger, As-of materialisation, briefs | Core | Twin core |
| Twin conversation | Answers and Action decisions, disclosure, leak scan, Transcripts | Core | Twin core |
| Evaluation | Pre-registered experiments on the production code path | Core | Twin core package, run offline |
| Access | Facets, Role templates, Grants, `allowed_facets()`, sign-in token hook | Core | Web (TypeScript, Vercel) + SQL functions |
| Agency | Channel adapters, Tester allowlist, Action log, stop-all | Supporting | Web (TypeScript, Vercel) |
| Voice | Style LoRA training and serving | Generic | Voice server (GPU, vLLM) |

## How the Modules Work Together
**Import.** Web → `staging.import` row → Ingestion `ingest(import_id)` → `staging.raw_record` → Privacy `process(import_id)` → Record store `write_records`, `vault.put`, `relationship_fact`, events. Contracts: staging tables (model, accepted: low volatility, same worker), RecordIn.

**Owner or Grantee asks.** Web → `POST /v1/ask` with the caller's JWT → Twin conversation builds `Caller` → Record store `retrieve(caller, …)` (RLS via `access.allowed_facets()`) + Self-model `brief(caller, …)` → Voice server (OpenAI-compatible) → Record store `leak_check` → Transcript. Contracts: versioned HTTP; in-process model coupling inside Twin core; SQL function contract to Access.

**Autonomous Action.** Channel → Agency → `privacy.pseudonym_for` → Tester check → `POST /v1/decide-action` → stop-switch check → `privacy.address_for` → send → Action log. Owner override → `POST /v1/decisions`.

**Consent withdrawal.** Owner sets consent in Web → Privacy calls Record store `delete_by_pseudonym` in the same transaction (single delete path), emits `consent_withdrawn` → Voice marks models whose manifest lists the Pseudonym stale → retrain.

**Experiment.** Evaluation registers (hash, cutoff T) → calls Twin conversation / Self-model / Record store in-process with As-of T and a read-only identity → writes `eval.result`, docs/experiments, RESEARCH_LOG.

## Coupling Assessment
| Integration | Strength | Distance | Volatility | Balanced? |
|---|---|---|---|---|
| Web → Twin core (`/v1/ask`, `/v1/decide-action`, `/v1/decisions`) | Contract | High | High | Yes |
| Twin conversation ↔ Self-model ↔ Record store | Model, in-process | Low | High | Yes (cohesion) |
| Access → Record store (RLS) | Contract (`allowed_facets()` only) | Medium | High | Yes, after rebalancing |
| Ingestion → Privacy | Model (staging) | Low | Low | Yes (low volatility) |
| Privacy → Record store | Model (RecordIn) | Medium | Low | Yes (low volatility) |
| Privacy → Vault; Self-model → Vault | Contract | Medium | Low / High | Yes |
| Privacy → Voice (consent) | Contract (event + manifest) | High | Low | Yes, after making it explicit |
| Agency → Privacy (resolvers) | Contract | Medium | Low | Yes |
| Twin core → Voice server | Contract (OpenAI-compatible) | High | Generic | Yes |
| Evaluation → Twin core modules | Functional, in-process | Low | High | Yes |
| Twin conversation → Record store (`leak_check`) | Contract (flags only) | Low | High | Yes, after review (was intrusive: needed a privileged connection) |
| Web → Transcripts (table via RLS) | Model | Medium | Medium | Minor imbalance (see risks) |

The decisive choice is co-locating the three most volatile, most knowledge-sharing core modules in one Python service (ADR 0004). Everything that crosses a language or deployment line is a contract.

## Design Decisions and Trade-offs
1. **Twin conversation in Python next to Self-model** (ADR 0004). Alternative: in the TS web app. Rejected because prompt assembly needs the Self-model's structure (model strength) and both are core (high volatility): across a language boundary that is a distributed monolith. Bonus: Evaluation runs the exact production path.
2. **Grants enforced by the database, as the caller's identity** (ADR 0002). The `Caller` type makes the service-role path unreachable from retrieval and briefs.
3. **Access publishes one function, not tables.** Record store knows only Facet ids.
4. **Vault server-side encrypted**, operator-readable; acceptable while Owner = operator.
5. **Vault-derived patterns allowed under Grants, content never** (Owner decision). Cost: inference attacks are in scope; Owner-approved grant-safe wording per claim.
6. **Testers separate from Grantees.** Agency can be tested without creating Grants.
7. **Identity folded into Access** (pass-through over Supabase Auth).
8. **Floor-plus-decay recency kernels** replace pure exponential decay (research/consciousness.md).

## Unresolved Risks
- **Web reads Transcripts directly (minor imbalance).** Revisit if the Transcript schema changes more than twice, or in v2 when Grantee UI grows; move behind `/v1/transcripts`.
- **Vault operator-readable.** Revisit before a second Owner joins (v2): browser-side encryption or per-Owner keys in a KMS.
- **Vault inference under Grants.** Release gate on the red-team leakage rate; fall back to "never under a Grant" if the rate cannot be pushed below threshold.
- **Voice serving stack** (Qwen3.5 LoRA bugs). Contained by the OpenAI-compatible contract; release gated on PEFT output diff.
- **Name collision** ("Splinter"). Trademark search before public launch.
- **Kernel parameters** are guesses until fitted on Owner data.
