# Record store

> **Status (2026-12-20):** Built: `records.record`, `records.unit` (exchange units) and `records.embedding_stage` (supabase/migrations/20261219000300_records.sql), `PostgresRecordStore.write_records` and `retrieve` (core/src/splinter/store/postgres.py, retrieval.py), RLS on `access.active_grant_facets()`. Not built: the Fact and Episode layer, SQL aggregate routing, the English-gloss key, a Facet classifier, `leak_check`, `delete_by_pseudonym`. The text below is the 2026-12-05 design except where marked "Now:".

## Functional Responsibilities
- Own the Record store: pseudonymised Records, their embeddings, Facet labels and flags (quotable, trainable).
- Retrieve Records for a question As-of a date: hybrid search (pgvector HNSW + full-text), filtered by `event_date < as_of`, by the caller's permitted Facets (enforced by RLS), with recency weighting (FR-4.1, 3.5, 6.3). Now: full-text (`simple`), trigram and dense (halfvec(1024) HNSW, iterative scan) rankings over exchange units, fused with RRF (k=60) and a floor-plus-decay recency weight `0.5 + 0.5·0.5**(age_days/180)` (untuned) (store/retrieval.py); an exchange straddling As-of is dropped whole.
- Keep an append-only Fact and Episode layer extracted from Records in Event-date order: `Fact(subject, predicate, value, known_from, superseded_at?, evidence_record_ids)`, `Episode(kind, started, ended, participants, record_ids)`. Facts are extra retrieval keys pointing back to Records, never retrieved instead of them (LongMemEval: +9.4% recall@k as added keys, loss when replacing). Supersession uses structured (subject, predicate) keys, never embedding similarity (cosine AUROC 0.59 for contradiction vs duplicate). As-of filter for Facts: `known_from < as_of AND (superseded_at IS NULL OR superseded_at >= as_of)`. See research/temporal-memory.md. Now: not built; `records.*` has only `record`, `unit` and `embedding_stage`.
- Time-aware query expansion: extract the question's time window (strong model only) and filter on Event date.
- Route count, duration and "last time" questions to SQL over Episodes rather than to retrieval (TimelineQA: 11.1% on aggregates even with perfect retrieval). Now: not built.
- Chunking: a Record per message; retrieval unit an exchange of ~256 tokens plus topic segments (Now: retrieval units are exchanges only; no topic segments); results returned in time order with the speaker named.
- Hinglish: `simple` text-search config plus trigram matching and an English-gloss key per chunk. Now: trigram is built; the gloss key is not.
- Assign Facets to Records (rules + a classifier; Owner can relabel). Now: every Record gets the one Facet passed to `write_records` (`DEFAULT_FACET = "general"`), and the loader refuses work calls there (`facets.KEPT_APART`); a classifier and relabelling are not built.
- Check a draft reply for leaks: `leak_check(caller, draft) -> LeakReport{flags: list[LeakFlag{kind: 'out_of_scope'|'non_quotable'|'vault'|'name', span}], record_ids_hashed}`. Runs as a narrowly privileged SQL function (`security definer`, n-gram index over all of the Owner's Records and Vault canary/hash index); returns flags and spans of the draft only, never Record text. Now: no such function; Twin conversation runs the Vault hash-index and Pseudonym-name checks in-process (twin/leak.py) and the claim check in twin/claimcheck.py.
- Expose `delete_by_pseudonym(pseudonym)` for Privacy to call inside its consent transaction (the only delete path). Now: not built. A Counterpart's Records leave the store with `python -m splinter.store.prune` after a new import (docs/runbooks/withdrawal.md); a Grantee's own withdrawal is `access.withdraw_grant()`.

## Encapsulated Knowledge
- Record table layout, embedding model and dimension, index type and partial indexes per Facet, iterative-scan settings, chunking, recency kernel parameters.
- How Facets are assigned to Records.

## Subdomain Classification
Part of the Twin core (core, high volatility on retrieval strategy). Co-located with Twin conversation and Self-model.

## Integration Contracts
- **Privacy → Record store**: `write_records(list[RecordIn])` (see Privacy). Record store owns migrations for `records.record`.
- **Access → Record store (RLS)**. Contract-level: Record store's RLS policy on `records.record` is exactly `facet_id = any(access.allowed_facets())` plus `owner_id` match. Record store knows nothing about Grants, Role templates or expiry. `access.allowed_facets()` is `security definer`, `stable`, returns `uuid[]` for the current JWT (`sub`, `grant_id` claim). The Owner's own JWT returns all Facets. Now: the Grantee policy on `records.record` is `owner_id = access.jwt_owner_id() and facet_id = any(access.active_grant_facets())` (units via `records.unit_visible_to_grantee`), the Owner policy is `access.is_owner_of(owner_id)`.
- **Twin conversation / Self-model / Evaluation → Record store** (in-process, model coupling, low distance). `retrieve(caller: Caller, query: str, as_of: datetime, k: int) -> list[RecordHit{record_id, event_date, author, text, facet_id, score, quotable}]`. `Caller` (shared type in `twin_schema`) is `OwnerCaller(owner_id)` or `GrantCaller(jwt)`; the Record store opens the database connection itself with that identity, so no caller can pass a service-role connection and the RLS invariant cannot be bypassed from outside. Errors: `GrantInactive` (expired or revoked), never an empty list for that case. Now: `retrieve(caller, query, as_of, k) -> list[RetrievedUnit]`; `Caller` is a Protocol in twin/caller.py with `OwnerCaller(owner_id, claims)` and `GrantCaller(owner_id, grant_id, claims)`, each carrying verified claims forwarded to Postgres; `GrantInactive` is in twin/errors.py.
- **Twin conversation → Record store**: `leak_check(caller, draft)` (contract: flags only). Now: not built (see above).
- **Privacy → Record store**: `delete_by_pseudonym` within Privacy's transaction; Record store does not consume events. Now: not built.

## Change Vectors
- Swap embedding model or add reranking → Record store only (re-embed job).
- Change recency weighting or chunking → Record store only.
- New Facet assignment rules → Record store only; Access still deals in Facet ids.
