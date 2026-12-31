# Privacy processing

> **Status (2026-12-23):** Built: `process(records, *, detector, pseudonyms, consent, write, vault, judge) -> PrivacyReport` (core/src/splinter/privacy/process.py), the layered detector (detect.py, names.py, address.py), the sensitive-topic judge (judge.py), keyed Pseudonyms (pseudonyms.py) and the redaction-recall scorer (evaluate.py). Not built: `privacy.*` tables and RPCs, the `events` table, `relationship_fact`, the `vault` schema, the resolvers, `delete_by_pseudonym`. The text below is the 2026-12-05 design except where marked "Now:".

## Functional Responsibilities
- Detect Counterparts in each RawRecord (author and mentions) with a layered detector: regex (phones, emails, handles), GLiNER-PII, a Hinglish NER pass, and a contact-name dictionary built from the exports themselves (FR-2.1). Now: Presidio patterns (phones, emails), a contact-name dictionary, an optional GLiNER-PII name finder (`names` extra), a finder for postal addresses and for places on a map, and a rule for links to a person's LinkedIn or Instagram page; after an import, `readable_names` lists known people whose names can still be read; there is no separate Hinglish NER module, and sensitive topics are routed by a context judge, not a word list.
- Assign each Counterpart a stable Pseudonym and replace every identifying span before writing a Record (FR-2.1).
- Apply Consent status per Counterpart: none → keep only facts for the Relationship profile, drop their words; context-only → keep words flagged `quotable=false, trainable=false`; full → keep (FR-2.2).
- Remove third-party special-category content and any counsellor Counterpart's client details (FR-2.3).
- Route the Owner's own secrets, health and vices to the Vault instead of Record store (FR-2.4).
- On consent withdrawal: call Record store `delete_by_pseudonym` (or downgrade flags) in the same transaction and emit `consent_withdrawn` (FR-2.5). Now: not built; consent is a per-run mapping argument to `process`, and a Grantee's own withdrawal is `access.withdraw_grant()`.
- Run the redaction-recall measurement against the hand-labelled sample and write the result to Evaluation's results table (FR-2.6). Now: `splinter.privacy.evaluate` `score(detector, messages)` measures recall; there is no results table.

## Encapsulated Knowledge
- The real-identity ↔ Pseudonym map (`privacy.identity_map`, encrypted with its own key). Now: no map is stored; Pseudonyms are derived from the Owner's key file (`Pseudonymiser`, `SPLINTER_PSEUDONYM_KEY_FILE`). Only Privacy reads it; Agency reaches it solely through the two resolver functions below, and Twin core never does.
- Detector stack, thresholds, the name dictionary, special-category classifiers and Vault-routing rules.
- Consent status per Counterpart and its history.

## Subdomain Classification
Supporting. Built from known parts; its rules are stable once set. Its correctness is critical (legal), so it gets the strongest tests, not the most design flexibility.

## Integration Contracts
- **Entry point**: `process(import_id) -> PrivacyReport{records_written, vault_items, counterparts_new, dropped_by_rule}`; all outputs below are side effects of this one call (plus `set_consent` and the two resolvers). Now: `process(records, *, detector, pseudonyms, consent, write, vault, judge) -> PrivacyReport{records_written, vault_items, dropped_by_consent, dropped_by_rule, spans_replaced}`.
- **Ingestion → Privacy**: see Ingestion (model, staging table, accepted).
- **Privacy → Record store** (Privacy writes). Model coupling to the Record schema, which Record store owns and migrates. Privacy calls `records.write_records(records: list[RecordIn])` (Python function in the shared `twin_schema` package) where `RecordIn = {owner_id, source_kind, event_date, author: 'owner'|Pseudonym, thread_ref, text, facet_ids, quotable, trainable, content_hash, privacy_version}`. Now: there is no `twin_schema` package; Privacy emits `RecordOut{source_kind, event_date, author, thread, text, quotable, trainable, content_hash}` (no identifiers, no `privacy_version`) and `PostgresRecordStore.write_records(records, facet_id=DEFAULT_FACET)` stores them under one Facet.
- **Privacy → Vault** (write only). Contract: `vault.put(owner_id, kind: 'secret'|'health'|'vice'|'other', event_date, text, source_ref)` into schema `vault`, encrypted with the Vault key. No Grantee role has any privilege on `vault`. Now: there is no `vault` schema; `process` calls an injected `vault(VaultItem)` callback and the CLI writes those items to a `--vault-out` JSONL file that is never loaded into Postgres.
- **Privacy → Self-model** (Relationship facts). Contract: `relationship_fact(owner_id, pseudonym, event_date, kind, value, evidence_ref)` rows; Self-model aggregates them into Relationship profiles. Now: not built.
- **Privacy → Voice, Record store, Self-model** (event). Contract: `consent_withdrawn {owner_id, pseudonym, at}` and `consent_changed {owner_id, pseudonym, from, to, at}` published on the `events` table (append-only, at-least-once; consumers are idempotent). Now: not built; there is no `events` table.
- **Privacy → Evaluation**: `redaction_recall` result rows (`experiment_id, sample_hash, recall, precision, by_entity_type jsonb`). Now: not built as rows; see `privacy/evaluate.py`.
- **Agency → Privacy** (contract, Owner-worker role only): `privacy.pseudonym_for(channel, address) -> Pseudonym|null` for incoming items and `privacy.address_for(pseudonym, channel) -> address|null` at send time. Agency never stores the map; Twin core only ever sees Pseudonyms. Now: the resolvers are not built.
- **Web → Privacy**: Owner sets Consent status and employer flags via `privacy.set_consent(pseudonym, status)` RPC; the web shows Pseudonyms only, with real names visible to the Owner through a dedicated Owner-only view. Now: not built; there is no `privacy.set_consent` RPC.

## Change Vectors
- Better detector or new language → detector stack only; rerun produces new `privacy_version` on Records (not built; Records carry no `privacy_version`).
- A new consent level or legal rule (DPDP, v2 jurisdictions) → consent rules only; consumers still see the same events.
- Vault routing broadened (e.g. finances) → routing rules only.
