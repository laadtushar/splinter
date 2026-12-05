# Privacy processing

## Functional Responsibilities
- Detect Counterparts in each RawRecord (author and mentions) with a layered detector: regex (phones, emails, handles), GLiNER-PII, a Hinglish NER pass, and a contact-name dictionary built from the exports themselves (FR-2.1).
- Assign each Counterpart a stable Pseudonym and replace every identifying span before writing a Record (FR-2.1).
- Apply Consent status per Counterpart: none → keep only facts for the Relationship profile, drop their words; context-only → keep words flagged `quotable=false, trainable=false`; full → keep (FR-2.2).
- Remove third-party special-category content and any counsellor Counterpart's client details (FR-2.3).
- Route the Owner's own secrets, health and vices to the Vault instead of Record store (FR-2.4).
- On consent withdrawal: call Record store `delete_by_pseudonym` (or downgrade flags) in the same transaction and emit `consent_withdrawn` (FR-2.5).
- Run the redaction-recall measurement against the hand-labelled sample and write the result to Evaluation's results table (FR-2.6).

## Encapsulated Knowledge
- The real-identity ↔ Pseudonym map (`privacy.identity_map`, encrypted with its own key). Only Privacy reads it; Agency reaches it solely through the two resolver functions below, and Twin core never does.
- Detector stack, thresholds, the name dictionary, special-category classifiers and Vault-routing rules.
- Consent status per Counterpart and its history.

## Subdomain Classification
Supporting. Built from known parts; its rules are stable once set. Its correctness is critical (legal), so it gets the strongest tests, not the most design flexibility.

## Integration Contracts
- **Entry point**: `process(import_id) -> PrivacyReport{records_written, vault_items, counterparts_new, dropped_by_rule}`; all outputs below are side effects of this one call (plus `set_consent` and the two resolvers).
- **Ingestion → Privacy**: see Ingestion (model, staging table, accepted).
- **Privacy → Record store** (Privacy writes). Model coupling to the Record schema, which Record store owns and migrates. Privacy calls `records.write_records(records: list[RecordIn])` (Python function in the shared `twin_schema` package) where `RecordIn = {owner_id, source_kind, event_date, author: 'owner'|Pseudonym, thread_ref, text, facet_ids, quotable, trainable, content_hash, privacy_version}`.
- **Privacy → Vault** (write only). Contract: `vault.put(owner_id, kind: 'secret'|'health'|'vice'|'other', event_date, text, source_ref)` into schema `vault`, encrypted with the Vault key. No Grantee role has any privilege on `vault`.
- **Privacy → Self-model** (Relationship facts). Contract: `relationship_fact(owner_id, pseudonym, event_date, kind, value, evidence_ref)` rows; Self-model aggregates them into Relationship profiles.
- **Privacy → Voice, Record store, Self-model** (event). Contract: `consent_withdrawn {owner_id, pseudonym, at}` and `consent_changed {owner_id, pseudonym, from, to, at}` published on the `events` table (append-only, at-least-once; consumers are idempotent).
- **Privacy → Evaluation**: `redaction_recall` result rows (`experiment_id, sample_hash, recall, precision, by_entity_type jsonb`).
- **Agency → Privacy** (contract, Owner-worker role only): `privacy.pseudonym_for(channel, address) -> Pseudonym|null` for incoming items and `privacy.address_for(pseudonym, channel) -> address|null` at send time. Agency never stores the map; Twin core only ever sees Pseudonyms.
- **Web → Privacy**: Owner sets Consent status and employer flags via `privacy.set_consent(pseudonym, status)` RPC; the web shows Pseudonyms only, with real names visible to the Owner through a dedicated Owner-only view.

## Change Vectors
- Better detector or new language → detector stack only; rerun produces new `privacy_version` on Records.
- A new consent level or legal rule (DPDP, v2 jurisdictions) → consent rules only; consumers still see the same events.
- Vault routing broadened (e.g. finances) → routing rules only.
