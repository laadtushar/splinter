# Privacy processing — Test Specification

> **Status (2026-12-20):** Real tests: core/tests/test_privacy.py and test_names.py (pseudonym stability, consent drops and flags, Vault routing, `process` report, name detection). Scenarios built on `process(import_id)`, `set_consent`, events, resolvers, `privacy.identity_map`, `eval.result` and `privacy_version` describe unbuilt mechanisms and are marked. The text below is the 2026-12-05 design except where marked "Now:".

## Unit Tests

- **pseudonym_stable**
  - Scenario: Same Counterpart named 'Rahul', 'rahul_k', '+91…' across Sources
  - Expected: One Pseudonym for all three
- **hinglish_name_detected**
  - Scenario: 'kal Priya bol rahi thi ki…'
  - Expected: Priya replaced with a Pseudonym
- **consent_none_drops_words**
  - Scenario: Counterpart with consent none
  - Expected: No Record contains their words; relationship_fact rows exist
- **consent_context_only_flags**
  - Scenario: Counterpart with context-only
  - Expected: Their Records written with quotable=false, trainable=false
- **third_party_health_removed**
  - Scenario: Counterpart says 'I was diagnosed with…'
  - Expected: Span removed; no Record or fact keeps it
- **owner_secret_to_vault**
  - Scenario: Owner's own health message
  - Expected: Written to vault, not to records

## Integration Contract Tests

- **process_report**
  - Scenario: process(records, …) on synthetic fixture (design text: process(import_id))
  - Expected: PrivacyReport counts match fixture ground truth
- **record_in_shape**
  - Scenario: Every write_records call
  - Expected: RecordIn validates; author is 'owner' or a Pseudonym, never a raw handle
- **consent_withdrawn_event** *(not yet written: events and `set_consent` not built)*
  - Scenario: set_consent(p, 'none') after 'full'
  - Expected: One consent_withdrawn event; Record store rows for p gone within the same transaction
- **resolver_roles** *(not yet written: resolvers not built)*
  - Scenario: pseudonym_for/address_for called as Grantee or Twin-core role
  - Expected: Permission denied; succeeds only as Owner-worker

## Boundary Tests

- **no_raw_name_in_records**
  - Scenario: Scan all Records after processing the synthetic corpus (seeded with 500 known names)
  - Expected: Zero known names present
- **redaction_recall_reported** (recall is scored by `splinter.privacy.evaluate`; no `eval.result` table)
  - Scenario: Hand-labelled 300-message sample
  - Expected: Recall per entity type written to eval.result; run fails if recall < agreed threshold
- **identity_map_unreadable** *(not yet written: no stored identity map; Pseudonyms derive from the Owner's key)*
  - Scenario: Select on privacy.identity_map as any role but Privacy
  - Expected: Denied
- **counsellor_client_details**
  - Scenario: Counterpart tagged counsellor describing a client
  - Expected: Client details removed

## Behavior Tests

- **friend_withdraws** *(not yet written: Voice staleness not built; Grantee withdrawal is `access.withdraw_grant()`)*
  - Scenario: A friend withdraws consent
  - Expected: Twin can no longer retrieve their Records; Voice models trained with them are stale
- **rerun_new_detector** *(not yet written: no `privacy_version`)*
  - Scenario: Detector upgraded and rerun
  - Expected: Records carry new privacy_version; no duplicates
