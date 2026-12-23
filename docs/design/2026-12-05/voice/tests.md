# Voice — Test Specification

> **Status (2026-12-23):** Real tests for the offline parts: core/tests/test_voice_export.py, test_voice_export_db.py, test_voice_overlap.py, test_voice_train.py, test_voice_generate.py, test_voice_audit.py. No Voice server or registry exists, so the scenarios that name them have no test. The only Voice experiment is docs/experiments/EXP-001-hinglish-register-retention.md. The scenarios below are the 2026-12-05 design.

## Unit Tests

- **training_set_owner_only_loss**
  - Scenario: Exported JSONL
  - Expected: Loss mask covers Owner turns only; entities masked
- **manifest_lists_pseudonyms**
  - Scenario: Training export
  - Expected: Manifest lists every Pseudonym appearing in context

## Integration Contract Tests

- **openai_compatible**
  - Scenario: Chat completion with voice model id
  - Expected: Valid OpenAI-shaped response
- **adapter_changes_output**
  - Scenario: Same prompt with and without adapter, vs HF PEFT reference
  - Expected: Outputs differ and match the PEFT reference within tolerance; release blocked otherwise
- **stale_on_withdrawal**
  - Scenario: consent_withdrawn for a Pseudonym in a manifest
  - Expected: Model status=stale; serving falls back to previous ready model without that Pseudonym or base

## Boundary Tests

- **non_trainable_excluded**
  - Scenario: Records with trainable=false
  - Expected: Absent from training set
- **adaption_upload_minimised**
  - Scenario: Build an Adaption upload from processed Records
  - Expected: Only Owner-authored, pseudonymised, trainable Records; no Vault text, no Counterpart words, no Pseudonym key or map

## Behavior Tests

- **hinglish_retention**
  - Scenario: 200 Owner-style prompts
  - Expected: Code-mixing index within agreed band of the Owner's own
