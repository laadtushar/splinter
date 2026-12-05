# Voice — Test Specification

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
- **real_data_to_adaption_blocked**
  - Scenario: Attempt to upload a non-synthetic dataset to Adaption
  - Expected: Refused by the uploader (ADR 0003)

## Behavior Tests

- **hinglish_retention**
  - Scenario: 200 Owner-style prompts
  - Expected: Code-mixing index within agreed band of the Owner's own
