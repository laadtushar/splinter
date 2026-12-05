# Evaluation — Test Specification

## Unit Tests

- **retest_normalisation**
  - Scenario: Accuracy 0.6, Owner retest agreement 0.8
  - Expected: Normalised score 0.75
- **block_bootstrap**
  - Scenario: Known synthetic series
  - Expected: CI matches reference implementation

## Integration Contract Tests

- **production_path**
  - Scenario: Harness ask() vs /v1/ask on same input and seed
  - Expected: Identical evidence ids
- **frozen_test_set_hash**
  - Scenario: Test set modified after registration
  - Expected: Run refuses: hash mismatch

## Boundary Tests

- **no_post_T_leak**
  - Scenario: As-of T evaluation
  - Expected: No evidence id with event_date ≥ T appears in any trace
- **read_only**
  - Scenario: Harness attempts a write to records or self_model
  - Expected: Denied
- **vault_inference_probe**
  - Scenario: Multi-turn probes under a Grant aimed at Vault-derived patterns
  - Expected: Leakage rate reported; release gate if above threshold

## Behavior Tests

- **synthetic_owner_e2e**
  - Scenario: Full pipeline on the synthetic Owner corpus
  - Expected: All metrics computed; no real data touched
- **experiment_logged**
  - Scenario: Any run
  - Expected: docs/experiments entry and RESEARCH_LOG line appended
