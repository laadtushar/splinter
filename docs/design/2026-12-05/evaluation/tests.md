# Evaluation — Test Specification

> **Status (2026-12-21):** Real tests: core/tests/test_replay.py, test_replay_db.py, test_memory_qa_replay.py, test_evaluation_index.py, test_h2a_*.py, test_s9_grader.py, test_arm_a0.py to test_arm_a3_sheets.py, test_opinions.py, test_elicitation_arms*.py, test_decision_*.py, test_eval_decisions.py, test_probes.py, test_rating_*.py, test_freeze_rehearsal.py. Scenarios that name `self_model` or a write-denied harness describe the design, not the code. The text below is the 2026-12-05 design except where marked "Now:".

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
  - Now: replay calls `AskService.ask(..., replay=True)` with an Owner caller (eval/replay.py).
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
  - Now: `self_model` does not exist. Replay writes only `twin_turn` rows marked `replay`; the evaluation index refuses a Grantee caller (test_evaluation_index.py).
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
