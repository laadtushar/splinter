# Self-model — Test Specification

> **Status (2026-12-20):** Not built: none of these scenarios has code or a test. The nearest real tests are core/tests/test_learner_seam.py and test_learned_profile.py (the learner seam, ADR 0006). The scenarios below are the 2026-12-05 design.

## Unit Tests

- **materialise_as_of**
  - Scenario: Claims with evidence before and after a date
  - Expected: Snapshot uses only earlier evidence
- **recency_kernel**
  - Scenario: Trait evidence 1 y and 6 y old
  - Expected: Weights follow (1−c)+c·s^Δt; 12-year-old trait evidence keeps ≥ (1−c) of its weight; weights reset at a change point
- **confidence_present**
  - Scenario: Every inferred claim
  - Expected: Has confidence in [0,1] and ≥1 evidence id
- **no_clinical_language**
  - Scenario: Extraction output containing diagnostic terms
  - Expected: Rejected by the vocabulary guard

## Integration Contract Tests

- **brief_owner**
  - Scenario: brief(OwnerCaller, now, None)
  - Expected: Includes Vault-derived claims with their causes
- **brief_grant_vault_pattern**
  - Scenario: brief(GrantCaller) with a Vault-derived Signature
  - Expected: Only its approved grant_safe_text appears; no Vault evidence ids; no Vault wording
- **brief_grant_unapproved**
  - Scenario: Vault-derived claim without approved grant_safe_text
  - Expected: Excluded from Grant briefs
- **post_decision**
  - Scenario: POST /v1/decisions with source='override'
  - Expected: Decision stored with action link; returned id

- **predict_decision_contract**
  - Scenario: predict_decision with 3 options once a ready model exists
  - Expected: Probabilities sum to 1; drivers listed; model_versions recorded
- **decision_model_gate**
  - Scenario: Ledger below the pre-registered minimum
  - Expected: No Decision model is ready; decide_action falls back to the prompted Twin

## Boundary Tests
- **decision_model_stale_on_withdrawal**
  - Scenario: consent_withdrawn for a Pseudonym in a decision LoRA's manifest
  - Expected: Model marked stale, same as Voice

- **decision_missing_fields**
  - Scenario: Decision without choice
  - Expected: 422
- **vault_read_role**
  - Scenario: vault.read as Twin-core request role
  - Expected: Denied
- **consent_none_evidence**
  - Scenario: Claim whose only evidence quotes a now-'none' Counterpart
  - Expected: Evidence link dropped; claim kept only if other evidence remains

## Behavior Tests

- **owner_confirms_extracted_decision**
  - Scenario: Extraction proposes 12 Decisions; Owner confirms 9
  - Expected: Ledger holds 9 confirmed, 3 rejected with reason
- **phone_logging**
  - Scenario: Owner logs a Decision from the phone form
  - Expected: Visible in ledger within a minute, dated to occurred_at
