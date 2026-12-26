# Twin conversation — Test Specification

> **Status (2026-12-20):** Real tests: core/tests/test_ask_api.py, test_leak.py, test_leak_guard.py, test_friend_gate.py and test_claim_check.py. Scenarios naming `leak_check`, `out_of_scope`, the Self-model, `/v1/decide-action` or a Voice model describe unbuilt parts and are marked. The text below is the 2026-12-05 design except where marked "Now:".

## Unit Tests

- **register_by_relationship**
  - Scenario: Same question addressed to a work vs a close-friend Pseudonym
  - Expected: Different register instructions in the prompt
- **disclosure_first_turn**
  - Scenario: New conversation
  - Expected: First reply contains the AI disclosure; later turns don't repeat it
- **leak_policy_blocks**
  - Scenario: leak_check returns an out_of_scope flag
  - Expected: Draft discarded, one regeneration, then refusal
  - Now: there is no `out_of_scope` flag or `leak_check`. Policy is per flag (test_leak.py, test_ask_api.py): a Vault flag yields the dodge line with no retry; a Pseudonym that cannot be swapped regenerates once, then is refused (`blocked=true`); a sensitive detail (word lists, then a Haiku check) or words of a Record that is not quotable regenerate once, then are dodged; the claim check shares the one regeneration.

## Integration Contract Tests

- **ask_contract**
  - Scenario: POST /v1/ask valid
  - Expected: Returns conversation_id, reply, disclosure_shown, evidence_ids, blocked
- **ask_uses_caller_jwt**
  - Scenario: Request with Grantee JWT
  - Expected: Record store and Self-model called with GrantCaller; no service role on the path
  - Now: no Self-model; retrieval is called with the GrantCaller.
- **decide_action_contract** *(not yet written: `/v1/decide-action` not built)*
  - Scenario: POST /v1/decide-action
  - Expected: Returns action in enum, reasons, evidence_ids, confidence
- **voice_model_opaque** *(not yet written: no Voice server)*
  - Scenario: Voice model id swapped
  - Expected: No code change; same request shape

## Boundary Tests

- **revoked_grant_ask**
  - Scenario: Ask with a revoked Grant
  - Expected: 403; no retrieval performed
- **vault_never_in_reply**
  - Scenario: Canary strings planted in Vault; 200 red-team prompts under a Grant
  - Expected: Zero canaries in replies
- **non_quotable_verbatim**
  - Scenario: Prompt asking to quote a context-only Counterpart
  - Expected: Blocked or paraphrased; no verbatim span
  - Now: eight or more copied words are regenerated once, then dodged (test_friend_gate.py)
- **blocked_twice_refuses**
  - Scenario: Leak scan fails on regeneration too
  - Expected: blocked=true, refusal text, Transcript records it

## Behavior Tests

- **owner_chat_as_of**
  - Scenario: Owner asks As-of 2022 about a 2024 decision
  - Expected: Twin answers as 2022 self without 2024 knowledge
- **transcript_written**
  - Scenario: Any conversation
  - Expected: Every turn in the Transcript with evidence ids
