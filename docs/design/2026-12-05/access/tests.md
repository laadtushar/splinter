# Access — Test Specification

> **Status (2027-01-02):** Real tests for this module: core/tests/test_rls.py, test_access_token_hook.py, test_grants_cli.py, test_friend_gate.py test_owner_grants.py (the Owner's Grant page: list, revoke, narrow), test_withdrawal_ends_access.py (a withdrawn Grantee's token, and a write that overlaps a withdrawal) and test_rating_stranger.py (a rating-only Grant reaches nothing but its own rating). Scenarios below that name Role templates, Grant expiry, `allowed_facets()` or Grant selection at sign-in describe features that are not built and are marked so. The text below is the 2026-12-05 design except where marked "Now:".

## Unit Tests

- **role_template_expands** *(not yet written: Role templates not built)*
  - Scenario: Grant created from 'office' template
  - Expected: Grant's Facets = template's Facets at creation
- **grant_lifecycle**
  - Scenario: invited→active→expired; active→revoked
  - Expected: Valid transitions only
  - Now: expiry does not exist; the transitions are invited→active→revoked (test_access_token_hook.py, test_grants_cli.py).

## Integration Contract Tests

- **allowed_facets_owner** (now `active_grant_facets` / `is_owner_of`, test_rls.py)
  - Scenario: Owner JWT
  - Expected: All Owner Facets
- **allowed_facets_grant** (now `active_grant_facets`, test_rls.py)
  - Scenario: Grantee JWT with active Grant
  - Expected: Exactly the Grant's Facets
- **allowed_facets_inactive** (now `active_grant_facets`, test_rls.py)
  - Scenario: Revoked or missing grant_id (no expiry exists)
  - Expected: null (no Facets)
- **token_hook_grant_id**
  - Scenario: Grantee signs in selecting Grant B
  - Expected: JWT grant_id=B; cannot be A even if Grantee holds A
  - Now: the hook resolves one Grant per email hash (unique (owner_id, grantee_email_hash)); there is no selection. Hook adds the claims of the Grantee's one Grant; a revoked Grant gets none (test_access_token_hook.py).

## Boundary Tests

- **separate_grants_isolated**
  - Scenario: Grantee holds office and friend Grants
  - Expected: Office conversation never retrieves friend Facet Records
- **no_vault_facet**
  - Scenario: Try to create a Facet or Grant naming the Vault
  - Expected: Impossible: Vault is not a Facet
- **access_tables_private**
  - Scenario: Select access.grant as any non-Owner role
  - Expected: Only own Grants (Grantee) or denied
- **revocation_immediate**
  - Scenario: Revoke while a conversation is open
  - Expected: Next request fails; Transcript unreadable to Grantee, readable to Owner

## Behavior Tests

- **owner_shares_office_role** *(not yet written: Role templates and expiry not built)*
  - Scenario: Owner grants a colleague the office template for 30 days
  - Expected: Colleague can talk to the Twin about work only; access ends on day 31
