# Access — Test Specification

## Unit Tests

- **role_template_expands**
  - Scenario: Grant created from 'office' template
  - Expected: Grant's Facets = template's Facets at creation
- **grant_lifecycle**
  - Scenario: invited→active→expired; active→revoked
  - Expected: Valid transitions only

## Integration Contract Tests

- **allowed_facets_owner**
  - Scenario: Owner JWT
  - Expected: All Owner Facets
- **allowed_facets_grant**
  - Scenario: Grantee JWT with active Grant
  - Expected: Exactly the Grant's Facets
- **allowed_facets_inactive**
  - Scenario: Expired, revoked, or missing grant_id
  - Expected: Empty array
- **token_hook_grant_id**
  - Scenario: Grantee signs in selecting Grant B
  - Expected: JWT grant_id=B; cannot be A even if Grantee holds A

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

- **owner_shares_office_role**
  - Scenario: Owner grants a colleague the office template for 30 days
  - Expected: Colleague can talk to the Twin about work only; access ends on day 31
