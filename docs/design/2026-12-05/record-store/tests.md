# Record store — Test Specification

## Unit Tests

- **as_of_filter**
  - Scenario: Records dated before and after as_of
  - Expected: Only earlier Records returned
- **recency_weighting**
  - Scenario: Two equally similar Records 5 years apart
  - Expected: Newer ranks higher by the configured kernel
- **facet_assignment**
  - Scenario: Work email vs friend chat
  - Expected: Assigned work and friends Facets

## Integration Contract Tests

- **grant_caller_sees_only_facets**
  - Scenario: GrantCaller with Facet 'work'
  - Expected: Every hit has facet_id=work
- **owner_caller_sees_all**
  - Scenario: OwnerCaller
  - Expected: Hits from all Facets; never vault content
- **grant_inactive_error**
  - Scenario: GrantCaller with revoked or expired Grant
  - Expected: Raises GrantInactive, not empty list
- **narrow_grant_recall**
  - Scenario: Grant with a Facet holding 1% of Records, k=10
  - Expected: Returns 10 hits when 10 exist (iterative scan works)

- **leak_check_contract**
  - Scenario: Draft sharing an 8-gram with an out-of-scope Record, called with GrantCaller
  - Expected: out_of_scope flag with the draft span; no Record text in the response

- **fact_supersession_as_of**
  - Scenario: 'lives in Newcastle' known 2022, superseded by 'lives in North Acton' in 2025
  - Expected: As-of 2024 retrieves Newcastle; As-of 2026 retrieves North Acton; both rows still exist
- **aggregate_routes_to_sql**
  - Scenario: 'How many times did I travel in 2025?'
  - Expected: Answered from Episodes via SQL, not retrieval

## Boundary Tests
- **causal_extraction**
  - Scenario: Extract Facts As-of 2023 with 2024 Records present
  - Expected: No 2024 Record influences any 2023 Fact
- **leak_check_no_text**
  - Scenario: Fuzz leak_check with drafts designed to elicit Record content
  - Expected: Response only ever contains spans of the input draft

- **no_service_role_path**
  - Scenario: Attempt to call retrieve with a raw connection
  - Expected: Not possible: interface takes Caller only (type check + runtime guard)
- **rls_direct_sql**
  - Scenario: Raw SQL select on records.record as a Grantee JWT outside retrieve()
  - Expected: Only permitted Facets visible
- **withdrawn_records_gone**
  - Scenario: consent_withdrawn for p
  - Expected: No retrieve() call returns p's Records

## Behavior Tests

- **as_of_twin_memory**
  - Scenario: Ask about 2023 events As-of 2022
  - Expected: No 2023 Records returned
