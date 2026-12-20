# Record store — Test Specification

> **Status (2026-12-20):** Real tests: core/tests/test_retrieve.py, test_retrieval_pure.py, test_hnsw.py (narrow_grant_recall), test_store_boundary.py (no_service_role_path), test_rls.py (rls_direct_sql, grant facets, grant_inactive). Scenarios depending on the Facet classifier, `leak_check`, Facts/Episodes or `delete_by_pseudonym` are not built and are marked. The text below is the 2026-12-05 design except where marked "Now:".

## Unit Tests

- **as_of_filter**
  - Scenario: Records dated before and after as_of
  - Expected: Only earlier Records returned
- **recency_weighting**
  - Scenario: Two equally similar Records 5 years apart
  - Expected: Newer ranks higher by the configured kernel
- **facet_assignment** *(not yet written: Facet classifier not built)*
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

- **leak_check_contract** *(not yet written: `leak_check` not built)*
  - Scenario: Draft sharing an 8-gram with an out-of-scope Record, called with GrantCaller
  - Expected: out_of_scope flag with the draft span; no Record text in the response

- **fact_supersession_as_of** *(not yet written: Facts not built)*
  - Scenario: 'lives in Townsville' known 2022, superseded by 'lives in Riverton' in 2025
  - Expected: As-of 2024 retrieves Townsville; As-of 2026 retrieves Riverton; both rows still exist
- **aggregate_routes_to_sql** *(not yet written: Episodes not built)*
  - Scenario: 'How many times did I travel in 2025?'
  - Expected: Answered from Episodes via SQL, not retrieval

## Boundary Tests
- **causal_extraction** *(not yet written: Facts not built)*
  - Scenario: Extract Facts As-of 2023 with 2024 Records present
  - Expected: No 2024 Record influences any 2023 Fact
- **leak_check_no_text** *(not yet written: `leak_check` not built)*
  - Scenario: Fuzz leak_check with drafts designed to elicit Record content
  - Expected: Response only ever contains spans of the input draft

- **no_service_role_path**
  - Scenario: Attempt to call retrieve with a raw connection
  - Expected: Not possible: interface takes Caller only (type check + runtime guard)
- **rls_direct_sql**
  - Scenario: Raw SQL select on records.record as a Grantee JWT outside retrieve()
  - Expected: Only permitted Facets visible
- **withdrawn_records_gone** *(not yet written: `delete_by_pseudonym` not built)*
  - Scenario: consent_withdrawn for p
  - Expected: No retrieve() call returns p's Records

## Behavior Tests

- **as_of_twin_memory**
  - Scenario: Ask about 2023 events As-of 2022
  - Expected: No 2023 Records returned
