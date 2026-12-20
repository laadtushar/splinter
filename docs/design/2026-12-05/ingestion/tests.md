# Ingestion — Test Specification

> **Status (2026-12-20):** Real tests: core/tests/test_ingestion_whatsapp.py, test_ingestion_instagram.py, test_ingestion_linkedin.py, test_ingestion_documents.py, test_ingestion_gmail.py and test_ingestion_elicitation.py. Scenarios that name `staging.raw_record` or `import.status` describe the design; there is no staging table or import status. The text below is the 2026-12-05 design except where marked "Now:".

## Unit Tests

- **detect_whatsapp_single_chat**
  - Scenario: A WhatsApp .txt export in dd/mm/yy and mm/dd/yy locales
  - Expected: Detected as WhatsApp; dates parsed per locale
- **event_date_not_export_date**
  - Scenario: Instagram message with timestamp 2021-03-01 in an export made 2026-11
  - Expected: event_date = 2021-03-01 in UTC
- **owner_author_marked**
  - Scenario: Each Source's own-message marker (Takeout 'from', Instagram sender_name)
  - Expected: author_role='owner' only for the Owner's items
- **hash_normalisation**
  - Scenario: Same message with CRLF vs LF and trailing spaces
  - Expected: Identical content_hash

## Integration Contract Tests

- **raw_record_schema**
  - Scenario: ingest() on each fixture export
  - Expected: Every staging.raw_record row has non-null event_date, source_kind, author_role, content_hash
  - Now: every RawRecord handed to `write` has them; there is no staging row.
- **import_report_counts**
  - Scenario: Fixture with 10 items, 2 duplicates, 1 employer-flagged
  - Expected: ImportReport{parsed:7, duplicate:2, excluded:1, failed:0}; import.status='parsed'
  - Now: the report holds parsed/duplicate/excluded/failed; no import status.

## Boundary Tests

- **reimport_is_noop**
  - Scenario: ingest() the same export twice
  - Expected: Second run writes zero rows
- **unknown_format_rejected**
  - Scenario: A random zip
  - Expected: import.status='failed' with reason 'unknown format'; no rows
  - Now: `ingest()` raises `UnknownFormat`; no records written.
- **employer_data_never_stored**
  - Scenario: Chat flagged as employer data
  - Expected: No staging row contains its text at any point
  - Now: the excluded chat's text is never passed to `write`.
- **malformed_line_isolated**
  - Scenario: One corrupt line in a WhatsApp export
  - Expected: That line counted as failed; the rest parsed

## Behavior Tests

- **owner_imports_takeout**
  - Scenario: Owner uploads a Takeout zip from the web
  - Expected: Import moves queued→parsed and Privacy picks it up
  - Now: not built (no web upload or import queue); the Owner runs the CLI.
- **memrylab_parity**
  - Scenario: Each parser ported from MemryLab @038c04b6 on MemryLab's own fixtures
  - Expected: Same item count and dates as MemryLab
