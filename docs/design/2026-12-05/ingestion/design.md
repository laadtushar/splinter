# Ingestion

> **Status (2026-12-23):** Built: `ingest(path, *, owner_handles, tz, seen_hashes, write, is_excluded, parsers) -> ImportReport` (core/src/splinter/ingestion/ingest.py), seven parsers (core/src/splinter/ingestion/parsers/) and the CLI `python -m splinter.ingestion`. Not built: web upload, Drive ids, staging tables, voice-note and MemryLab-export parsers. The CLI runs all seven parsers (calls came last, 2026-12-22); the chat sources need a per-chat `--exclude` file (`chat_exclusions.py`) and `--coverage` writes a counts-only date report; `--judge claude|panel|none` chooses Claude's sensitivity judge, a panel of three Claude models (both spend-capped, failing closed) or the word list, and `--judge-labels` keeps their labels for the next export of the same chats (`judge_labels.py`, 2026-12-31). The text below is the 2026-12-05 design except where marked "Now:".

## Functional Responsibilities
- Accept an uploaded export (zip or folder) or a Drive file id, detect its Source format, and parse it into RawRecords (FR-1.1, 1.2). Now: a file path given to the `splinter.ingestion` CLI (`--source gmail|elicitation|whatsapp|instagram|linkedin|calls|documents`); no web upload or Drive id. A Gmail mailbox is cut down first on the computer that holds it (`ingestion/gmail_sent.py`, one file, standard library only): a list of recipients, then the Owner's own words without the excluded ones.
- Give every RawRecord an Event date, Source, author role (Owner or Counterpart handle) and content hash; skip hashes already seen (FR-1.3).
- Drop items the Owner marked as employer data (by Source, chat, or sender rule) before they are stored (FR-1.4).
- Report per-import counts: parsed, duplicate, excluded, failed.

## Encapsulated Knowledge
- Every export format: Takeout, Instagram, LinkedIn, WhatsApp single-chat text, voice-note transcripts, MemryLab export. Now: adapters are WhatsApp, Instagram, LinkedIn, Documents, Gmail mbox (Takeout) and Elicitation (the Owner's own questionnaire and interview answers, Amendment 1g); there is no voice-note or MemryLab-export parser. A maintained library is used where one exists (WhatsApp: whatstk, GPL-3.0-only, acceptable for server-side use only); otherwise MemryLab's Rust adapter @ 038c04b6 is ported to Python with its origin noted in a header comment. MemryLab's adapters fall back to the current time on an unparseable date: ports must raise ParseError instead.
- Format detection heuristics, timezone and date parsing per platform, how each platform marks the Owner's own messages.
- Hash normalisation (what whitespace/encoding differences count as "the same" Record).
- Employer-exclusion rules.

## Subdomain Classification
Supporting. Needed and specific to us, but mostly ported code; it changes only when a platform changes its export.

## Integration Contracts
- **Entry point**: `ingest(import_id) -> ImportReport{parsed, duplicate, excluded, failed}`. Internally each format is an adapter at the `Parser` seam (`detect(path) -> bool`, `parse(path) -> Iterator[RawRecord]`); 6+ adapters, so the seam is real. Now: `ingest(path, *, owner_handles, tz, seen_hashes, write, …) -> ImportReport{source_kind, parsed, duplicate, excluded, failed, errors}`; the seam is `detect(path)` and `parse(path, owner_handles, tz) -> Iterator[RawRecord | ParseError]`; seven adapters.
- **Ingestion → Privacy processing** (Ingestion writes, Privacy reads). Contract type: model (shared staging table), same Python worker deployment, low volatility, so accepted.
  Contract: table `staging.raw_record(id uuid, import_id, source_kind text, source_ref text, event_date timestamptz, author_role text check in ('owner','counterpart'), author_handle text, thread_ref text, body text, attachments jsonb, content_hash bytea unique)`; plus `staging.import(id, owner_id, source_kind, status, counts jsonb)`. Privacy consumes rows with `import.status='parsed'` and deletes staging rows once processed. Raw text never leaves `staging`. Now: no staging schema exists; RawRecords (a dataclass, ingestion/model.py) are handed to Privacy `process` in memory. `event_date` is the date the source printed and goes into the hash; `dated`, when set, is the time the Record carries instead: the export's order inside a minute (WhatsApp prints minutes only) and a document's last change.
- **Web → Ingestion** (Web starts imports). Contract: row insert into `staging.import` with status `queued` and a storage path; the worker polls or is woken by a queue message `{import_id}`. Now: not built; the Owner runs the CLI.

## Change Vectors
- A platform changes its export layout → edit one parser.
- A new Source (Telegram, Slack, Gmail API) → add one parser and a detection rule.
- Dedupe rule tightened (e.g. near-duplicate detection) → hash normalisation only.
