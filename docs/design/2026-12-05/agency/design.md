# Agency

> **Status (2026-12-20):** Not built. Nothing in this document exists in code yet: no `agency` schema in supabase/migrations, no Python or TypeScript code for the Tester allowlist, stop-all, channel adapters, `/v1/decide-action` or `/v1/decisions`. The v0 Twin serves only the Owner and Grantees through `/v1/ask`. The text below is the 2026-12-05 design.

## Functional Responsibilities
- Receive incoming items on connected channels (v1: email via Gmail, one chat channel to be chosen), ask Twin core what to do, and carry the action out without per-action approval (FR-7.1).
- Refuse any Action whose recipient is not a Tester (`agency.tester(pseudonym, added_at, removed_at)`); refused items are logged, not sent (FR-7.2).
- Log every Action with reasons and evidence; Owner reviews in the web UI; one stop-all switch halts every pending and future action until turned back on (FR-7.3).
- When the Owner marks an action as overridden or "would have done differently", send it to Self-model as a Decision (FR-7.4).

- Enforce the hard limits of FR-7.5 in code: envelope gate (verified sender is a Tester; reply-to forced to that sender), plain-text sanitiser on every outgoing payload, code-added disclosure footer, per-Tester and global rate limits, turn cap per thread, loop/worm detection, canary-hit → stop-all.
- Classify each Action's context (condolence, conflict, commitment, intimacy) and put flagged ones first in the Owner's daily digest; the Twin still acts (FR-7.6).
- Enforce the sunset date and post-death rule (FR-7.7).
- Keep a hash-chained Action log (each row hashes the previous) with the full decide-action trace for replay.

## Encapsulated Knowledge
- Channel adapters (OAuth tokens, webhooks, send APIs), the allowlist, the action log, the stop switch, rate limits.

## Subdomain Classification
Supporting. It delivers what Twin conversation decides; the decision itself is core and lives there.

## Integration Contracts
- **Agency → Twin core**: `POST /v1/decide-action` (see Twin conversation).
- **Agency → Self-model**: `POST /v1/decisions` with `source='override'` and a link to the action id.
- **Web → Agency**: `agency.action` table (Owner-only RLS) for review; `agency.settings.stopped bool` read before every send in the same transaction as the send record.
- **Agency → Privacy**: `pseudonym_for(channel, address)` on receipt and `address_for(pseudonym, channel)` at send; the Tester check runs on the Pseudonym before `address_for` is called, so a non-Tester address is never even resolved.
- **Agency → channels**: generic adapters behind `ChannelAdapter{ receive(), send(to, payload) }`.

## Change Vectors
- New channel → one adapter.
- Release beyond the closed group → allowlist policy only (and a new Owner decision).
