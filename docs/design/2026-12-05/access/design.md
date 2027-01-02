# Access

> **Status (2027-01-02):** Built: `access.grant` (with `kind`: `grantee`, or `stranger`, a rating-only Grant with no Facet that `active_grant_facets()` answers with null, `20261221000100_rating_sessions.sql`), `access.consent_record`, `access.active_grant_facets()`, `access.jwt_owner_id()`, `jwt_grant_id()`, `is_owner_of()`, `access.withdraw_grant()`, the trigger `access.refuse_after_withdrawal()` on every table that can hold a Grantee's words or agreement (nothing is written for a withdrawn Grant, also by a request that was running: `20270102000100_nothing_after_withdrawal.sql`) and the sign-in hook `access.custom_access_token_hook` (supabase/migrations/20261219000200_access.sql and later), plus the Owner CLI `python -m splinter.twin.grants` (core/src/splinter/twin/grants.py), which creates Grants and, after a restore, gives a Grantee their sign-in back (`relink`), and the Owner's Grant page (web `/grants`, `POST /v1/grants/list|revoke|facets`, supabase/migrations/20261220000100_owner_grant_admin.sql), which lists, revokes and narrows them. Not built: Role templates, Grant expiry, a Facet table, creating a Grant from the web. The text below is the 2026-12-05 design except where marked "Now:".

## Functional Responsibilities
- Owner defines Facets and Role templates (FR-6.1). Now: Facets are text labels on Records (`facet_id`); there is no Facet table and Role templates are not built.
- Owner creates Grants: Grantee (by email invite), Facets (directly or from a Role template), expiry; one Grantee may hold several Grants, each its own conversation context (FR-6.2). Now: the Owner runs `python -m splinter.twin.grants create|list|revoke` on their own machine (creating needs the Pseudonym key and the Supabase service-role key, which the server never holds, so creation is never a web action; the web page lists, revokes and narrows, below) (Grantee email, Facets; default the Facet `general` alone; Records loaded under another Facet, such as work calls, reach a Grantee only when the Owner names it), which makes a confirmed Auth user without an invite email. Grants have no expiry (no expiry column, #39); the Owner revokes. The hook resolves one Grant per Grantee email hash.
- Publish the database-level permission check that every Record read runs through (FR-6.3).
- Revoke a Grant: Grantee immediately loses retrieval and Transcript access; Owner keeps Transcripts (FR-6.4). Now: revoking, from the CLI or the Grant page, sets `status = 'revoked'` and `revoked_at` and nothing else (no Transcript is erased: erasure is the Grantee's own withdrawal); the Grantee's next `/v1/ask` is 403 `grant_inactive`.
- Narrow a Grant (spec #65 §7: the Owner narrows a Grant from the queue). Now: the Grant page replaces a Grant's `facet_ids` through `access.owner_set_grant_facets` (the Owner's own JWT, `security invoker`): the new set must be non-empty, never name the Vault, and be among the Owner's non-Vault Facets or the Grant's own; the Owner may widen back; a revoked Grant is not changed; it takes effect on the Grantee's next query because `access.active_grant_facets()` reads the row each time.
- v1: tables and RLS exist and are tested with a synthetic Grantee; the UI is Owner-only. Now: `/grants` in web/ is Owner-only (a Grantee's session is told so and the API answers 403): it lists Grants (id, display name, status, dates, Facet ids; never an email hash or a Pseudonym), revokes one after a confirm step and saves a Grant's Facets. It has no export. Creating a Grant remains the CLI's.

## Encapsulated Knowledge
- Grant lifecycle (invited, active, expired, revoked), Role template contents, how a JWT carries `grant_id`, expiry rules. Now: lifecycle is invited → active (set by the sign-in hook) → revoked (`access.grant.status` check); there is no expiry and no Role template.

## Subdomain Classification
Core. The v2 product and the paper's leakage results.

## Integration Contracts
- **Access → Record store, Twin conversation (DB contract)**: SQL functions in schema `access`, all `security definer stable`:
  - `access.allowed_facets() returns uuid[]` — empty if the JWT's grant is missing, expired or revoked; all Owner Facets if the JWT is the Owner's.
  - `access.grant_active(grant_id uuid) returns bool`.
  Now: neither function exists. Built: `access.active_grant_facets() returns text[]` (Facet ids are text) — the Facets of the caller's active Grant, null otherwise; `access.jwt_owner_id()`, `access.jwt_grant_id()` and `access.is_owner_of(owner_id)`, all `security definer stable`. RLS policies call these directly (…0300_records.sql); Owner access is `access.is_owner_of(owner_id)`.
  Nothing outside `access` reads `access.*` tables. The Vault Facet does not exist as a Facet: the Vault is a separate schema, so no Grant can name it. Now: there is no `vault` schema; the Vault is not stored in the database at all (ADR 0002), so no Grant can name it, and the Facet label `vault` is excluded from default Facets.
- **Web (UI) → Access**: TS server actions on Vercel over `access.grant`, `access.facet`, `access.role_template`, using the Owner's JWT. Now: built as the Twin core's Owner-only `/v1/grants/*` routes with SQL functions that run as the Owner's JWT (`access.owner_grants`, `owner_facets`, `owner_revoke_grant`, `owner_set_grant_facets`) and the `/grants` page; creating a Grant stays in the Owner's CLI (no Facet table or Role templates).
- **Sign-in (Supabase Auth, folded in from the former Identity module)**: Access owns the custom access-token hook, which adds `grant_id` (the Grant selected at sign-in or by conversation) to the JWT. Now: `access.custom_access_token_hook` finds the Grant by email hash, activates an `invited` one and adds `owner_id` and `grant_id` in `app_metadata`; a revoked or missing Grant gets neither claim, and the Grantee selects nothing. Tokens live 600 s.

## Change Vectors
- Time-of-day or per-topic limits on Grants → `allowed_facets()` body only (now `active_grant_facets()`).
- Org/team Grants in v2 → Access only.
- New Role templates → data, not code (not built).
