# Access

## Functional Responsibilities
- Owner defines Facets and Role templates (FR-6.1).
- Owner creates Grants: Grantee (by email invite), Facets (directly or from a Role template), expiry; one Grantee may hold several Grants, each its own conversation context (FR-6.2).
- Publish the database-level permission check that every Record read runs through (FR-6.3).
- Revoke a Grant: Grantee immediately loses retrieval and Transcript access; Owner keeps Transcripts (FR-6.4).
- v1: tables and RLS exist and are tested with a synthetic Grantee; the UI is Owner-only.

## Encapsulated Knowledge
- Grant lifecycle (invited, active, expired, revoked), Role template contents, how a JWT carries `grant_id`, expiry rules.

## Subdomain Classification
Core. The v2 product and the paper's leakage results.

## Integration Contracts
- **Access → Record store, Twin conversation (DB contract)**: SQL functions in schema `access`, all `security definer stable`:
  - `access.allowed_facets() returns uuid[]` — empty if the JWT's grant is missing, expired or revoked; all Owner Facets if the JWT is the Owner's.
  - `access.grant_active(grant_id uuid) returns bool`.
  Nothing outside `access` reads `access.*` tables. The Vault Facet does not exist as a Facet: the Vault is a separate schema, so no Grant can name it.
- **Web (UI) → Access**: TS server actions on Vercel over `access.grant`, `access.facet`, `access.role_template`, using the Owner's JWT.
- **Sign-in (Supabase Auth, folded in from the former Identity module)**: Access owns the custom access-token hook, which adds `grant_id` (the Grant selected at sign-in or by conversation) to the JWT.

## Change Vectors
- Time-of-day or per-topic limits on Grants → `allowed_facets()` body only.
- Org/team Grants in v2 → Access only.
- New Role templates → data, not code.
