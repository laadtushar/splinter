# Supabase setup for one Owner (Twin v0)

These are the infrastructure steps for each Owner's project. Migrations cannot do them, and no test can check them (spec laadtushar/splinter#65, S0).

1. **Project.** Use the Free plan, in the region nearest the Owner, and the same region as that Owner's Cloud Run service. Use one project per Owner.
2. **Data API: expose no Twin schema.** Under Settings → API → Exposed schemas, `records`, `access` and `twin` must **not** be listed. Only the Twin core queries them, forwarding the caller's JWT, so every reply passes the claim and leak checks. If these schemas were exposed, a Grantee could read raw Records of their Facets directly from the browser.
3. **Extensions.** Enable `vector` (0.8 or later) and `pg_trgm` in the `extensions` schema, then run `supabase/migrations/` in order.
4. **Auth.** Use email OTP only, with custom SMTP (Resend). Set `app_metadata.owner_id`, and `app_metadata.grant_id` for a Grantee, with the service role, never from the client. `user_metadata` is editable by the user and is never read by a policy. Keep the project on **JWT signing keys** (asymmetric, the default for new projects): the Twin core checks each token against `<SUPABASE_URL>/auth/v1/.well-known/jwks.json` and its `iss`. A project still on the legacy JWT secret either migrates (Settings → JWT Keys) or passes that secret to the service as `SUPABASE_JWT_SECRET` until it does.
5. **Secrets.** Add `SUPABASE_DB_URL` and `DUMP_PASSPHRASE` as GitHub Actions secrets for the weekly dump (`docs/ops/db-restore.md`). The Free plan has no backups, so the dump is required.
6. **Terms.** Read the data processing terms before real Records are loaded.
