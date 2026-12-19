# Restoring the Twin database from a weekly dump

Supabase Free keeps no backups, so `.github/workflows/db-dump.yml` runs `scripts/db_dump.sh` every Sunday. The dump holds the `records`, `access` and `twin` schemas only (pseudonymised Records, Grants, Transcripts); the Vault and the pseudonym key are never in Postgres.

1. Download the `splinter-db-dump` artifact (last 30 days) and decrypt it: `gpg --output x.dump --decrypt splinter-….dump.gpg` (passphrase: the `DUMP_PASSPHRASE` secret).
2. Make a new Supabase project in the same region (or use a local Postgres 16+ with pgvector 0.8). Enable the extensions only: `create extension vector with schema extensions; create extension pg_trgm with schema extensions;`. The dump creates the schemas, tables, policies and grants itself; Supabase supplies `auth` and the roles.
3. `pg_restore --no-owner --dbname "$NEW_DB_URL" --clean --if-exists x.dump`
4. Check row counts of `records.record` against the dump date, then run the embedding job if the dump predates a model swap.

`core/tests/test_db_dump.py` runs steps 2 to 3 on a throwaway cluster with synthetic data.
