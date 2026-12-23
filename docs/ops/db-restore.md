# Restoring the Twin database from a dump

Supabase Free keeps no backups, so the private data repository runs `scripts/db_dump.sh` every day (`deploy/README.md`, step 13). A dump is one `.tar.gz.gpg` file with two files inside, both read at the same moment:

- `db.dump`: the `records`, `access` and `twin` schemas (Grants, consent, Transcripts, ratings) in pg_dump format, without the Records' rows;
- `records.sql`: the rows of `records.record` and `records.unit` (pseudonymised Records), without their search vectors, which the embedding job computes again.

The Vault and the pseudonym key are never in Postgres, so they are not in a dump.

1. Download the `splinter-db-dump` artifact (last 30 days) from the private data repository and open it: `gpg --decrypt splinter-….tar.gz.gpg | tar -xz` (passphrase: your own copy of `DUMP_PASSPHRASE`; GitHub does not show a secret again).
2. Make a new Supabase project in the same region (or use a local Postgres 17 or newer with pgvector 0.8). The workflow dumps with pg_dump 17, and an older server rejects the settings a pg 17 dump writes (`SET transaction_timeout`). Enable the extensions only: `create extension vector with schema extensions; create extension pg_trgm with schema extensions;`. The dump creates the schemas, tables, policies and grants itself; Supabase supplies `auth` and the roles.
3. With pg_restore and psql 17 or newer: `pg_restore --no-owner --dbname "$NEW_DB_URL" --clean --if-exists db.dump`, then `psql "$NEW_DB_URL" -X -q -1 -v ON_ERROR_STOP=1 -f records.sql`.
4. Check the row counts of `records.record` against the dump date, then run the embedding job (`docs/runbooks/restore.md`, step 7).

`core/tests/test_db_dump.py` runs steps 1 to 4 on a throwaway cluster with synthetic data, using the client tools of that cluster's own major version.

The whole recovery (stopping writes, Auth users, withdrawals made since the dump, repointing the service) is in `docs/runbooks/restore.md`.
