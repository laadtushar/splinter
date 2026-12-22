# Restore runbook

Follow this when the Twin's database is lost, corrupted or must be rebuilt (a deleted project, a bad migration, a breach clean-up). It builds a new database from the weekly dump and points the service at it. Each step ends with a "done when". The dump mechanics are in `docs/ops/db-restore.md`; this runbook is the whole recovery around it.

Expect data loss up to one week: the dump is weekly (`.github/workflows/db-dump.yml`, Sundays). Anything written after the dump (Transcripts, Grants, consent records, withdrawals) is gone unless you have a private log. Say so to affected Grantees (see `breach.md`, step 6, if personal data was exposed).

## 0. What is and is not in a dump

| In the dump | Not in the dump: redo it |
|---|---|
| schemas `records`, `access`, `twin`: Records, embeddings, Grants, consent records, tombstones, Transcripts, feedback, budget alerts | Supabase Auth users and the Auth settings (hook registration, sign-in rate limits, redirect URLs, email template) |
| | the database setting `hnsw.iterative_scan` and the `twin_core` role password |
| | the Vault and the pseudonym key (they live in the private data repo, never in Postgres) |
| | Cloud Run secrets and Vercel variables |

## 1. Stop writes

1. Pause the service by removing public access: `gcloud run services remove-iam-policy-binding <SERVICE_NAME> --region <REGION> --member=allUsers --role=roles/run.invoker`. Done when `curl -s -o /dev/null -w "%{http_code}" $API/healthz` prints `403`.
2. Write the time down (UTC). Done when it is in the private note.

## 2. Get the latest dump

```
gh api repos/<REPO>/actions/artifacts --jq '.artifacts[] | select(.name=="splinter-db-dump" and (.expired|not)) | [.id, .created_at] | @tsv' | head -3
gh run download <RUN_ID> -R <REPO> -n splinter-db-dump -D restore-work   # or download the artifact zip from the Actions page
gpg --output restore-work/x.dump --decrypt restore-work/splinter-*.dump.gpg    # passphrase: the DUMP_PASSPHRASE secret
```

Done when `pg_restore --list restore-work/x.dump | grep -c "TABLE DATA"` prints a number above 0 and the dump's date (in the file name) is the newest you expected. Write the date in the private note: that is your data-loss window.

## 3. Make the new database

Follow `deploy/README.md` steps 2 to 4 (new Supabase project in the same region; create the `twin_core` role), but skip the migration loop of step 3. That loop is what normally enables the two extensions, so enable them yourself: `psql "$DIRECT_DB_URL" -c "create extension if not exists vector with schema extensions" -c "create extension if not exists pg_trgm with schema extensions"`. If you restore into the **same** project because the data is damaged but the project is fine, drop the three schemas first: `psql "$DIRECT_DB_URL" -c "drop schema records, access, twin cascade"`. Done when `psql "$NEW_DB_URL" -At -c "select extname from pg_extension where extname in ('vector','pg_trgm') order by 1"` prints both.

Do **not** run the migration loop of step 3 in `deploy/README.md` now: the dump creates the schemas, tables, policies and grants itself. You run only the migrations newer than the dump (step 5).

## 4. Restore

Use pg_restore 17 or newer (`pg_restore --version`). An older client or server rejects the settings a version 17 dump writes.

```
pg_restore --no-owner --dbname "$NEW_DB_URL" --clean --if-exists restore-work/x.dump
```

Done when it exits 0 (a few "does not exist, skipping" notices from `--if-exists` are normal) and these queries return the dump-era counts you expect: `select count(*) from records.record;`, `select count(*) from access.grant;`, `select count(*) from twin.twin_turn;`.

## 5. Apply migrations newer than the dump

The dump holds the schema as of its date. List what the repo has beyond it: `ls supabase/migrations`, compare with the date of the dump, and apply each later file in order with `psql "$DIRECT_DB_URL" -v ON_ERROR_STOP=1 -f supabase/migrations/<file>`. Done when `psql "$NEW_DB_URL" -At -c "select count(*) from pg_tables where schemaname in ('records','access','twin') and not rowsecurity"` prints `0` and the row counts from step 4 are unchanged.

## 6. Re-do what the dump does not hold

1. **The database setting.** `psql "$DIRECT_DB_URL" -c "alter database postgres set hnsw.iterative_scan = 'relaxed_order'"`. Done when a new session's `show hnsw.iterative_scan` prints `relaxed_order`.
2. **The `twin_core` role password** (deploy step 4) and the new `DATABASE_URL` secret. Done when `psql "<twin_core url>" -At -c "select 1"` prints `1`.
3. **Auth settings and hook** (`docs/ops/supabase-setup.md`, the steps for the access-token hook, sign-in rate limits, redirect URLs and the email template; `deploy/README.md` step 6). Done when the Auth page shows the hook registered to `access.custom_access_token_hook` and the settings match the setup doc.
4. **Auth users for the existing Grants.** Auth users are not in the dump (the Grant holds only a hash of the email, so you cannot rebuild them from the database). Ask each active Grantee for the address they use, or take it from your private invitation notes, and recreate it with the Auth admin API, linking it to the Grant through `app_metadata`:

   ```
   curl -s -X POST "$SUPABASE_URL/auth/v1/admin/users" \
     -H "apikey: $SERVICE_ROLE_KEY" -H "Authorization: Bearer $SERVICE_ROLE_KEY" -H "Content-Type: application/json" \
     -d '{"email":"<EMAIL>","email_confirm":true,"app_metadata":{"grantee_of":"<OWNER_ID>"}}'
   ```

   The Grant is matched to the Auth user by a hash of the email (the access-token hook looks up `grantee_email_hash`), so nothing else needs linking: on the Grantee's next sign-in the token carries their `grant_id`. Done when each active Grantee can sign in and chat. There is no command for this yet (open item below).
5. **Withdrawals made since the dump.** From your private withdrawal log, run `withdrawal.md` step 2 for each Grant withdrawn after the dump date. Done when each prints `turns_still_holding_text = 0`. This step is not optional: a restore otherwise brings back text someone had erased.
6. **Revocations made since the dump.** Re-run `SPLINTER_OWNER_ID=<OWNER_ID> SPLINTER_ADMIN_DATABASE_URL="$DIRECT_DB_URL" python -m splinter.twin.grants revoke --grant-id <GRANT_ID>` for each. Done when `select id, status from access.grant` matches your log.

## 7. Embeddings

Check the stored vectors match the model in the Owner's config: `psql "$DIRECT_DB_URL" -At -c "select count(*) filter (where embedding is null), count(*) from records.unit"`.

- **No test set is frozen yet.** If the dump predates a model swap, or the first number is not 0, run `deploy/README.md` step 12's embedding command. Done when the first number is 0.
- **A test set is frozen.** The held-out units have no vector on purpose, so the first number is above 0. Never fill them. Run the job with the frozen manifest: `DATABASE_URL="$DIRECT_DB_URL" python -m splinter.store.embedding --owner-id <OWNER_ID> --frozen <frozen.json> --expect-sha256 <SHA>` (add `--swap` if it prints `staged` above 0). Done when it prints `"embedded": 0` and `"staged": 0` on a second run, and the first number equals its `blocked`.

## 8. Point everything at the new database

1. Update the Cloud Run secrets `DATABASE_URL` and the service's `SUPABASE_URL` if the project changed, then `gcloud run services update <SERVICE_NAME> --region <REGION> --update-env-vars SUPABASE_URL=<NEW_URL>` or redeploy with `scripts/deploy_owner.sh`. Done when `curl -s $API/healthz` prints `{"status":"ok"}` on the new revision.
2. Update the Vercel variables `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` and redeploy the web app. Done when the sign-in page loads from the new project.
3. Update the GitHub secret `SUPABASE_DB_URL` so the weekly dump reads the new database (and `DUMP_PASSPHRASE` if you rotated it). Done when a manual run of the `db-dump` workflow succeeds.
4. Re-allow traffic: `gcloud run services add-iam-policy-binding <SERVICE_NAME> --region <REGION> --member=allUsers --role=roles/run.invoker`. Done when `curl -s -o /dev/null -w "%{http_code}" -X POST $API/v1/ask -H "Content-Type: application/json" -d '{}'` prints `401` (the service answers, and refuses an unsigned request).

## 9. Check it works as a user

1. Sign in as the Owner on the web app and send one chat message. Done when the reply arrives and a new `twin.twin_turn` row exists.
2. Sign in as one Grantee (or use a test Grant) and send one message. Done when it answers, or shows the notice if they have not agreed to the current version.
3. `psql "$NEW_DB_URL" -At -c "select tablename from pg_tables where schemaname in ('records','access','twin') and not rowsecurity"` prints nothing. Done when it does.

## 10. Record it

Add an entry to `docs/incidents.md` (date, what failed, the data-loss window in days, what was redone; categories and counts, no names). Done when `python3 scripts/leak_guard.py` passes. Tell any Grantee whose conversations fall in the loss window. Put the details in the private note.

## Open items

- A `grants relink` subcommand that recreates an Auth user for an existing Grant (the CLI only creates Auth users together with a new Grant), so step 6.4 is one command.
- The dump is weekly. If a week of loss is too much, run the workflow more often (edit the cron in `.github/workflows/db-dump.yml`) before the study starts.
- This runbook has not been exercised against a live project. The restore of a dump into a throwaway cluster is tested (`core/tests/test_db_dump.py`); steps 1, 6.3 and 8 are not.
