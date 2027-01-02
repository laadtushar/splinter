# Restore runbook

Follow this when the Twin's database is lost, corrupted or must be rebuilt (a deleted project, a bad migration, a breach clean-up). It builds a new database from the latest daily dump and points the service at it. Each step ends with a "done when". The dump mechanics are in `docs/ops/db-restore.md`; this runbook is the whole recovery around it.

Expect data loss up to one day: the dump runs daily in your private data repository. Anything written after the dump (Transcripts, Grants, consent records, withdrawals) is gone unless you have a private log. Say so to affected Grantees (see `breach.md`, step 6, if personal data was exposed).

## The whole order

Do the steps from top to bottom. Friends are locked out from step 1 until step 8.4, and that is on purpose: until step 6.6 is done, the restored database can hold text that somebody had erased.

| Step | New Supabase project | Same project, damaged data |
|---|---|---|
| 1. Copy the newest withdrawals into your log, stop the service | yes | yes |
| 2. Fetch and open the dump | yes | yes |
| 3. Make the database | project, two extensions, the `twin_core` role | drop the three schemas |
| 4. Restore the dump | yes | yes |
| 5. Apply migrations newer than the dump | yes | yes |
| 6.1 The `hnsw.iterative_scan` setting | yes | check it |
| 6.2 The `twin_core` password, in the secret | yes | still there: check it |
| 6.3 Auth settings and the access-token hook | yes | still there: check the hook |
| 6.4 Withdrawals since the dump | yes | yes |
| 6.5 Revocations since the dump | yes | yes |
| 6.6 Records taken out since the dump | yes | yes |
| 6.7 Auth users: the Owner, then each active Grantee | yes | still there |
| 7. Compute the search vectors | yes | yes |
| 8. Point the service, the web app and the daily dump at it, then open | all four points | 8.1 (a new revision) and 8.4 |
| 9 and 10. Check as a user, write it down | yes | yes |

## 0. What is and is not in a dump

| In the dump | Not in the dump: redo it |
|---|---|
| schemas `records`, `access`, `twin`: Records, Grants, consent records, tombstones, Transcripts, feedback, ratings, budget alerts | Supabase Auth users and the Auth settings (hook registration, sign-in rate limits, redirect URLs, email template) |
| | the search vectors: computed again in step 7 |
| the access-token hook's function and its rights | the hook's registration on the Auth page |
| | the database setting `hnsw.iterative_scan`, and the `twin_core` role with its password |
| | the Vault and the pseudonym key (they live in the private data repo, never in Postgres) |
| | Cloud Run secrets and Vercel variables |

## 1. Stop writes

First, if the old database still answers, run the withdrawal check of `withdrawal.md` ("How you learn of a withdrawal"): `psql "$ADMIN_DATABASE_URL" -At -c "select grant_id, at from access.erasure_tombstone order by at"`. Copy what is missing into your private withdrawal log. The dump you restore does not hold the newer lines.

1. Pause the service by removing public access: `gcloud run services remove-iam-policy-binding <SERVICE_NAME> --region <REGION> --member=allUsers --role=roles/run.invoker`. Done when `curl -s -o /dev/null -w "%{http_code}" $API/healthz` prints `403`.
2. Write the time down (UTC). Done when it is in the private note.

## 2. Get the latest dump

```
gh api repos/<PRIVATE_REPO>/actions/artifacts --jq '.artifacts[] | select(.name=="splinter-db-dump" and (.expired|not)) | [.id, .created_at] | @tsv' | head -3
gh run download <RUN_ID> -R <PRIVATE_REPO> -n splinter-db-dump -D restore-work   # or download the artifact zip from the Actions page
gpg --decrypt restore-work/splinter-*.tar.gz.gpg | tar -xz -C restore-work    # passphrase: your copy of DUMP_PASSPHRASE
```

Done when `pg_restore --list restore-work/db.dump | grep -c "TABLE DATA"` prints a number above 0, `tail -n 1 restore-work/records.sql` prints `-- end of records`, and the dump's date (in the file name) is the newest you expected. Write the date in the private note: that is your data-loss window.

## 3. Make the new database

Follow `deploy/README.md` steps 2 to 4 (new Supabase project in the same region; create the `twin_core` role), but skip the migration loop of step 3. That loop is what normally enables the two extensions, so enable them yourself: `psql "$DIRECT_DB_URL" -c "create extension if not exists vector with schema extensions" -c "create extension if not exists pg_trgm with schema extensions"`. If you restore into the **same** project because the data is damaged but the project is fine, drop the three schemas first: `psql "$DIRECT_DB_URL" -c "drop schema records, access, twin cascade"`. Done when `psql "$NEW_DB_URL" -At -c "select extname from pg_extension where extname in ('vector','pg_trgm') order by 1"` prints both.

Do **not** run the migration loop of step 3 in `deploy/README.md` now: the dump creates the schemas, tables, policies and grants itself. You run only the migrations newer than the dump (step 5).

## 4. Restore

Use pg_restore and psql 17 or newer (`pg_restore --version`). An older client or server rejects the settings a version 17 dump writes.

```
pg_restore --no-owner --dbname "$NEW_DB_URL" --clean --if-exists restore-work/db.dump
psql "$NEW_DB_URL" -X -q -1 -v ON_ERROR_STOP=1 -f restore-work/records.sql
```

Done when both exit 0 (a few "does not exist, skipping" notices from `--if-exists` are normal) and these queries return the dump-era counts you expect: `select count(*) from records.record;`, `select count(*) from access.grant;`, `select count(*) from twin.twin_turn;`.

## 5. Apply migrations newer than the dump

The dump holds the schema as of its date. List what the repo has beyond it: `ls supabase/migrations`, compare with the date of the dump, and apply each later file in order with `psql "$DIRECT_DB_URL" -v ON_ERROR_STOP=1 -f supabase/migrations/<file>`. Done when `psql "$NEW_DB_URL" -At -c "select count(*) from pg_tables where schemaname in ('records','access','twin') and not rowsecurity"` prints `0` and the row counts from step 4 are unchanged.

## 6. Re-do what the dump does not hold

1. **The database setting.** `psql "$DIRECT_DB_URL" -c "alter database postgres set hnsw.iterative_scan = 'relaxed_order'"`. Done when a new session's `show hnsw.iterative_scan` prints `relaxed_order`.
2. **The `twin_core` role** (made in step 3 with `deploy/README.md` step 4, which a dump never holds): put its new connection string in the secret, `gcloud secrets versions add twin-<short>-db-url --data-file=<file>`, and delete the file. Done when `psql "<twin_core url>" -At -c "select 1"` prints `1`, and `psql "<twin_core url>" -c "select count(*) from records.record"` is refused with `permission denied`.
3. **Auth settings and hook** (`docs/ops/supabase-setup.md`, steps 2, 4, 8 to 12 and 14: exposed schemas, signing keys, the hook, invite only, the six-digit code, Resend, the 600-second token, the web app's addresses). Done when the Auth page shows the hook registered to `access.custom_access_token_hook` and the settings match the setup doc.
4. **Withdrawals made since the dump.** From your private withdrawal log, filled from the mails and the tombstone check (`withdrawal.md`, "How you learn of a withdrawal"), run `withdrawal.md` step 2 for each Grant withdrawn after the dump date, then point 2 of its section 7 (the dump brings their name back). Done when each prints `turns_still_holding_text = 0` and the name is blank. This step is not optional: a restore otherwise brings back text someone had erased.
5. **Revocations made since the dump.** Re-run `SPLINTER_OWNER_ID=<OWNER_ID> SPLINTER_ADMIN_DATABASE_URL="$DIRECT_DB_URL" python -m splinter.twin.grants revoke --grant-id <GRANT_ID>` for each. Done when `select id, status from access.grant` matches your log.
6. **Records taken out since the dump** (somebody from the old chats said no, or messages moved to the Vault): `withdrawal.md`, section 9, step 2. The files in the private data repository are the truth, so no log is needed. Done when `store.prune` prints `"not_in_the_files": 0`.
7. **Auth users for the existing Grants.** Auth users are not in the dump (the Grant holds only a hash of the email, so you cannot rebuild them from the database). Points 4 and 5 come first, so that nobody who withdrew or was revoked is let back in. Ask each active Grantee for the address they use, or take it from your private invitation notes, and run, once per Grantee, with `SPLINTER_OWNER_ID`, `SPLINTER_ADMIN_DATABASE_URL`, `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` set for the **new** project:

   ```
   python -m splinter.twin.grants relink --email <EMAIL>
   ```

   It finds the Grant by a hash of the email, makes the Auth user and prints the Grant's id; the Grant, its Facets and the agreement stay as they were. It refuses an address with no Grant and a revoked Grant. A rating-only Grant works the same way. Done when it has printed one id for every row that `python -m splinter.twin.grants list` shows as `active` or `invited`, and one of them can sign in and chat.
   **The Owner's own Auth user** is not in the dump either. Make it again by hand, with `app_metadata.owner_id` (`docs/ops/supabase-setup.md` step 4). Done when the Owner can sign in.

## 7. Embeddings

Check the stored vectors match the model in the Owner's config: `psql "$DIRECT_DB_URL" -At -c "select count(*) filter (where embedding is null), count(*) from records.unit"`.

A dump holds no search vectors, so after a restore both numbers are the same.

- **No test set is frozen yet.** Run `deploy/README.md` step 12's embedding command. Done when the first number is 0.
- **A test set is frozen.** The held-out units have no vector on purpose, so the first number is above 0. Never fill them. Run the job with the frozen manifest: `DATABASE_URL="$DIRECT_DB_URL" python -m splinter.store.embedding --owner-id <OWNER_ID> --frozen <frozen.json> --expect-sha256 <SHA>` (add `--swap` if it prints `staged` above 0). Done when it prints `"embedded": 0` and `"staged": 0` on a second run, and the first number equals its `blocked`.

## 8. Point everything at the new database

1. The secret behind `DATABASE_URL` was changed in step 6.2. If the project changed, change the service's `SUPABASE_URL` too: `gcloud run services update <SERVICE_NAME> --region <REGION> --update-env-vars SUPABASE_URL=<NEW_URL>` or redeploy with `scripts/deploy_owner.sh`. Done when `curl -s -H "Authorization: Bearer $(gcloud auth print-identity-token)" $API/healthz` prints `{"status":"ok"}` on the new revision (without that header it answers 403 until point 4).
2. Update the Vercel variables `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` and redeploy the web app. Done when the sign-in page loads from the new project.
3. Update the secret `SUPABASE_DB_URL` of your private data repository so the daily dump reads the new database (and `DUMP_PASSPHRASE` if you rotated it). Done when a manual run of its "Twin backup" workflow succeeds.
4. Re-allow traffic: `gcloud run services add-iam-policy-binding <SERVICE_NAME> --region <REGION> --member=allUsers --role=roles/run.invoker`. Done when `curl -s -o /dev/null -w "%{http_code}" -X POST $API/v1/ask -H "Content-Type: application/json" -d '{}'` prints `401` (the service answers, and refuses an unsigned request).

## 9. Check it works as a user

1. Sign in as the Owner on the web app and send one chat message. Done when the reply arrives and a new `twin.twin_turn` row exists.
2. Sign in as one Grantee (or use a test Grant) and send one message. Done when it answers, or shows the notice if they have not agreed to the current version.
3. `psql "$NEW_DB_URL" -At -c "select tablename from pg_tables where schemaname in ('records','access','twin') and not rowsecurity"` prints nothing. Done when it does.

## 10. Record it

Add an entry to `docs/incidents.md` (date, what failed, the data-loss window in days, what was redone; categories and counts, no names). Done when `LEAK_DENYLIST="$(cat "$NAMES")" python3 scripts/leak_guard.py` (`NAMES`: the path of your private name list, one name per line, kept outside this repo) passes. Tell any Grantee whose conversations fall in the loss window. Put the details in the private note.

## Open items

- This runbook has not been exercised against a live project. The restore of a dump into a throwaway cluster is tested (`core/tests/test_db_dump.py`): steps 3 and 4 in a new database and again over a damaged one, and that points 1 and 2 of step 6 are missing afterwards and come back with the commands given here, and that the hook's function still answers. Steps 1, 8 and the Auth page (6.3) are not.
