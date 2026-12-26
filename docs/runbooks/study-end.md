# Study end runbook

Follow this on the last day of the study (the `study_ends` date of your config, which the rating notice states) or on the day you stop it early. It does what the notice promised: it deletes email addresses, names, the two background answers and the list that links a rater code to a person, and keeps the choices without them. Work from the Owner's machine, with `$ADMIN_DATABASE_URL` as in `withdrawal.md`, step 2, and `$PRIV` as in `freeze-day.md`. Each step ends with a "Done when". Do them in this order: withdrawing erases the ratings and chats in the database, so what you keep has to be exported first.

## 1. Close the app

Remove public access to the service: `gcloud run services remove-iam-policy-binding <SERVICE_NAME> --region <REGION> --member=allUsers --role=roles/run.invoker`. Invite nobody after this. Done when `curl -s -o /dev/null -w "%{http_code}" $API/healthz` prints `403`.

## 2. Make every result that needs the database

1. Ratings: `release`, `export` and `score` (`freeze-day.md`, step 27), and the mixed model files. Done when `rating_score.json` is in `$PRIV` and you have read it. This report keeps the figures that used the background answers.
2. Any other registered figure read from chats or feedback. Keep figures, not text. Done when each one is written down.

## 3. Withdraw every Grant

The first command withdraws every Grant that ever agreed, with the same function as `withdrawal.md`, step 2. The second ends the invitations nobody took up.

```bash
for g in $(psql "$ADMIN_DATABASE_URL" -At -c "select id from access.grant g where owner_id = '<OWNER_ID>' and exists (select 1 from access.consent_record c where c.grant_id = g.id and c.event = 'agreed')"); do
  psql "$ADMIN_DATABASE_URL" -v ON_ERROR_STOP=1 -v owner=<OWNER_ID> -v grant="$g" -v scope=<consent_scope_version> -v notice=<notice_version> -f docs/runbooks/sql/withdraw-for-grantee.sql
done
psql "$ADMIN_DATABASE_URL" -v ON_ERROR_STOP=1 -At -c "update access.grant set status = 'revoked', revoked_at = now() where owner_id = '<OWNER_ID>' and status <> 'revoked'"
```

Done when `psql "$ADMIN_DATABASE_URL" -At -c "select count(*) from access.grant where owner_id = '<OWNER_ID>' and status <> 'revoked'"` prints `0` and `psql "$ADMIN_DATABASE_URL" -At -c "select count(*) from twin.twin_turn where owner_id = '<OWNER_ID>' and grant_id is not null and (user_message <> '' or reply_text <> '')"` prints `0`.

## 4. Take their chats out of training

Do `withdrawal.md`, section 5, for every Grant that chatted. Done when its `grep` finds no file, or you have retired every version of the model trained on such a file.

## 5. Delete sign-in users and names

1. Supabase dashboard, **Authentication**, **Users**: delete every user but your own. Done when yours is the only row.
2. `psql "$ADMIN_DATABASE_URL" -v ON_ERROR_STOP=1 -At -c "update access.grant set grantee_display_name = '', grantee_email_hash = 'deleted:' || id where owner_id = '<OWNER_ID>'"` (the hash too: somebody who knows an address can find it again from its hash). Done when `psql "$ADMIN_DATABASE_URL" -At -c "select count(*) from access.grant where owner_id = '<OWNER_ID>' and (grantee_display_name <> '' or grantee_email_hash not like 'deleted:%')"` prints `0`.
3. Delete the addresses from your private invitation notes and from any mail draft or contact list you made for the study. The sign-in and mail vendors keep their own logs for their own retention periods. Done when you can find no invited address in your notes.

## 6. Clean the exported files

1. Take the texts out of every trial file (the command of `withdrawal.md`, section 6, point 2, once per file). Done when `grep -l '"prompt"' "$PRIV"/rating_trials/*` prints nothing.
2. Keep from `covariates.jsonl` only each code's closing answers, then delete the file: `python3 -c 'import json, sys; [print(json.dumps({k: r[k] for k in ("rater_id", "looked_up", "remembered")})) for r in map(json.loads, open(sys.argv[1], encoding="utf-8"))]' "$PRIV/covariates.jsonl" > "$PRIV/looked_up.jsonl" && rm "$PRIV/covariates.jsonl"`. Done when `covariates.jsonl` is gone and `grep -c familiarity "$PRIV/looked_up.jsonl"` prints `0`.
3. Delete the list that links codes to people: `roster.jsonl`, `assignment/`, and the `--assign` pairs in your private note. Done when none of them is left.
4. Delete `ratings.jsonl` copies outside `$PRIV`, and any feedback or training export that holds their chats. **Keep** `ratings.jsonl`, the stripped trial files, the returned key and `rating_score.json`: they hold the choices and no name, and the figures can be checked from them. The trial ids still point at items of your own message history, so keep these files private.
5. If any of the files of this step was ever committed (the roster is archived at `freeze-day.md`, step 21), rewrite the history: `git filter-repo --invert-paths --path <file>`, then a forced push, and delete old clones. Done when `git log --all --oneline -- <file>` prints nothing.

## 7. Delete the backups

Disable the "Twin backup" workflow of your private data repository. Then delete the dumps (`withdrawal.md`, step 4, "Daily backups"), or wait the 30 days they are kept. Done when the artifact list shows no `splinter-db-dump`.

## 8. Record it

In the private note: the date, how many Grants were withdrawn and what was kept. In `docs/RESEARCH_LOG.md`: the date the study ended, and nothing about people. Done when both exist and `LEAK_DENYLIST="$(cat "$NAMES")" python3 scripts/leak_guard.py` (`NAMES`: the path of your private name list, one name per line, kept outside this repo) passes. Your Records are not part of the study's data and stay.
