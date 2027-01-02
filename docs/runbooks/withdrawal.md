# Withdrawal runbook

Follow this when a Grantee withdraws, or asks you to stop using what they said in the Twin chat. For somebody who never used the Twin and does not want their old messages kept, go to section 9. Work top to bottom. Each step ends with a "done when" you can check. Withdrawal is the Grantee's right at any time, as easy as agreeing; do not ask why.

Terms (Owner, Grantee, Grant, Record, Vault, Transcript) are in `CONTEXT.md`. Use Grant ids and names only from your private notes, never in this repo.

## How you learn of a withdrawal

- **A mail.** When somebody presses the button, the service sends one mail to the `alert_email` of your config (the contact address if it is unset), subject "A Grant was withdrawn". It holds the Grant id, the date (UTC) and this file's name, nothing else. A mail that could not be sent does not stop the withdrawal: the service logs `withdrawal_alert_failed` with the Grant id. Because a mail can be lost, the check below is still needed.
- **A check, every week and before any restore.** This lists every withdrawal the database has done:

  ```
  psql "$ADMIN_DATABASE_URL" -At -c "select grant_id, at from access.erasure_tombstone order by at"
  ```

  Copy every line that is not yet there into your private withdrawal log. A restore from an older dump loses the newer lines, so this is the only record of them outside the database. Done when every line is in the log.

For each new line or mail, do steps 1 and 3 to 8. Step 2 is already done when the button was used.

## 0. Two routes, one effect

| Route | Who acts | What runs |
|---|---|---|
| The withdraw button in the chat | the Grantee | `POST /v1/withdraw`, which calls `access.withdraw_grant` as that Grantee |
| A message to the Owner (email, in person) | you | `docs/runbooks/sql/withdraw-for-grantee.sql`, which calls the same function for the named Grant |

`access.withdraw_grant(scope, notice, language, purpose)` does these things in one transaction, and only for a Grant whose status is `active`:

1. writes a `withdrawn` row in `access.consent_record` (append-only);
2. sets the Grant to `revoked`;
3. empties the text of every Transcript turn of that Grant (the turn rows stay, with their cost, so spend history is whole) and of every candidate (alternative reply);
4. deletes the Grantee's feedback rows, and the Owner's rewrites and picks on that Grantee's turns;
5. inserts one `access.erasure_tombstone` row holding counts only (conversations, turns, feedback), never text;
6. deletes the rater's trials, ratings and covariate answers (`/rate`), and writes a second `withdrawn` record, of kind `rating`, if they had agreed to the rating notice.

A request that was running at that moment leaves nothing behind: the database refuses to store it (`access.refuse_after_withdrawal`), the Grantee gets `403` instead of a reply, and only what the model calls cost is kept. The same rule stops you from saving a rewrite, a pick or a second candidate for one of their turns.

`python -m splinter.twin.grants revoke --grant-id <GRANT_ID>` (or Revoke on the web `/grants` page) is **not** a withdrawal. It ends access and nothing else: the Transcript text stays. Use it to stop a Grantee quickly (see `re-notice.md`); use this runbook to erase.

## 1. Find the Grant

1. **List the Grants.** `SPLINTER_OWNER_ID=<OWNER_ID> SPLINTER_ADMIN_DATABASE_URL=$ADMIN_DATABASE_URL python -m splinter.twin.grants list`. Done when you have the one Grant id for the person, matched in your private notes by display name.
2. **Look at its state.** `psql "$ADMIN_DATABASE_URL" -c "select id, status, revoked_at from access.grant where id = '<GRANT_ID>'"`. Done when you know whether the status is `active`, `revoked` or `invited`.

   - `active`: go to step 2.
   - `revoked` and the Grantee used the button: already erased. Check with step 3 and stop.
   - `revoked` by `grants revoke` (no tombstone): not erased yet. Step 2 handles it.
   - `invited` (never signed in): nothing to erase. Set `status = 'revoked'` with `update access.grant set status='revoked', revoked_at=now() where id='<GRANT_ID>' and status='invited'`. Done when the select shows `revoked`.

## 2. Withdraw them

Read `<consent_scope_version>` and `<notice_version>` from the Owner's private config (`[notice] consent_scope_version`, `[notice] version`).

```
psql "$ADMIN_DATABASE_URL" -v ON_ERROR_STOP=1 \
  -v owner=<OWNER_ID> -v grant=<GRANT_ID> \
  -v scope=<consent_scope_version> -v notice=<notice_version> \
  -f docs/runbooks/sql/withdraw-for-grantee.sql
```

`$ADMIN_DATABASE_URL` is the Owner's own admin connection (a role that may `set role authenticated`). Never the service's `twin_core` connection. The script re-activates a Grant that was only revoked, runs the function as that Grantee, and prints a result row. It is safe to run twice: a Grant that already has a tombstone is left alone.

Done when the printed row reads `grant_status = revoked`, `turns_still_holding_text = 0`, `feedback_left = 0`, `tombstones = 1`, `withdrawn_records = 1` (`2` for a Grantee who had agreed to the rating notice). (`core/tests/test_runbook_sql.py` runs this script on a throwaway database and checks it leaves the same state as the button.)

## 3. Check from the Grantee's side

1. The next request from that Grantee is refused. With their sign-in the service answers `403` (`grant_inactive`). Done when you have seen the refusal, or confirmed the Grant is `revoked` (they cannot be signed in as a Grantee of a revoked Grant).
2. `psql "$ADMIN_DATABASE_URL" -At -c "select count(*) from twin.twin_turn where grant_id='<GRANT_ID>' and (user_message <> '' or reply_text <> '')"` prints `0`. Done when it does.

## 4. What this does not reach

State these to the Grantee in your reply, plainly:

- **Records about them in the Owner's own message history** are a separate consent with a separate process (`docs/research/paper-method.md`, the Records and pseudonymisation pipeline). Withdrawing from the chat does not remove them. If they ask for that too, follow "Removing one person" in the private data repo's README: one line and one command take their messages out of the Records for good, and it lists the copies to remove by hand. Then take them out of the live database too: section 9, step 2. Done when you have asked them whether they want it and written their answer in the private note.
- **Daily backups.** The encrypted dump artifact `splinter-db-dump` in your private data repository keeps 30 days of daily dumps, and an older dump still has the text. Either wait for them to expire (the oldest is gone 30 days after the withdrawal) and tell the Grantee that date, or delete them now: `gh api repos/<PRIVATE_REPO>/actions/artifacts --paginate --jq '.artifacts[] | select(.name=="splinter-db-dump") | .id'`, then `gh api -X DELETE repos/<PRIVATE_REPO>/actions/artifacts/<ARTIFACT_ID>` for each. Done when the list shows no artifact older than the withdrawal, or you have told the Grantee the expiry date.
- **A restore brings the text back.** If you ever restore from a dump older than a withdrawal, run this step again for every withdrawal made since (`restore.md`, step 6, item 4). Keep a private log of withdrawals (date and Grant id) so that you can.
- **Results already reported.** Paper tables made before the withdrawal are not recalled by this function; say in the paper's limitations how withdrawals are handled. A quote they had agreed to comes out of anything not yet published; a published one cannot be recalled, and they were told so when they agreed. Exports and trained versions of the model are step 5.
- **Vendor retention.** Model prompts sent before the withdrawal are held by the model vendor under its own retention. You cannot erase them from here.

## 5. Train again without them

A Grantee's message can be in a trained version of the model in one way: the Owner rewrote a reply to it, or picked between two, and `python -m splinter.feedback.export` wrote the conversation up to that reply as the prompt of a training row. Such a version is taken out of use and trained again without them (Owner, 2026-12-25; the same rule as for old messages, 2026-12-05). The withdrawal empties the text of their turns but keeps the rows, so this works after step 2.

The study's own arms hold no such row: with its default dates the export leaves out every turn after the start of the test period, and Grantees chat after it.

1. **List their turns.** `psql "$ADMIN_DATABASE_URL" -At -c "select id from twin.twin_turn where grant_id = '<GRANT_ID>'" > their-turns.txt`, in the private data repository. Done when it has as many lines as `select turns from access.erasure_tombstone where grant_id = '<GRANT_ID>'` says. An empty file: they never chatted, so go to section 6.
2. **Find the exports that hold them.** `grep -rlFf their-turns.txt --include='*.meta.jsonl' "$PRIV"` (`$PRIV` is the folder of `laptop-training.md`, with every export and run in it). It prints the files with one of their turns. Nothing printed: delete `their-turns.txt`, note "no training text held their chats" for section 8, and go to section 6.
3. **Find the versions trained on those exports.** For each export: `PYTHONPATH=core/src python -c "import json, sys; from splinter.eval.testset import manifest_hash; print(manifest_hash(json.load(open(sys.argv[1]))))" <EXPORT>/manifest.json`, then `grep -rl <THAT_SHA256> --include=run.json "$PRIV"` (the run's `data.manifest_sha256`). Done when every export of point 2 has its list of runs, or "none".
4. **Take those versions out of use** the same day: point the Twin at the version before, or stop it. Done when no running program loads one of them.
5. **Export and train again.** Run the export into a new directory. It holds none of their turns: step 2 deleted the feedback that made the rows, and the export refuses a withdrawn Grant as well. Train with the old run's settings (`config` in its `run.json`). Done when the `grep` of point 2 prints nothing for the new export and the new `run.json` names the new export's sha256.
6. **Delete** the old exports and the old versions' folders. Done when the `grep` of point 2 finds no file; then delete `their-turns.txt` too.

## 6. Take their ratings out of the exported files

Do this if they rated and you have already exported or scored (`freeze-day.md`, step 27). The withdrawal erased their answers from the database, not from your copies. Otherwise go to section 7.

`<CODE>` is their rater code (`g1`, `s1`, ...). The database forgets it at the withdrawal, so take it from your private note of the `--assign` pairs.

1. **Delete** the ratings file (`ratings.jsonl`), the covariates file (`covariates.jsonl`) and every report made from them (`rating_score.json`, `mixed_model.csv`, `mixed_model.json`). Done when none is left in `$PRIV`.
2. **Take the texts out of their trial file.** It holds what they were shown. Keep its ids: the scorer refuses to run when a trial of the key is in no file, so do not delete the file.

   ```
   python3 -c 'import json, sys; p = sys.argv[1]; head, *rows = [json.loads(line) for line in open(p, encoding="utf-8")]; rows = [{k: r[k] for k in ("type", "trial_id", "pool_id") if k in r} for r in rows]; open(p, "w", encoding="utf-8").write("".join(json.dumps(r) + "\n" for r in [head, *rows]))' "$PRIV/rating_trials/trials_<CODE>.jsonl"
   ```

   Done when `grep -c '"prompt"' "$PRIV/rating_trials/trials_<CODE>.jsonl"` prints `0`.
3. **Export and score again** with the commands of `freeze-day.md`, step 27. Keep every `--trials`: a rater with no ratings is left out of every test. Done when `score` exits 0 and `grep -c '"rater_id": "<CODE>"' "$PRIV/ratings.jsonl" "$PRIV/covariates.jsonl"` prints `0` for both.

Exports are never committed to any repository, the private one included. A committed copy stays in git history until the history is rewritten (`git filter-repo --invert-paths --path <file>`, then a forced push and a fresh clone everywhere).

## 7. Delete their sign-in and their name, within 7 days

The withdrawal page says their name and sign-in email are deleted by hand within 7 days. Do both.

1. **Sign-in user.** Supabase dashboard of your project, **Authentication**, **Users**, search for their address (from your private invitation notes), open the row's menu, **Delete user**. Done when the search finds nothing. Then delete the address from your private notes.
2. **Name, and the hash of the email** (somebody who knows an address can find it again from its hash).

   ```
   psql "$ADMIN_DATABASE_URL" -v ON_ERROR_STOP=1 -At -c "update access.grant set grantee_display_name = '', grantee_email_hash = 'deleted:' || id where id = '<GRANT_ID>' and status = 'revoked' returning id"
   ```

   Done when it prints the Grant id. The Grant id, their Pseudonym and the records of what they agreed to stay.

A restore from an older dump brings the name back: do point 2 again (`restore.md`, step 6, item 4).

## 8. Record it

1. In the private note: date, Grant id, which route (button or Owner), the printed result row (Owner route), the dump decision, what step 5 found, and that sections 6 and 7 are done. Done when it exists.
2. In `docs/incidents.md` only if something went wrong (a failed erasure, text found after withdrawal). Counts and categories only, no names. Done when `LEAK_DENYLIST="$(cat "$NAMES")" python3 scripts/leak_guard.py` (`NAMES`: the path of your private name list, one name per line, kept outside this repo) passes.
3. Reply to the Grantee: withdrawn, what was erased, what was not (step 4), the date the last backup copy expires, and whether a version of the model is trained again without them (step 5). In the same message ask once, in these words or close to them: "Your old messages to me from before the study are still kept. Do you want me to delete those too? If you don't answer, they stay, and you can ask me at any time." (Amendment 2o item 6.) Done when sent and logged.
4. If they say yes, do section 9 for them. If they say no or do not answer, write that down and do not ask again. Done when the answer, or "no answer" after 14 days, is in the private note.

## 9. Somebody from the old chats says no

Two kinds of people come here. One never used the Twin: the Owner told them that their old messages are kept, and they said no. There is no Grant, so sections 1 to 8 do not apply. The other left the Twin and said yes to the question in section 8, step 3; sections 1 to 8 are then already done.

1. Add their line to `consent/withdrawn.txt` in the private data repository and run its import with `--keep-labels`. Their messages leave the Records. Done when the import's report counts none from them.
2. Take them out of the live database: `python -m splinter.store.prune --records <every file that was loaded> --owner-id "$OWNER_ID" --before-freeze` prints how many Records the files no longer hold; the same with `--delete` takes them out. Loading again does not: it only adds. Then run the embedding job (`freeze-day.md`, step 14). Done when a second run prints `"not_in_the_files": 0`. Older dumps still hold them: section 4, "Daily backups".
3. **Before the test set is sealed** (`freeze-day.md`, step 5) that is all. **After it**, give `prune` the test set and the person's code instead of `--before-freeze`: `--frozen <frozen.json> --expect-sha256 <SHA> --withdrawn Person-xxxxxxxx`, with `SPLINTER_FROZEN_WITHDRAWN` set to a private file (the same one for every withdrawal; the first `--delete` makes it). Sealed messages of theirs are the only ones it lets go; it writes their ids to that file. Keep the variable set for the embedding job, the exports and the replays, and give the file to the service as a secret (`FROZEN_WITHDRAWN_SECRET`, or `FROZEN_WITHDRAWN_FILE` from the bucket: `deploy/README.md` step 14) and redeploy: each of them refuses to run while a sealed message is missing for any other reason. Then Amendment 2k item 10 holds: every test item built from their conversation is dropped from every arm, counted and reported; no item replaces it; no arm runs again, except A3 if it was trained on their words (point 4). No command drops those items yet: issue #251. Score nothing until it exists.
4. If a version of the model was trained with their messages in it, follow "Removing one person", point 5, in the private data repository's README: it finds the training sets and the versions by the person's code. Done when no running program loads one of those versions.
5. Answer them: what was taken out, and that copies in the private repository's history stay until that history is rewritten. Done when sent and logged.
