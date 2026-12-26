# Withdrawal runbook

Follow this when a Grantee withdraws, or asks you to stop using what they said in the Twin chat. Work top to bottom. Each step ends with a "done when" you can check. Withdrawal is the Grantee's right at any time, as easy as agreeing; do not ask why.

Terms (Owner, Grantee, Grant, Record, Vault, Transcript) are in `CONTEXT.md`. Use Grant ids and names only from your private notes, never in this repo.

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

- **Records about them in the Owner's own message history** are a separate consent with a separate process (`docs/research/paper-method.md`, the Records and pseudonymisation pipeline). Withdrawing from the chat does not remove them. If they ask for that too, follow "Removing one person" in the private data repo's README: one line and one command take their messages out of the Records for good, and it lists the copies to remove by hand. Then load the Records into the live database again. Done when you have asked them whether they want it and written their answer in the private note.
- **Daily backups.** The encrypted dump artifact `splinter-db-dump` in your private data repository keeps 30 days of daily dumps, and an older dump still has the text. Either wait for them to expire (the oldest is gone 30 days after the withdrawal) and tell the Grantee that date, or delete them now: `gh api repos/<PRIVATE_REPO>/actions/artifacts --paginate --jq '.artifacts[] | select(.name=="splinter-db-dump") | .id'`, then `gh api -X DELETE repos/<PRIVATE_REPO>/actions/artifacts/<ARTIFACT_ID>` for each. Done when the list shows no artifact older than the withdrawal, or you have told the Grantee the expiry date.
- **A restore brings the text back.** If you ever restore from a dump older than a withdrawal, run this step again for every withdrawal made since (`restore.md`, step 6, item 5). Keep a private log of withdrawals (date and Grant id) so that you can.
- **Results already reported.** Paper tables made before the withdrawal are not recalled by this function; say in the paper's limitations how withdrawals are handled. A quote they had agreed to comes out of anything not yet published; a published one cannot be recalled, and they were told so when they agreed. Exports and trained versions of the model are step 5.
- **Vendor retention.** Model prompts sent before the withdrawal are held by the model vendor under its own retention. You cannot erase them from here.

## 5. Train again without them

A Grantee's message can be in a trained version of the model in one way: the Owner rewrote a reply to it, or picked between two, and `python -m splinter.feedback.export` wrote the conversation up to that reply as the prompt of a training row. Such a version is taken out of use and trained again without them (Owner, 2026-12-25; the same rule as for old messages, 2026-12-05). The withdrawal empties the text of their turns but keeps the rows, so this works after step 2.

The study's own arms hold no such row: with its default dates the export leaves out every turn after the start of the test period, and Grantees chat after it.

1. **List their turns.** `psql "$ADMIN_DATABASE_URL" -At -c "select id from twin.twin_turn where grant_id = '<GRANT_ID>'" > their-turns.txt`, in the private data repository. Done when it has as many lines as `select turns from access.erasure_tombstone where grant_id = '<GRANT_ID>'` says. An empty file: they never chatted, so go to step 6.
2. **Find the exports that hold them.** `grep -rlFf their-turns.txt --include='*.meta.jsonl' "$PRIV"` (`$PRIV` is the folder of `laptop-training.md`, with every export and run in it). It prints the files with one of their turns. Nothing printed: delete `their-turns.txt`, note "no training text held their chats" for step 6, and go there.
3. **Find the versions trained on those exports.** For each export: `PYTHONPATH=core/src python -c "import json, sys; from splinter.eval.testset import manifest_hash; print(manifest_hash(json.load(open(sys.argv[1]))))" <EXPORT>/manifest.json`, then `grep -rl <THAT_SHA256> --include=run.json "$PRIV"` (the run's `data.manifest_sha256`). Done when every export of point 2 has its list of runs, or "none".
4. **Take those versions out of use** the same day: point the Twin at the version before, or stop it. Done when no running program loads one of them.
5. **Export and train again.** Run the export into a new directory. It holds none of their turns: step 2 deleted the feedback that made the rows, and the export refuses a withdrawn Grant as well. Train with the old run's settings (`config` in its `run.json`). Done when the `grep` of point 2 prints nothing for the new export and the new `run.json` names the new export's sha256.
6. **Delete** the old exports and the old versions' folders. Done when the `grep` of point 2 finds no file; then delete `their-turns.txt` too.

## 6. Record it

1. In the private note: date, Grant id, which route (button or Owner), the printed result row, the dump decision, and what step 5 found. Done when it exists.
2. In `docs/incidents.md` only if something went wrong (a failed erasure, text found after withdrawal). Counts and categories only, no names. Done when `LEAK_DENYLIST="$(cat "$NAMES")" python3 scripts/leak_guard.py` (`NAMES`: the path of your private name list, one name per line, kept outside this repo) passes.
3. Reply to the Grantee: withdrawn, what was erased, what was not (step 4), the date the last backup copy expires, and whether a version of the model is trained again without them (step 5). Done when sent and logged.
