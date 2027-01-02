# Cost pause runbook

Follow this when the Twin's model spend reaches an alert level, steps down to the cheaper model, or pauses friends at the monthly ceiling, or when spend looks wrong. Each step ends with a "done when". The design is in `docs/research/paper-method.md` (budget) and the code is `core/src/splinter/twin/budget.py` and `ask.py`.

## 0. How the budget behaves

Settings come from the Owner's private config, `[budget]`: `monthly_ceiling_usd`, `alert_levels` (fractions of the ceiling), `step_down_at`, `generation_model`, `step_down_model`, `conversation_ceiling_usd`, optional `alert_email` (the notice contact when absent).

| Spend this month (UTC calendar month) | What the service does |
|---|---|
| reaches an alert level | one email to `alert_email` per level per month; a row in `twin.budget_alert` (Owner, month, level) |
| reaches `step_down_at` | every reply uses `step_down_model` instead of `generation_model` |
| reaches 100% of the ceiling | friends are paused: the in-character pause line, no model call, the turn is stored with `guard_outcome = 'paused'` and a `twin.failure_log` row (`kind = 'cap'`, `outcome = 'monthly_budget'`). The Owner can still chat. The review pair for the Owner's pick is also off. |
| one conversation passes `conversation_ceiling_usd` | that conversation is paused for any caller (`outcome = 'conversation_budget'`) |

A reply that fails after a paid model call is counted too: its cost, never its text, is a row in `twin.failed_turn`, and it counts toward every line of the table. It also counts toward the daily turn caps. A call whose answer never came counts at the most it can have cost.

The month restarts at 00:00 UTC on the 1st: spend is summed per month, so the pause lifts itself and alerts can fire again (a new month has no `twin.budget_alert` rows). Budget settings are re-read on every turn; nothing else in the config is.

## 1. When an alert email arrives

1. **Read the level and month** in the subject. Done when you know which level fired.
2. **Check the real spend.** Done when you have a dollar figure to compare with the ceiling.

   ```
   psql "$ADMIN_DATABASE_URL" -c "with spent as (
     select 'finished' as kind, owner_id, created_at, grant_id is null as owner_turn, usage from twin.twin_turn
     union all select 'failed', owner_id, created_at, grant_id is null, usage from twin.failed_turn
     union all select 'second candidate', owner_id, created_at, true, usage from twin.candidate)
   select left(created_at::text, 10) as day, kind, owner_turn, count(*), round(sum((usage->>'cost_usd')::numeric), 2) as usd
   from spent where owner_id = '<OWNER_ID>' and created_at >= date_trunc('month', now() at time zone 'utc') at time zone 'utc'
   group by rollup ((1, 2, 3)) order by 1, 2, 3"
   ```

   The last row is the month's total (counts and dollars only, never text).
3. **Say where it went.** Read the rows above the total. Many `failed` rows mean replies are paid for and lost: read the service log for `failed_turn` and its `error`. Done when you can name the day, the kind or the caller class that drove it.
4. **Decide.** Normal use, a burst from one Grantee, or abuse. If abuse or a loop: step 4 (emergency stop) first. Done when the decision is in the private note.

An alert that never arrives: `select * from twin.budget_alert order by sent_at desc limit 5` shows whether the service claimed it. A row with no email means the send failed (the claim is given back and retried on the next turn; the service logs `budget_alert_failed`); check the mail provider key and sender (`deploy/README.md`, Resend step). No row and spend above a level: the config's `alert_levels` may not contain it, or the service has no mailer (the Resend variables are unset). Done when you know which.

## 2. Check the step-down

1. `psql "$ADMIN_DATABASE_URL" -c "select model_id, count(*) from twin.twin_turn where owner_id='<OWNER_ID>' and created_at > now() - interval '1 day' group by 1"`. Done when new turns after the step-down level carry the step-down model and earlier ones the generation model.

## 3. At the ceiling (friends paused)

1. **Confirm it.** `psql "$ADMIN_DATABASE_URL" -c "select outcome, count(*) from twin.failure_log where owner_id='<OWNER_ID>' and kind='cap' and at >= date_trunc('month', now() at time zone 'utc') group by 1"` shows `monthly_budget` rows. Done when a Grantee turn exists with `guard_outcome = 'paused'`.
2. **Tell the Grantees who hit it, if you want to**: the pause line they saw says the Twin is resting until the month turns; nothing is lost.
3. **Choose**: wait for 00:00 UTC on the 1st, or raise the ceiling for this month (step 3a). The research protocol may say a raise needs a log line; add one to `docs/RESEARCH_LOG.md` if a number in the paper depends on it.

### 3a. Raise the ceiling

The config lives in a Secret Manager secret mounted on the service (`deploy/README.md` steps 7 and 9). The service reads the budget settings each turn from the mounted file, and every other setting only when an instance starts. Google says that reading a mounted secret [always fetches its latest version](https://docs.cloud.google.com/run/docs/configuring/services/secrets), so a new ceiling should act at once (not tried on a live service). A **new revision** is the sure way, and the only one for any other setting:

```
gcloud secrets versions access latest --secret twin-<short>-owner-config > <OWNER_ID>.toml     # a private directory
# edit [budget] monthly_ceiling_usd in that file, then:
gcloud secrets versions add twin-<short>-owner-config --data-file=<OWNER_ID>.toml
shred -u <OWNER_ID>.toml   # or delete it
gcloud run services update <SERVICE_NAME> --region <REGION> --update-env-vars CONFIG_REVISION=$(date +%s)
```

(`CONFIG_REVISION` is read by nothing; changing it only makes Cloud Run create a new revision.) Done when the new revision serves (`gcloud run services describe <SERVICE_NAME> --region <REGION> --format='value(status.latestReadyRevisionName)'`) and a Grantee message gets a real reply instead of the pause line. If the file is not valid, the service refuses to start the new revision: read the error in the logs and re-add a corrected version. An instance that is already running keeps the last budget it could read and logs `budget_config_unreadable`. Alert levels that were already sent this month are not sent again (the rows in `twin.budget_alert` stay).

## 4. Emergency stop

When spend is climbing and you do not know why:

1. Stop Grantee access at once without erasing anything: `SPLINTER_OWNER_ID=<OWNER_ID> SPLINTER_ADMIN_DATABASE_URL=$ADMIN_DATABASE_URL python -m splinter.twin.grants revoke --grant-id <GRANT_ID>` for each Grant in the pattern from step 1.3, or remove public access to the whole service (`restore.md`, step 1). Done when `select id, status from access.grant` shows them `revoked`, or the service answers `403`.
2. Lower the ceiling to the amount already spent: step 3a with that number. Done when new Grantee turns are paused.
3. If a model API key may be abused (spend with no matching turns), rotate it: create a new key in the vendor console, update the secret `twin-<short>-anthropic`, redeploy, delete the old key. Done when the old key fails a test call from your own machine and the service replies on the new one. Treat it as a possible breach: `breach.md`.
4. Reactivate a Grant you revoked only for this stop (it has no erasure tombstone): `psql "$ADMIN_DATABASE_URL" -c "update access.grant set status='active', revoked_at=null where id='<GRANT_ID>' and status='revoked' and not exists (select 1 from access.erasure_tombstone t where t.grant_id=access.grant.id)"`. Done when the Grantee can chat again.

## 5. After it

1. Write a line in the private note: month, level, cause, action. If a limit needs changing for next month (`monthly_ceiling_usd`, `grantee_daily_turns`, `conversation_ceiling_usd`), change it in the config and redeploy. Done when the note has the line.
2. Check the provider's own billing page against the sum in step 1.2: the database sums the costs the service recorded; the vendor's invoice is the truth. A gap above a few percent means a call is not being recorded. Done when you have compared them, or noted why not.

## Open items

- That a running instance sees a new version of the mounted config is Google's documentation, not something tried here, hence the new revision in step 3a.
- This runbook has not been run against a live deployment. The alert, step-down and pause behaviours are tested with a fake model and fake mail (`core/tests/test_budget.py`).
