# Re-notice runbook

Follow this when the Grantee notice changes (a new text, a new purpose, a new law) and every Grantee must see and agree to it again, or to pause the Grants of those who have not. The plan, the dates and what the notice must contain are in `docs/ethics/re-notice-plan.md`; this runbook is the mechanics. Each step ends with a "done when".

## 0. How the app enforces a new notice

- The notice text, `[notice] version` and `[notice] consent_scope_version` are in the Owner's private config. The service reads them **when an instance starts** (the budget settings are the only part re-read per turn).
- Every conversation records the notice version it agreed under, and a new conversation always starts with the notice. When the configured version differs from that, the next request in a conversation returns the notice and **no reply**, and they cannot chat until they press "I agree". Agreeing writes a new `agreed` row in `access.consent_record` with the new `notice_version`, the scope version and the language.
- The Owner chat is not behind the notice.
- Nothing is ticked for a Grantee, and silence is not agreement.

## 1. Prepare the new notice

1. Write the new text in the private config as `[notice] template` and set a **new** `[notice] version` (for example the old name with the next number) and, if the scope of what is stored changed, a new `consent_scope_version`. If the text is not English, set `[notice] language` too (`"es"`): the consent records state it. A changed template with an unchanged version shows nothing new to people who agreed before. Done when `python -c "from splinter.twin.config import OwnerConfig as C; c=C.load('<OWNER_ID>'); print(c.notice_version, c.consent_scope_version)"` (with `SPLINTER_OWNER_CONFIG_DIR` set to the private directory) prints the new values and no `OwnerConfigError`.
2. Check the text, line by line, against `docs/ethics/re-notice-plan.md` ("What the re-notice must contain"). Done when the Owner has approved the text and the date is in the private note.
3. Write to every Grantee first, by the email they sign in with, that a new notice is coming, what changed, and (if you offer more than English) which language they want. Done when the count sent equals the count of Grants (`step 2`).

## 2. Count who has to agree

```
psql "$ADMIN_DATABASE_URL" -c "
select count(*) filter (where g.status = 'active') as active_grants,
       count(*) filter (where g.status = 'active' and exists (select 1 from access.consent_record c where c.grant_id = g.id and c.event = 'agreed' and c.notice_version = '<NEW_NOTICE_VERSION>')) as agreed_new,
       count(*) filter (where g.status = 'active' and not exists (select 1 from access.consent_record c where c.grant_id = g.id and c.event = 'agreed' and c.notice_version = '<NEW_NOTICE_VERSION>')) as still_to_agree
from access.grant g where g.owner_id = '<OWNER_ID>'"
```

Counts only. Keep the list of who is still to agree in the private note, not in this repo. Done when the three numbers are written down with the date.

## 3. Roll the new notice out

The service must restart to read the new config:

```
gcloud secrets versions add twin-<short>-owner-config --data-file=<OWNER_ID>.toml      # from the private directory
gcloud run services update <SERVICE_NAME> --region <REGION> --update-env-vars CONFIG_REVISION=$(date +%s)
```

(`CONFIG_REVISION` is read by nothing; changing it makes Cloud Run create a new revision that mounts the new secret version.)

Done when all three hold:

1. the new revision is serving: `gcloud run services describe <SERVICE_NAME> --region <REGION> --format='value(status.latestReadyRevisionName)'` names a revision newer than the secret version's time;
2. a first request from a test Grantee shows the new version string: `curl -s -X POST $API/v1/ask -H "Authorization: Bearer <test Grantee token>" -H "Content-Type: application/json" -d '{"conversation_id":null,"message":"hello"}'` answers `"reply": null` and `"notice": {"version": "<NEW_NOTICE_VERSION>", ...}`;
3. a test Grantee who agreed to the old version is shown the new notice and gets no reply until they agree, and then their `access.consent_record` has an `agreed` row with the new `notice_version`.

## 4. Chase and count

1. Re-run the step 2 query each week. Done when `still_to_agree` falls or you have written to each person who has not agreed, once more, before the date set in the plan.
2. A Grantee who declines or asks to leave: run `withdrawal.md`. Done when they are withdrawn.

## 5. After the deadline: pause the Grants that did not agree

The proposed rule in the plan (not yet approved) is a pause, not erasure. **Check that the Owner has approved it first.** A pause is an Owner revoke, which ends access and keeps the Transcripts:

```
SPLINTER_OWNER_ID=<OWNER_ID> SPLINTER_ADMIN_DATABASE_URL=$ADMIN_DATABASE_URL \
  python -m splinter.twin.grants revoke --grant-id <GRANT_ID>
```

for each Grant in the private still-to-agree list. Done when `select count(*) from access.grant where owner_id='<OWNER_ID>' and status='active' and not exists (select 1 from access.consent_record c where c.grant_id=access.grant.id and c.event='agreed' and c.notice_version='<NEW_NOTICE_VERSION>')` prints `0`.

To undo one (they come back and agree): `psql "$ADMIN_DATABASE_URL" -c "update access.grant set status='active', revoked_at=null where id='<GRANT_ID>' and status='revoked' and not exists (select 1 from access.erasure_tombstone t where t.grant_id=access.grant.id)"`. Done when they sign in and are shown the new notice. A Grant with a tombstone is erased for good and cannot be reactivated.

Whether to erase the paused Grants' Transcripts is a separate decision of the Owner (`withdrawal.md`).

## 6. Record it

Add to `docs/RESEARCH_LOG.md`: the new notice version name, the date it went live and the counts (agreed, withdrawn, paused). No names. Done when `LEAK_DENYLIST="$(cat "$NAMES")" python3 scripts/leak_guard.py` (`NAMES`: the path of your private name list, one name per line, kept outside this repo) passes.

## Limits

- **Language.** The agreement row stores a language, but the service writes `en` today (`twin/notice.py`, `LANGUAGE`) and the web app sends no language, so a Grantee's choice of another language cannot be recorded in the row until both carry it. Keep the choice in the private note meanwhile (`re-notice-plan.md`, "Language choice").
- **Config needs a new revision.** There is no hot reload for the notice.
- This runbook has not been run against a live deployment. The notice gate (a changed version blocks chat until agreement, and writes a new row) is tested in `core/tests/test_friend_gate.py`.
