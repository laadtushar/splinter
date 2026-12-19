-- Withdraw one Grantee from the Owner's side: the same single action as the withdraw button
-- (access.withdraw_grant: Grant revoked, a `withdrawn` consent record, the Grantee's turn and candidate text
-- emptied, feedback deleted, one erasure tombstone), run as that Grantee, because the function takes no
-- arguments and works on whoever the JWT claims say is calling.
--
--   psql "$ADMIN_DATABASE_URL" -v ON_ERROR_STOP=1 -v owner=<OWNER_ID> -v grant=<GRANT_ID> \
--        -v scope=<consent_scope_version> -v notice=<notice_version> -f docs/runbooks/sql/withdraw-for-grantee.sql
--
-- `scope` and `notice` are the Owner's config values (the consent record names them). The connection is the
-- Owner's admin connection (a role that can `set role authenticated`), never the service's `twin_core`.
-- Safe to run twice: a Grant that has a tombstone is left alone (the function answers false).
-- docs/runbooks/withdrawal.md and docs/runbooks/restore.md say when to run it.
begin;

-- A Grant the Owner revoked earlier (`grants revoke`) has not been erased: that command only ends access. The
-- function erases only an active Grant, so such a Grant is made active for this one transaction; the function
-- revokes it again. A Grant that already has a tombstone is not touched.
update access.grant set status = 'active', revoked_at = null
 where id = :'grant' and owner_id = :'owner' and status = 'revoked'
   and not exists (select 1 from access.erasure_tombstone t where t.grant_id = access.grant.id);

select set_config('request.jwt.claims',
                  json_build_object('role', 'authenticated', 'app_metadata',
                                    json_build_object('owner_id', :'owner', 'grant_id', :'grant'))::text, true);
set local role authenticated;
select access.withdraw_grant(:'scope', :'notice', 'en', 'twin_chat: withdrawal made for the Grantee by the Owner') as withdrawn;
reset role;

commit;

-- What it left behind: no text, a revoked Grant, one tombstone with counts. (Counts only, never text.)
select g.status as grant_status, g.revoked_at is not null as has_revoked_at,
       (select count(*) from twin.twin_turn t where t.owner_id = g.owner_id and t.grant_id = g.id and (t.user_message <> '' or t.reply_text <> '')) as turns_still_holding_text,
       (select count(*) from twin.feedback_event f where f.owner_id = g.owner_id and f.rater_grant_id = g.id) as feedback_left,
       (select count(*) from access.erasure_tombstone t where t.grant_id = g.id) as tombstones,
       (select count(*) from access.consent_record c where c.grant_id = g.id and c.event = 'withdrawn') as withdrawn_records
  from access.grant g where g.id = :'grant' and g.owner_id = :'owner';
