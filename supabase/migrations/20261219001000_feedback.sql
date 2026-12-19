-- Feedback capture (spec #65, S6): thumb up/down with an optional reason, one per rater per turn.
--
-- A Grantee never writes `twin.feedback_event` directly: it calls `twin.record_thumb`, which takes
-- every identity from the caller's JWT and everything else (Owner, rater role, Grant, notice
-- version, `exclude_from_training`) from the turn row, so a Grantee cannot rate another Grantee's or
-- the Owner's turn, cannot choose its own flags, and cannot set `revoked_at`. The only direct
-- Grantee access is a read of its own thumb rows. Nothing writes the old reason value, so it is
-- renamed in place: the old one was gendered and specific to one Owner.

alter table twin.feedback_event drop constraint feedback_event_thumb_reason_check;
alter table twin.feedback_event
  add constraint feedback_event_thumb_reason_check check (thumb_reason in ('not_like_owner', 'wrong_fact', 'off'));
alter table twin.feedback_event
  add constraint feedback_event_reason_needs_down check (thumb_reason is null or thumb = 'down');

-- Set by the server on a thumb whose turn failed the claim check (spec §4.4); the export (S8) leaves
-- such rows out. `revoked_at` stays the separate "hide from export" switch.
alter table twin.feedback_event add column exclude_from_training boolean not null default false;

-- One thumb per (turn, rater): a second thumb replaces the first. The Owner has no Grant, so its
-- rows share the nil-uuid marker (an Owner has exactly one rating identity per turn).
create unique index feedback_one_thumb_per_rater on twin.feedback_event
  (twin_turn_id, (coalesce(rater_grant_id, '00000000-0000-0000-0000-000000000000'::uuid)))
  where kind = 'thumb';

-- A Grantee may read its own thumb rows, nothing else and nothing while its Grant is not active.
create policy grantee_reads_own_thumbs on twin.feedback_event for select to authenticated
  using (kind = 'thumb' and rater_role = 'grantee' and rater_grant_id = access.jwt_grant_id()
         and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null);

-- Returns 'recorded', 'grant_inactive' (a Grantee whose Grant is not active), 'not_found' (no such turn
-- for this caller, or an erased one), or 'not_ratable' (a paused turn: it holds no model reply).
-- The Owner rates only its own conversations; a Grantee only turns of its own Grant. `p_scope_version`
-- is the Owner config's consent scope; the notice version is the conversation's own for a Grantee
-- (what that Grantee agreed to) and `p_notice_version` (the Owner config's) for the Owner.
create function twin.record_thumb(p_turn_id uuid, p_thumb text, p_reason text, p_scope_version text, p_notice_version text)
returns text
language plpgsql security definer set search_path = '' as $$
declare
  o uuid := access.jwt_owner_id();
  g uuid := access.jwt_grant_id();
  t record;
  notice text;
  failed boolean;
begin
  if o is null then
    return 'not_found';
  end if;
  if p_thumb not in ('up', 'down') or (p_reason is not null and p_thumb <> 'down')
     or p_reason not in ('not_like_owner', 'wrong_fact', 'off') then
    raise exception 'invalid thumb' using errcode = '22023';
  end if;
  if g is not null and access.active_grant_facets() is null then
    return 'grant_inactive';
  end if;
  select tt.id, tt.guard_outcome, tt.claim_check, c.notice_version into t
    from twin.twin_turn tt join twin.conversation c on c.id = tt.conversation_id and c.owner_id = tt.owner_id
    where tt.id = p_turn_id and tt.owner_id = o and tt.grant_id is not distinct from g and tt.erased_at is null;
  if not found then
    return 'not_found';
  end if;
  if t.guard_outcome = 'paused' then
    return 'not_ratable';
  end if;
  notice := case when g is null then p_notice_version else t.notice_version end;
  failed := exists (select 1 from jsonb_array_elements(coalesce(t.claim_check, '[]'::jsonb)) e
                    where e ->> 'passed' = 'false');
  insert into twin.feedback_event (twin_turn_id, owner_id, kind, rater_role, rater_grant_id, consent_scope_version,
                                   notice_version, thumb, thumb_reason, exclude_from_training)
    values (p_turn_id, o, 'thumb', case when g is null then 'owner' else 'grantee' end, g, p_scope_version, notice,
            p_thumb, p_reason, failed)
    on conflict (twin_turn_id, (coalesce(rater_grant_id, '00000000-0000-0000-0000-000000000000'::uuid))) where kind = 'thumb'
    do update set thumb = excluded.thumb, thumb_reason = excluded.thumb_reason, consent_scope_version = excluded.consent_scope_version,
                  notice_version = excluded.notice_version, exclude_from_training = excluded.exclude_from_training,
                  created_at = now();  -- revoked_at is left as it is: a new thumb does not undo a revocation
  return 'recorded';
end $$;

revoke execute on function twin.record_thumb(uuid, text, text, text, text) from public;
grant execute on function twin.record_thumb(uuid, text, text, text, text) to authenticated, service_role;
