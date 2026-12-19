-- Friend gate, server side (spec #65, S4a). A Grantee chats through the Twin core, which forwards the
-- Grantee's own JWT (`ask_uses_caller_jwt`), so the Grantee's role needs the rows its own turn
-- writes. Every policy below keys on the JWT and on an ACTIVE Grant: a revoked Grantee reads and
-- writes nothing. `twin` and `access` are never exposed through the Data API (docs/ops/supabase-setup.md).
--
-- A Grantee gets: its own conversations and turns (select, insert; a conversation may be updated
-- to record the notice agreement), failure-log rows for its own turns (insert), and an `agreed`
-- consent record. It still gets no feedback_event and no write to access.grant.

-- Conversations: read, create and update (agreement, style pool) only the caller's own.
create policy grantee_reads_own on twin.conversation for select to authenticated
  using (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null);
create policy grantee_creates_own on twin.conversation for insert to authenticated
  with check (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null);
create policy grantee_updates_own on twin.conversation for update to authenticated
  using (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null)
  with check (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null);

create policy grantee_reads_own on twin.twin_turn for select to authenticated
  using (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null);
create policy grantee_writes_own on twin.twin_turn for insert to authenticated
  with check (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null);

-- A failure row belongs to the caller's own turn (the turn's own policy hides everyone else's).
create policy grantee_writes_own on twin.failure_log for insert to authenticated
  with check (owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null
              and exists (select 1 from twin.twin_turn t where t.id = twin_turn_id and t.owner_id = failure_log.owner_id
                          and t.grant_id = access.jwt_grant_id()));

-- A Grantee may append only its own `agreed` record, and only while its Grant is active. A
-- `withdrawn` record is written by access.withdraw_grant() below, never directly.
create policy grantee_agrees on access.consent_record for insert to authenticated
  with check (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and event = 'agreed'
              and access.active_grant_facets() is not null);

-- Erasure tombstone (spec S4, §8): counts and time, never text. One row per withdrawal.
create table access.erasure_tombstone (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null,
  grant_id uuid not null,
  at timestamptz not null default now(),
  conversations int not null,
  turns int not null,
  feedback int not null,
  foreign key (grant_id, owner_id) references access.grant (id, owner_id)
);
alter table access.erasure_tombstone enable row level security;
create policy owner_read on access.erasure_tombstone for select to authenticated
  using (access.is_owner_of(owner_id));
grant select on access.erasure_tombstone to authenticated;
grant all on access.erasure_tombstone to service_role;

-- Withdrawal: one action, atomic, and it takes no arguments: whose Grant it withdraws comes from the
-- caller's own JWT, so it cannot touch anyone else's. Returns false (and changes nothing) when the
-- caller has no active Grant. A turn keeps its row (its token usage still counts toward the budget
-- and its outcome toward the study's rates) but every text column is emptied and `erased_at` is set;
-- the Grantee's feedback rows are deleted. Records are untouched: Record consent is a separate
-- thing, withdrawn only through the privacy pipeline.
create function access.withdraw_grant(p_scope_version text, p_notice_version text, p_language text, p_purpose text)
returns boolean
language plpgsql security definer set search_path = '' as $$
declare
  g uuid := access.jwt_grant_id();
  o uuid := access.jwt_owner_id();
  n_conv int; n_turn int; n_fb int;
begin
  perform 1 from access.grant where id = g and owner_id = o and status = 'active' for update;
  if not found then
    return false;
  end if;
  update access.grant set status = 'revoked', revoked_at = now() where id = g and owner_id = o;
  insert into access.consent_record (owner_id, grant_id, kind, scope_version, notice_version, language, purpose, event)
    values (o, g, 'twin_chat', p_scope_version, p_notice_version, p_language, p_purpose, 'withdrawn');
  delete from twin.feedback_event
    where owner_id = o and (rater_grant_id = g or twin_turn_id in (select id from twin.twin_turn where owner_id = o and grant_id = g));
  get diagnostics n_fb = row_count;
  update twin.twin_turn
    set user_message = '', reply_text = '', rendered_prompt = '{}'::jsonb, expanded_query = null, claims = null,
        commitments = null, evidence_ids = '{}', erased_at = coalesce(erased_at, now())
    where owner_id = o and grant_id = g;
  get diagnostics n_turn = row_count;
  select count(*) into n_conv from twin.conversation where owner_id = o and grant_id = g;
  insert into access.erasure_tombstone (owner_id, grant_id, conversations, turns, feedback) values (o, g, n_conv, n_turn, n_fb);
  return true;
end $$;

-- Today's turn counts for the abuse caps (spec §12 item 10): the caller's own Grant's turns, and every
-- turn of the caller's Owner (Owner and Grantees together). Counts only; paused turns do not count.
-- Security definer because a Grantee reads only its own turns.
create function twin.turns_today(p_day_start timestamptz)
returns table (grant_turns int, owner_turns int)
language sql stable security definer set search_path = '' as $$
  select (count(*) filter (where t.grant_id is not distinct from access.jwt_grant_id()))::int, count(*)::int
  from twin.twin_turn t
  where t.owner_id = access.jwt_owner_id() and t.created_at >= p_day_start and t.guard_outcome <> 'paused'
$$;

revoke execute on function access.withdraw_grant(text, text, text, text), twin.turns_today(timestamptz) from public;
grant execute on function access.withdraw_grant(text, text, text, text), twin.turns_today(timestamptz) to authenticated, service_role;
