-- What a turn that failed had already spent (laadtushar/splinter#213, gap 3). `twin.twin_turn` holds finished turns only, so a
-- turn that failed after a paid model call left its cost nowhere and the monthly ceiling never saw it.
--
--   1. twin.failed_turn: one row per failed request that had paid for something. Token counts and costs only, never text,
--      so a withdrawal leaves it as it leaves the `usage` of the turns.
--   2. twin.charge_failed_turn(conversation, usage): the only way a row is written. Security definer so that a Grantee whose
--      Grant ended during the turn is still charged for it.
--   3. twin.month_spend adds these rows. Everything else in the function is as in 20261219001100_review_queue.sql.

create table twin.failed_turn (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null,
  owner_id uuid not null,
  grant_id uuid,                              -- the caller whose request failed; null for the Owner
  usage jsonb not null,                       -- as twin_turn.usage
  created_at timestamptz not null default now(),
  foreign key (conversation_id, owner_id) references twin.conversation (id, owner_id),
  foreign key (grant_id, owner_id) references access.grant (id, owner_id)
);
alter table twin.failed_turn enable row level security;
create policy owner_reads on twin.failed_turn for select to authenticated
  using (access.is_owner_of(owner_id));
create policy grantee_reads_own on twin.failed_turn for select to authenticated
  using (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null);
grant select on twin.failed_turn to authenticated;
grant all on twin.failed_turn to service_role;

-- True when the row was written: the conversation is the caller's own, or the caller is its Owner.
create function twin.charge_failed_turn(p_conversation uuid, p_usage jsonb)
returns boolean
language plpgsql security definer set search_path = '' as $$
begin
  insert into twin.failed_turn (conversation_id, owner_id, grant_id, usage)
    select c.id, c.owner_id, access.jwt_grant_id(), p_usage
    from twin.conversation c
    where c.id = p_conversation and c.owner_id = access.jwt_owner_id()
      and (access.is_owner_of(c.owner_id) or c.grant_id = access.jwt_grant_id());
  return found;
end
$$;
revoke execute on function twin.charge_failed_turn(uuid, jsonb) from public;
grant execute on function twin.charge_failed_turn(uuid, jsonb) to authenticated, service_role;

create or replace function twin.month_spend(p_from timestamptz, p_to timestamptz)
returns numeric
language sql stable security definer set search_path = '' as $$
  select coalesce((select sum((t.usage ->> 'cost_usd')::numeric)
                   from twin.twin_turn t
                   where t.owner_id = access.jwt_owner_id() and t.created_at >= p_from and t.created_at < p_to
                     and (access.is_owner_of(t.owner_id) or access.active_grant_facets() is not null)), 0)
       + coalesce((select sum((c.usage ->> 'cost_usd')::numeric)
                   from twin.candidate c
                   where c.owner_id = access.jwt_owner_id() and c.created_at >= p_from and c.created_at < p_to
                     and (access.is_owner_of(c.owner_id) or access.active_grant_facets() is not null)), 0)
       + coalesce((select sum((f.usage ->> 'cost_usd')::numeric)
                   from twin.failed_turn f
                   where f.owner_id = access.jwt_owner_id() and f.created_at >= p_from and f.created_at < p_to
                     and (access.is_owner_of(f.owner_id) or access.active_grant_facets() is not null)), 0)
$$;
