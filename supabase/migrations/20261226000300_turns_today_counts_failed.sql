-- A request that failed after a paid model call now counts toward the daily caps. `twin.turns_today` counted `twin.twin_turn`
-- only, which holds finished turns, so a caller whose requests kept failing was never capped and could spend the month's
-- ceiling in one day.
--
--   1. twin.failed_turn.replay: a failed eval replay stays out of the caps, as a replayed turn does.
--   2. twin.charge_failed_turn takes it, and keeps it only for the Owner: a Grantee cannot mark a failure as not counting.
--   3. twin.turns_today adds the day's failed turns to both counts. Everything else is as in
--      20261221000100_rating_sessions.sql and 20261223000100_failed_turn_cost.sql.

alter table twin.failed_turn add column replay boolean not null default false;

drop function twin.charge_failed_turn(uuid, jsonb);
create function twin.charge_failed_turn(p_conversation uuid, p_usage jsonb, p_replay boolean default false)
returns boolean
language plpgsql security definer set search_path = '' as $$
begin
  insert into twin.failed_turn (conversation_id, owner_id, grant_id, usage, replay)
    select c.id, c.owner_id, access.jwt_grant_id(), p_usage, p_replay and access.is_owner_of(c.owner_id)
    from twin.conversation c
    where c.id = p_conversation and c.owner_id = access.jwt_owner_id()
      and (access.is_owner_of(c.owner_id) or c.grant_id = access.jwt_grant_id());
  return found;
end
$$;
revoke execute on function twin.charge_failed_turn(uuid, jsonb, boolean) from public;
grant execute on function twin.charge_failed_turn(uuid, jsonb, boolean) to authenticated, service_role;

create or replace function twin.turns_today(p_day_start timestamptz)
returns table (grant_turns int, owner_turns int)
language sql stable security definer set search_path = '' as $$
  select (count(*) filter (where t.grant_id is not distinct from access.jwt_grant_id()))::int, count(*)::int
  from (select owner_id, grant_id, created_at, replay from twin.twin_turn where guard_outcome <> 'paused'
        union all
        select owner_id, grant_id, created_at, replay from twin.failed_turn) t
  where t.owner_id = access.jwt_owner_id() and t.created_at >= p_day_start and not t.replay
    and (access.jwt_grant_id() is null or access.active_grant_facets() is not null)
$$;
