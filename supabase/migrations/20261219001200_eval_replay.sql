-- S9 eval replay (spec #65 S9): frozen-set items replayed through the live Twin path as the Owner are marked, so
-- they are kept apart from real traffic. No new table (the replay results live in a private output directory, next
-- to the frozen manifest), so no new policy: `twin_turn` keeps its Owner-only `owner_all` policy and grants.
--
-- 1. twin.twin_turn.replay: true only for a turn the eval runner wrote (`AskService.ask(..., replay=True)`, Owner
--    callers only; /v1/ask never sets it). The review queue (S7) and the preference export (S8) leave such turns out.
-- 2. twin.turns_today: replayed turns no longer count toward the daily caps, so a replay run of hundreds of items
--    cannot pause the Owner's Grantees (`owner_daily_turns`). Otherwise as in 20261219000700_friend_gate.sql.
--    `twin.month_spend` is unchanged on purpose: a replay is real spend and counts toward the Owner's ceiling.

alter table twin.twin_turn add column replay boolean not null default false;
comment on column twin.twin_turn.replay is
  'S9: written by the eval replay runner (frozen-set item, Owner caller). Not Grantee traffic; never in the review queue, the preference export or the daily caps; its cost counts toward the month.';

create or replace function twin.turns_today(p_day_start timestamptz)
returns table (grant_turns int, owner_turns int)
language sql stable security definer set search_path = '' as $$
  select (count(*) filter (where t.grant_id is not distinct from access.jwt_grant_id()))::int, count(*)::int
  from twin.twin_turn t
  where t.owner_id = access.jwt_owner_id() and t.created_at >= p_day_start and t.guard_outcome <> 'paused'
    and not t.replay
$$;

revoke execute on function twin.turns_today(timestamptz) from public;
grant execute on function twin.turns_today(timestamptz) to authenticated, service_role;
