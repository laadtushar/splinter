-- The closing question on memory (preregistration Amendment 2k item 5). A Grantee's trials hold replies to their own messages,
-- so with the look-up question (20261222000100) they are also asked how often they remembered the real reply. A stranger's
-- texts are not from their chats, so a stranger is not asked. One submit saves both, in the same row, which opens to the Owner
-- only with twin.rating_release, and a withdrawal erases it with the rest.
-- The column is nullable: a stranger has no answer. The function, not the table, requires one of a Grantee and refuses one of a
-- stranger. `p_remembered` has a default, so the previous service's one-argument call still saves a stranger's closing; a
-- Grantee's is refused ('invalid') until the service that sends both answers is deployed.

alter table twin.rating_closing add column remembered text check (remembered in ('never', 'few', 'half', 'most'));

-- Dropped, not replaced: a second argument would otherwise make a second function, and a one-argument call would be ambiguous.
drop function twin.record_closing(boolean);

-- As in 20261226000100_rating_closes_at_release.sql, plus `p_remembered`.
create function twin.record_closing(p_looked_up boolean, p_remembered text default null) returns text
language plpgsql security definer set search_path = '' as $$
declare
  r record;
begin
  if access.active_grant_kind() is null then
    return 'grant_inactive';
  end if;
  if twin.notice_missing() then
    return 'notice_first';
  end if;
  if twin.rating_closed() then
    return 'rating_closed';
  end if;
  select * into r from twin.rating_rater where grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() for update;
  if not found then
    return 'not_assigned';
  end if;
  if exists (select 1 from twin.rating_closing c where c.owner_id = r.owner_id and c.rater_id = r.rater_id) then
    return 'already_answered';
  end if;
  if twin.seen_pending(r.owner_id, r.rater_id) is not null or exists (
      select 1 from twin.rating_item i where i.owner_id = r.owner_id and i.rater_id = r.rater_id
        and not exists (select 1 from twin.rating_response p where p.owner_id = i.owner_id and p.item_id = i.item_id)) then
    return 'out_of_order';
  end if;
  if p_looked_up is null or (r.rater_group = 'grantee') <> (p_remembered is not null) or p_remembered not in ('never', 'few', 'half', 'most') then
    return 'invalid';
  end if;
  insert into twin.rating_closing (owner_id, rater_id, looked_up, remembered) values (r.owner_id, r.rater_id, p_looked_up, p_remembered);
  return 'recorded';
end $$;

revoke execute on function twin.record_closing(boolean, text) from public;
grant execute on function twin.record_closing(boolean, text) to authenticated, service_role;
