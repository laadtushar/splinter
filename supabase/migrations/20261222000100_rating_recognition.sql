-- Recognition and look-up questions (preregistration Amendment 2g).
--  * After each H1t topic trial (question 'writing') is saved, the rater says whether they had seen either text before. It is
--    asked once the choice can no longer change, so it cannot steer it, and nothing else is saved until it is answered.
--  * After the last item, one closing question: whether they looked the study up while taking part. It lives in a table of its
--    own because the Owner reads twin.rating_rater at any time: like a choice, this answer opens only with twin.rating_release.
-- A withdrawal erases both (cascade from twin.rating_rater).

alter table twin.rating_response add column seen text check (seen in ('yes', 'no', 'unsure'));

create table twin.rating_closing (
  owner_id uuid not null,
  rater_id text not null,
  looked_up boolean not null,
  created_at timestamptz not null default now(),
  primary key (owner_id, rater_id),
  foreign key (owner_id, rater_id) references twin.rating_rater (owner_id, rater_id) on delete cascade
);
alter table twin.rating_closing enable row level security;
create policy owner_reads_after_release on twin.rating_closing for select to authenticated
  using (access.is_owner_of(owner_id) and exists (select 1 from twin.rating_release r where r.owner_id = rating_closing.owner_id));
create policy grantee_reads_own on twin.rating_closing for select to authenticated
  using (owner_id = access.jwt_owner_id() and exists (  -- rating_rater's own policy limits this to the caller's row
    select 1 from twin.rating_rater r where r.owner_id = rating_closing.owner_id and r.rater_id = rating_closing.rater_id
      and r.grant_id = access.jwt_grant_id()));
grant select on twin.rating_closing to authenticated;
grant all on twin.rating_closing to service_role;

-- The rater's saved topic trial whose recognition question is unanswered, or null. Security invoker: a direct call sees
-- what the caller's policies show; inside the definer functions below it sees the rater's rows.
create function twin.seen_pending(p_owner uuid, p_rater text) returns text
language sql stable security invoker set search_path = '' as $$
  select i.item_id from twin.rating_item i join twin.rating_response p on p.owner_id = i.owner_id and p.item_id = i.item_id
  where i.owner_id = p_owner and i.rater_id = p_rater and i.question = 'writing' and p.seen is null
  order by i.seq limit 1
$$;

-- As in 20261221000100_rating_sessions.sql, plus 'seen_first': the last topic trial still waits for its recognition answer.
create or replace function twin.record_rating(p_item text, p_choice text, p_confidence int, p_ranking jsonb)
returns text
language plpgsql security definer set search_path = '' as $$
declare
  r record;
  i record;
begin
  if access.active_grant_kind() is null then
    return 'grant_inactive';
  end if;
  if twin.notice_missing() then
    return 'notice_first';
  end if;
  select * into r from twin.rating_rater where grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() for update;
  if not found then
    return 'not_assigned';
  end if;
  select * into i from twin.rating_item where owner_id = r.owner_id and rater_id = r.rater_id and item_id = p_item;
  if not found then
    return 'not_found';
  end if;
  if exists (select 1 from twin.rating_response where owner_id = r.owner_id and item_id = p_item) then
    return 'already_rated';
  end if;
  if r.covariates_at is null then
    return 'covariates_first';
  end if;
  if twin.seen_pending(r.owner_id, r.rater_id) is not null then
    return 'seen_first';
  end if;
  if exists (select 1 from twin.rating_item e where e.owner_id = r.owner_id and e.rater_id = r.rater_id and e.seq < i.seq
             and not exists (select 1 from twin.rating_response p where p.owner_id = e.owner_id and p.item_id = e.item_id)) then
    return 'out_of_order';
  end if;
  if i.kind = 'trial' then
    if p_ranking is not null or p_choice is null or p_choice not in ('left', 'right') or p_confidence is null
       or p_confidence not between 1 and 5 then
      return 'invalid';
    end if;
  elsif p_choice is not null or p_confidence is not null or p_ranking is null or jsonb_typeof(p_ranking) <> 'array'
        or (select array_agg(x order by x) from jsonb_array_elements_text(p_ranking) x)
           is distinct from (select array_agg(o ->> 'option_id' order by o ->> 'option_id') from jsonb_array_elements(i.options) o) then
    return 'invalid';
  end if;
  insert into twin.rating_response (owner_id, item_id, choice, confidence, ranking)
    values (r.owner_id, p_item, p_choice, p_confidence, p_ranking);
  return 'recorded';
end $$;

-- The recognition answer of a saved topic trial, once. Returns 'recorded', 'grant_inactive', 'notice_first', 'not_assigned',
-- 'not_found' (no such saved topic trial of this rater), 'already_answered' or 'invalid'.
create function twin.record_seen(p_item text, p_seen text) returns text
language plpgsql security definer set search_path = '' as $$
declare
  r record;
  cur record;
begin
  if access.active_grant_kind() is null then
    return 'grant_inactive';
  end if;
  if twin.notice_missing() then
    return 'notice_first';
  end if;
  select * into r from twin.rating_rater where grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() for update;
  if not found then
    return 'not_assigned';
  end if;
  select p.seen into cur from twin.rating_response p join twin.rating_item i on i.owner_id = p.owner_id and i.item_id = p.item_id
    where p.owner_id = r.owner_id and i.rater_id = r.rater_id and i.item_id = p_item and i.question = 'writing';
  if not found then
    return 'not_found';
  end if;
  if cur.seen is not null then
    return 'already_answered';
  end if;
  if p_seen is null or p_seen not in ('yes', 'no', 'unsure') then
    return 'invalid';
  end if;
  update twin.rating_response set seen = p_seen where owner_id = r.owner_id and item_id = p_item;
  return 'recorded';
end $$;

-- The closing answer, once, after every item and recognition question. Returns 'recorded', 'grant_inactive', 'notice_first',
-- 'not_assigned', 'already_answered', 'out_of_order' (something is still unanswered) or 'invalid'.
create function twin.record_closing(p_looked_up boolean) returns text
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
  if p_looked_up is null then
    return 'invalid';
  end if;
  insert into twin.rating_closing (owner_id, rater_id, looked_up) values (r.owner_id, r.rater_id, p_looked_up);
  return 'recorded';
end $$;

revoke execute on function twin.seen_pending(uuid, text), twin.record_seen(text, text), twin.record_closing(boolean) from public;
grant execute on function twin.seen_pending(uuid, text), twin.record_seen(text, text), twin.record_closing(boolean) to authenticated, service_role;
