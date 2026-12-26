-- Rating closes at release. Once twin.rating_release holds the analysis commit the Owner may read the ratings, so an answer
-- saved after that could follow a look at the results, and two exports of one study would differ. Every function that saves a
-- rater's answer now returns 'rating_closed' for that Owner. A rater still reads its own rows, and can still withdraw.

-- True once the caller's Owner has released the ratings. Security definer: a rater has no policy on twin.rating_release.
create function twin.rating_closed() returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (select 1 from twin.rating_release r where r.owner_id = access.jwt_owner_id())
$$;
revoke execute on function twin.rating_closed() from public;
grant execute on function twin.rating_closed() to authenticated, service_role;

-- The four functions below are as in 20261221000100_rating_sessions.sql (covariates) and 20261222000100_rating_recognition.sql,
-- plus the check.

create or replace function twin.record_covariates(p_texting int, p_familiarity int)
returns text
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
  if p_texting is null or p_familiarity is null or p_texting not between 1 and 7 or p_familiarity not between 1 and 7 then
    raise exception 'invalid covariates' using errcode = '22023';
  end if;
  select * into r from twin.rating_rater where grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() for update;
  if not found then
    return 'not_assigned';
  end if;
  if r.covariates_at is not null then
    return 'already_answered';
  end if;
  update twin.rating_rater set texting_frequency = p_texting, ai_familiarity = p_familiarity, covariates_at = now()
    where owner_id = r.owner_id and rater_id = r.rater_id;
  return 'recorded';
end $$;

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
  if twin.rating_closed() then
    return 'rating_closed';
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

create or replace function twin.record_seen(p_item text, p_seen text) returns text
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
  if twin.rating_closed() then
    return 'rating_closed';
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

create or replace function twin.record_closing(p_looked_up boolean) returns text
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
  if p_looked_up is null then
    return 'invalid';
  end if;
  insert into twin.rating_closing (owner_id, rater_id, looked_up) values (r.owner_id, r.rater_id, p_looked_up);
  return 'recorded';
end $$;
