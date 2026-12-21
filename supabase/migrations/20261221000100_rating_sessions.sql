-- Rating sessions (laadtushar/splinter#146; preregistration Amendments 1, 1q, 1r): the blind trials of each rater and the
-- choices they save. No column here says which reply is real or which arm wrote it: the key file never reaches this database.
--
-- Who may do what, all by RLS and the JWT:
--  * a rater (a Grantee with an active Grant) reads only its own rows, and writes only through the two functions below,
--    which take its identity from the token. A saved rating cannot be changed or saved twice (no update or delete
--    privilege, primary key), and only the next unrated item in the file's order can be saved.
--  * the Owner loads trials (insert) and sees how far each rater is (twin.rating_progress: counts only), but reads no
--    saved choice, confidence or ranking until twin.rating_release holds the analysis commit. This keeps the registered
--    rule that nothing is looked at before the analysis code is committed. It is a procedure with a record, not a barrier:
--    the Owner administers the database (Amendment 1r item 1 states the same limit for the key).
--  * a withdrawal erases the rater's trials and ratings (access.withdraw_grant, below).

create table twin.rating_rater (
  owner_id uuid not null,
  rater_id text not null check (rater_id ~ '^[A-Za-z0-9_-]{1,40}$'),  -- the code of the trial file, never a name
  grant_id uuid not null,
  rater_group text not null check (rater_group in ('grantee', 'stranger')),
  key_sha256 text not null check (key_sha256 ~ '^[0-9a-f]{64}$'),
  texting_frequency smallint check (texting_frequency between 1 and 7),  -- Amendment 1 item 3
  ai_familiarity smallint check (ai_familiarity between 1 and 7),
  covariates_at timestamptz,
  loaded_at timestamptz not null default now(),
  primary key (owner_id, rater_id),
  unique (grant_id),
  unique (owner_id, rater_id, grant_id),
  foreign key (grant_id, owner_id) references access.grant (id, owner_id),
  check ((covariates_at is null) = (texting_frequency is null) and (covariates_at is null) = (ai_familiarity is null))
);

-- One ranking pool or forced-choice trial. `seq` is the order it is shown in: every ranking pool first, so that no opinion
-- trial is seen before the pool of its prompt (Amendment 1r item 4), then the trials in the file's order.
create table twin.rating_item (
  owner_id uuid not null,
  item_id text not null check (item_id ~ '^[A-Za-z0-9_-]{1,60}$'),  -- the file's trial_id or pool_id
  rater_id text not null,
  grant_id uuid not null,
  seq int not null check (seq >= 1),
  kind text not null check (kind in ('pool', 'trial')),
  session smallint not null check (session in (1, 2)),
  question text check (question in ('real', 'style')),
  prompt text not null,
  left_text text,
  right_text text,
  options jsonb,
  primary key (owner_id, item_id),
  unique (owner_id, rater_id, seq),
  foreign key (owner_id, rater_id, grant_id) references twin.rating_rater (owner_id, rater_id, grant_id) on delete cascade,
  check (case kind when 'trial' then question is not null and left_text is not null and right_text is not null and options is null
                   else question is null and left_text is null and right_text is null and jsonb_typeof(options) = 'array' end)
);

create table twin.rating_response (
  owner_id uuid not null,
  item_id text not null,
  choice text check (choice in ('left', 'right')),
  confidence smallint check (confidence between 1 and 5),
  ranking jsonb,
  created_at timestamptz not null default now(),
  primary key (owner_id, item_id),
  foreign key (owner_id, item_id) references twin.rating_item (owner_id, item_id) on delete cascade,
  check ((choice is null) = (confidence is null) and (choice is null) <> (ranking is null))
);

-- Written once, by the Owner, when the analysis script is committed; it opens the ratings to the Owner.
create table twin.rating_release (
  owner_id uuid primary key,
  analysis_commit text not null check (analysis_commit ~ '^[0-9a-f]{40}$'),
  released_at timestamptz not null default now()
);

alter table twin.rating_rater enable row level security;
alter table twin.rating_item enable row level security;
alter table twin.rating_response enable row level security;
alter table twin.rating_release enable row level security;

create policy owner_reads on twin.rating_rater for select to authenticated using (access.is_owner_of(owner_id));
create policy owner_loads on twin.rating_rater for insert to authenticated with check (access.is_owner_of(owner_id));
create policy grantee_reads_own on twin.rating_rater for select to authenticated
  using (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null);

create policy owner_reads on twin.rating_item for select to authenticated using (access.is_owner_of(owner_id));
create policy owner_loads on twin.rating_item for insert to authenticated with check (access.is_owner_of(owner_id));
create policy grantee_reads_own on twin.rating_item for select to authenticated
  using (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id() and access.active_grant_facets() is not null);

create policy owner_reads_after_release on twin.rating_response for select to authenticated
  using (access.is_owner_of(owner_id) and exists (select 1 from twin.rating_release r where r.owner_id = rating_response.owner_id));
create policy grantee_reads_own on twin.rating_response for select to authenticated
  using (owner_id = access.jwt_owner_id() and exists (  -- rating_item's own policy limits this to the caller's items
    select 1 from twin.rating_item i where i.owner_id = rating_response.owner_id and i.item_id = rating_response.item_id
      and i.grant_id = access.jwt_grant_id()));

create policy owner_reads on twin.rating_release for select to authenticated using (access.is_owner_of(owner_id));
create policy owner_releases on twin.rating_release for insert to authenticated with check (access.is_owner_of(owner_id));

grant select, insert on twin.rating_rater, twin.rating_item, twin.rating_release to authenticated;
grant select on twin.rating_response to authenticated;
grant all on twin.rating_rater, twin.rating_item, twin.rating_response, twin.rating_release to service_role;

-- How far each rater is, for the Owner: counts, never a choice.
create function twin.rating_progress()
returns table (rater_id text, rater_group text, done bigint, total bigint, covariates boolean)
language sql stable security definer set search_path = '' as $$
  select r.rater_id, r.rater_group, count(p.item_id), count(i.item_id), r.covariates_at is not null
  from twin.rating_rater r
  join twin.rating_item i on i.owner_id = r.owner_id and i.rater_id = r.rater_id
  left join twin.rating_response p on p.owner_id = i.owner_id and p.item_id = i.item_id
  where r.owner_id = access.jwt_owner_id() and access.is_owner_of(r.owner_id)
  group by r.owner_id, r.rater_id
  order by r.rater_id
$$;

-- The two covariate answers, once. Returns 'recorded', 'grant_inactive', 'not_assigned' or 'already_answered'.
create function twin.record_covariates(p_texting int, p_familiarity int)
returns text
language plpgsql security definer set search_path = '' as $$
declare
  r record;
begin
  if access.jwt_grant_id() is null or access.active_grant_facets() is null then
    return 'grant_inactive';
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

-- One rating: a trial takes a choice and a confidence, a pool a ranking of exactly its options. Returns 'recorded',
-- 'grant_inactive', 'not_assigned', 'not_found' (no such item of this rater), 'already_rated', 'covariates_first',
-- 'out_of_order' or 'invalid'.
create function twin.record_rating(p_item text, p_choice text, p_confidence int, p_ranking jsonb)
returns text
language plpgsql security definer set search_path = '' as $$
declare
  r record;
  i record;
begin
  if access.jwt_grant_id() is null or access.active_grant_facets() is null then
    return 'grant_inactive';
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

revoke execute on function twin.rating_progress(), twin.record_covariates(int, int), twin.record_rating(text, text, int, jsonb) from public;
grant execute on function twin.rating_progress(), twin.record_covariates(int, int), twin.record_rating(text, text, int, jsonb)
  to authenticated, service_role;

-- Withdrawal also erases the rater's trials and ratings (the scorer treats a withdrawn rater as absent). Everything else
-- in the function is as in 20261219001100_review_queue.sql.
create or replace function access.withdraw_grant(p_scope_version text, p_notice_version text, p_language text, p_purpose text)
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
  delete from twin.rating_rater where owner_id = o and grant_id = g;  -- cascades to its trials and ratings
  delete from twin.feedback_event
    where owner_id = o and (rater_grant_id = g or twin_turn_id in (select id from twin.twin_turn where owner_id = o and grant_id = g));
  get diagnostics n_fb = row_count;
  update twin.candidate
    set text = '', erased_at = coalesce(erased_at, now())
    where owner_id = o and twin_turn_id in (select id from twin.twin_turn where owner_id = o and grant_id = g);
  update twin.twin_turn
    set user_message = '', reply_text = '', rendered_prompt = '{}'::jsonb, expanded_query = null, claims = null,
        commitments = null, evidence_ids = '{}', erased_at = coalesce(erased_at, now())
    where owner_id = o and grant_id = g;
  get diagnostics n_turn = row_count;
  select count(*) into n_conv from twin.conversation where owner_id = o and grant_id = g;
  insert into access.erasure_tombstone (owner_id, grant_id, conversations, turns, feedback) values (o, g, n_conv, n_turn, n_fb);
  return true;
end $$;
