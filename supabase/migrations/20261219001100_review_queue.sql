-- Owner review queue (spec #65, S7): pick-one-of-two candidates, rewrites with an Owner-correction Record, and
-- "what would you do" decisions. Everything here is the Owner's: the core writes it as the Owner's own JWT, so the
-- existing `owner_all` policies on twin.feedback_event and the new one on twin.candidate are the access rule, and
-- a Grantee reads or writes none of it. No function below is `security definer` except the two that already were
-- (month_spend, withdraw_grant), which are replaced in place with the extra lines S7 needs.
--
-- 1. twin.feedback_event
--    * a decision answers a vignette, not a turn, so `twin_turn_id` may be null, and only for kind 'decision';
--    * `correction_record_id`: the Owner-correction Record a `fact` rewrite wrote (spec §4.5);
--    * the Owner-only kinds carry their own required columns;
--    * one rewrite and one pick per turn, one decision per vignette, unless revoked (`revoked_at`).

alter table twin.feedback_event alter column twin_turn_id drop not null;
alter table twin.feedback_event add column correction_record_id bytea;

alter table twin.feedback_event
  add constraint feedback_event_decision_has_no_turn check ((kind = 'decision') = (twin_turn_id is null)),
  add constraint feedback_event_owner_only_kinds check (kind not in ('rewrite', 'pick', 'decision') or rater_role = 'owner'),
  add constraint feedback_event_rewrite_complete check (kind <> 'rewrite' or (
    rewrite_text is not null and rewrite_tag is not null and edit_distance >= 0 and edit_class is not null)),
  add constraint feedback_event_correction_only_for_fact check (
    correction_record_id is null or (kind = 'rewrite' and rewrite_tag = 'fact')),
  add constraint feedback_event_pick_complete check (kind <> 'pick' or (
    pick_position in (0, 1) and chosen_candidate_id is not null)),
  add constraint feedback_event_decision_complete check (kind <> 'decision' or (
    decision_prompt_id is not null and decision_answer is not null));

create unique index feedback_one_rewrite_per_turn on twin.feedback_event (twin_turn_id)
  where kind = 'rewrite' and revoked_at is null;
create unique index feedback_one_pick_per_turn on twin.feedback_event (twin_turn_id)
  where kind = 'pick' and revoked_at is null;
create unique index feedback_one_decision_per_vignette on twin.feedback_event (owner_id, decision_prompt_id)
  where kind = 'decision' and revoked_at is null;

-- 2. twin.candidate: the two replies of a sampled pair. 'shown' is the reply the Grantee (or the Owner) saw; the
--    'alternative' is the second generation. `twin_turn.candidate_ids` lists their ids in the order the Owner
--    reviews them (the position a pick records), which is not always shown-first. `status`: an alternative is
--    'pending' while its generation runs (the row is the claim that stops a second request paying for another),
--    'ready' once stored, 'discarded' when it could not be used (a Pseudonym that cannot be swapped, Vault wording,
--    a Commitment): kept, with its cost, so the turn is not generated again. `usage` carries the generation's
--    token counts and `cost_usd`, which `twin.month_spend` below adds to the month, so the second call is
--    in the ceiling like every other call. `meta` says what was not checked on the alternative.
create table twin.candidate (
  id uuid primary key default gen_random_uuid(),
  twin_turn_id uuid not null,
  owner_id uuid not null,
  source text not null check (source in ('shown', 'alternative')),
  status text not null check (status in ('pending', 'ready', 'discarded')),
  text text,
  model_id text,
  usage jsonb not null default '{}',
  meta jsonb not null default '{}',
  created_at timestamptz not null default now(),
  erased_at timestamptz,
  unique (id, owner_id),
  unique (twin_turn_id, source),
  foreign key (twin_turn_id, owner_id) references twin.twin_turn (id, owner_id)
);
alter table twin.candidate enable row level security;
create policy owner_all on twin.candidate for all to authenticated
  using (access.is_owner_of(owner_id)) with check (access.is_owner_of(owner_id));
grant select, insert, update, delete on twin.candidate to authenticated;
grant all on twin.candidate to service_role;

alter table twin.feedback_event
  add constraint feedback_event_chosen_candidate_fk foreign key (chosen_candidate_id, owner_id)
    references twin.candidate (id, owner_id);

-- 3. The Owner's month spend now includes the alternatives' generations (same Owner-wide, JWT-derived rule as
--    before: a Grantee reads only its own turns, but the ceiling is the Owner's).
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
$$;

-- 4. Withdrawal also empties the candidate texts of the Grantee's turns (the rows and their cost stay, as the
--    turns' do). Everything else in the function is as in 20261219000700_friend_gate.sql. An Owner-correction
--    Record a `fact` rewrite of such a turn wrote is the Owner's own text and stays; the rewrite event itself is
--    deleted with the rest of the Grantee's feedback by the existing statement.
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
