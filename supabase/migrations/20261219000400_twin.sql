-- twin.*: conversations, turns, feedback, failure log (spec §4.3, §4.4, §4.6).
-- Written by the Twin core with the service role; the Owner may read them. A Grantee reads none
-- of these directly (a turn holds the rendered prompt, which can carry Records outside their
-- Facets); the core answers a Grantee through /v1/ask.

create table twin.conversation (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null,
  grant_id uuid,                              -- null for the Owner
  started_at timestamptz not null default now(),
  notice_version text not null,
  language text not null,
  agreed_at timestamptz,
  style_pool_id text,
  as_of timestamptz not null,
  unique (id, owner_id),
  foreign key (grant_id, owner_id) references access.grant (id, owner_id)
);

create table twin.twin_turn (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null,
  owner_id uuid not null,
  grant_id uuid,
  turn_index int not null,
  user_message text not null,
  as_of timestamptz not null,
  rendered_prompt jsonb not null,
  template_sha text not null,
  evidence_ids bytea[] not null default '{}',
  expanded_query text,
  claims jsonb,
  commitments jsonb,
  claim_check jsonb,
  regenerations int not null default 0,
  guard_outcome text not null check (guard_outcome in ('ok', 'regenerated', 'dodged', 'refused', 'paused')),
  leak_flags jsonb not null default '[]',     -- kind, record_ids, outcome; never text
  reply_text text not null,
  model_id text not null,
  step_down boolean not null default false,
  params jsonb not null,
  candidate_ids uuid[],
  sampling_probability real not null default 1.0,
  style_pool_id text,
  usage jsonb not null,
  created_at timestamptz not null default now(),
  erased_at timestamptz,
  unique (id, owner_id),
  unique (conversation_id, turn_index),
  foreign key (conversation_id, owner_id) references twin.conversation (id, owner_id),
  foreign key (grant_id, owner_id) references access.grant (id, owner_id)
);

create table twin.feedback_event (
  id uuid primary key default gen_random_uuid(),
  twin_turn_id uuid not null,
  owner_id uuid not null,
  kind text not null check (kind in ('rewrite', 'thumb', 'pick', 'decision')),
  rater_role text not null check (rater_role in ('owner', 'grantee')),
  rater_grant_id uuid,
  consent_scope_version text not null,
  notice_version text not null,
  thumb text check (thumb in ('up', 'down')),
  thumb_reason text check (thumb_reason in ('not_like_him', 'wrong_fact', 'off')),
  pick_position int,
  chosen_candidate_id uuid,
  rewrite_text text,
  rewrite_tag text check (rewrite_tag in ('style', 'fact', 'judgement')),
  edit_distance int,
  edit_class text,
  decision_prompt_id text,
  decision_answer jsonb,
  created_at timestamptz not null default now(),
  revoked_at timestamptz,
  foreign key (twin_turn_id, owner_id) references twin.twin_turn (id, owner_id),
  foreign key (rater_grant_id, owner_id) references access.grant (id, owner_id)
);

create table twin.failure_log (
  id uuid primary key default gen_random_uuid(),
  twin_turn_id uuid not null,
  owner_id uuid not null,
  kind text not null,
  record_ids bytea[] not null default '{}',
  outcome text not null,                      -- no text, ever (#53)
  at timestamptz not null default now(),
  foreign key (twin_turn_id, owner_id) references twin.twin_turn (id, owner_id)
);

alter table twin.conversation enable row level security;
alter table twin.twin_turn enable row level security;
alter table twin.feedback_event enable row level security;
alter table twin.failure_log enable row level security;

create policy owner_all on twin.conversation for all to authenticated
  using (access.is_owner_of(owner_id)) with check (access.is_owner_of(owner_id));
create policy owner_all on twin.twin_turn for all to authenticated
  using (access.is_owner_of(owner_id)) with check (access.is_owner_of(owner_id));
create policy owner_all on twin.feedback_event for all to authenticated
  using (access.is_owner_of(owner_id)) with check (access.is_owner_of(owner_id));
create policy owner_all on twin.failure_log for all to authenticated
  using (access.is_owner_of(owner_id)) with check (access.is_owner_of(owner_id));

grant select, insert, update, delete on all tables in schema twin to authenticated;
grant all on all tables in schema twin to service_role;
