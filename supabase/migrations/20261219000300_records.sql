-- records.*: pseudonymised Records, their exchange units, and staged re-embeddings.
-- Ids are content hashes (ingestion.model.content_hash). Two Owners can hold the same hash, so
-- the key is (owner_id, id).

create table records.record (
  id bytea not null,
  owner_id uuid not null,
  event_date timestamptz not null,
  author text not null,                       -- 'owner' or a Pseudonym
  thread text not null,
  text text not null,
  source_kind text not null,
  facet_id text not null,
  quotable boolean not null,
  trainable boolean not null,
  embedding extensions.halfvec(1024),
  embed_model text,
  fts tsvector generated always as (to_tsvector('simple', text)) stored,
  owner_correction boolean not null default false,
  created_at timestamptz not null default now(),
  primary key (owner_id, id),
  check ((embedding is null) = (embed_model is null))
);

create table records.unit (
  id bytea not null,                          -- sha256 of the member Record ids, in order
  owner_id uuid not null,
  record_ids bytea[] not null,
  start_date timestamptz not null,
  thread text not null,
  text text not null,
  embedding extensions.halfvec(1024),
  embed_model text,
  fts tsvector generated always as (to_tsvector('simple', text)) stored,
  primary key (owner_id, id),
  check ((embedding is null) = (embed_model is null))
);

-- A re-embedding under a different model id lands here and leaves the live column untouched
-- until the swap job moves it (core/src/splinter/store/embedding.py). Same dimension, since
-- the live columns are halfvec(1024).
create table records.embedding_stage (
  owner_id uuid not null,
  target text not null check (target in ('record', 'unit')),
  id bytea not null,
  embed_model text not null,
  embedding extensions.halfvec(1024) not null,
  primary key (owner_id, target, id, embed_model)
);

create index record_fts on records.record using gin (fts);
create index record_text_trgm on records.record using gin (text extensions.gin_trgm_ops);
create index record_thread on records.record (owner_id, thread, event_date);
create index record_embedding on records.record using hnsw (embedding extensions.halfvec_cosine_ops)
  with (m = 16, ef_construction = 64);

create index unit_fts on records.unit using gin (fts);
create index unit_text_trgm on records.unit using gin (text extensions.gin_trgm_ops);
create index unit_thread on records.unit (owner_id, thread, start_date);
create index unit_embedding on records.unit using hnsw (embedding extensions.halfvec_cosine_ops)
  with (m = 16, ef_construction = 64);

-- True when the calling session is an active Grantee of this unit's Owner and every Record of
-- the unit that exists lies in that Grant's Facets. Security definer because the Grantee's own
-- policy on records.record would hide exactly the Records that must veto a unit. It takes no
-- Owner or Facet arguments: both come from the caller's JWT, so it cannot be used to probe
-- another Owner's Records or Facets other than the caller's own Grant.
create function records.unit_visible_to_grantee(o uuid, ids bytea[]) returns boolean
language sql stable security definer set search_path = '' as $$
  select o = access.jwt_owner_id() and access.active_grant_facets() is not null and not exists (
    select 1 from records.record r
    where r.owner_id = o and r.id = any (ids)
      and not (r.facet_id = any (access.active_grant_facets()))
  )
$$;

alter table records.record enable row level security;
alter table records.unit enable row level security;
alter table records.embedding_stage enable row level security;

create policy owner_all on records.record for all to authenticated
  using (access.is_owner_of(owner_id)) with check (access.is_owner_of(owner_id));
-- These schemas must never be exposed through Supabase's Data API (PostgREST "Exposed schemas"):
-- only the Twin core reads them, with the caller's JWT, so every reply passes the claim and leak
-- checks. See docs/ops/supabase-setup.md.
-- Grantees: read only, only their Grant's Facets (ADR 0002: the database enforces it, before retrieval).
-- No insert/update/delete policy exists for them, so every write is refused.
create policy grantee_reads_facets on records.record for select to authenticated
  using (owner_id = access.jwt_owner_id() and facet_id = any (access.active_grant_facets()));

create policy owner_all on records.unit for all to authenticated
  using (access.is_owner_of(owner_id)) with check (access.is_owner_of(owner_id));
create policy grantee_reads_facets on records.unit for select to authenticated
  using (owner_id = access.jwt_owner_id() and records.unit_visible_to_grantee(owner_id, record_ids));

create policy owner_all on records.embedding_stage for all to authenticated
  using (access.is_owner_of(owner_id)) with check (access.is_owner_of(owner_id));

grant select, insert, update, delete on records.record, records.unit, records.embedding_stage to authenticated;
grant all on records.record, records.unit, records.embedding_stage to service_role;
grant execute on all functions in schema records to authenticated, service_role;
