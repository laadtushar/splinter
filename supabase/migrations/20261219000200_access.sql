-- access.*: Grants and consent, plus the JWT helpers every RLS policy uses.
--
-- Claims (Supabase Auth, set server-side in `app_metadata`, never `user_metadata`, which a
-- user can edit themselves):
--   app_metadata.owner_id  uuid  the Owner whose Twin this session talks to. Always present.
--   app_metadata.grant_id  uuid  present only for a Grantee; absent for the Owner.
-- A session with a grant_id is a Grantee and is never treated as the Owner.

create function access.jwt_owner_id() returns uuid
language sql stable as $$
  select nullif(auth.jwt() -> 'app_metadata' ->> 'owner_id', '')::uuid
$$;

create function access.jwt_grant_id() returns uuid
language sql stable as $$
  select nullif(auth.jwt() -> 'app_metadata' ->> 'grant_id', '')::uuid
$$;

-- The calling session is the Owner `o` (not a Grantee of `o`'s Twin).
create function access.is_owner_of(o uuid) returns boolean
language sql stable as $$
  select o is not null and o = access.jwt_owner_id() and access.jwt_grant_id() is null
$$;

create table access.grant (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null,
  grantee_email_hash text not null,           -- the email itself lives in Supabase Auth
  grantee_pseudonym text not null,            -- so the name swap needs no key (#40)
  grantee_display_name text not null,
  facet_ids text[] not null,                  -- default at creation: the default Facet alone (`twin/grants.py`)
  status text not null default 'invited' check (status in ('invited', 'active', 'revoked')),
  created_at timestamptz not null default now(),
  revoked_at timestamptz,
  unique (id, owner_id),
  unique (owner_id, grantee_email_hash)
);                                            -- no expiry column (#39)

-- The Facets of the calling Grantee's active Grant, or null when the session is not an active
-- Grantee of the Owner in its own claims. Security definer so policies on other tables can ask
-- without a Grantee needing read access to the grant table; it reads only the caller's row.
create function access.active_grant_facets() returns text[]
language sql stable security definer set search_path = '' as $$
  select g.facet_ids from access.grant g
  where g.id = access.jwt_grant_id() and g.owner_id = access.jwt_owner_id() and g.status = 'active'
$$;

create table access.consent_record (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null,
  grant_id uuid,
  kind text not null check (kind in ('twin_chat')),
  scope_version text not null,
  notice_version text not null,
  language text not null,
  purpose text not null,
  event text not null check (event in ('agreed', 'withdrawn')),
  at timestamptz not null default now(),
  conversation_id uuid,
  foreign key (grant_id, owner_id) references access.grant (id, owner_id)
);

create function access.consent_record_append_only() returns trigger
language plpgsql as $$
begin
  raise exception 'access.consent_record is append-only' using errcode = '42501';
end $$;
create trigger consent_record_append_only before update or delete on access.consent_record
  for each row execute function access.consent_record_append_only();

alter table access.grant enable row level security;
alter table access.consent_record enable row level security;

create policy owner_all on access.grant for all to authenticated
  using (access.is_owner_of(owner_id)) with check (access.is_owner_of(owner_id));
create policy grantee_reads_own on access.grant for select to authenticated
  using (id = access.jwt_grant_id() and owner_id = access.jwt_owner_id());

create policy owner_read on access.consent_record for select to authenticated
  using (access.is_owner_of(owner_id));
create policy owner_append on access.consent_record for insert to authenticated
  with check (access.is_owner_of(owner_id));
create policy grantee_reads_own on access.consent_record for select to authenticated
  using (grant_id = access.jwt_grant_id() and owner_id = access.jwt_owner_id());

grant select, insert, update, delete on access.grant to authenticated;
grant select, insert on access.consent_record to authenticated;
grant all on access.grant, access.consent_record to service_role;
grant execute on all functions in schema access to authenticated, service_role;
