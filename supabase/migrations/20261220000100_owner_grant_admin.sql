-- Owner Grant page (spec #65 S4): the Owner lists, revokes and narrows Grants from the web, as the Owner's own JWT.
-- Creating a Grant is NOT here: it needs the Pseudonym key and the Supabase service-role key, which never reach the
-- server, so it stays in the Owner's laptop CLI (`python -m splinter.twin.grants create`).
--
-- Four functions, all `security invoker`: they run as the calling `authenticated` session, so the existing Owner-only
-- `owner_all` policy on access.grant and on records.record is the access rule, and a Grantee's token reads and changes
-- nothing even if a caller forgot the role check. Each also tests `access.is_owner_of`, so a Grantee is refused here
-- too. None returns the email hash or the Pseudonym: the list names the columns it returns.
--
-- 1. access.owner_grants()          the Owner's Grants: id, display name, status, dates, Facet ids.
-- 2. access.owner_facets()          the Facets the Owner's Records use, minus the reserved Vault name: what a Grant may name.
-- 3. access.owner_revoke_grant(id)  the same update as the CLI's revoke (status 'revoked', revoked_at = now()); the next
--                                   /v1/ask by that Grantee is 403 `grant_inactive`. It erases nothing: erasure of a
--                                   Grantee's Transcripts is the Grantee's own withdrawal (access.withdraw_grant).
-- 4. access.owner_set_grant_facets(id, facets)  replaces a Grant's Facets, narrowing or widening back. The new set must be
--                                   non-empty, hold no Vault name, and be a subset of the Owner's non-Vault Facets plus
--                                   what the Grant already holds (a Facet named at creation before it had Records stays
--                                   grantable). A revoked Grant is not changed. Takes effect on the Grantee's next query:
--                                   `access.active_grant_facets()` reads this row on every statement.
-- Results are codes, not exceptions, so a refusal is a normal answer: the core maps them to HTTP statuses.

create function access.owner_grants()
returns table (id uuid, display_name text, status text, created_at timestamptz, revoked_at timestamptz, facet_ids text[])
language sql stable security invoker set search_path = '' as $$
  select g.id, g.grantee_display_name, g.status, g.created_at, g.revoked_at, g.facet_ids
  from access.grant g
  where access.is_owner_of(g.owner_id) and g.owner_id = access.jwt_owner_id()
  order by g.created_at, g.id
$$;

create function access.owner_facets()
returns table (facet_id text)
language sql stable security invoker set search_path = '' as $$
  select distinct r.facet_id
  from records.record r
  where access.is_owner_of(r.owner_id) and r.owner_id = access.jwt_owner_id() and r.facet_id !~* '^\s*vault\s*$'
  order by 1
$$;

create function access.owner_revoke_grant(p_grant uuid)
returns text
language plpgsql security invoker set search_path = '' as $$
declare
  st text;
begin
  if not access.is_owner_of(access.jwt_owner_id()) then
    return 'not_found';
  end if;
  select g.status into st from access.grant g where g.id = p_grant and g.owner_id = access.jwt_owner_id() for update;
  if not found then
    return 'not_found';
  end if;
  if st = 'revoked' then
    return 'already_revoked';
  end if;
  update access.grant set status = 'revoked', revoked_at = now() where id = p_grant and owner_id = access.jwt_owner_id();
  return 'revoked';
end $$;

create function access.owner_set_grant_facets(p_grant uuid, p_facets text[])
returns text
language plpgsql security invoker set search_path = '' as $$
declare
  cur text[];
  st text;
  allowed text[];
  clean text[];
begin
  if not access.is_owner_of(access.jwt_owner_id()) then
    return 'not_found';
  end if;
  select g.facet_ids, g.status into cur, st from access.grant g where g.id = p_grant and g.owner_id = access.jwt_owner_id() for update;
  if not found then
    return 'not_found';
  end if;
  if st = 'revoked' then
    return 'revoked';
  end if;
  if p_facets is null or cardinality(p_facets) = 0 then
    return 'empty';
  end if;
  if exists (select 1 from unnest(p_facets) f where f is null or f ~ '^\s*$') then
    return 'unknown_facet';
  end if;
  if exists (select 1 from unnest(p_facets) f where f ~* '^\s*vault\s*$') then
    return 'vault';
  end if;
  allowed := array(select facet_id from access.owner_facets())
          || array(select f from unnest(cur) f where f !~* '^\s*vault\s*$');
  if exists (select 1 from unnest(p_facets) f where not (f = any (allowed))) then
    return 'unknown_facet';
  end if;
  clean := array(select s.f from (select t.f, min(t.o) as o from unnest(p_facets) with ordinality as t(f, o) group by t.f) s order by s.o);
  update access.grant set facet_ids = clean where id = p_grant and owner_id = access.jwt_owner_id();
  return 'ok';
end $$;

revoke execute on function access.owner_grants(), access.owner_facets(), access.owner_revoke_grant(uuid),
  access.owner_set_grant_facets(uuid, text[]) from public;
grant execute on function access.owner_grants(), access.owner_facets(), access.owner_revoke_grant(uuid),
  access.owner_set_grant_facets(uuid, text[]) to authenticated, service_role;
