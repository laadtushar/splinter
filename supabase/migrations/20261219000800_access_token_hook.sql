-- Custom Access Token hook (spec #65, S4b): decides, each time Supabase Auth mints an access token, which
-- of the claims `access.*` and every RLS policy read (`app_metadata.owner_id`, `app_metadata.grant_id`) a
-- token carries. Enable it under Authentication > Hooks (docs/ops/supabase-setup.md, step 6).
--
-- Contract, from the Supabase docs (read 2026-12-19):
--   https://supabase.com/docs/guides/auth/auth-hooks/custom-access-token-hook
--     "The custom access token hook runs before a token is issued and allows you to add additional
--      claims based on the authentication method used." Input `event` has `user_id`, `claims` and
--      `authentication_method`; output is `{"claims": {...}}`; "Supabase Auth will check for these
--      claims after the hook is run and return an error if they are not present" (iss, aud, exp, iat,
--      sub, role, aal, session_id, email, phone, is_anonymous). So this hook only edits
--      `claims.app_metadata` and returns the rest of the event untouched.
--   https://supabase.com/docs/guides/auth/auth-hooks
--     "The function should take in a single argument -- the event of type JSONB -- and return a JSONB
--      object." It runs as `supabase_auth_admin` ("the Postgres role that is used by Supabase Auth to
--      make requests to your database"), which needs `execute` on the function, `usage` on the schema and
--      access to the tables it reads (RLS applies to it); the other roles must lose `execute`. "We
--      recommend that you do not use [security definer] and explicitly grant permissions to
--      `supabase_auth_admin`." Postgres hooks "have 2 seconds to complete processing". An error is
--      `{"error": {"http_code": ..., "message": ...}}`, but "403, 400 ... are treated as Internal Server
--      Errors and return a 500", so a refusal cannot be told apart from an outage; this hook never
--      returns one (see "Revoked or missing" below).
--
-- Who is who. Supabase Auth keeps `app_metadata` server-side (only the service role writes it). The
-- Owner's CLI (`python -m splinter.twin.grants`) writes `app_metadata.grantee_of = <owner uuid>` on a
-- Grantee's user and NEVER `owner_id`, because a token that carries `owner_id` and no `grant_id` is the
-- Owner (`access.is_owner_of`, `caller_from_claims`). This hook is the only thing that turns
-- `grantee_of` into `owner_id` + `grant_id`, and only for an active Grant, so a withdrawn Grantee's token
-- can never be mistaken for the Owner's. The Owner's own user has `owner_id` set directly and no
-- `grantee_of`; the hook leaves it alone.
--
-- Per token, for a user with `grantee_of`:
--   Grant `invited`  -> becomes `active` (the first sign-in is the acceptance); claims `owner_id`, `grant_id`.
--   Grant `active`   -> claims `owner_id`, `grant_id`.
--   Revoked or missing -> neither claim: the token is inert (the core answers 403 `forbidden`, RLS shows
--     nothing). Why not refuse the token: Postgres-hook errors reach the client as HTTP 500, which the web
--     app cannot tell from an outage, and a refused refresh may be retried in a loop; an inert token ends
--     access just as surely and the client can sign the user out on the 403.
-- `grant_id` is removed from every token first, so no value written into `app_metadata` by mistake can
-- grant anything. Tokens already issued keep working until they expire (docs/ops/supabase-setup.md).

-- The one definition of the email hash, shared with the Owner CLI (`splinter.twin.grants.email_hash`):
-- hex sha256 of the address with surrounding space, tab, CR and LF removed and lower-cased. ASCII
-- addresses only (the CLI refuses others), so SQL `lower` and Python `str.lower` agree.
create function access.email_hash(p_email text) returns text
language sql immutable strict parallel safe set search_path = '' as $$
  select encode(sha256(convert_to(lower(btrim(p_email, E' \t\r\n')), 'UTF8')), 'hex')
$$;

create function access.custom_access_token_hook(event jsonb) returns jsonb
language plpgsql set search_path = '' as $$
declare
  meta jsonb := coalesce(event #> '{claims,app_metadata}', '{}'::jsonb) - 'grant_id';
  o uuid;
  g record;
begin
  begin
    o := nullif(meta ->> 'grantee_of', '')::uuid;
  exception when invalid_text_representation then
    o := null;
    meta := meta - 'owner_id';           -- a malformed marker is a Grantee we cannot place: inert
  end;
  if o is null and not (meta ? 'grantee_of') then
    return jsonb_set(event, '{claims,app_metadata}', meta);   -- the Owner's user, or a stranger with no owner_id
  end if;

  meta := meta - 'owner_id';
  if o is not null then
    select id, status into g from access.grant
      where owner_id = o and grantee_email_hash = access.email_hash(event #>> '{claims,email}');
    if found and g.status = 'invited' then
      update access.grant set status = 'active' where id = g.id and status = 'invited';
      g.status := 'active';
    end if;
    if found and g.status = 'active' then
      meta := meta || jsonb_build_object('owner_id', o, 'grant_id', g.id);
    end if;
  end if;
  return jsonb_set(event, '{claims,app_metadata}', meta);
end $$;

-- Least privilege: the hook role reads four columns, may change only `status`, and only from invited
-- to active. Nobody else may call the hook.
revoke execute on function access.custom_access_token_hook(jsonb), access.email_hash(text)
  from public, anon, authenticated, service_role;
grant usage on schema access to supabase_auth_admin;
grant execute on function access.custom_access_token_hook(jsonb), access.email_hash(text) to supabase_auth_admin;
grant select (id, owner_id, grantee_email_hash, status), update (status) on access.grant to supabase_auth_admin;
create policy auth_hook_reads on access.grant for select to supabase_auth_admin using (true);
create policy auth_hook_activates on access.grant for update to supabase_auth_admin
  using (status = 'invited') with check (status = 'active');
