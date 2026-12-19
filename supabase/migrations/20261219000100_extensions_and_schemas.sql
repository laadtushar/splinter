-- Twin v0 foundations (spec laadtushar/splinter#65, S0). Schemas and extensions.
--
-- Supabase provides the `extensions` schema, the `auth` schema (auth.jwt()), and the roles
-- `anon`, `authenticated` and `service_role`. This migration does not create them; the test
-- harness (core/tests/sql/supabase_shim.sql) mirrors them for a plain Postgres.
-- There is deliberately no Vault schema or table here (ADR 0002): the Vault stays on the
-- Owner's own machine and has no Grant path.

create schema if not exists extensions;
create extension if not exists vector with schema extensions;   -- pgvector >= 0.8 (halfvec, iterative scan)
create extension if not exists pg_trgm with schema extensions;

create schema if not exists records;
create schema if not exists access;
create schema if not exists twin;

grant usage on schema records, access, twin to authenticated, service_role;
