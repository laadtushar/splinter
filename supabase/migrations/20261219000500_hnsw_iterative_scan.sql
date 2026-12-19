-- A selective Facet filter (a Grantee who holds one small Facet) would otherwise leave an HNSW
-- scan with fewer than k rows once ef_search candidates are filtered away. relaxed_order keeps
-- scanning until k rows pass the filter (pgvector >= 0.8, which Supabase ships).
--
-- Set as a database setting, because Supabase does not let a migration set it per connection
-- pool and a role setting would miss the service role. It applies to new sessions; the retrieval
-- function (S1) also sets it per query so an old pooled session cannot leave it off.
-- If the platform refuses a database-level setting, warn rather than fail the migration: the
-- per-query setting in the retrieval function is the guarantee, this is a default.
do $$
begin
  execute format('alter database %I set hnsw.iterative_scan = %L', current_database(), 'relaxed_order');
exception when insufficient_privilege or undefined_object then
  raise warning 'hnsw.iterative_scan not set at database level (%); the retrieval function sets it per query', sqlerrm;
end $$;
