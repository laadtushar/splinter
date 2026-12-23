#!/usr/bin/env bash
# Off-platform dump of the Twin's Postgres (spec §12 item 1: Supabase Free has no automatic backups).
#
#   SUPABASE_DB_URL=postgresql://... scripts/db_dump.sh OUT_DIR
#
# Writes splinter-<time>.tar.gz with two files, both read from the same moment of the database:
#   db.dump      the records, access and twin schemas in pg_dump custom format, without the rows of the tables below
#   records.sql  the rows of records.record and records.unit, without their search vectors
# The vectors are left out because they are most of the size (about 4.5 KB of an encrypted dump for each row, against 0.1)
# and the embedding job computes them again after a restore; 30 daily dumps must fit a private repository's free storage.
#
# SUPABASE_DB_URL is a secret and is never printed: this script has no `set -x`, and any message of a
# client program is shown with the URL replaced. With DUMP_PASSPHRASE set, the dump is encrypted
# (gpg, AES-256) and the plain file removed. Restore: docs/ops/db-restore.md.
set -euo pipefail
umask 077

if [[ -z "${SUPABASE_DB_URL:-}" ]]; then
  echo "db_dump: SUPABASE_DB_URL is not set. Add the Supabase session-pooler connection string as that secret; no dump was made." >&2
  exit 2
fi
export SUPABASE_DB_URL
out_dir="${1:?usage: db_dump.sh OUT_DIR}"
mkdir -p "$out_dir"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
file="$out_dir/splinter-$stamp.tar.gz"
WORK="$(mktemp -d)"
export WORK
trap 'rm -rf "$WORK"' EXIT

# One transaction holds the snapshot that pg_dump reads too. row_security off makes a hidden row an error, not a gap.
# A table added later is dumped whole by pg_dump, and a column added later is copied, both without a change here.
psql -X -q -At -v ON_ERROR_STOP=1 -v records="$WORK/records.sql" --dbname="$SUPABASE_DB_URL" >/dev/null 2>"$WORK/err" <<'SQL' || true
begin isolation level repeatable read read only;
set local row_security = off;
set local statement_timeout = 0;  -- as pg_dump does for itself; Supabase's default is 2 minutes
set local idle_in_transaction_session_timeout = 0;
select pg_export_snapshot() as snapshot \gset
\setenv SNAPSHOT :snapshot
\! pg_dump --snapshot="$SNAPSHOT" --format=custom --no-owner --schema=records --schema=access --schema=twin --exclude-table-data=records.record --exclude-table-data=records.unit --exclude-table-data=records.embedding_stage --dbname="$SUPABASE_DB_URL" --file="$WORK/db.dump" 2>>"$WORK/err" && touch "$WORK/dumped"
select max(cols) filter (where table_name = 'record') as record_cols, max(cols) filter (where table_name = 'unit') as unit_cols
  from (select table_name, string_agg(quote_ident(column_name), ', ' order by ordinal_position) as cols
        from information_schema.columns
        where table_schema = 'records' and is_generated = 'NEVER' and column_name not in ('embedding', 'embed_model')
        group by table_name) t \gset
\o :records
\qecho 'copy records.record (' :record_cols ') from stdin;'
copy records.record (:record_cols) to stdout;
\qecho '\\.'
\qecho 'copy records.unit (' :unit_cols ') from stdin;'
copy records.unit (:unit_cols) to stdout;
\qecho '\\.'
\qecho '-- end of records'
\o
commit;
SQL
if [[ ! -e "$WORK/dumped" ]] || [[ "$(tail -n 1 "$WORK/records.sql" 2>/dev/null)" != "-- end of records" ]]; then
  echo "db_dump: the dump failed:" >&2
  msg="$(cat "$WORK/err")"
  echo "${msg//"$SUPABASE_DB_URL"/<SUPABASE_DB_URL>}" >&2
  exit 1
fi
tar -czf "$file" -C "$WORK" db.dump records.sql

if [[ -n "${DUMP_PASSPHRASE:-}" ]]; then
  gpg --batch --yes --quiet --pinentry-mode loopback --passphrase-fd 3 \
      --symmetric --cipher-algo AES256 --output "$file.gpg" "$file" 3<<<"$DUMP_PASSPHRASE"
  rm -f "$file"
  file="$file.gpg"
fi
echo "db_dump: wrote $(basename "$file") ($(wc -c <"$file") bytes)"
