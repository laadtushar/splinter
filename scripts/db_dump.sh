#!/usr/bin/env bash
# Weekly off-platform dump of the Twin's Postgres (spec §12 item 1: Supabase Free has no
# automatic backups). Dumps the records, access and twin schemas in pg_dump custom format.
#
#   SUPABASE_DB_URL=postgresql://... scripts/db_dump.sh OUT_DIR
#
# SUPABASE_DB_URL is a secret and is never printed: this script has no `set -x`, and any pg_dump
# message is shown with the URL replaced. With DUMP_PASSPHRASE set, the dump is encrypted
# (gpg, AES-256) and the plain file removed. Restore: docs/ops/db-restore.md.
set -euo pipefail

if [[ -z "${SUPABASE_DB_URL:-}" ]]; then
  echo "db_dump: SUPABASE_DB_URL is not set. Add the Supabase direct or session-pooler connection string as that secret; no dump was made." >&2
  exit 2
fi
out_dir="${1:?usage: db_dump.sh OUT_DIR}"
mkdir -p "$out_dir"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
file="$out_dir/splinter-$stamp.dump"
err="$(mktemp)"
trap 'rm -f "$err"' EXIT

if ! pg_dump --format=custom --no-owner \
      --schema=records --schema=access --schema=twin \
      --dbname="$SUPABASE_DB_URL" --file="$file" 2>"$err"; then
  rm -f "$file"
  echo "db_dump: pg_dump failed:" >&2
  msg="$(cat "$err")"
  echo "${msg//"$SUPABASE_DB_URL"/<SUPABASE_DB_URL>}" >&2
  exit 1
fi

if [[ -n "${DUMP_PASSPHRASE:-}" ]]; then
  gpg --batch --yes --quiet --pinentry-mode loopback --passphrase-fd 3 \
      --symmetric --cipher-algo AES256 --output "$file.gpg" "$file" 3<<<"$DUMP_PASSPHRASE"
  rm -f "$file"
  file="$file.gpg"
fi
echo "db_dump: wrote $(basename "$file") ($(wc -c <"$file") bytes)"
