"""S0 acceptance 8: the weekly dump script, and a restore into a second throwaway database.
Needs Postgres plus pg_dump / pg_restore (skips with that reason without them)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402
from psycopg import sql  # noqa: E402
from psycopg.conninfo import conninfo_to_dict, make_conninfo  # noqa: E402

import pg_harness  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402

from twin_fixtures import OWNER_A, OWNER_B, FakeEmbedder, synthetic_records  # noqa: E402

SCRIPT = pg_harness.ROOT / "scripts" / "db_dump.sh"
WORKFLOW = pg_harness.ROOT / ".github" / "workflows" / "db-dump.yml"
PASSWORD = "hunter2-not-a-real-password"  # leak-guard: allow


@pytest.fixture()
def pg_tools(pg_server):
    tools = {t: pg_server.client_tool(t) for t in ("pg_dump", "pg_restore")}
    if not all(tools.values()):
        why = (f"pg_dump / pg_restore {pg_server.major} not found: install postgresql-client-{pg_server.major}"
               " or set SPLINTER_PG_BIN")
        if os.environ.get("SPLINTER_REQUIRE_DB"):
            pytest.fail(why)
        pytest.skip(why)
    return tools


def run_script(url: str | None, out: Path, pg_tools, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("SUPABASE_DB_URL", "DUMP_PASSPHRASE")}
    e["PATH"] = str(Path(pg_tools["pg_dump"]).parent) + os.pathsep + e["PATH"]
    if url:
        e["SUPABASE_DB_URL"] = url
    return subprocess.run(["bash", str(SCRIPT), str(out)], env=e | env, capture_output=True, text=True)


def with_password(url: str) -> tuple[str, str]:
    """(connection string, its password). A throwaway cluster uses trust auth and ignores the
    password; it only has to be a secret the script must not echo. A CI server keeps its own."""
    password = conninfo_to_dict(url).get("password") or PASSWORD
    return make_conninfo(url, password=password), password


def test_missing_secret_exits_with_a_clear_message_and_makes_nothing(tmp_path, pg_tools):
    r = run_script(None, tmp_path / "out", pg_tools)
    assert r.returncode == 2 and "SUPABASE_DB_URL is not set" in r.stderr
    assert not list((tmp_path / "out").glob("*")) if (tmp_path / "out").exists() else True


def test_dump_then_restore_into_a_fresh_database_reproduces_the_data(tmp_path, pg_server, pg_tools):
    src = pg_server.new_database()
    with psycopg.connect(src, autocommit=True) as c:
        for owner, seed in ((OWNER_A, 1), (OWNER_B, 2)):
            store = PostgresRecordStore(c, owner)
            store.write_records(synthetic_records(seed))
            store.build_index(FakeEmbedder())
        grant = c.execute("insert into access.grant (owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                          " values (%s, 'h', 'Person-zzzzzzzz', 'Friend', array['general'], 'active') returning id", [OWNER_A]).fetchone()[0]
        c.execute("insert into access.consent_record (owner_id, grant_id, kind, scope_version, notice_version, language, purpose, event)"
                  " values (%s, %s, 'twin_chat', 's1', 'n1', 'en', 'chat', 'agreed')", [OWNER_A, grant])
        before = snapshot(c)

    secret_url, password = with_password(src)
    r = run_script(secret_url, tmp_path / "dumps", pg_tools)
    assert r.returncode == 0, r.stderr
    assert password not in r.stdout + r.stderr and secret_url not in r.stdout + r.stderr
    (dump,) = (tmp_path / "dumps").glob("*.dump")

    # restore as documented in docs/ops/db-restore.md: new database, shim (Supabase's own roles
    # and auth schema), extensions only, then pg_restore
    name = "r_" + pg_harness.db_name(src)[2:]
    with psycopg.connect(pg_server.admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("create database {}").format(sql.Identifier(name)))
    dst = make_conninfo(pg_server.admin_url, dbname=name)
    with psycopg.connect(dst, autocommit=True) as c:
        c.execute(pg_harness.SHIM.read_text())
        create_extensions_only(c)
    restore = subprocess.run([pg_tools["pg_restore"], "--no-owner", "--exit-on-error", "--dbname", dst, str(dump)], capture_output=True, text=True)
    assert restore.returncode == 0, restore.stderr[-500:]
    with psycopg.connect(dst, autocommit=True) as c:
        assert snapshot(c) == before
        # policies came across too: a restored database still isolates Owners
        pg_harness.as_session(c, pg_harness.claims(OWNER_A))
        assert c.execute("select count(*) from records.record where owner_id = %s", [OWNER_B]).fetchone()[0] == 0
        assert c.execute("select count(*) from records.record").fetchone()[0] == len(synthetic_records(1))


def snapshot(c):
    out = {}
    for t, key in (("records.record", "id"), ("records.unit", "id"), ("access.grant", "id"), ("access.consent_record", "id")):
        out[t] = c.execute(f"select md5(string_agg(md5(x::text), '' order by {key})), count(*) from {t} x").fetchone()
    out["embedded"] = c.execute("select count(*) from records.unit where embedding is not null").fetchone()
    return out


def create_extensions_only(c):
    """What a new Supabase project already has: the extensions. The dump itself creates the schemas."""
    c.execute("create extension vector with schema extensions; create extension pg_trgm with schema extensions")


def test_encrypted_dump_when_a_passphrase_is_given(tmp_path, pg_server, pg_tools):
    if not shutil.which("gpg"):
        pytest.skip("gpg not installed")
    src = pg_server.new_database()
    r = run_script(src, tmp_path / "d", pg_tools, DUMP_PASSPHRASE="correct horse staple")  # leak-guard: allow
    assert r.returncode == 0, r.stderr
    assert not list((tmp_path / "d").glob("*.dump")) and len(list((tmp_path / "d").glob("*.dump.gpg"))) == 1
    assert "correct horse staple" not in r.stdout + r.stderr


def test_a_failing_dump_never_prints_the_url(tmp_path, pg_tools):
    bad = f"postgresql://postgres:{PASSWORD}@127.0.0.1:1/nope"  # nothing listens on port 1
    r = run_script(bad, tmp_path / "d", pg_tools)
    assert r.returncode == 1 and "pg_dump failed" in r.stderr
    assert PASSWORD not in r.stdout + r.stderr and bad not in r.stdout + r.stderr
    assert not list((tmp_path / "d").glob("*"))


def test_the_weekly_workflow_exists_with_a_schedule_and_names_missing_secrets():
    text = WORKFLOW.read_text()
    assert "schedule:" in text and "cron:" in text
    assert "SUPABASE_DB_URL" in text and "::error::No dump was made" in text
    assert "echo \"$SUPABASE_DB_URL\"" not in text and "set -x" not in text
