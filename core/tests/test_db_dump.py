"""S0 acceptance 8: the dump script, and a restore into a second throwaway database.
Needs Postgres plus pg_dump / pg_restore (skips with that reason without them)."""

from __future__ import annotations

import json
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
RUNBOOK = pg_harness.ROOT / "docs" / "runbooks" / "restore.md"
PASSWORD = "hunter2-not-a-real-password"  # leak-guard: allow


@pytest.fixture()
def pg_tools(pg_server):
    tools = {t: pg_server.client_tool(t) for t in ("pg_dump", "pg_restore", "psql")}
    if not all(tools.values()):
        why = (f"pg_dump / pg_restore / psql {pg_server.major} not found: install postgresql-client-{pg_server.major}"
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


TABLES = "select schemaname || '.' || tablename from pg_tables where schemaname in ('records', 'access', 'twin') order by 1"


def snapshot(c):
    """Every row of every table, without the vector columns a dump leaves out."""
    out = {}
    for (t,) in c.execute(TABLES).fetchall():
        if t != "records.embedding_stage":
            rows = c.execute(f"select md5((to_jsonb(x) - 'embedding' - 'embed_model')::text) from {t} x").fetchall()
            out[t] = sorted(h for (h,) in rows)
    return out


def restored(archive: Path, src: str, pg_server, pg_tools, tmp_path) -> str:
    """docs/ops/db-restore.md on a new database: the shim (Supabase's own roles and auth schema), the extensions only,
    then its commands."""
    name = "r_" + pg_harness.db_name(src)[2:]
    with psycopg.connect(pg_server.admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("create database {}").format(sql.Identifier(name)))
    dst = make_conninfo(pg_server.admin_url, dbname=name)
    with psycopg.connect(dst, autocommit=True) as c:
        c.execute(pg_harness.SHIM.read_text())
        create_extensions_only(c)
    subprocess.run(["tar", "-xzf", archive, "-C", tmp_path], check=True)
    for cmd in ([pg_tools["pg_restore"], "--no-owner", "--exit-on-error", "--dbname", dst, tmp_path / "db.dump"],
                [pg_tools["psql"], "-X", "-q", "-1", "-v", "ON_ERROR_STOP=1", "-d", dst, "-f", tmp_path / "records.sql"]):
        done = subprocess.run(cmd, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-500:]
    return dst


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
        # text that COPY has to escape, and a column a later migration adds
        c.execute("alter table records.record add column added_later text")
        c.execute("update records.record set added_later = %s where owner_id = %s", ["tab\there, line\nbreak, back\\slash, \\. and 🙂", OWNER_A])
        # limits a hosted database may set for every session: shorter than one pg_dump
        for limit in ("statement_timeout", "idle_in_transaction_session_timeout"):
            c.execute(sql.SQL("alter database {} set {} = '40ms'").format(sql.Identifier(pg_harness.db_name(src)), sql.Identifier(limit)))
        before = snapshot(c)
        assert before["records.unit"] and c.execute("select count(*) from records.unit where embedding is null").fetchone()[0] == 0

    secret_url, password = with_password(src)
    r = run_script(secret_url, tmp_path / "dumps", pg_tools)
    assert r.returncode == 0, r.stderr
    assert password not in r.stdout + r.stderr and secret_url not in r.stdout + r.stderr
    (archive,) = (tmp_path / "dumps").iterdir()
    assert archive.name.endswith(".tar.gz") and archive.stat().st_mode & 0o077 == 0

    with psycopg.connect(restored(archive, src, pg_server, pg_tools, tmp_path), autocommit=True) as c:
        assert snapshot(c) == before
        # the vectors were left out, and the embedding job computes them again
        assert c.execute("select count(*) from records.unit where embedding is not null").fetchone()[0] == 0
        PostgresRecordStore(c, OWNER_A).build_index(FakeEmbedder())
        assert c.execute("select count(*) from records.unit where owner_id = %s and embedding is null", [OWNER_A]).fetchone()[0] == 0
        # policies came across too: a restored database still isolates Owners
        pg_harness.as_session(c, pg_harness.claims(OWNER_A))
        assert c.execute("select count(*) from records.record where owner_id = %s", [OWNER_B]).fetchone()[0] == 0
        assert c.execute("select count(*) from records.record").fetchone()[0] == len(synthetic_records(1))


def test_what_a_restored_database_lacks_is_what_the_runbook_puts_back(tmp_path, pg_server, pg_tools):
    """docs/runbooks/restore.md, steps 3, 4 and 6: the runbook's own commands, and the three things a dump does not hold."""
    runbook = " ".join(RUNBOOK.read_text(encoding="utf-8").split())
    src = pg_server.new_database()
    with psycopg.connect(src, autocommit=True) as c:
        PostgresRecordStore(c, OWNER_A).write_records(synthetic_records(1))
        grant = c.execute("insert into access.grant (owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids)"
                          " values (%s, access.email_hash('friend@example.com'), 'Person-zzzzzzzz', 'Friend', array['general']) returning id",
                          [OWNER_A]).fetchone()[0]
    assert run_script(src, tmp_path / "dumps", pg_tools).returncode == 0
    (archive,) = (tmp_path / "dumps").iterdir()
    dst = restored(archive, src, pg_server, pg_tools, tmp_path)

    def one(query):
        with psycopg.connect(dst, autocommit=True) as c:  # a new session each time: database settings apply to new ones only
            return c.execute(query).fetchone()[0]

    # the same project, its data damaged: drop the three schemas and restore again, with the command as the runbook has it
    drop, options = "drop schema records, access, twin cascade", "--no-owner --dbname \"$NEW_DB_URL\" --clean --if-exists"
    assert drop in runbook and options in runbook
    with psycopg.connect(dst, autocommit=True) as c:
        c.execute(drop)
    for cmd in ([pg_tools["pg_restore"], "--no-owner", "--dbname", dst, "--clean", "--if-exists", tmp_path / "db.dump"],
                [pg_tools["psql"], "-X", "-q", "-1", "-v", "ON_ERROR_STOP=1", "-d", dst, "-f", tmp_path / "records.sql"]):
        done = subprocess.run(cmd, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-500:]
    assert one("select count(*) from records.record") == len(synthetic_records(1))
    unguarded = "select count(*) from pg_tables where schemaname in ('records','access','twin') and not rowsecurity"
    assert unguarded in runbook and one(unguarded) == 0

    # 6.1 the database setting is not in the dump
    setting = "alter database postgres set hnsw.iterative_scan = 'relaxed_order'"
    with psycopg.connect(dst, autocommit=True) as c:
        c.execute("select '[1,2]'::extensions.vector")  # loads the library that defines the setting
        assert c.execute("show hnsw.iterative_scan").fetchone()[0] != "relaxed_order"
        assert setting in runbook
        c.execute(setting.replace("database postgres", f'database "{pg_harness.db_name(dst)}"'))
    assert one("show hnsw.iterative_scan") == "relaxed_order"

    # 6.2 the service's role: made again with the statement of deploy/README.md, it reads nothing until it becomes the caller
    role = f"restore_probe_{pg_harness.db_name(dst)[-8:]}"
    made = "create role twin_core login noinherit password '<generate one>'; grant authenticated to twin_core;"
    assert made in (pg_harness.ROOT / "deploy" / "README.md").read_text(encoding="utf-8")
    with psycopg.connect(dst, autocommit=True) as c:
        c.execute(made.replace("twin_core", role).replace("<generate one>", PASSWORD))
    try:
        with psycopg.connect(dst, user=role, password=PASSWORD, autocommit=True) as c:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute("select count(*) from records.record")
            pg_harness.as_session(c, pg_harness.claims(OWNER_A))
            assert c.execute("select count(*) from records.record").fetchone()[0] == len(synthetic_records(1))
    finally:
        with psycopg.connect(dst, autocommit=True) as c:
            c.execute(f"drop role {role}")

    # 6.3 the hook function and its rights are in the dump; only its registration on the Auth page is not
    event = {"user_id": "00000000-0000-4000-8000-0000000000f1", "authentication_method": "otp",
             "claims": {"sub": "00000000-0000-4000-8000-0000000000f1", "role": "authenticated", "email": "friend@example.com", "app_metadata": {"grantee_of": OWNER_A}}}
    with psycopg.connect(dst, autocommit=True) as c:
        c.execute("set role supabase_auth_admin")
        out = c.execute("select access.custom_access_token_hook(%s)", [json.dumps(event)]).fetchone()[0]
    assert out["claims"]["app_metadata"]["grant_id"] == str(grant)


def create_extensions_only(c):
    """What a new Supabase project already has: the extensions. The dump itself creates the schemas."""
    c.execute("create extension vector with schema extensions; create extension pg_trgm with schema extensions")


def test_encrypted_dump_when_a_passphrase_is_given(tmp_path, pg_server, pg_tools):
    if not shutil.which("gpg"):
        pytest.skip("gpg not installed")
    src = pg_server.new_database()
    r = run_script(src, tmp_path / "d", pg_tools, DUMP_PASSPHRASE="correct horse staple")  # leak-guard: allow
    assert r.returncode == 0, r.stderr
    (archive,) = (tmp_path / "d").iterdir()
    assert archive.name.endswith(".tar.gz.gpg")
    assert "correct horse staple" not in r.stdout + r.stderr


def test_a_failing_dump_never_prints_the_url(tmp_path, pg_tools):
    bad = f"postgresql://postgres:{PASSWORD}@127.0.0.1:1/nope"  # nothing listens on port 1
    r = run_script(bad, tmp_path / "d", pg_tools)
    assert r.returncode == 1 and "the dump failed" in r.stderr
    assert PASSWORD not in r.stdout + r.stderr and bad not in r.stdout + r.stderr
    assert not list((tmp_path / "d").glob("*"))


def test_half_a_dump_is_no_dump(tmp_path, pg_server, pg_tools):
    """pg_dump works and the rows cannot be read: nothing is written, and the run fails."""
    src = pg_server.new_database()
    with psycopg.connect(src, autocommit=True) as c:
        c.execute("alter table records.unit rename to unit_moved")
    r = run_script(src, tmp_path / "d", pg_tools)
    assert r.returncode == 1 and not list((tmp_path / "d").iterdir())


def test_the_workflow_only_runs_when_a_private_repository_calls_it():
    text = WORKFLOW.read_text()
    assert "workflow_call:" in text and "schedule:" not in text and "workflow_dispatch" not in text
    assert text.index("--jq .private") < text.index("Dump and encrypt")
    assert "SUPABASE_DB_URL" in text and "::error::No dump was made" in text
    assert "echo \"$SUPABASE_DB_URL\"" not in text and "set -x" not in text
