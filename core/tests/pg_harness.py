"""Throwaway Postgres for the database tests.

Two ways to get a server, in this order:
  1. SPLINTER_TEST_DATABASE_URL: a server whose user may create databases and roles (CI's
     pgvector/pgvector:pg16 service container uses this).
  2. A private cluster started here from the PostgreSQL binaries (SPLINTER_PG_BIN, or the
     Debian/Ubuntu default /usr/lib/postgresql/*/bin, or PATH), run as `postgres` when root.
Each test gets its own empty database with the Supabase shim and every migration applied.

pgvector older than 0.8 has neither halfvec nor iterative scans. Then the migrations are
applied with halfvec swapped for vector, and the iterative-scan migration is skipped; tests
that depend on those two things skip with a reason (`needs_pgvector_08`).
"""

from __future__ import annotations

import glob
import os
import pwd
import re
import shutil
import socket
import subprocess
import tempfile
import uuid
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = ROOT / "supabase" / "migrations"
SHIM = Path(__file__).parent / "sql" / "supabase_shim.sql"
ITERATIVE_SCAN_MIGRATION = "hnsw_iterative_scan"


def find_pg_bin() -> Path | None:
    env = os.environ.get("SPLINTER_PG_BIN")
    if env:
        return Path(env)
    cands = sorted(glob.glob("/usr/lib/postgresql/*/bin"), reverse=True)
    for c in cands:
        if (Path(c) / "initdb").exists():
            return Path(c)
    found = shutil.which("initdb")
    return Path(found).parent if found else None


def _client_major(tool: Path) -> int | None:
    out = subprocess.run([str(tool), "--version"], capture_output=True, text=True).stdout
    m = re.search(r"\(PostgreSQL\)\s+(\d+)", out)
    return int(m.group(1)) if m else None


class Server:
    """A reachable Postgres server and a way to make fresh databases on it."""

    def __init__(self, admin_url: str, pg_bin: Path | None, stop=None):
        self.admin_url = admin_url
        self.pg_bin = pg_bin
        self._stop = stop
        with psycopg.connect(admin_url, autocommit=True) as c:
            self.vector_version = _vector_version(c)
            self.major = int(c.execute("show server_version_num").fetchone()[0]) // 10000

    def client_tool(self, name: str) -> str | None:
        """Path of a client program (pg_dump, pg_restore) of this server's major version, or None.
        A newer pg_dump writes settings an older server rejects on restore (pg 17+ emits
        `SET transaction_timeout`), so a dump test must use the server's own major."""
        dirs = [self.pg_bin, Path(f"/usr/lib/postgresql/{self.major}/bin")]
        found = shutil.which(name)
        if found:
            dirs.append(Path(found).parent)
        for d in dirs:
            if d and (d / name).exists() and _client_major(d / name) == self.major:
                return str(d / name)
        return None

    @property
    def has_pgvector_08(self) -> bool:
        return self.vector_version is not None and self.vector_version >= (0, 8)

    def new_database(self) -> str:
        """URL of a new empty database with the shim and all migrations applied."""
        name = "t_" + uuid.uuid4().hex[:12]
        with psycopg.connect(self.admin_url, autocommit=True) as c:
            c.execute(sql.SQL("create database {}").format(sql.Identifier(name)))
        url = make_conninfo(self.admin_url, dbname=name)
        with psycopg.connect(url, autocommit=True) as c:
            c.execute(SHIM.read_text())
            apply_migrations(c, halfvec_ok=self.has_pgvector_08)
        return url

    def shutdown(self) -> None:
        if self._stop:
            self._stop()


def _vector_version(conn) -> tuple[int, int] | None:
    row = conn.execute("select default_version from pg_available_extensions where name = 'vector'").fetchone()
    if not row:
        return None
    major, minor, *_ = (int(p) for p in re.findall(r"\d+", row[0]))
    return major, minor


def migration_files() -> list[Path]:
    return sorted(MIGRATIONS.glob("*.sql"))


def apply_migrations(conn, *, halfvec_ok: bool) -> None:
    for f in migration_files():
        text = f.read_text()
        if not halfvec_ok:
            if ITERATIVE_SCAN_MIGRATION in f.name:
                continue
            text = text.replace("halfvec", "vector")
        conn.execute(text)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server() -> tuple[Server | None, str]:
    """(server, "") or (None, reason it is unavailable)."""
    url = os.environ.get("SPLINTER_TEST_DATABASE_URL")
    if url:
        try:
            return Server(url, find_pg_bin()), ""
        except psycopg.Error as e:
            return None, f"SPLINTER_TEST_DATABASE_URL is set but not usable: {type(e).__name__}"
    pg_bin = find_pg_bin()
    if pg_bin is None:
        return None, "no database: set SPLINTER_TEST_DATABASE_URL or install PostgreSQL (initdb not found)"
    root = os.geteuid() == 0
    run_as = {}
    if root:
        try:
            pwd.getpwnam("postgres")
        except KeyError:
            return None, "running as root and there is no `postgres` user to run initdb as"
        run_as = {"user": "postgres"}
    tmp = Path(tempfile.mkdtemp(prefix="splinter-pg-"))
    if root:
        shutil.chown(tmp, user="postgres")
    data, sock = tmp / "data", tmp / "sock"
    sock.mkdir()
    if root:
        shutil.chown(sock, user="postgres")
    port = _free_port()
    try:
        subprocess.run([pg_bin / "initdb", "-D", data, "-U", "postgres", "-A", "trust", "-E", "UTF8"],
                       check=True, capture_output=True, **run_as)
        opts = f"-p {port} -k {sock} -c listen_addresses=127.0.0.1 -c fsync=off -c full_page_writes=off"
        subprocess.run([pg_bin / "pg_ctl", "-D", data, "-o", opts, "-l", tmp / "log", "-w", "start"],
                       check=True, capture_output=True, **run_as)
    except (subprocess.CalledProcessError, OSError) as e:
        shutil.rmtree(tmp, ignore_errors=True)
        detail = (e.stderr or b"").decode(errors="replace")[-300:] if isinstance(e, subprocess.CalledProcessError) else str(e)
        return None, f"could not start a throwaway cluster: {detail.strip()}"

    def stop():
        subprocess.run([pg_bin / "pg_ctl", "-D", data, "-m", "immediate", "stop"], capture_output=True, **run_as)
        shutil.rmtree(tmp, ignore_errors=True)

    return Server(f"postgresql://postgres@127.0.0.1:{port}/postgres", pg_bin, stop), ""


# --- acting as a Supabase session ------------------------------------------------------------

def claims(owner_id: str, grant_id: str | None = None) -> dict:
    meta = {"owner_id": owner_id} | ({"grant_id": grant_id} if grant_id else {})
    return {"role": "authenticated", "sub": str(uuid.uuid4()), "app_metadata": meta}


def as_session(conn, jwt_claims: dict | None, role: str = "authenticated") -> None:
    """Make `conn` behave like PostgREST would for this JWT: role switched, claims set for the session."""
    import json
    conn.execute("reset role")
    conn.execute("select set_config('request.jwt.claims', %s, false)", [json.dumps(jwt_claims or {})])
    conn.execute(sql.SQL("set role {}").format(sql.Identifier(role)))


def db_name(url: str) -> str:
    return conninfo_to_dict(url)["dbname"]
