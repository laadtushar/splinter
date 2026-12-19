"""S1 acceptance 5: Records, exchange units and turns are reached only through `splinter/store`.
No other module in the package imports a database driver or opens a connection. Test helpers
(this directory, pg_harness) are exempt: they build throwaway databases."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "splinter"
DRIVERS = {"psycopg", "psycopg2", "psycopg_pool", "asyncpg", "sqlalchemy", "pg8000", "sqlite3", "peewee", "databases"}


def violations(root: Path, allowed_dir: str = "store") -> list[str]:
    found = []
    for path in sorted(root.rglob("*.py")):
        if path.relative_to(root).parts[0] == allowed_dir:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "connect":
                found.append(f"{path.relative_to(root)}:{node.lineno} calls .{node.func.attr}(...)")
            found += [f"{path.relative_to(root)}:{node.lineno} imports {n}" for n in names if n.split(".")[0] in DRIVERS]
    return found


def test_only_the_store_package_opens_database_connections():
    assert violations(PACKAGE) == []


def test_the_store_is_where_the_connection_is_opened():
    assert any("psycopg" in p.read_text() for p in (PACKAGE / "store").glob("*.py"))


def test_the_scan_catches_planted_violations(tmp_path):
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "ok.py").write_text("import psycopg\n")
    (tmp_path / "twin").mkdir()
    (tmp_path / "twin" / "bad.py").write_text("import psycopg\nfrom psycopg import Connection\nc = psycopg.connect('x')\n")
    (tmp_path / "twin" / "bad2.py").write_text("import sqlalchemy\nengine = sqlalchemy.create_engine('x')\n")
    hits = violations(tmp_path)
    assert len(hits) == 4 and not any("ok.py" in h for h in hits)
