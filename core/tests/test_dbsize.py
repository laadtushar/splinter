"""Database size check (spec #65 §12 item 2): sizes per schema, the threshold exit code, numbers only. Needs Postgres."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")

from splinter.store import dbsize  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402

from twin_fixtures import OWNER_A, FakeEmbedder, synthetic_records  # noqa: E402


@pytest.fixture()
def loaded(db_url, conn):
    store = PostgresRecordStore(conn, OWNER_A)
    store.write_records(synthetic_records(1))
    store.build_index(FakeEmbedder())
    return db_url


def run(db_url, monkeypatch, capsys, *args):
    monkeypatch.setenv("SPLINTER_ADMIN_DATABASE_URL", db_url)
    code = dbsize.main(list(args))
    return code, capsys.readouterr().out


def test_reports_positive_sizes_per_schema_after_a_load(loaded, monkeypatch, capsys):
    code, out = run(loaded, monkeypatch, capsys)
    r = json.loads(out)
    assert code == 0
    assert set(r["schema_bytes"]) == {"records", "access", "twin"}
    assert all(v > 0 for v in r["schema_bytes"].values())
    assert r["database_bytes"] >= sum(r["schema_bytes"].values()) > 0
    assert r["limit_bytes"] == 500 * 1024 * 1024 and r["threshold"] == 0.70
    assert r["used_fraction"] == pytest.approx(r["database_bytes"] / r["limit_bytes"], abs=1e-4)
    assert r["over_threshold"] is False


def test_exits_2_at_or_over_the_threshold_with_a_tiny_limit(loaded, monkeypatch, capsys):
    code, out = run(loaded, monkeypatch, capsys, "--limit-mb", "1")
    assert code == 2 and json.loads(out)["over_threshold"] is True


def test_threshold_is_configurable(loaded, monkeypatch, capsys):
    assert run(loaded, monkeypatch, capsys, "--threshold", "1")[0] == 0  # 500 MB limit, tiny database: under 100%
    code, out = run(loaded, monkeypatch, capsys, "--threshold", "0.0001")
    assert code == 2 and json.loads(out)["threshold"] == 0.0001


def test_bad_arguments_and_no_database_exit_2(monkeypatch, capsys):
    monkeypatch.delenv("SPLINTER_ADMIN_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert dbsize.main([]) == 2
    assert "SPLINTER_ADMIN_DATABASE_URL" in capsys.readouterr().err


def test_output_is_numbers_only_no_row_text(loaded, monkeypatch, capsys):
    _, out = run(loaded, monkeypatch, capsys)
    r = json.loads(out)

    def leaves(x):
        return [i for v in x.values() for i in leaves(v)] if isinstance(x, dict) else [x]

    assert all(isinstance(v, (int, float, bool)) for v in leaves(r))
    assert "synthetic message" not in out
