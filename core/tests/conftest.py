from __future__ import annotations

import os

import pytest

# psycopg is imported lazily so the tests that need no database run without the `db` extra.


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_pgvector_08: needs pgvector >= 0.8 (halfvec, hnsw.iterative_scan)")


@pytest.fixture(scope="session")
def pg_server():
    pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
    import pg_harness
    server, why = pg_harness.start_server()
    if server is None:
        if os.environ.get("SPLINTER_REQUIRE_DB"):  # CI's database job: a missing database is a failure, not a skip
            pytest.fail(f"SPLINTER_REQUIRE_DB is set but there is no database: {why}")
        pytest.skip(f"database tests skipped: {why}")
    yield server
    server.shutdown()


@pytest.fixture()
def db_url(pg_server, request):
    if request.node.get_closest_marker("needs_pgvector_08") and not pg_server.has_pgvector_08:
        if os.environ.get("SPLINTER_REQUIRE_DB"):
            pytest.fail(f"SPLINTER_REQUIRE_DB is set but pgvector is {pg_server.vector_version}, need >= 0.8")
        pytest.skip(f"needs pgvector >= 0.8 (halfvec, iterative scan); server has {pg_server.vector_version}")
    return pg_server.new_database()


@pytest.fixture()
def conn(db_url):
    import psycopg
    with psycopg.connect(db_url, autocommit=True) as c:
        yield c
