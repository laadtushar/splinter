"""S0 acceptance 6: hnsw.iterative_scan = relaxed_order from the migration, and a selective Facet
filter still returns k rows. Needs Postgres with pgvector >= 0.8 (halfvec, iterative scan);
without it these skip with that reason."""

from __future__ import annotations

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import numpy as np  # noqa: E402
import psycopg  # noqa: E402
from psycopg.conninfo import make_conninfo  # noqa: E402

from pg_harness import as_session, claims  # noqa: E402
from twin_fixtures import OWNER_A  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08

GRANT = "00000000-0000-4000-8000-0000000000a1"


def lit(v) -> str:
    return "[" + ",".join(f"{x:.6g}" for x in v) + "]"


def test_relaxed_order_is_set_by_the_migration_for_new_sessions(db_url):
    with psycopg.connect(db_url) as fresh:  # a brand-new session, not the one that ran the migration
        assert fresh.execute("show hnsw.iterative_scan").fetchone()[0] == "relaxed_order"
    with psycopg.connect(db_url) as fresh:
        fresh.execute("set role service_role")
        assert fresh.execute("show hnsw.iterative_scan").fetchone()[0] == "relaxed_order"


def test_a_selective_facet_filter_still_returns_k_rows(db_url):
    rng = np.random.default_rng(7)
    n, rare, k = 3000, 60, 10  # a Grantee holds a Facet that is 2% of the unit table
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                  " values (%s, %s, 'h', 'Person-zzzzzzzz', 'F', array['rare'], 'active')", [GRANT, OWNER_A])
        with c.cursor() as cur:
            for i in range(n):
                v = rng.standard_normal(1024).astype(np.float32)
                v /= np.linalg.norm(v)
                facet = "rare" if i < rare else "common"
                cur.execute("insert into records.record (id, owner_id, event_date, author, thread, text, source_kind, facet_id, quotable,"
                            " trainable, embedding, embed_model) values (%s, %s, now(), 'owner', 't', %s, 'w', %s, true, true, %s, 'm')",
                            [i.to_bytes(4, "big"), OWNER_A, f"row {i}", facet, lit(v)])
        c.execute("analyze records.record")
        query = lit(rng.standard_normal(1024))
        sql = ("select id from records.record where facet_id = 'rare' order by embedding <=> %s::extensions.halfvec limit %s")

        as_session(c, claims(OWNER_A, GRANT))
        c.execute("set search_path = public, extensions")  # what a Supabase session has, so `<=>` resolves
        # Force the HNSW index, the case that loses rows. At 3,000 rows the planner otherwise reads the
        # (owner_id, id) key under the RLS predicate and sorts, which is exact and proves nothing; with
        # sorting off, only the HNSW index can supply rows in distance order.
        c.execute("set enable_seqscan = off")
        c.execute("set enable_sort = off")
        plan = " ".join(r[0] for r in c.execute("explain " + sql, [query, k]))
        assert "record_embedding" in plan, plan
        assert len(c.execute(sql, [query, k]).fetchall()) == k

        c.execute("set hnsw.iterative_scan = off")  # the control: without iteration the filter starves the scan
        assert len(c.execute(sql, [query, k]).fetchall()) < k
