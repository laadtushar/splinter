"""S9 acceptance 2, second half: "Swapping the model is a config change plus a re-embed job; the retrieval contract tests
pass unchanged." Index with model X, re-embed and swap to model Y changing only the Owner config's embedding model, and the
S1 retrieval contract (test_retrieve.py) still holds: As-of exclusion, k results, the served rows' model, frozen exclusion."""

from __future__ import annotations

from datetime import timedelta

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")

from splinter.eval.testset import FrozenTestSet  # noqa: E402
from splinter.store.embedding import live_models, reembed, require_single_model  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402

from test_reembed import cfg  # noqa: E402
from test_retrieve import BASE, BURST_EVERY, CALLER_A, FAR_FUTURE, dated_corpus  # noqa: E402
from twin_fixtures import OWNER_A, FakeEmbedder  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
QUERY = "meeting plan budget"


def assert_retrieval_contract(conn, store, *, model, frozen_ids=frozenset()):
    """The S1 acceptance 2 assertions of test_retrieve.py, plus the model of the rows served and the frozen rule."""
    for as_of in (BASE - timedelta(days=1), BASE + 5 * BURST_EVERY + timedelta(hours=3), FAR_FUTURE):
        got = store.retrieve(CALLER_A, QUERY, as_of, 8)
        assert len(got) <= 8
        assert (len(got) == 8) == (as_of != BASE - timedelta(days=1))  # k results whenever anything is dated before As-of
        for u in got:
            assert u.start_date < as_of and all(ln.event_date < as_of for ln in u.lines)
        ids = [ln.record_id for u in got for ln in u.lines]
        assert not set(ids) & frozen_ids
        if ids:
            assert conn.execute("select max(event_date) from records.record where id = any(%s)", [ids]).fetchone()[0] < as_of
            served = {m for (m,) in conn.execute("select distinct embed_model from records.unit where record_ids && %s", [ids])}
            assert served == {model}
    assert store.retrieve(CALLER_A, QUERY, BASE - timedelta(days=1), 8) == []


def test_swapping_the_embedding_model_leaves_the_retrieval_contract_unchanged(conn):
    recs = list(dated_corpus(1))
    frozen_ids = {recs[4].content_hash, recs[40].content_hash}
    frozen = FrozenTestSet(sorted(frozen_ids))
    old, new = FakeEmbedder("fake/model-x"), FakeEmbedder("fake/model-y")

    before = PostgresRecordStore(conn, OWNER_A, embedder=old, frozen=frozen)
    before.write_records(recs)
    before.build_index(old, frozen=frozen)
    assert_retrieval_contract(conn, before, model="fake/model-x", frozen_ids=frozen_ids)

    # the swap: a config change (embed_model only) plus the re-embed job
    config = cfg("fake/model-y")
    assert config.embed_model == "fake/model-y" and config.embed_targets == ("unit",)
    out = reembed(conn, config, embedder_factory=lambda *a, **k: new, frozen=frozen, swap=True)
    assert set(out["live_models"]) == {"fake/model-y"} and set(live_models(conn, OWNER_A)) == {"fake/model-y"}
    require_single_model(conn, OWNER_A, "fake/model-y")

    after = PostgresRecordStore(conn, OWNER_A, embedder=new, frozen=frozen)
    assert_retrieval_contract(conn, after, model="fake/model-y", frozen_ids=frozen_ids)
    # the old model's query embedder now compares no vector (the dense leg is per model), yet the contract still holds
    assert_retrieval_contract(conn, PostgresRecordStore(conn, OWNER_A, embedder=old, frozen=frozen), model="fake/model-y", frozen_ids=frozen_ids)
