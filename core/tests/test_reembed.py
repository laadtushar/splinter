"""S9 acceptance 2: swapping the embedding model is a config change plus a re-embed job. The job is idempotent and
resumable, and it never leaves two models in one Owner's live index. Needs Postgres; fake embedders only."""

from __future__ import annotations

from dataclasses import replace

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")

from splinter.store.embedding import (  # noqa: E402
    IncompleteReembed,
    MixedEmbeddingModels,
    live_models,
    reembed,
    require_single_model,
    swap_embeddings,
)
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from splinter.twin.config import OwnerConfig  # noqa: E402

from pg_harness import claims  # noqa: E402
from twin_fixtures import CONFIG_DIR, OWNER_A, OWNER_B, FakeEmbedder, make_record  # noqa: E402


class FlakyEmbedder(FakeEmbedder):
    """Fails on call number `fail_at` (1-based), as a job killed part-way would."""

    def __init__(self, name, fail_at):
        super().__init__(name)
        self.n, self.fail_at = 0, fail_at

    def embed(self, texts, *, query):
        self.n += 1
        if self.n == self.fail_at:
            raise RuntimeError("killed")
        return super().embed(texts, query=query)


def load(conn, owner=OWNER_A, start=0, n=40):
    recs = [make_record(k, thread=f"Person-th{k // 10}aaaaa", text="a longer message " * 8 + str(k)) for k in range(start, start + n)]
    PostgresRecordStore(conn, owner).write_records(recs)
    return recs


def unit_models(conn, owner=OWNER_A):
    return dict(conn.execute("select coalesce(embed_model, '<none>'), count(*) from records.unit where owner_id = %s group by 1",
                             [owner]).fetchall())


def cfg(model, owner=OWNER_A):
    return replace(OwnerConfig.load(owner, config_dir=CONFIG_DIR), embed_model=model, embed_targets=("unit",))


def test_new_rows_during_a_re_embed_are_staged_not_written_live(conn):
    load(conn)
    reembed(conn, cfg("model-old"), embedder_factory=FakeEmbedder)
    load(conn, start=100, n=20)  # new Records arrive: their units have no vector yet
    assert "<none>" in unit_models(conn)
    out = reembed(conn, cfg("model-new"), embedder_factory=FakeEmbedder)
    assert set(live_models(conn, OWNER_A)) == {"model-old"}  # never two models live
    assert out["embedded"] == 0 and out["staged"] == sum(unit_models(conn).values())
    out = reembed(conn, cfg("model-new"), embedder_factory=FakeEmbedder, swap=True)
    assert out["staged"] == 0 and out["swapped"] > 0
    assert unit_models(conn) == {"model-new": sum(unit_models(conn).values())}  # every unit, the new ones too


def test_an_interrupted_re_embed_resumes_and_the_swap_waits_for_it(conn):
    load(conn)
    reembed(conn, cfg("model-old"), embedder_factory=FakeEmbedder)
    total = sum(unit_models(conn).values())
    from splinter.store.embedding import embed_pending

    with pytest.raises(RuntimeError, match="killed"):
        embed_pending(conn, OWNER_A, FlakyEmbedder("model-new", fail_at=2), batch_size=2)
    done = conn.execute("select count(*) from records.embedding_stage where embed_model = 'model-new'").fetchone()[0]
    assert 0 < done < total  # the first batch was committed
    snapshot = conn.execute("select id, embedding::text, embed_model from records.unit order by id").fetchall()
    with pytest.raises(IncompleteReembed):
        swap_embeddings(conn, OWNER_A, "model-new")
    assert conn.execute("select id, embedding::text, embed_model from records.unit order by id").fetchall() == snapshot

    resumed = reembed(conn, cfg("model-new"), embedder_factory=FakeEmbedder, swap=True)
    assert resumed["staged"] == total - done  # only what was missing
    assert resumed["live_models"] == {"model-new": total}


def test_the_job_is_idempotent(conn):
    load(conn)
    first = reembed(conn, cfg("model-a"), embedder_factory=FakeEmbedder, swap=True)
    again = reembed(conn, cfg("model-a"), embedder_factory=FakeEmbedder, swap=True)
    assert first["embedded"] > 0 and (again["embedded"], again["staged"], again["swapped"]) == (0, 0, 0)
    reembed(conn, cfg("model-b"), embedder_factory=FakeEmbedder, swap=True)
    again = reembed(conn, cfg("model-b"), embedder_factory=FakeEmbedder, swap=True)
    assert (again["embedded"], again["staged"], again["swapped"]) == (0, 0, 0)
    assert again["live_models"] == {"model-b": sum(unit_models(conn).values())}


def test_a_service_can_refuse_an_index_that_is_not_its_model(conn):
    load(conn)
    require_single_model(conn, OWNER_A, "model-new")  # an empty index passes
    reembed(conn, cfg("model-old"), embedder_factory=FakeEmbedder)
    reembed(conn, cfg("model-new"), embedder_factory=FakeEmbedder)  # staged, not swapped: config ahead of the index
    with pytest.raises(MixedEmbeddingModels, match="model-old"):
        require_single_model(conn, OWNER_A, "model-new")
    swap_embeddings(conn, OWNER_A, "model-new")
    require_single_model(conn, OWNER_A, "model-new")


def test_retrieval_compares_only_vectors_of_the_query_model(conn):
    """The store's dense leg filters on embed_model: before the swap a new-model query embedder finds no vector to
    compare (the keyword legs still answer), after it the new vectors are searched."""
    from datetime import datetime, timezone

    load(conn)
    reembed(conn, cfg("model-old"), embedder_factory=FakeEmbedder)
    reembed(conn, cfg("model-new"), embedder_factory=FakeEmbedder)
    as_of = datetime(2030, 1, 1, tzinfo=timezone.utc)
    query = "zzzz-no-keyword-match"
    new_store = PostgresRecordStore(conn, OWNER_A, embedder=FakeEmbedder("model-new"))
    assert new_store.retrieve(OwnerCaller(OWNER_A, claims(OWNER_A)), query, as_of, 5) == []  # no old-model vector is compared
    swap_embeddings(conn, OWNER_A, "model-new")
    assert len(new_store.retrieve(OwnerCaller(OWNER_A, claims(OWNER_A)), query, as_of, 5)) == 5


def test_a_re_embed_touches_only_its_owner(conn):
    load(conn, OWNER_A)
    load(conn, OWNER_B)
    reembed(conn, cfg("model-old", OWNER_B), embedder_factory=FakeEmbedder, swap=True)
    reembed(conn, cfg("model-new", OWNER_A), embedder_factory=FakeEmbedder, swap=True)
    assert set(live_models(conn, OWNER_B)) == {"model-old"} and set(live_models(conn, OWNER_A)) == {"model-new"}
