"""S0 acceptance 5 and 7: the freeze guard on the retrieval index, and the embedding job. Needs Postgres."""

from __future__ import annotations

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")

from splinter.eval.testset import FrozenTestSet  # noqa: E402
from splinter.store.embedding import FreezeNotLoaded, embed_pending, swap_embeddings  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402

from twin_fixtures import OWNER_A, OWNER_B, FakeEmbedder, make_record, synthetic_records  # noqa: E402

BOTH = ("record", "unit")


def embedded_ids(conn, table: str) -> set[bytes]:
    return {bytes(i) for (i,) in conn.execute(f"select id from {table} where embedding is not null")}


def loaded(conn, owner=OWNER_A):
    recs = [make_record(n, thread=f"Person-th{n // 10}aaaaa", text="a longer message " * 8 + str(n)) for n in range(40)]
    store = PostgresRecordStore(conn, owner)
    store.write_records(recs)
    return store, recs


def unit_members(conn) -> dict[bytes, list[bytes]]:
    return {bytes(i): [bytes(r) for r in ids] for i, ids in conn.execute("select id, record_ids from records.unit")}


# --- freeze guard -------------------------------------------------------------------------------

def test_frozen_records_and_their_exchange_neighbours_are_not_in_the_index(conn):
    store, recs = loaded(conn)
    units = unit_members(conn)
    test_item = recs[13].content_hash
    unit_of_item = next(u for u, ids in units.items() if test_item in ids)
    neighbours = [i for i in units[unit_of_item] if i != test_item]
    assert neighbours, "fixture should put the test item in an exchange with others"
    frozen = FrozenTestSet([test_item], context_ids=neighbours)

    report = store.build_index(FakeEmbedder(), frozen=frozen, targets=BOTH)

    in_index_records, in_index_units = embedded_ids(conn, "records.record"), embedded_ids(conn, "records.unit")
    assert test_item not in in_index_records and not set(neighbours) & in_index_records
    assert unit_of_item not in in_index_units
    assert in_index_units == set(units) - {unit_of_item}  # every other unit is embedded
    assert in_index_records == {r.content_hash for r in recs} - {test_item, *neighbours}
    assert report.blocked == 1 + len(neighbours) + 1


def test_a_unit_is_left_out_when_any_member_is_blocked_even_if_its_own_id_is_not_listed(conn):
    store, recs = loaded(conn)
    units = unit_members(conn)
    uid, ids = next((u, i) for u, i in units.items() if len(i) > 1)
    store.build_index(FakeEmbedder(), frozen=FrozenTestSet([], context_ids=[ids[-1]]))
    assert uid not in embedded_ids(conn, "records.unit")


def test_the_freeze_removes_embeddings_made_before_it(conn):
    store, recs = loaded(conn)
    store.build_index(FakeEmbedder(), targets=BOTH)
    assert len(embedded_ids(conn, "records.record")) == len(recs)
    report = store.build_index(FakeEmbedder(), frozen=FrozenTestSet([recs[0].content_hash]), targets=BOTH)
    assert recs[0].content_hash not in embedded_ids(conn, "records.record")
    assert report.cleared >= 2  # the Record and its unit
    assert conn.execute("select count(*) from records.record where embedding is null and embed_model is not null").fetchone()[0] == 0


def test_friend_mode_fails_closed_without_a_manifest(conn):
    store, _ = loaded(conn)
    with pytest.raises(FreezeNotLoaded):
        store.build_index(FakeEmbedder(), mode="friend")
    assert embedded_ids(conn, "records.unit") == set()
    store.build_index(FakeEmbedder(), mode="friend", frozen=FrozenTestSet([]))  # a loaded (even empty) manifest passes
    assert embedded_ids(conn, "records.unit")


def test_the_guard_works_on_the_real_synthetic_pipeline(conn):
    recs = synthetic_records(3)
    store = PostgresRecordStore(conn, OWNER_A)
    store.write_records(recs)
    frozen = FrozenTestSet([r.content_hash for r in recs[::25]])
    store.build_index(FakeEmbedder(), frozen=frozen, targets=BOTH)
    assert not {bytes(i).hex() for i in embedded_ids(conn, "records.record")} & frozen.ids
    for uid, ids in unit_members(conn).items():
        assert (uid in embedded_ids(conn, "records.unit")) == (not any(frozen.blocks(i) for i in ids))


# --- embedding job ------------------------------------------------------------------------------

def test_embed_model_is_written_on_every_embedded_row(conn):
    store, recs = loaded(conn)
    store.build_index(FakeEmbedder("fake/embed-v1"), targets=BOTH)
    models = conn.execute("select embed_model, count(*) from records.record group by 1").fetchall()
    assert models == [("fake/embed-v1", len(recs))]
    assert conn.execute("select count(*) from records.unit where embed_model is null or embedding is null").fetchone()[0] == 0


def test_the_default_target_is_exchange_units_only(conn):
    store, _ = loaded(conn)
    store.build_index(FakeEmbedder())
    assert embedded_ids(conn, "records.record") == set() and embedded_ids(conn, "records.unit")


def test_a_second_run_embeds_nothing_again(conn):
    store, _ = loaded(conn)
    first = store.build_index(FakeEmbedder(), targets=BOTH)
    second = store.build_index(FakeEmbedder(), targets=BOTH)
    assert first.embedded > 0 and (second.embedded, second.staged) == (0, 0)


def test_the_vectors_are_the_embedders_vectors(conn):
    store, recs = loaded(conn)
    store.build_index(FakeEmbedder(), targets=BOTH)
    text = conn.execute("select text from records.record where id = %s", [recs[3].content_hash]).fetchone()[0]
    expected = FakeEmbedder().embed([text], query=False)[0]
    got = conn.execute("select embedding::text from records.record where id = %s", [recs[3].content_hash]).fetchone()[0]
    values = [float(x) for x in got.strip("[]").split(",")]
    assert len(values) == 1024
    assert max(abs(a - b) for a, b in zip(values, expected)) < 1e-2  # halfvec keeps ~3 digits


def test_re_embedding_with_another_model_id_leaves_the_live_column_alone_until_the_swap(conn):
    store, recs = loaded(conn)
    store.build_index(FakeEmbedder("model-old"), targets=BOTH)
    snapshot = conn.execute("select id, embedding::text, embed_model from records.record order by id").fetchall()

    report = store.build_index(FakeEmbedder("model-new"), targets=BOTH)
    assert report.staged == len(recs) + len(unit_members(conn)) and report.embedded == 0
    assert conn.execute("select id, embedding::text, embed_model from records.record order by id").fetchall() == snapshot
    assert conn.execute("select count(*) from records.embedding_stage where embed_model = 'model-new'").fetchone()[0] == report.staged
    assert store.build_index(FakeEmbedder("model-new"), targets=BOTH).staged == 0  # resumable, no duplicates

    swapped = swap_embeddings(conn, OWNER_A, "model-new", targets=BOTH)
    assert swapped == report.staged
    assert conn.execute("select distinct embed_model from records.record").fetchall() == [("model-new",)]
    assert conn.execute("select distinct embed_model from records.unit").fetchall() == [("model-new",)]
    assert conn.execute("select count(*) from records.embedding_stage").fetchone()[0] == 0
    changed = conn.execute("select id, embedding::text from records.record order by id").fetchall()
    assert [c[1] for c in changed] != [s[1] for s in snapshot]


def test_the_swap_only_touches_the_named_owner(conn):
    store_a, _ = loaded(conn, OWNER_A)
    store_b, _ = loaded(conn, OWNER_B)
    for s in (store_a, store_b):
        s.build_index(FakeEmbedder("model-old"))
        s.build_index(FakeEmbedder("model-new"))
    swap_embeddings(conn, OWNER_A, "model-new")
    got = dict(conn.execute("select owner_id::text, min(embed_model) from records.unit group by 1").fetchall())
    assert got == {OWNER_A: "model-new", OWNER_B: "model-old"}


def test_wrong_dimension_is_refused(conn):
    store, _ = loaded(conn)
    with pytest.raises(ValueError, match="1024"):
        store.build_index(FakeEmbedder("small", dim=384))
    assert embedded_ids(conn, "records.unit") == set()


def test_records_embedded_for_owner_a_never_touch_owner_b(conn):
    store_a, _ = loaded(conn, OWNER_A)
    loaded(conn, OWNER_B)
    store_a.build_index(FakeEmbedder(), targets=BOTH)
    assert conn.execute("select count(*) from records.record where owner_id = %s and embedding is not null", [OWNER_B]).fetchone()[0] == 0


def test_the_job_takes_its_model_and_targets_from_the_owner_config(conn, tmp_path):
    from dataclasses import replace

    from splinter.store.embedding import run_embedding_job
    from splinter.twin.config import OwnerConfig

    from twin_fixtures import CONFIG_DIR, SYNTHETIC_B

    owner_b = SYNTHETIC_B  # the synthetic file whose targets are unit and record, whichever Owner the suite runs for
    cfg = OwnerConfig.load(owner_b, config_dir=CONFIG_DIR)
    loaded(conn, owner_b)
    seen = []
    factory = lambda model: seen.append(model) or FakeEmbedder(model)  # noqa: E731
    run_embedding_job(conn, replace(cfg, embed_model="BAAI/bge-m3"), embedder_factory=factory)
    assert seen == ["BAAI/bge-m3"]
    assert conn.execute("select distinct embed_model from records.record").fetchall() == [("BAAI/bge-m3",)]

    run_embedding_job(conn, replace(cfg, embed_model="other/model"), embedder_factory=factory)  # a config change only
    assert swap_embeddings(conn, owner_b, "other/model", targets=cfg.embed_targets) > 0
    assert conn.execute("select distinct embed_model from records.unit").fetchall() == [("other/model",)]

    with pytest.raises(ValueError, match="config says"):
        run_embedding_job(conn, cfg, embedder_factory=lambda m: FakeEmbedder("something-else"))
