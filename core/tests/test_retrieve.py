"""S1 acceptance 2 and 3 (and the retrieval rules around them): `RecordStore.retrieve` on Postgres."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from pg_harness import claims  # noqa: E402
from splinter.eval.retrieval_bench import BM25, Record, build_units, rank_desc  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from splinter.ingestion.model import content_hash  # noqa: E402
from splinter.privacy.process import RecordOut  # noqa: E402

from twin_fixtures import FakeEmbedder, OWNER_A, OWNER_B, make_record  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
CALLER_A = OwnerCaller(OWNER_A, claims(OWNER_A))
FAR_FUTURE = datetime(2100, 1, 1, tzinfo=timezone.utc)
HINGLISH_QUERY = "doctor ke paas kab jaana hai?"
EXPANSION = "dentist appointment thursday tooth"
TARGET_TEXT = "dentist appointment thursday 4pm confirmed, tooth pain again"


def store_for(conn, owner=OWNER_A, embedder=None):
    return PostgresRecordStore(conn, owner, embedder=embedder)


def distractor_corpus(n_threads: int = 40):
    """One short thread per entry; every distractor shares common Hinglish function words with the
    query, the target shares none, so lexical overlap alone cannot find it."""
    recs = []
    for t in range(n_threads):
        thread = f"Person-{t:08d}"
        for j in range(3):
            recs.append(make_record(t * 10 + j, thread=thread, author="owner" if j % 2 == 0 else thread,
                                    text=f"ye batao ke paas kab jaana hai mall number {t}.{j}" if t != 17 or j != 1 else TARGET_TEXT))
    return recs


def test_hinglish_paraphrase_finds_its_target_where_plain_bm25_misses(conn):  # S1 acceptance 3
    recs = distractor_corpus()
    target = next(r for r in recs if r.text == TARGET_TEXT).content_hash
    emb = FakeEmbedder()
    store = store_for(conn, embedder=emb)
    store.write_records(recs)
    store.build_index(emb)

    # plain BM25 (the benchmark's own) over the same exchange units: the target scores zero, rank > 10
    by_order = [Record(r.content_hash.hex(), r.thread, r.author, r.text, n, r.event_date.timestamp()) for n, r in enumerate(recs)]
    units = build_units(by_order, "exchange")
    top = rank_desc(BM25([u.text for u in units]).scores(HINGLISH_QUERY), 10)
    assert not any(target.hex() in units[i].record_ids for i in top)

    # the hybrid with the expansion stub puts it in the top 10
    from twin_ask_fixtures import StubExpander
    expansion = StubExpander({HINGLISH_QUERY: EXPANSION}).expand(HINGLISH_QUERY).text
    got = store.retrieve(CALLER_A, f"{HINGLISH_QUERY} {expansion}", FAR_FUTURE, 10)
    assert len(got) == 10
    assert any(ln.record_id == target for u in got for ln in u.lines)


def test_returns_time_ordered_exchanges_with_the_speaker_named(conn):
    recs = [make_record(n, thread="Person-aaaaaaaa", text=f"lunch plan {n}", author="owner" if n % 2 else "Person-aaaaaaaa")
            for n in range(6)]
    emb = FakeEmbedder()
    store = store_for(conn, embedder=emb)
    store.write_records(recs)
    store.build_index(emb)
    got = store.retrieve(CALLER_A, "lunch plan", FAR_FUTURE, 5)
    assert got and [u.start_date for u in got] == sorted(u.start_date for u in got)
    lines = [ln for u in got for ln in u.lines]
    assert lines == sorted(lines, key=lambda ln: ln.event_date)
    assert {ln.author for ln in lines} == {"owner", "Person-aaaaaaaa"}


def test_empty_media_records_are_dropped_from_the_context(conn):
    recs = [make_record(0, thread="Person-aaaaaaaa", text="photo from the trip"),
            make_record(1, thread="Person-aaaaaaaa", text=""),
            make_record(2, thread="Person-aaaaaaaa", text="<Media omitted>"),
            make_record(3, thread="Person-aaaaaaaa", text="trip was great")]
    emb = FakeEmbedder()
    store = store_for(conn, embedder=emb)
    store.write_records(recs)
    store.build_index(emb)
    got = store.retrieve(CALLER_A, "trip photo", FAR_FUTURE, 5)
    assert [ln.text for u in got for ln in u.lines] == ["photo from the trip", "trip was great"]
    only_media = [make_record(10, thread="Person-bbbbbbbb", text=""), make_record(11, thread="Person-bbbbbbbb", text="<Media omitted>")]
    store.write_records(only_media)
    assert all(u.thread != "Person-bbbbbbbb" for u in store.retrieve(CALLER_A, "omitted", FAR_FUTURE, 5))


def test_another_owners_records_are_never_returned(conn):
    emb = FakeEmbedder()
    for owner, word in ((OWNER_A, "alpha"), (OWNER_B, "beta")):
        s = store_for(conn, owner, emb)
        s.write_records([make_record(n, thread="Person-aaaaaaaa", text=f"shared topic {word} {n}") for n in range(4)])
        s.build_index(emb)
    got = store_for(conn, embedder=emb).retrieve(CALLER_A, "shared topic alpha beta", FAR_FUTURE, 10)
    assert got and all("beta" not in ln.text for u in got for ln in u.lines)
    with pytest.raises(PermissionError):  # a caller of another Owner may not even ask this store
        store_for(conn, OWNER_B, emb).retrieve(CALLER_A, "shared", FAR_FUTURE, 3)


def test_naive_as_of_is_refused(conn):
    with pytest.raises(ValueError):
        store_for(conn).retrieve(CALLER_A, "x", datetime(2024, 1, 1), 3)


def test_the_query_embedding_only_searches_vectors_of_its_own_model(conn):
    recs = [make_record(n, thread="Person-aaaaaaaa", text=f"zzz{n}") for n in range(3)]
    old, new = FakeEmbedder("fake/old"), FakeEmbedder("fake/new")
    store = store_for(conn, embedder=old)
    store.write_records(recs)
    store.build_index(old)
    # no lexical overlap, so only the dense leg can answer; a different model id finds nothing
    assert store.retrieve(CALLER_A, "qqq", FAR_FUTURE, 3)
    assert store_for(conn, embedder=new).retrieve(CALLER_A, "qqq", FAR_FUTURE, 3) == []


# --- S1 acceptance 2: nothing dated at or after As-of is ever retrieved ---------------------------

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


BURST_EVERY = timedelta(days=6)


def dated_corpus(seed: int, bursts: int = 10) -> list[RecordOut]:
    """Three threads, each a run of bursts: six messages within about six hours, a new burst every
    six days. A burst is one multi-Record exchange, so an As-of date inside it straddles the unit;
    every Record shares words with every query, so the date filter is all that keeps later ones out."""
    rng = random.Random(seed)
    recs = []
    for t in range(3):
        thread = f"Person-{t:08d}"
        for b in range(bursts):
            for j in range(6):
                when = BASE + b * BURST_EVERY + timedelta(hours=j, minutes=t * 7 + rng.randint(0, 20))
                text = f"meeting plan note {t}.{b}.{j} about the budget"
                recs.append(RecordOut("whatsapp", when, "owner", thread, text, True, True,
                                      content_hash("whatsapp", thread, "owner", when, text)))
    return recs


AS_OF_MINUTES = st.one_of(
    st.integers(min_value=-3 * 24 * 60, max_value=64 * 24 * 60),
    st.builds(lambda b, m: b * 6 * 24 * 60 + m, st.integers(0, 9), st.integers(0, 7 * 60)),  # inside a burst
)


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(as_of_minutes=AS_OF_MINUTES, k=st.integers(min_value=1, max_value=12))
def test_records_dated_after_as_of_are_never_retrieved(conn, as_of_minutes, k):
    store = store_for(conn, embedder=FakeEmbedder())
    if conn.execute("select count(*) from records.record").fetchone()[0] == 0:  # the corpus is loaded once per database
        store.write_records(dated_corpus(1))
        store.build_index(FakeEmbedder())
    as_of = BASE + timedelta(minutes=as_of_minutes)
    got = store.retrieve(CALLER_A, "meeting plan budget", as_of, k)
    assert len(got) <= k
    for u in got:
        assert u.start_date < as_of
        assert all(ln.event_date < as_of for ln in u.lines)
    ids = [ln.record_id for u in got for ln in u.lines]
    if ids:  # cross-check against the stored dates, not the returned ones
        latest = conn.execute("select max(event_date) from records.record where id = any(%s)", [ids]).fetchone()[0]
        assert latest < as_of
    if as_of_minutes < 0:
        assert got == []


def test_the_property_test_is_not_vacuous_and_a_straddling_exchange_is_excluded(conn):
    store = store_for(conn, embedder=FakeEmbedder())
    store.write_records(dated_corpus(1))
    store.build_index(FakeEmbedder())
    as_of = BASE + 5 * BURST_EVERY + timedelta(hours=3)  # inside the sixth burst
    got = store.retrieve(CALLER_A, "meeting plan budget", as_of, 12)
    assert len(got) == 12
    straddling = [bytes(i) for (i,) in conn.execute(
        "select u.id from records.unit u where u.start_date < %s and exists (select 1 from records.record r where r.id = any(u.record_ids)"
        " and r.event_date >= %s)", [as_of, as_of])]
    assert straddling, "the corpus should hold an exchange spanning the As-of date"
    assert not {u.unit_id for u in got} & set(straddling)


def test_a_frozen_exchange_is_never_returned_even_when_only_text_search_finds_it(conn):
    """The index build clears a blocked exchange's vector; FTS and trigram search still read its
    text, so `retrieve` must drop it itself (spec §2: FrozenTestSet guards retrieval)."""
    from splinter.eval.testset import FrozenTestSet
    held = [make_record(n, thread="Person-bbbbbbbb", text=f"zebra crossing plan {n}",
                        author="owner" if n % 2 else "Person-bbbbbbbb") for n in range(2)]
    other = [make_record(10 + n, thread="Person-cccccccc", text=f"zebra crossing other {n}",
                         author="owner" if n % 2 else "Person-cccccccc") for n in range(2)]
    frozen = FrozenTestSet([held[1].content_hash])
    emb = FakeEmbedder()
    plain = store_for(conn, embedder=emb)
    plain.write_records(held + other)
    plain.build_index(emb, frozen=frozen)
    without = plain.retrieve(CALLER_A, "zebra crossing plan", FAR_FUTURE, 5)
    assert any(ln.record_id == held[1].content_hash for u in without for ln in u.lines)  # the leak this guards
    guarded = PostgresRecordStore(conn, OWNER_A, embedder=emb, frozen=frozen)
    got = guarded.retrieve(CALLER_A, "zebra crossing plan", FAR_FUTURE, 5)
    ids = {ln.record_id for u in got for ln in u.lines}
    assert not ids & {r.content_hash for r in held}
    assert ids & {r.content_hash for r in other}
