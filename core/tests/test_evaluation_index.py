"""The evaluation index (preregistration §3 "Storage and guard" (4); `store.evaluation`) on Postgres.

The leak canaries: the live store never returns a frozen test item or its exchange neighbour, before or after any
As-of, by any leg, with or without an evaluation index built beside it; building the evaluation index writes nothing.
The replay path: the frozen exchange is returned only As-of after its last message, by text and by vector, to the
Owner only, and a memory-QA replay through the live pipeline retrieves its answer and says so.
Synthetic Records only, FakeAnthropic, fake embedders; no model, no network."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from pg_harness import claims  # noqa: E402
from splinter.eval import replay as rp  # noqa: E402
from splinter.eval.testset import FrozenTestSet, answerable_as_of  # noqa: E402
from splinter.ingestion.model import content_hash  # noqa: E402
from splinter.privacy.process import RecordOut  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.evaluation import EvaluationDatabase, EvaluationIndexRefused, EvaluationRecordStore, EvaluationVectors  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.caller import GrantCaller, OwnerCaller  # noqa: E402

from twin_fixtures import OWNER_A, FakeEmbedder  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
CALLER = OwnerCaller(OWNER_A, claims(OWNER_A))
GRANT = "00000000-0000-4000-8000-0000000000e1"
GRANTEE = GrantCaller(OWNER_A, GRANT, claims(OWNER_A, GRANT))
UTC = timezone.utc
HELD, OTHER = "Person-bbbbbbbb", "Person-cccccccc"
START = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
CANARY = "quokka lighthouse"  # words only the frozen exchange holds


def rec(thread, author, when, text) -> RecordOut:
    return RecordOut("whatsapp", when, author, thread, text, True, author == "owner", content_hash("whatsapp", thread, author, when, text))


def world():
    """A frozen exchange (a question, the Owner's answer: the test item, a reaction ten minutes later) and an ordinary
    exchange a day earlier in another thread."""
    prompt = rec(HELD, HELD, START, "where shall we meet on saturday")
    answer = rec(HELD, "owner", START + timedelta(minutes=5), f"at the {CANARY} by the old pier")
    reaction = rec(HELD, HELD, START + timedelta(minutes=10), "perfect see you there then")
    other = [rec(OTHER, OTHER, START - timedelta(days=1), "did you book the ferry for saturday"),
             rec(OTHER, "owner", START - timedelta(days=1, minutes=-3), "yes the ferry is booked for saturday morning")]
    frozen = FrozenTestSet([answer.content_hash], sha256="e" * 64, context_ids=[prompt.content_hash, reaction.content_hash])
    return [prompt, answer, reaction, *other], frozen, answer, reaction


class AliasEmbedder(FakeEmbedder):
    """FakeEmbedder, except that `alias` embeds as `target` does: a query no text-search leg can match whose vector is
    the frozen exchange's own, so only the dense leg can find it."""

    def __init__(self, alias: str, target: str, name: str = "fake/embed-v1"):
        super().__init__(name)
        self.alias, self.target = alias, target

    def embed(self, texts, *, query: bool):
        return super().embed([self.target if t == self.alias else t for t in texts], query=query)


@pytest.fixture()
def loaded(db_url):
    recs, frozen, answer, reaction = world()
    emb = FakeEmbedder()
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=emb)
        store.write_records(recs)
        store.build_index(emb, frozen=frozen)  # the live index: the frozen exchange has no vector
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                  " values (%s, %s, 'h' || %s, 'Person-rrrrrrrr', 'Pat', '{general}', 'active')", [GRANT, OWNER_A, GRANT])
    return db_url, frozen, answer, reaction


def ids_of(units) -> set[bytes]:
    return {ln.record_id for u in units for ln in u.lines}


def held_unit_text(conn) -> str:
    return conn.execute("select text from records.unit where thread = %s", [HELD]).fetchone()[0]


def eval_store(conn, frozen, embedder) -> EvaluationRecordStore:
    return EvaluationRecordStore(conn, OWNER_A, embedder=embedder, frozen=frozen,
                                 vectors=EvaluationVectors.build(conn, OWNER_A, CALLER, embedder, frozen))


def test_the_live_store_never_returns_the_frozen_exchange_at_any_as_of(loaded):
    db_url, frozen, answer, reaction = loaded
    with psycopg.connect(db_url, autocommit=True) as c:
        text = held_unit_text(c)
        live = PostgresRecordStore(c, OWNER_A, embedder=AliasEmbedder("zz alias zz", text), frozen=frozen)
        EvaluationVectors.build(c, OWNER_A, CALLER, FakeEmbedder(), frozen)  # an evaluation build beside it changes nothing
        for as_of in (START, answerable_as_of(answer.event_date, [reaction.event_date]), datetime(2100, 1, 1, tzinfo=UTC)):
            for q in (f"{CANARY} pier", "zz alias zz", text):  # text legs, the dense leg, and all three at once
                assert not ids_of(live.retrieve(CALLER, q, as_of, 8)) & ({answer.content_hash} | set(map(bytes.fromhex, frozen.context_ids)))
            assert live.load_records(CALLER, [answer.content_hash], as_of) == []


def test_building_the_evaluation_index_writes_nothing(loaded):
    db_url, frozen, *_ = loaded
    with psycopg.connect(db_url, autocommit=True) as c:
        before = c.execute("select id, embed_model, embedding::text from records.unit order by id").fetchall()
        stage = c.execute("select count(*) from records.embedding_stage").fetchone()
        vectors = EvaluationVectors.build(c, OWNER_A, CALLER, FakeEmbedder(), frozen)
        assert len(vectors.unit_ids) == 1  # the one blocked exchange, embedded in memory
        assert c.execute("select id, embed_model, embedding::text from records.unit order by id").fetchall() == before
        assert c.execute("select count(*) from records.embedding_stage").fetchone() == stage
        blocked = c.execute("select embedding from records.unit where id = %s", [vectors.unit_ids[0]]).fetchone()
        assert blocked == (None,)  # the live column keeps no vector for it


def test_the_evaluation_index_sees_the_frozen_exchange_only_as_of_after_its_last_message(loaded):
    db_url, frozen, answer, reaction = loaded
    as_of = answerable_as_of(answer.event_date, [reaction.event_date])
    with psycopg.connect(db_url, autocommit=True) as c:
        store = eval_store(c, frozen, FakeEmbedder())
        assert answer.content_hash in ids_of(store.retrieve(CALLER, f"{CANARY} pier", as_of, 8))
        for early in (answer.event_date, reaction.event_date, as_of - timedelta(microseconds=1)):  # the old As-of hid it
            assert answer.content_hash not in ids_of(store.retrieve(CALLER, f"{CANARY} pier", early, 8))
            assert store.reachable(CALLER, [answer.content_hash], early) == set()
        assert store.reachable(CALLER, [answer.content_hash], as_of) == {answer.content_hash}
        assert [ln.record_id for ln in store.load_records(CALLER, [answer.content_hash], as_of)] == [answer.content_hash]
        assert store.load_records(CALLER, [answer.content_hash], answer.event_date) == []  # strictly before As-of, as live


def test_the_evaluation_index_finds_the_frozen_exchange_by_vector_alone(loaded):
    db_url, frozen, answer, reaction = loaded
    as_of = answerable_as_of(answer.event_date, [reaction.event_date])
    with psycopg.connect(db_url, autocommit=True) as c:
        emb = AliasEmbedder("zz alias zz", held_unit_text(c))
        store = eval_store(c, frozen, emb)
        got = store.retrieve(CALLER, "zz alias zz", as_of, 1)
        assert ids_of(got) >= {answer.content_hash}  # distance 0 on the in-memory vector: the dense leg ranks it first
        assert answer.content_hash not in ids_of(store.retrieve(CALLER, "zz alias zz", answer.event_date, 8))


def test_the_evaluation_index_serves_the_owner_only_and_keeps_style_pools_clean(loaded):
    db_url, frozen, answer, reaction = loaded
    as_of = answerable_as_of(answer.event_date, [reaction.event_date])
    with psycopg.connect(db_url, autocommit=True) as c:
        store = eval_store(c, frozen, FakeEmbedder())
        for call in (lambda: store.retrieve(GRANTEE, CANARY, as_of, 8), lambda: store.load_records(GRANTEE, [answer.content_hash], as_of),
                     lambda: store.reachable(GRANTEE, [answer.content_hash], as_of),
                     lambda: EvaluationVectors.build(c, OWNER_A, GRANTEE, FakeEmbedder(), frozen)):
            with pytest.raises(EvaluationIndexRefused):
                call()
        with pytest.raises(EvaluationIndexRefused):
            EvaluationDatabase(db_url, caller=GRANTEE)
        pool = store.style_candidates(CALLER, datetime(2100, 1, 1, tzinfo=UTC), kinds=["whatsapp"], limit=50)
        assert answer.content_hash not in {s.line.record_id for s in pool}  # a test item never becomes a style example
        with pytest.raises(ValueError, match="another model"):
            EvaluationRecordStore(c, OWNER_A, embedder=FakeEmbedder("fake/other"), frozen=frozen, vectors=store.vectors)


def _service(db_url, database, client, frozen):
    from splinter.twin.ask import AskService
    from splinter.twin.claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker
    from splinter.twin.expand import HaikuQueryExpander
    from splinter.twin.generate import ClaudeGenerator
    from twin_ask_fixtures import config

    return AskService(config=config(), database=database, embedder=FakeEmbedder(), expander=HaikuQueryExpander(client),
                      generator=ClaudeGenerator(client), checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client), extractor=HaikuClaimExtractor(client),
                      frozen=frozen)


def test_a_memory_qa_replay_on_the_evaluation_index_retrieves_its_answer_and_the_live_path_cannot(loaded, tmp_path):
    pytest.importorskip("anthropic", reason="the replay needs the `serve` extra")
    from twin_ask_fixtures import FakeAnthropic

    db_url, frozen, answer, reaction = loaded
    connect = lambda: psycopg.connect(db_url, autocommit=True)  # noqa: E731
    as_of = answerable_as_of(answer.event_date, [reaction.event_date])
    item = {"item_id": "mqa:0001", "prompt_message": f"where was the {CANARY} meeting point", "as_of": as_of.isoformat(),
            "record_ids": [answer.content_hash.hex()], "kind": "memory_qa"}
    items = rp.load_items(json.dumps(item).encode(), frozen)
    results = {}
    for name, database in (("evaluation", EvaluationDatabase(caller=CALLER, connect=connect)), ("live", Database(connect=connect))):
        backend = rp.TwinReplayBackend(_service(db_url, database, FakeAnthropic(), frozen), CALLER)
        out = tmp_path / f"{name}.jsonl"
        s = rp.replay_all(items, out, backend=backend, manifest_sha256="e" * 64, qa_manifest_sha256="f" * 64)
        assert (s.replayed, s.failed) == (1, 0)
        (results[name],) = rp.load_results(out)
    ev, live = results["evaluation"], results["live"]
    assert ev["index"] == "evaluation" and ev["answer_retrieved"] is True and ev["answer_reachable"] is True
    assert answer.content_hash.hex() in ev["evidence_ids"] and ev["qa_manifest_sha256"] == "f" * 64
    assert any(CANARY in line for line in ev["evidence_lines"])  # the claim checker's evidence holds the answer too
    assert live["index"] == "live" and live["answer_retrieved"] is False
    assert not set(live["evidence_ids"]) & ({answer.content_hash.hex()} | set(frozen.context_ids))  # the live guard held
    with psycopg.connect(db_url, autocommit=True) as c:
        assert c.execute("select count(*) from records.unit where thread = %s and embedding is not null", [HELD]).fetchone() == (0,)
        assert c.execute("select bool_and(replay) from twin.twin_turn").fetchone() == (True,)
