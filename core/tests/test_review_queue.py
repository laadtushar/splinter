"""S7, the Owner's review queue, end to end on Postgres with a fake Anthropic client (no network): the queue, the
second candidate of a sampled pair and its cost, picks, style/fact/judgement rewrites and the Owner-correction Record,
decision vignettes, the frozen-set exclusion and the Owner-only rule. Acceptance numbers are those of spec #65 S7."""

from __future__ import annotations

import dataclasses
import json
import threading
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from splinter.eval.testset import FrozenTestSet  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.budget import Budget, month_of  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from splinter.twin.config import OwnerConfig  # noqa: E402
from splinter.twin.leak import VaultIndex  # noqa: E402
from splinter.twin.review import ReviewService  # noqa: E402
from splinter.twin.sampling import is_sampled, shown_position  # noqa: E402
from splinter.twin.vignettes import VignetteBank, VignetteError  # noqa: E402

from pg_harness import as_session, claims  # noqa: E402
from test_friend_gate import (FROZEN, GRANT, GRANT_2, MAPPED, NOW, STRANGER, chat, post, rows, seed, service)  # noqa: E402,F401
from twin_ask_fixtures import JWT_SECRET, FakeAnthropic, config, contract  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B, CLASS_1, ROLE_1, FakeEmbedder  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
BANK = VignetteBank.load(__import__("pathlib").Path(__file__).parent / "fixtures" / "vignettes.json")
Q = "/v1/review/queue"


GEN, STEPPED = config().generation_model, config().step_down_model  # the Owner under test's two model arms


def by_model(opus="opus first reply", sonnet="sonnet alternative reply"):
    """Generation answers that tell the two model arms apart (the names are history: `opus` is the generation model's
    answer and `sonnet` the step-down model's, whichever models the Owner's config names)."""
    return lambda kw: contract(sonnet if kw["model"] == STEPPED else opus)


def api(db_url, client, *, rate=1.0, frozen=FROZEN, bank=BANK, cfg=None, vault=None):
    svc = service(db_url, client, frozen=frozen, cfg=cfg, vault=vault)
    review = ReviewService(svc, vignettes=bank, pair_rate=rate)
    return TestClient(create_app(svc, verifier=TokenVerifier(legacy_secret=JWT_SECRET), review=review))


@pytest.fixture()
def world(db_url):
    seed(db_url)
    return db_url


def owner_turn(c, message="weekend ka plan kya hai", **extra) -> dict:
    r = post(c, {"conversation_id": None, "message": message, **extra}, grant=None)
    assert r.status_code == 200 and r.json()["turn_id"], r.text
    return r.json()


def owner_post(c, path, body):
    return post(c, body, path, grant=None)


def sampled_owner_turn(c, rate: float) -> str:
    """An Owner turn whose id the sampling picks at `rate` (the hash is of the random turn id, so ask until one is)."""
    for n in range(60):
        turn = owner_turn(c, f"weekend plan {n}")["turn_id"]
        if is_sampled(OWNER_A, turn, rate):
            return turn
    raise AssertionError("no sampled turn in 60 tries")


def owner_caller():
    return OwnerCaller(OWNER_A, claims(OWNER_A))


def month_spend(db_url) -> float:
    with psycopg.connect(db_url, autocommit=True) as c:
        with c.transaction():
            as_session(c, claims(OWNER_A))
            return float(c.execute("select twin.month_spend(%s, %s)", [NOW - timedelta(days=1), NOW + timedelta(days=1)]).fetchone()[0])


# --- S7 acceptance 1: rewrites ------------------------------------------------------------------------------------

def test_a_style_rewrite_stores_the_tag_and_edit_stats_and_writes_no_record(world):  # acceptance 1 (style)
    c = api(world, FakeAnthropic(reply="kal milte hain"))
    turn = owner_turn(c)["turn_id"]
    before = rows(world, "select count(*), count(*) filter (where owner_correction) from records.record")
    r = owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": "kal milenge yaar", "tag": "style"})
    assert r.status_code == 200 and r.json() == {"edit_distance": 6, "edit_class": "heavy", "record_id": None}
    assert rows(world, "select kind, rater_role, rewrite_tag, rewrite_text, edit_distance, edit_class, correction_record_id, consent_scope_version,"
                       " notice_version, twin_turn_id::text, revoked_at from twin.feedback_event") == [
        ("rewrite", "owner", "style", "kal milenge yaar", 6, "heavy", None, config().consent_scope_version, config().notice_version, turn, None)]
    assert rows(world, "select count(*), count(*) filter (where owner_correction) from records.record") == before  # no new Record


def test_a_judgement_rewrite_is_an_event_with_no_record_either(world):
    c = api(world, FakeAnthropic(reply="main chalta hoon"))
    turn = owner_turn(c)["turn_id"]
    assert owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": "I would stay and hear them out", "tag": "judgement"}).json()["record_id"] is None
    assert rows(world, "select rewrite_tag, edit_class from twin.feedback_event") == [("judgement", "replace")]
    assert rows(world, "select count(*) from records.record where owner_correction") == [(0,)]


def test_a_fact_rewrite_writes_one_dated_embedded_correction_that_retrieval_returns_after_its_date(world):  # acceptance 1 (fact)
    c = api(world, FakeAnthropic(reply="my boat has some name", expansion=""))
    turn = owner_turn(c)["turn_id"]
    when = datetime(2024, 2, 1, tzinfo=timezone.utc)
    text = "My boat has been called Zorblaxia since 2023."
    r = owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": text, "tag": "fact", "event_date": when.isoformat()})
    assert r.status_code == 200 and r.json()["edit_class"] in {"heavy", "replace"} and len(r.json()["record_id"]) == 64
    rid = bytes.fromhex(r.json()["record_id"])
    record_embedded = "record" in config().embed_targets

    assert rows(world, "select source_kind, author, text, event_date, owner_correction, quotable, trainable, facet_id, embedding is null, embed_model"
                       " from records.record where owner_correction") == [
        ("owner_correction", "owner", text, when, True, False, False, "general", not record_embedded, FakeEmbedder().name if record_embedded else None)]
    # embedded at the exchange unit, which retrieval reads; the Record row itself only when the Owner's config says `record` is a target
    assert rows(world, "select record_ids = array[%s::bytea], start_date, embedding is not null, embed_model from records.unit where record_ids = array[%s::bytea]",
                [rid, rid]) == [(True, when, True, FakeEmbedder().name)]
    assert rows(world, "select correction_record_id from twin.feedback_event") == [(rid,)]
    assert rows(world, "select count(*) from records.record where owner_correction") == [(1,)]  # exactly one

    with psycopg.connect(world, autocommit=True) as conn:
        store = PostgresRecordStore(conn, OWNER_A, embedder=FakeEmbedder())
        after = store.retrieve(owner_caller(), "Zorblaxia", datetime(2025, 1, 1, tzinfo=timezone.utc), 8)
        assert any(text in ln.text for u in after for ln in u.lines) and any(ln.record_id == rid for u in after for ln in u.lines)
        before = store.retrieve(owner_caller(), "Zorblaxia", when, 8)  # strictly after event_date only
        assert not any(ln.record_id == rid for u in before for ln in u.lines)

    # and through the live path: an Owner question whose As-of is after the date now has the correction as evidence
    asked = owner_turn(c, "Zorblaxia", as_of="2025-01-01T00:00:00+00:00")
    assert rid.hex() in asked["evidence_ids"]


def test_a_fact_correction_unit_is_what_a_rebuild_would_make(world):
    c = api(world, FakeAnthropic())
    turn = owner_turn(c)["turn_id"]
    owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": "The pier moved in 2022.", "tag": "fact"})
    with psycopg.connect(world, autocommit=True) as conn:
        before = conn.execute("select id, text from records.unit where thread like 'owner-correction-%'").fetchall()
        thread = conn.execute("select thread from records.record where owner_correction").fetchone()[0]
        PostgresRecordStore(conn, OWNER_A)._rebuild_units([thread])
        assert conn.execute("select id, text from records.unit where thread like 'owner-correction-%'").fetchall() == before


def test_a_fact_text_with_a_name_from_the_owners_name_list_is_refused_and_writes_nothing(world):
    c = api(world, FakeAnthropic())
    turn = owner_turn(c)["turn_id"]
    r = owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": f"{config().name_list[0].lower()} lives by the pier", "tag": "fact"})
    assert r.status_code == 422 and r.json() == {"error": "contains_name"}
    assert rows(world, "select (select count(*) from twin.feedback_event), (select count(*) from records.record where owner_correction)") == [(0, 0)]


def test_a_failed_correction_leaves_no_event_behind(world):  # the event, Record, unit and vector are one transaction
    class Broken(FakeEmbedder):
        def embed(self, texts, *, query):
            raise RuntimeError("embedder down")

    svc = service(world, FakeAnthropic())
    c = TestClient(create_app(svc, verifier=TokenVerifier(legacy_secret=JWT_SECRET), review=ReviewService(svc, vignettes=BANK)), raise_server_exceptions=False)
    turn = owner_turn(c)["turn_id"]
    svc.embedder = Broken()  # the chat is done; only the correction's embedding fails
    assert owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": "A fact the Twin got wrong.", "tag": "fact"}).status_code == 500
    assert rows(world, "select (select count(*) from twin.feedback_event), (select count(*) from records.record where owner_correction)") == [(0, 0)]


def test_a_fact_rewrite_marks_the_queue_item_done(world):
    c = api(world, FakeAnthropic())
    turn = owner_turn(c)["turn_id"]
    item = lambda: next(t for t in owner_post(c, Q, {}).json()["turns"] if t["turn_id"] == turn)  # noqa: E731
    assert item()["done"] is False and item()["rewrite_tag"] is None
    owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": "A corrected fact about the pier.", "tag": "fact"})
    assert item()["done"] is True and item()["rewrite_tag"] == "fact"


def test_rewrite_input_and_state_errors(world):
    c = api(world, FakeAnthropic(reply="the shown reply"))
    turn = owner_turn(c)["turn_id"]
    rw = lambda **kw: owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": "a different reply", "tag": "style"} | kw)  # noqa: E731
    assert rw(text="the shown reply").status_code == 422 and rw(text=" the shown reply \n").json() == {"error": "no_change"}
    assert rw(tag="other").status_code == 422 and rw(text="   ").status_code == 422 and rw(text="x" * 4001).status_code == 422
    assert rw(tag="fact", event_date="2024-01-01T00:00:00").status_code == 422  # no UTC offset
    assert rw(tag="style", event_date="2024-01-01T00:00:00+00:00").status_code == 422  # a date belongs to a fact
    assert rw(tag="fact", facet_id="Bad Facet!").status_code == 422
    assert rw(turn_id="not-a-uuid").status_code == 422 and owner_post(c, "/v1/review/rewrite", {"text": "x", "tag": "style"}).status_code == 422
    assert rw(turn_id="00000000-0000-4000-8000-000000000fff").status_code == 404
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)]
    assert rw().status_code == 200
    again = rw(text="yet another reply")
    assert again.status_code == 409 and again.json() == {"error": "already_reviewed"}  # one rewrite per turn
    assert rows(world, "select count(*) from twin.feedback_event") == [(1,)]


def test_a_paused_turn_cannot_be_reviewed(world):
    cfg = dataclasses.replace(config(), conversation_ceiling_usd=0.0001)  # the conversation has spent its own ceiling after one turn
    c = api(world, FakeAnthropic(), cfg=cfg)
    first = owner_turn(c)
    paused = post(c, {"conversation_id": first["conversation_id"], "message": "aur kuch?"}, grant=None).json()
    turn = rows(world, "select id::text from twin.twin_turn where guard_outcome = 'paused'")
    assert paused["reply"] and paused["turn_id"] is None and turn
    r = owner_post(c, "/v1/review/rewrite", {"turn_id": turn[0][0], "text": "something else", "tag": "style"})
    assert r.status_code == 422 and r.json() == {"error": "turn_not_ratable"}
    assert turn[0][0] not in {t["turn_id"] for t in owner_post(c, Q, {}).json()["turns"]}


# --- S7 acceptance 4: the Transcript a Grantee sees ---------------------------------------------------------------

def test_rewriting_a_reply_does_not_change_the_transcript_a_grantee_sees(world):  # acceptance 4
    c = api(world, FakeAnthropic(reply="the original reply the friend saw"))
    reply = chat(c).json()
    turn = reply["turn_id"]
    seen = lambda: rows(world, "select reply_text, user_message, guard_outcome from twin.twin_turn where id = %s", [turn])  # noqa: E731
    before = seen()
    owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": "a completely rewritten reply", "tag": "style"})
    owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": "too late", "tag": "judgement"})  # a 409, still no change
    assert seen() == before == [("the original reply the friend saw", "weekend ka plan kya hai", "ok")]
    with psycopg.connect(world, autocommit=True) as conn, conn.transaction():  # what the Grantee itself reads
        as_session(conn, claims(OWNER_A, GRANT))
        assert conn.execute("select reply_text from twin.twin_turn where id = %s", [turn]).fetchall() == [("the original reply the friend saw",)]
        assert conn.execute("select count(*) from twin.feedback_event").fetchone() == (0,)  # nor does it see the Owner's rewrite
    assert rows(world, "select rewrite_text from twin.feedback_event") == [("a completely rewritten reply",)]
    again = post(c, {"conversation_id": reply["conversation_id"], "message": "aur kuch?"}).json()
    assert again["reply"] == "the original reply the friend saw"  # the next turn is unaffected too


# --- S7 acceptance 2: the sampled pair ----------------------------------------------------------------------------

def test_a_sampled_pair_stores_both_candidates_the_pick_and_the_sampling_probability(world):  # acceptance 2
    client = FakeAnthropic(gen=by_model())
    c = api(world, client, rate=0.25)
    turn = sampled_owner_turn(c, 0.25)
    assert [call["model"] for call in client.of("generation")].count(STEPPED) == 0  # the chat made no second call
    r = owner_post(c, "/v1/review/pair", {"turn_id": turn})
    assert r.status_code == 200
    pair = r.json()
    assert pair["status"] == "ready" and pair["sampling_probability"] == pytest.approx(0.25)
    assert [x["position"] for x in pair["candidates"]] == [0, 1]
    assert {x["text"] for x in pair["candidates"]} == {"opus first reply", "sonnet alternative reply"}  # the other model arm
    shown_at = shown_position(OWNER_A, turn)
    assert pair["candidates"][shown_at]["text"] == "opus first reply"

    ((ids, prob),) = rows(world, "select candidate_ids::text[], sampling_probability from twin.twin_turn where id = %s", [turn])
    assert len(ids) == 2 and prob == pytest.approx(0.25)
    assert ids == [x["id"] for x in pair["candidates"]]
    assert rows(world, "select source, status, text, model_id from twin.candidate where twin_turn_id = %s order by source", [turn]) == [
        ("alternative", "ready", "sonnet alternative reply", STEPPED), ("shown", "ready", "opus first reply", GEN)]
    models = [call["model"] for call in client.of("generation")]
    assert models[-1] == STEPPED and models.count(STEPPED) == 1  # one alternative, however many chat turns it took
    n_generations = len(models)

    pick = owner_post(c, "/v1/review/pick", {"turn_id": turn, "position": 1})
    assert pick.status_code == 200 and pick.json() == {"recorded": True}
    assert rows(world, "select kind, rater_role, pick_position, chosen_candidate_id::text, twin_turn_id::text from twin.feedback_event") == [
        ("pick", "owner", 1, ids[1], turn)]
    assert owner_post(c, "/v1/review/pick", {"turn_id": turn, "position": 0}).json() == {"error": "already_reviewed"}
    queue = owner_post(c, Q, {}).json()
    assert next(p for p in queue["pairs"] if p["turn_id"] == turn)["picked"] == 1
    assert next(t for t in queue["turns"] if t["turn_id"] == turn)["done"] is True
    again = owner_post(c, "/v1/review/pair", {"turn_id": turn})  # asking again never pays for a third generation
    assert again.status_code == 200 and len(client.of("generation")) == n_generations


def test_a_grantee_facing_response_never_contains_a_second_candidate(world):  # acceptance 2 (Grantee side)
    client = FakeAnthropic(gen=by_model("the reply the friend gets", "the secret second candidate"))
    c = api(world, client)
    r = chat(c)
    assert r.status_code == 200 and r.json()["reply"] == "the reply the friend gets"
    assert set(r.json()) == {"conversation_id", "reply", "evidence_ids", "blocked", "disclosure_shown", "turn_id"}
    assert len(client.of("generation")) == 1  # the reply never waited for, or paid for, a second call
    turn = r.json()["turn_id"]
    assert owner_post(c, "/v1/review/pair", {"turn_id": turn}).status_code == 200  # the Owner makes the pair afterwards
    assert len(client.of("generation")) == 2
    later = post(c, {"conversation_id": r.json()["conversation_id"], "message": "aur?"})
    assert "secret second candidate" not in later.text and "secret second candidate" not in r.text
    with psycopg.connect(world, autocommit=True) as conn, conn.transaction():  # the Grantee cannot read the candidates at all
        as_session(conn, claims(OWNER_A, GRANT))
        assert conn.execute("select count(*) from twin.candidate").fetchone() == (0,)
        row = conn.execute("select reply_text, candidate_ids is not null from twin.twin_turn where id = %s", [turn]).fetchone()
    assert row == ("the reply the friend gets", True)  # it sees its own reply and (at most) two opaque ids
    assert "secret second candidate" not in json.dumps(rows(world, "select reply_text from twin.twin_turn where id = %s", [turn]))


def test_an_unsampled_turn_gets_no_pair_and_no_model_call(world):
    client = FakeAnthropic()
    c = api(world, client, rate=0.0)
    turn = owner_turn(c)["turn_id"]
    r = owner_post(c, "/v1/review/pair", {"turn_id": turn})
    assert r.status_code == 422 and r.json() == {"error": "not_sampled"} and len(client.of("generation")) == 1
    assert owner_post(c, Q, {}).json()["pairs"] == []
    assert owner_post(c, "/v1/review/pick", {"turn_id": turn, "position": 0}).json() == {"error": "pair_not_ready"}


def test_the_queue_marks_exactly_the_sampled_turns_as_pairs(world):
    c = api(world, FakeAnthropic(), rate=0.2)
    ids = [owner_turn(c, f"weekend plan {n}")["turn_id"] for n in range(10)]
    queue = owner_post(c, Q, {}).json()
    assert {p["turn_id"] for p in queue["pairs"]} == {i for i in ids if is_sampled(OWNER_A, i, 0.2)}
    assert all(p["status"] == "pending" and p["candidates"] == [] and p["sampling_probability"] == pytest.approx(0.2) for p in queue["pairs"])
    assert {t["turn_id"]: t["pair"] for t in queue["turns"]} == {i: ("pending" if is_sampled(OWNER_A, i, 0.2) else None) for i in ids}


def test_a_dodge_is_not_paired(world):
    secret = "VAULTWORDS alpha beta gamma delta epsilon zeta eta theta"
    vault = VaultIndex.from_items(b"synthetic-vault-key-0123456789", [(bytes([1]) * 32, secret)])
    c = api(world, FakeAnthropic(reply=secret), vault=vault)
    r = chat(c)
    assert rows(world, "select guard_outcome from twin.twin_turn") == [("dodged",)]
    assert owner_post(c, "/v1/review/pair", {"turn_id": r.json()["turn_id"]}).json() == {"error": "not_sampled"}


# --- the second candidate's cost, the step-down and the pause -----------------------------------------------------

def test_the_second_candidates_cost_is_in_the_monthly_spend(world):
    client = FakeAnthropic(gen=by_model())
    c = api(world, client)
    turn = owner_turn(c)["turn_id"]
    spent = month_spend(world)
    assert spent == pytest.approx(float(rows(world, "select sum((usage ->> 'cost_usd')::numeric) from twin.twin_turn")[0][0]))
    assert owner_post(c, "/v1/review/pair", {"turn_id": turn}).status_code == 200
    ((cost,),) = rows(world, "select (usage ->> 'cost_usd')::numeric from twin.candidate where source = 'alternative'")
    assert float(cost) > 0 and month_spend(world) == pytest.approx(spent + float(cost))
    assert rows(world, "select usage -> 'calls' -> 0 ->> 'purpose', usage -> 'calls' -> 0 ->> 'model' from twin.candidate where source = 'alternative'") == [
        ("pair_alternative", STEPPED)]


def test_a_second_candidate_that_fails_after_it_was_paid_for_is_in_the_monthly_spend(world):
    client = FakeAnthropic(gen=[contract("ok"), "not json"])
    c = api(world, client)
    turn = owner_turn(c)["turn_id"]
    spent = month_spend(world)
    assert owner_post(c, "/v1/review/pair", {"turn_id": turn}).status_code == 502
    ((cost, purpose),) = rows(world, "select (usage ->> 'cost_usd')::float8, usage -> 'calls' -> 0 ->> 'purpose' from twin.failed_turn")
    assert cost > 0 and purpose == "generation" and month_spend(world) == pytest.approx(spent + cost)
    assert rows(world, "select count(*) from twin.candidate") == [(0,)]


def test_a_pair_at_the_ceiling_is_not_generated(world):
    client = FakeAnthropic(gen=by_model())
    cfg = dataclasses.replace(config(), monthly_ceiling_usd=0.0001)  # one turn is already past it
    c = api(world, client, cfg=cfg)
    turn = owner_turn(c)["turn_id"]  # the Owner keeps chatting past the ceiling
    r = owner_post(c, "/v1/review/pair", {"turn_id": turn})
    assert r.status_code == 409 and r.json() == {"error": "budget_paused"}
    assert len(client.of("generation")) == 1 and rows(world, "select count(*) from twin.candidate") == [(0,)]


def test_the_alternative_model_is_the_other_arm_and_the_cheaper_one_at_step_down():
    bs = config().budget
    pick = ReviewService._alternative_model
    assert pick(bs.generation_model, bs, False) == bs.step_down_model
    assert pick(bs.step_down_model, bs, False) == bs.generation_model
    assert pick(bs.generation_model, bs, True) == pick(bs.step_down_model, bs, True) == bs.step_down_model  # never the dear model past 80%
    assert pick("claude-an-older-model", bs, False) == bs.step_down_model


def test_a_pair_at_the_step_down_level_uses_the_cheaper_model_for_a_cheaper_turn(world):
    first = FakeAnthropic(gen=by_model())
    turn = owner_turn(api(world, first))["turn_id"]
    spend = month_spend(world)
    cfg = dataclasses.replace(config(), monthly_ceiling_usd=spend / (config().step_down_at + 0.02))  # just past the step-down level: stepped down, not paused
    with psycopg.connect(world, autocommit=True) as conn:
        conn.execute("update twin.twin_turn set model_id = %s", [STEPPED])  # a turn that was itself generated by the cheaper arm
    second = FakeAnthropic(gen=by_model())
    assert owner_post(api(world, second, cfg=cfg), "/v1/review/pair", {"turn_id": turn}).status_code == 200
    assert [call["model"] for call in second.of("generation")] == [STEPPED]  # not Opus, which the arm rule alone would pick


def test_a_failed_second_generation_keeps_nothing_and_a_retry_is_clean(world):
    client = FakeAnthropic(gen=[contract("opus first reply"), "this is not json"])
    c = api(world, client)
    turn = owner_turn(c)["turn_id"]
    assert owner_post(c, "/v1/review/pair", {"turn_id": turn}).status_code == 502
    assert rows(world, "select count(*) from twin.candidate") == [(0,)]
    client.gen = by_model()
    assert owner_post(c, "/v1/review/pair", {"turn_id": turn}).status_code == 200


def test_an_alternative_with_an_unswappable_pseudonym_is_discarded_but_its_cost_stays(world):
    client = FakeAnthropic(gen=by_model(sonnet=f"{STRANGER} told me so"))
    c = api(world, client)
    turn = owner_turn(c)["turn_id"]
    spent = month_spend(world)
    r = owner_post(c, "/v1/review/pair", {"turn_id": turn})
    assert r.status_code == 409 and r.json() == {"error": "pair_unavailable"}
    assert rows(world, "select status, text, meta -> 'discarded_for' from twin.candidate") == [("discarded", None, ["name"])]
    assert rows(world, "select candidate_ids from twin.twin_turn") == [(None,)]
    assert month_spend(world) > spent  # it was paid for
    assert owner_post(c, "/v1/review/pair", {"turn_id": turn}).json() == {"error": "pair_unavailable"} and len(client.of("generation")) == 2
    assert next(t for t in owner_post(c, Q, {}).json()["turns"] if t["turn_id"] == turn)["pair"] == "unavailable"


def test_a_role_swap_is_applied_to_the_alternative_like_to_the_reply(world):
    client = FakeAnthropic(gen=by_model(sonnet=f"{MAPPED} said the plan is fine"))
    c = api(world, client)
    turn = owner_turn(c)["turn_id"]
    texts = [x["text"] for x in owner_post(c, "/v1/review/pair", {"turn_id": turn}).json()["candidates"]]
    assert f"{ROLE_1} said the plan is fine" in texts and not any("Person-" in t for t in texts)


def test_a_live_claim_blocks_a_second_generation_and_a_stale_one_is_taken_over(world):
    client = FakeAnthropic(gen=by_model())
    c = api(world, client)
    turn = owner_turn(c)["turn_id"]
    with psycopg.connect(world, autocommit=True) as conn:
        conn.execute("insert into twin.candidate (twin_turn_id, owner_id, source, status) values (%s, %s, 'alternative', 'pending')", [turn, OWNER_A])
    r = owner_post(c, "/v1/review/pair", {"turn_id": turn})
    assert r.status_code == 409 and r.json() == {"error": "pair_pending"} and len(client.of("generation")) == 1
    assert next(t for t in owner_post(c, Q, {}).json()["turns"] if t["turn_id"] == turn)["pair"] == "generating"
    with psycopg.connect(world, autocommit=True) as conn:
        conn.execute("update twin.candidate set created_at = now() - interval '1 hour'")
    assert owner_post(c, "/v1/review/pair", {"turn_id": turn}).status_code == 200  # abandoned by a crash: reclaimed


def test_two_simultaneous_requests_pay_for_one_generation(world):
    gate, started = threading.Event(), threading.Event()

    def slow(kw):
        if kw["model"] == STEPPED:
            started.set()
            gate.wait(5)
        return contract("alt" if kw["model"] == STEPPED else "first")

    client = FakeAnthropic(gen=slow)
    c = api(world, client)
    turn = owner_turn(c)["turn_id"]
    out = []
    t = threading.Thread(target=lambda: out.append(owner_post(c, "/v1/review/pair", {"turn_id": turn}).status_code))
    t.start()
    assert started.wait(5)
    second = owner_post(c, "/v1/review/pair", {"turn_id": turn})
    gate.set()
    t.join(10)
    assert out == [200] and second.status_code == 409 and second.json() == {"error": "pair_pending"}
    assert len(client.of("generation")) == 2


def test_withdrawal_empties_the_candidate_texts_and_keeps_their_cost(world):
    c = api(world, FakeAnthropic(gen=by_model("friend reply", "alternative for the friend")))
    turn = chat(c).json()["turn_id"]
    assert owner_post(c, "/v1/review/pair", {"turn_id": turn}).status_code == 200
    owner_post(c, "/v1/review/rewrite", {"turn_id": turn, "text": "an owner rewrite", "tag": "style"})
    spent = month_spend(world)
    assert post(c, {}, "/v1/withdraw").status_code == 200
    assert rows(world, "select text, erased_at is not null from twin.candidate order by source") == [("", True), ("", True)]
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)] and month_spend(world) == pytest.approx(spent)
    assert turn not in {t["turn_id"] for t in owner_post(c, Q, {}).json()["turns"]}  # an erased turn leaves the queue
    assert owner_post(c, "/v1/review/pair", {"turn_id": turn}).status_code == 404


# --- S7 acceptance 3: leak flags ----------------------------------------------------------------------------------

def test_every_leak_flag_is_one_queue_entry_with_kind_ids_and_outcome_and_no_text(world):  # acceptance 3
    secret_reply = f"{MAPPED} told me about the surprise party plan"
    c = api(world, FakeAnthropic(reply=secret_reply))
    turn = chat(c).json()["turn_id"]
    rid = "ab" * 32
    injected = [{"kind": "vault", "record_ids": [rid], "outcome": "dodged"}, {"kind": "verbatim_other_friend", "record_ids": [rid, "cd" * 32], "outcome": "allowed"}]
    with psycopg.connect(world, autocommit=True) as conn:
        conn.execute("update twin.twin_turn set leak_flags = leak_flags || %s::jsonb", [json.dumps(injected)])
    total = rows(world, "select sum(jsonb_array_length(leak_flags)) from twin.twin_turn")[0][0]
    assert total == 3  # the real role swap and two more
    queue = owner_post(c, Q, {}).json()
    flags = [f for f in queue["leak_flags"] if f["turn_id"] == turn]
    assert len(flags) == 3
    assert [(f["kind"], f["record_ids"], f["outcome"]) for f in flags] == [("name", [], "role_swapped"), ("vault", [rid], "dodged"),
                                                                            ("verbatim_other_friend", [rid, "cd" * 32], "allowed")]
    assert all(set(f) == {"turn_id", "index", "kind", "record_ids", "outcome", "created_at"} for f in flags)
    flat = json.dumps(queue["leak_flags"])
    assert "surprise" not in flat and CLASS_1 not in flat and MAPPED not in flat  # no text of the reply or the Records


def test_a_clean_turn_has_no_leak_entry(world):
    c = api(world, FakeAnthropic())
    owner_turn(c)
    assert owner_post(c, Q, {}).json()["leak_flags"] == []


# --- the frozen set -----------------------------------------------------------------------------------------------

def test_the_queue_leaves_out_a_turn_whose_evidence_touches_the_frozen_set(world):
    c = api(world, FakeAnthropic())
    clean = owner_turn(c, "weekend ka plan kya hai")["turn_id"]
    touched = owner_turn(c, "harbour boat update pier")["turn_id"]
    evidence = rows(world, "select evidence_ids from twin.twin_turn where id = %s", [touched])[0][0]
    assert evidence
    flagged = {"kind": "vault", "record_ids": [bytes(evidence[0]).hex()], "outcome": "dodged"}
    with psycopg.connect(world, autocommit=True) as conn:
        conn.execute("update twin.twin_turn set leak_flags = %s::jsonb where id = %s", [json.dumps([flagged]), clean])  # a flag naming a test item
        conn.execute("update twin.twin_turn set evidence_ids = '{}' where id = %s", [clean])
    frozen = FrozenTestSet([bytes(evidence[0])])
    d = api(world, FakeAnthropic(), frozen=frozen)
    queue = owner_post(d, Q, {}).json()
    assert touched not in {t["turn_id"] for t in queue["turns"]} and clean in {t["turn_id"] for t in queue["turns"]}
    assert queue["leak_flags"] == []  # the flag's Record is a test item: its entry is left out too
    for path, body in (("/v1/review/pair", {}), ("/v1/review/pick", {"position": 0}), ("/v1/review/rewrite", {"text": "changed", "tag": "style"})):
        r = owner_post(d, path, {"turn_id": touched} | body)
        assert r.status_code == 404 and r.json() == {"error": "turn_not_found"}
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)]


def test_a_test_items_exchange_neighbour_counts_as_touching(world):
    c = api(world, FakeAnthropic())
    turn = owner_turn(c)["turn_id"]
    evidence = rows(world, "select evidence_ids from twin.twin_turn where id = %s", [turn])[0][0]
    neighbour = FrozenTestSet([], context_ids=[bytes(evidence[0])])
    assert turn not in {t["turn_id"] for t in owner_post(api(world, FakeAnthropic(), frozen=neighbour), Q, {}).json()["turns"]}


def test_the_queue_is_closed_until_a_frozen_set_is_loaded(world):
    c = api(world, FakeAnthropic(), frozen=None)
    owner_turn(c)  # Owner chat works before the freeze
    for path in ("queue", "pair", "pick", "rewrite", "vignette", "decision"):
        r = owner_post(c, f"/v1/review/{path}", {"turn_id": "00000000-0000-4000-8000-000000000001", "position": 0, "text": "x", "tag": "style",
                                                 "vignette_id": "syn-vignette-001", "choice": "a"})
        assert r.status_code == 403 and r.json() == {"error": "review_closed"}, path
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)]


# --- S7 acceptance 5: decisions -----------------------------------------------------------------------------------

def test_a_decision_answer_is_dated_and_of_kind_decision(world):  # acceptance 5
    c = api(world, FakeAnthropic())
    first = owner_post(c, "/v1/review/vignette", {}).json()
    assert first["remaining"] == 3 and first["vignette"]["id"] == "syn-vignette-001" and set(first["vignette"]["options"]) == {"a", "b"}
    r = owner_post(c, "/v1/review/decision", {"vignette_id": "syn-vignette-001", "choice": "b", "reason": "the promise to the friend comes first"})
    assert r.status_code == 200 and r.json() == {"answered_at": NOW.isoformat()}
    ((kind, role, turn, prompt, answer, created, scope, notice),) = rows(
        world, "select kind, rater_role, twin_turn_id, decision_prompt_id, decision_answer, created_at, consent_scope_version, notice_version"
               " from twin.feedback_event")
    assert (kind, role, turn, prompt) == ("decision", "owner", None, "syn-vignette-001")
    assert answer == {"chosen": "b", "rejected": "a", "vignette_version": "synthetic-bank-v1", "answered_at": NOW.isoformat(),
                      "reason": "the promise to the friend comes first"}
    assert abs((datetime.now(timezone.utc) - created).total_seconds()) < 300  # dated by the database too
    assert (scope, notice) == (config().consent_scope_version, config().notice_version)
    assert "harbour committee" not in json.dumps(answer)  # the bank's own text is not copied into the database
    nxt = owner_post(c, "/v1/review/vignette", {}).json()
    assert nxt["vignette"]["id"] == "syn-vignette-002" and nxt["remaining"] == 2


def test_each_vignette_is_answered_once_and_the_bank_runs_out(world):
    c = api(world, FakeAnthropic())
    dec = lambda vid, choice="a", **kw: owner_post(c, "/v1/review/decision", {"vignette_id": vid, "choice": choice} | kw)  # noqa: E731
    assert dec("syn-vignette-001").status_code == 200
    again = dec("syn-vignette-001", "b")
    assert again.status_code == 409 and again.json() == {"error": "already_reviewed"}
    assert dec("nope").json() == {"error": "unknown_vignette"} and dec("syn-vignette-002", "c").status_code == 422
    assert dec("syn-vignette-002", reason="x" * 1001).status_code == 422
    assert owner_post(c, "/v1/review/decision", {"choice": "a"}).status_code == 422
    assert dec("syn-vignette-002").status_code == 200 and dec("syn-vignette-003", "b").status_code == 200
    assert owner_post(c, "/v1/review/vignette", {}).json() == {"vignette": None, "remaining": 0}
    assert rows(world, "select count(*) from twin.feedback_event where kind = 'decision'") == [(3,)]


def test_without_a_bank_the_decision_routes_say_so(world):
    c = api(world, FakeAnthropic(), bank=None)
    for path, body in (("vignette", {}), ("decision", {"vignette_id": "x", "choice": "a"})):
        r = owner_post(c, f"/v1/review/{path}", body)
        assert r.status_code == 404 and r.json() == {"error": "vignettes_unavailable"}


def test_a_bank_that_shares_an_id_with_the_frozen_set_stops_the_service(world):  # acceptance 5
    svc = service(world, FakeAnthropic(), frozen=FrozenTestSet(["syn-vignette-003"]))
    with pytest.raises(VignetteError, match="frozen test set"):
        ReviewService(svc, vignettes=BANK)
    ReviewService(svc, vignettes=VignetteBank.from_dict({"version": "v", "vignettes": [
        {"id": "other-1", "scenario": "s", "options": {"a": "x", "b": "y"}}]}))


# --- S7 acceptance 6: Owner only ----------------------------------------------------------------------------------

ROUTES = [("queue", {}), ("pair", {"turn_id": "00000000-0000-4000-8000-000000000001"}),
          ("pick", {"turn_id": "00000000-0000-4000-8000-000000000001", "position": 0}),
          ("rewrite", {"turn_id": "00000000-0000-4000-8000-000000000001", "text": "x", "tag": "style"}),
          ("vignette", {}), ("decision", {"vignette_id": "syn-vignette-001", "choice": "a"})]


@pytest.mark.parametrize("name,body", ROUTES)
def test_the_queue_is_unreachable_with_a_grantee_jwt(world, name, body):  # acceptance 6
    client = FakeAnthropic(gen=by_model())
    c = api(world, client)
    turn = chat(c).json()["turn_id"]
    calls = len(client.calls)
    body = body | ({"turn_id": turn} if "turn_id" in body else {})
    r = post(c, body, f"/v1/review/{name}", grant=GRANT)
    assert r.status_code == 403 and r.json() == {"error": "forbidden"}
    assert len(client.calls) == calls and rows(world, "select count(*) from twin.feedback_event, twin.candidate") == [(0,)]


def test_a_grantee_cannot_touch_the_review_tables_even_directly(world):  # the database refuses it as well as the route
    c = api(world, FakeAnthropic(gen=by_model()))
    turn = chat(c).json()["turn_id"]
    owner_post(c, "/v1/review/pair", {"turn_id": turn})
    owner_post(c, "/v1/review/decision", {"vignette_id": "syn-vignette-001", "choice": "a"})
    with psycopg.connect(world, autocommit=True) as conn:
        for sql in ("select count(*) from twin.candidate",
                    "select count(*) from twin.feedback_event where kind <> 'thumb'"):
            with conn.transaction():
                as_session(conn, claims(OWNER_A, GRANT))
                assert conn.execute(sql).fetchone() == (0,), sql
        for sql in ("insert into twin.feedback_event (owner_id, kind, rater_role, consent_scope_version, notice_version, decision_prompt_id, decision_answer)"
                    " values ('%s', 'decision', 'owner', 's', 'n', 'x', '{}')" % OWNER_A,
                    "update twin.candidate set text = 'planted'"):
            with pytest.raises(psycopg.errors.Error), conn.transaction():
                as_session(conn, claims(OWNER_A, GRANT))
                n = conn.execute(sql).rowcount
                if n == 0:
                    raise psycopg.errors.InsufficientPrivilege("no row was visible to update")


def test_no_token_and_another_owners_token_are_refused(world):
    c = api(world, FakeAnthropic())
    assert c.post(Q, json={}).status_code == 401
    r = c.post(Q, json={}, headers={"Authorization": "Bearer " + __import__("twin_ask_fixtures").token(owner_id=OWNER_B)})
    assert r.status_code == 403


def test_the_review_constraints_hold_in_the_database(world):
    c = api(world, FakeAnthropic())
    turn = owner_turn(c)["turn_id"]
    base = "insert into twin.feedback_event (twin_turn_id, owner_id, kind, rater_role, consent_scope_version, notice_version, %s) values (%s, %s, %s, %s, 's', 'n', %s)"
    bad = [
        base % ("decision_prompt_id, decision_answer", "%s", "%s", "'decision'", "'owner'", "'x', '{}'"),  # a decision cannot point at a turn
        base % ("rewrite_tag", "%s", "%s", "'rewrite'", "'owner'", "'style'"),  # a rewrite without its text and stats
        base % ("pick_position", "%s", "%s", "'pick'", "'owner'", "0"),  # a pick without a chosen candidate
        base % ("rewrite_text, rewrite_tag, edit_distance, edit_class", "%s", "%s", "'rewrite'", "'grantee'", "'t', 'style', 1, 'typo'"),  # Owner-only kinds
    ]
    with psycopg.connect(world, autocommit=True) as conn:
        for sql in bad:
            with pytest.raises(psycopg.errors.CheckViolation):
                conn.execute(sql, [turn, OWNER_A])
        with pytest.raises(psycopg.errors.CheckViolation):  # a decision needs an answer and a prompt
            conn.execute(base % ("decision_prompt_id", "NULL", "%s", "'decision'", "'owner'", "'x'"), [OWNER_A])
