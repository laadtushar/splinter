"""A withdrawal ends everything at once (laadtushar/splinter#272): the access token a friend still holds opens no route and reads
nothing in the database, and a request that was running while they withdrew leaves nothing behind. Needs Postgres; no network."""

from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from psycopg import sql  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from splinter.store.access import PostgresAccessStore  # noqa: E402
from splinter.store.rating import PostgresRatingStore, RatingLoadError  # noqa: E402
from splinter.store.review import PostgresReviewStore  # noqa: E402
from splinter.store.session import as_caller  # noqa: E402
from splinter.store.twin_log import PostgresTwinStore, TurnRecord  # noqa: E402
from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.caller import GrantCaller, OwnerCaller  # noqa: E402
from splinter.twin.errors import GrantInactive, TurnNotFound  # noqa: E402
from splinter.twin.grantadmin import GrantAdminService  # noqa: E402
from splinter.twin.rating import RatingService  # noqa: E402
from splinter.twin.review import ReviewService  # noqa: E402

from pg_harness import as_session, claims  # noqa: E402
from test_friend_gate import GRANT, NOW, chat, post, rows, seed, service, uncapped  # noqa: E402
from twin_ask_fixtures import JWT_SECRET, FakeAnthropic, contract  # noqa: E402
from twin_fixtures import OWNER_A  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
FRIEND = GrantCaller(OWNER_A, GRANT, claims(OWNER_A, GRANT))
OWNER = OwnerCaller(OWNER_A, claims(OWNER_A))
SECRET = "my private question"


@pytest.fixture()
def world(db_url):
    seed(db_url)
    return db_url


def api(svc) -> TestClient:
    return TestClient(create_app(svc, verifier=TokenVerifier(legacy_secret=JWT_SECRET), review=ReviewService(svc),
                                 grants=GrantAdminService(svc.database, OWNER_A), rating=RatingService(svc.database, svc.config)))


def everything(db_url) -> dict[str, list]:
    with psycopg.connect(db_url, autocommit=True) as c:
        names = c.execute("select schemaname, tablename from pg_tables where schemaname in ('records', 'access', 'twin') order by 1, 2").fetchall()
        return {f"{s}.{t}": sorted(r[0] for r in c.execute(sql.SQL("select x::text from {}.{} x").format(sql.Identifier(s), sql.Identifier(t))))
                for s, t in names}


def holds(db_url, text) -> list[str]:
    return [table for table, found in everything(db_url).items() if any(text in row for row in found)]


def test_the_token_a_withdrawn_friend_still_holds_opens_no_route(world):
    client = FakeAnthropic()
    c = api(service(world, client, cfg=uncapped()))
    first = chat(c, SECRET).json()
    bodies = {"/v1/ask": {"conversation_id": first["conversation_id"], "message": "hi", "agree": True},
              "/v1/feedback": {"turn_id": first["turn_id"], "thumb": "up"}, "/v1/withdraw": {},
              "/v1/rating/next": {}, "/v1/rating/agree": {"version": "any"},
              "/v1/rating/covariates": {"texting_frequency": 4, "ai_familiarity": 4},
              "/v1/rating/answer": {"id": "t1", "choice": "left", "confidence": 3}, "/v1/rating/seen": {"id": "t1", "seen": "no"},
              "/v1/rating/closing": {"looked_up": False, "remembered": "never"}}
    routes = {r.path for r in c.app.routes if "POST" in r.methods}
    assert post(c, {}, "/v1/withdraw").status_code == 200
    calls, before = len(client.calls), everything(world)
    for path in sorted(routes):  # a route added later is called too, and fails here until its body is listed above
        r = post(c, bodies.get(path, {}), path)
        owner_only = path.startswith(("/v1/review/", "/v1/grants/"))
        assert (r.status_code, r.json()) == (403, {"error": "forbidden" if owner_only else "grant_inactive"}), path
    assert post(c, {"conversation_id": None, "message": "hi"}).status_code == 403
    assert len(client.calls) == calls and everything(world) == before


def test_the_database_shows_a_withdrawn_friend_only_their_own_grant_and_consent(world):
    c = api(service(world, FakeAnthropic()))
    chat(c, SECRET)
    assert post(c, {}, "/v1/withdraw").status_code == 200
    seen = {}
    with psycopg.connect(world, autocommit=True) as conn:
        tables = conn.execute("select schemaname, tablename from pg_tables where schemaname in ('records', 'access', 'twin')"
                              " union all select schemaname, viewname from pg_views where schemaname in ('records', 'access', 'twin')").fetchall()
        as_session(conn, claims(OWNER_A, GRANT))
        for s, t in tables:
            try:
                (n,) = conn.execute(sql.SQL("select count(*) from {}.{}").format(sql.Identifier(s), sql.Identifier(t))).fetchone()
            except psycopg.errors.InsufficientPrivilege:
                continue
            if n:
                seen[f"{s}.{t}"] = n
    assert seen == {"access.grant": 1, "access.consent_record": 2}


def test_a_reply_that_was_being_written_during_the_withdrawal_is_not_sent_or_kept(world):
    box = {}

    def withdraw_then_answer(kw):
        box["withdrawn"] = post(box["api"], {}, "/v1/withdraw").status_code
        return contract("a reply nobody should get")

    box["api"] = api(service(world, FakeAnthropic(gen=withdraw_then_answer)))
    r = chat(box["api"], SECRET)
    assert box["withdrawn"] == 200 and (r.status_code, r.json()) == (403, {"error": "grant_inactive"})
    assert holds(world, SECRET) == holds(world, "nobody should get") == []
    assert len(rows(world, "select 1 from twin.failed_turn")) == 1  # what the calls cost is still counted


# --- the two orders in which a write and a withdrawal can overlap ----------------------------------------------------------

def turn(cid) -> TurnRecord:
    return TurnRecord(cid, SECRET, NOW, {"messages": SECRET}, "sha", (), SECRET, SECRET, "m", {}, {"cost_usd": 0}, "pool")


def withdraw(conn) -> bool:
    return PostgresAccessStore(conn, OWNER_A).withdraw(FRIEND, scope_version="s", notice_version="n", language="en", purpose="p")


def writes(conn, cid, tid, claim):
    """Every write that can carry a friend's words or consent, by name: who writes it and how."""
    twin, review, access = PostgresTwinStore(conn, OWNER_A), PostgresReviewStore(conn, OWNER_A), PostgresAccessStore(conn, OWNER_A)
    versions = dict(scope_version="s", notice_version="n")
    return {
        "conversation": lambda: twin.create_conversation(FRIEND, as_of=NOW, notice_version="n", style_pool_id=None),
        "turn": lambda: twin.write_turn(FRIEND, turn(cid)),
        "agreement": lambda: access.agree(FRIEND, cid, language="en", purpose="p", **versions),
        "thumb": lambda: twin.record_thumb(FRIEND, tid, "up", None, **versions),
        "candidate": lambda: review.finish_alternative(OWNER, tid, claim, status="ready", text=SECRET, model_id="m", usage={"cost_usd": 0},
                                                       meta={}, shown_position=0, probability=1.0),
        "rewrite": lambda: review.record_rewrite(OWNER, tid, text=SECRET, tag="style", distance=1, edit_class="c", **versions),
    }


WRITES = ("conversation", "turn", "agreement", "thumb", "candidate", "rewrite")


@pytest.fixture()
def overlap(world):
    """Two connections, and a turn of the friend with a claimed second candidate."""
    with psycopg.connect(world, autocommit=True) as one, psycopg.connect(world, autocommit=True) as two:
        cid = PostgresTwinStore(one, OWNER_A).create_conversation(FRIEND, as_of=NOW, notice_version="n", style_pool_id=None)
        tid, _ = PostgresTwinStore(one, OWNER_A).write_turn(FRIEND, turn(cid))
        claim = PostgresReviewStore(one, OWNER_A).claim_alternative(OWNER, tid)
        yield world, one, two, (cid, tid, claim)


def waiting(run) -> tuple[threading.Thread, dict]:
    """`run` in a thread, started and by now blocked on a lock."""
    out: dict = {}

    def target():
        try:
            out["result"] = run()
        except Exception as e:  # noqa: BLE001 - the test looks at it
            out["error"] = e

    t = threading.Thread(target=target)
    t.start()
    time.sleep(0.4)
    assert t.is_alive(), out
    return t, out


@pytest.mark.parametrize("what", WRITES)
def test_a_write_that_overlaps_a_withdrawal_is_refused(overlap, what):
    world, one, two, ids = overlap
    with two.transaction():
        assert withdraw(two)
        t, out = waiting(writes(one, *ids)[what])
    t.join(10)
    assert isinstance(out.get("error"), TurnNotFound if what in ("candidate", "rewrite") else GrantInactive), out
    assert holds(world, SECRET) == [] and rows(world, "select event from access.consent_record") == [("withdrawn",)]
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)] and len(rows(world, "select 1 from twin.conversation")) == 1


@pytest.mark.parametrize("what", WRITES)
def test_a_withdrawal_that_overlaps_a_write_waits_and_erases_it(overlap, what):
    world, one, two, ids = overlap
    with one.transaction():
        writes(one, *ids)[what]()
        t, out = waiting(lambda: withdraw(two))
    t.join(10)
    assert out == {"result": True} and holds(world, SECRET) == []
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)]
    assert rows(world, "select event from access.consent_record order by at desc limit 1") == [("withdrawn",)]


def test_a_withdrawn_friend_is_given_no_rating_trials(world):
    with psycopg.connect(world, autocommit=True) as c:
        assert withdraw(c)
        with pytest.raises(RatingLoadError, match="was withdrawn"):
            PostgresRatingStore(c, OWNER_A).load(OWNER, [{"rater_id": "g1", "grant_id": GRANT, "group": "grantee", "key_sha256": "a" * 64}], [])


def test_a_refusal_while_the_grant_is_active_is_not_called_an_ended_grant(world):
    """Only an ended Grant turns a refused write into `GrantInactive`: a fault in a policy must still show as one."""
    with psycopg.connect(world, autocommit=True) as c, pytest.raises(psycopg.errors.InsufficientPrivilege), as_caller(c, FRIEND):
        c.execute("insert into twin.conversation (owner_id, grant_id, notice_version, language, as_of) values (%s, null, 'n', 'en', now())", [OWNER_A])
