"""S6, feedback capture: a thumb per rater and turn, with its scope and notice versions, a reason or none, and
`exclude_from_training` on a turn whose claim check failed. Postgres, a fake Anthropic client, no network."""

from __future__ import annotations

import dataclasses
import uuid

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402

from pg_harness import as_session, claims  # noqa: E402
from test_friend_gate import FRIEND_2, GRANT, GRANT_2, chat, http, post, rows, seed, service  # noqa: E402,F401
from twin_ask_fixtures import FakeAnthropic, config, contract  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
FB = "/v1/feedback"
EVENT = ("select kind, rater_role, rater_grant_id::text, consent_scope_version, notice_version, thumb, thumb_reason, "
         "exclude_from_training, revoked_at from twin.feedback_event order by created_at")


@pytest.fixture()
def world(db_url):
    seed(db_url)
    return db_url


def second_grantee(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                  " values (%s, %s, 'h2', %s, 'Sam', '{general}', 'active')", [GRANT_2, OWNER_A, FRIEND_2])


def grantee_turn(svc) -> str:
    r = chat(svc).json()
    assert r["turn_id"]
    return r["turn_id"]


def owner_turn(svc) -> str:
    return post(svc, {"conversation_id": None, "message": "hi"}, grant=None).json()["turn_id"]


def thumb(svc, turn, value="up", reason=None, **auth):
    return post(svc, {"turn_id": turn, "thumb": value} | ({"reason": reason} if reason else {}), FB, **auth)


# --- acceptance 1: one event with kind, role, versions, reason ----------------------------------------------------

def test_a_grantee_thumb_writes_one_event_with_its_versions_and_reason(world):  # S6 acceptance 1
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    r = thumb(svc, turn, "down", "wrong_fact")
    assert r.status_code == 200 and r.json() == {"recorded": True}
    cfg = config()
    assert rows(world, EVENT) == [("thumb", "grantee", GRANT, cfg.consent_scope_version, cfg.notice_version, "down", "wrong_fact", False, None)]
    assert rows(world, "select twin_turn_id::text, owner_id::text from twin.feedback_event") == [(turn, OWNER_A)]


def test_a_thumb_without_a_reason_stores_null(world):
    svc = http(service(world, FakeAnthropic()))
    assert thumb(svc, grantee_turn(svc), "up").status_code == 200
    assert rows(world, "select thumb, thumb_reason from twin.feedback_event") == [("up", None)]


def test_the_grantees_notice_version_is_the_one_its_conversation_agreed_to(world):
    """Not the Owner config's current version: a later notice change must not rewrite what was agreed."""
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    with psycopg.connect(world, autocommit=True) as c:
        c.execute("update twin.conversation set notice_version = 'agreed-v0'")
    assert thumb(svc, turn).status_code == 200
    assert rows(world, "select notice_version, consent_scope_version from twin.feedback_event") == [("agreed-v0", config().consent_scope_version)]


def test_an_owner_thumb_carries_the_owner_configs_versions(world):
    svc = http(service(world, FakeAnthropic()))
    turn = owner_turn(svc)
    assert thumb(svc, turn, "down", "not_like_owner", grant=None).status_code == 200
    cfg = config()
    assert rows(world, EVENT) == [("thumb", "owner", None, cfg.consent_scope_version, cfg.notice_version, "down", "not_like_owner", False, None)]


def test_the_ask_reply_returns_the_turn_id_and_null_for_a_notice(world):
    svc = http(service(world, FakeAnthropic()))
    first = post(svc, {"conversation_id": None, "message": "hi"}).json()
    assert first["notice"] and first["turn_id"] is None
    turn = chat(svc).json()["turn_id"]
    assert rows(world, "select id::text from twin.twin_turn") == [(turn,)]


# --- acceptance 2: own turns only; a second thumb replaces ---------------------------------------------------------

def test_two_thumbs_on_one_turn_replace_not_duplicate(world):  # S6 acceptance 2
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    assert thumb(svc, turn, "down", "off").status_code == 200
    assert thumb(svc, turn, "up").status_code == 200
    assert rows(world, "select thumb, thumb_reason from twin.feedback_event") == [("up", None)]  # the reason went with the old thumb
    assert thumb(svc, turn, "down", "wrong_fact").status_code == 200
    assert rows(world, "select thumb, thumb_reason from twin.feedback_event") == [("down", "wrong_fact")]


def test_the_owner_and_a_grantee_each_keep_their_own_thumb_but_a_grantee_cannot_rate_the_owners_turn(world):
    svc = http(service(world, FakeAnthropic()))
    mine = owner_turn(svc)
    theirs = grantee_turn(svc)
    assert thumb(svc, mine, "up", grant=None).status_code == 200
    assert thumb(svc, mine, "up", grant=None).status_code == 200  # the Owner's second thumb replaces too
    assert thumb(svc, mine).status_code == 404 and thumb(svc, mine, grant=GRANT_2).status_code == 403  # a Grantee on the Owner's turn
    assert thumb(svc, theirs, "down", grant=None).status_code == 404  # the Owner rates its own conversations only
    assert rows(world, "select rater_role, count(*) from twin.feedback_event group by 1") == [("owner", 1)]


def test_a_grantee_cannot_rate_another_grantees_turn(world):  # S6 acceptance 2, through the API
    second_grantee(world)
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    r = thumb(svc, turn, "up", grant=GRANT_2)
    assert r.status_code == 404 and r.json() == {"error": "turn_not_found"}
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)]
    assert thumb(svc, str(uuid.uuid4())).status_code == 404  # unknown: the same answer
    assert thumb(svc, turn, "up", owner_id=OWNER_B).status_code == 403  # another Owner's token is not a caller of this Twin


def test_each_grantee_has_its_own_thumb_on_its_own_turn(world):
    second_grantee(world)
    svc = http(service(world, FakeAnthropic()))
    t1 = grantee_turn(svc)
    first = post(svc, {"conversation_id": None, "message": "hi"}, grant=GRANT_2).json()
    t2 = post(svc, {"conversation_id": first["conversation_id"], "message": "hi", "agree": True}, grant=GRANT_2).json()["turn_id"]
    assert thumb(svc, t1, "up").status_code == 200 and thumb(svc, t2, "down", grant=GRANT_2).status_code == 200
    assert rows(world, "select rater_grant_id::text, thumb from twin.feedback_event order by thumb") == [(GRANT_2, "down"), (GRANT, "up")]


def test_a_grantee_cannot_write_feedback_directly_and_sees_only_its_own_thumbs(world):  # S6 acceptance 2, the role itself
    second_grantee(world)
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    assert thumb(svc, turn, "up").status_code == 200
    with psycopg.connect(world, autocommit=True) as c:
        other_turn = c.execute("select id from twin.twin_turn limit 1").fetchone()[0]
        c.execute("insert into twin.feedback_event (twin_turn_id, owner_id, kind, rater_role, consent_scope_version, notice_version, thumb)"
                  " values (%s, %s, 'thumb', 'owner', 's', 'n', 'down')", [other_turn, OWNER_A])  # the Owner's row, via the service role
        as_session(c, claims(OWNER_A, GRANT))
        ins = ("insert into twin.feedback_event (twin_turn_id, owner_id, kind, rater_role, rater_grant_id, consent_scope_version, notice_version,"
               " thumb{extra}) values (%s, %s, 'thumb', 'grantee', %s, 's', 'n', 'up'{more})")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):  # an insert of its own, bypassing record_thumb
            c.execute(ins.format(extra="", more=""), [turn, OWNER_A, GRANT])
        with pytest.raises(psycopg.errors.InsufficientPrivilege):  # as the other Grantee
            c.execute(ins.format(extra="", more=""), [turn, OWNER_A, GRANT_2])
        assert c.execute("select thumb from twin.feedback_event").fetchall() == [("up",)]  # its own thumb, not the Owner's
        assert c.execute("update twin.feedback_event set thumb = 'down'").rowcount == 0
        assert c.execute("update twin.feedback_event set exclude_from_training = true, revoked_at = now()").rowcount == 0
        assert c.execute("delete from twin.feedback_event").rowcount == 0
        as_session(c, claims(OWNER_A, GRANT_2))  # another Grantee sees none of them
        assert c.execute("select count(*) from twin.feedback_event").fetchone()[0] == 0
        assert c.execute("select twin.record_thumb(%s, 'up', null, 's', 'n')", [turn]).fetchone()[0] == "not_found"
        as_session(c, claims(OWNER_B, GRANT))  # a token of another Owner: no active Grant of that Owner's
        assert c.execute("select count(*) from twin.feedback_event").fetchone()[0] == 0
        assert c.execute("select twin.record_thumb(%s, 'up', null, 's', 'n')", [turn]).fetchone()[0] == "grant_inactive"
        as_session(c, claims(OWNER_A))  # the Owner sees both rows
        assert c.execute("select count(*) from twin.feedback_event").fetchone()[0] == 2
    assert rows(world, "select count(*) from twin.feedback_event") == [(2,)]


def test_the_function_derives_the_rater_so_a_grantee_cannot_choose_its_flags(world):
    """`record_thumb` takes no role, Grant, flag or revocation argument: a Grantee's row is always its own."""
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    with psycopg.connect(world, autocommit=True) as c:
        as_session(c, claims(OWNER_A, GRANT))
        assert c.execute("select twin.record_thumb(%s, 'up', null, 'scope-x', 'ignored-notice')", [turn]).fetchone()[0] == "recorded"
    assert rows(world, "select rater_role, rater_grant_id::text, consent_scope_version, notice_version, exclude_from_training, revoked_at "
                       "from twin.feedback_event") == [("grantee", GRANT, "scope-x", config().notice_version, False, None)]


# --- acceptance 3: a failed claim check ----------------------------------------------------------------------------

def test_a_thumb_on_a_failed_claim_check_is_flagged_exclude_from_training(world):  # S6 acceptance 3
    bad = contract("it is at the pier", claims=[("at the pier", [])])  # an uncited claim fails, also after the retry
    svc = http(service(world, FakeAnthropic(gen=bad)))
    r = chat(svc).json()
    assert rows(world, "select guard_outcome from twin.twin_turn") == [("dodged",)]
    assert thumb(svc, r["turn_id"], "down", "off").status_code == 200
    assert rows(world, "select exclude_from_training from twin.feedback_event") == [(True,)]


def test_a_thumb_on_a_passing_turn_is_not_flagged_and_the_flag_follows_a_replacement(world):
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    thumb(svc, turn)
    assert rows(world, "select exclude_from_training from twin.feedback_event") == [(False,)]
    with psycopg.connect(world, autocommit=True) as c:  # the check is read when the thumb is written
        c.execute("update twin.twin_turn set claim_check = '[{\"index\": 0, \"passed\": false, \"reason\": \"x\"}]'")
    thumb(svc, turn, "down")
    assert rows(world, "select exclude_from_training from twin.feedback_event") == [(True,)]


def test_an_owner_thumb_on_a_failed_claim_check_is_flagged_too(world):
    bad = contract("it is at the pier", claims=[("at the pier", [])])
    svc = http(service(world, FakeAnthropic(gen=bad)))
    turn = post(svc, {"conversation_id": None, "message": "hi"}, grant=None).json()["turn_id"]
    thumb(svc, turn, grant=None)
    assert rows(world, "select rater_role, exclude_from_training from twin.feedback_event") == [("owner", True)]


# --- acceptance 4: withdrawal erases; revoked_at keeps the row -----------------------------------------------------

def test_withdrawal_erases_the_grantees_events_and_only_theirs(world):  # S6 acceptance 4
    second_grantee(world)
    svc = http(service(world, FakeAnthropic()))
    t1 = grantee_turn(svc)
    first = post(svc, {"conversation_id": None, "message": "hi"}, grant=GRANT_2).json()
    t2 = post(svc, {"conversation_id": first["conversation_id"], "message": "hi", "agree": True}, grant=GRANT_2).json()["turn_id"]
    mine = owner_turn(svc)
    for t, kw in ((t1, {}), (t2, {"grant": GRANT_2}), (mine, {"grant": None})):
        assert thumb(svc, t, "up", **kw).status_code == 200
    assert post(svc, {}, "/v1/withdraw").status_code == 200
    assert rows(world, "select rater_role, rater_grant_id::text from twin.feedback_event order by rater_role") == [("grantee", GRANT_2), ("owner", None)]
    assert rows(world, "select feedback from access.erasure_tombstone") == [(1,)]


def test_revoked_at_keeps_the_row_and_a_new_thumb_does_not_undo_it(world):  # S6 acceptance 4
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    thumb(svc, turn, "up")
    with psycopg.connect(world, autocommit=True) as c:  # the Owner revokes the event (export hides it in S8): no delete
        as_session(c, claims(OWNER_A))
        assert c.execute("update twin.feedback_event set revoked_at = now()").rowcount == 1
    assert rows(world, "select thumb, revoked_at is not null from twin.feedback_event") == [("up", True)]
    thumb(svc, turn, "down")
    assert rows(world, "select thumb, revoked_at is not null from twin.feedback_event") == [("down", True)]


# --- the API's refusals ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("body", [
    {}, {"thumb": "up"}, {"turn_id": "not-a-uuid", "thumb": "up"}, {"turn_id": 5, "thumb": "up"},
    {"turn_id": "00000000-0000-4000-8000-0000000000aa"}, {"turn_id": "00000000-0000-4000-8000-0000000000aa", "thumb": "meh"},
    {"turn_id": "00000000-0000-4000-8000-0000000000aa", "thumb": "up", "reason": "off"},  # a reason only goes with "down"
    {"turn_id": "00000000-0000-4000-8000-0000000000aa", "thumb": "down", "reason": "not_like_him"},  # the retired value
    {"turn_id": "00000000-0000-4000-8000-0000000000aa", "thumb": "down", "reason": 3}, [], "x",
])
def test_a_bad_body_is_422_and_writes_nothing(world, body):
    svc = http(service(world, FakeAnthropic()))
    assert post(svc, body, FB).status_code == 422 and post(svc, body, FB, grant=None).status_code == 422
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)]


def test_no_token_is_401_and_the_opposite_of_a_thumb_is_not_a_default(world):
    svc = http(service(world, FakeAnthropic()))
    assert svc.post(FB, json={"turn_id": str(uuid.uuid4()), "thumb": "up"}).status_code == 401
    assert svc.get(FB).status_code == 405


def test_a_revoked_grant_is_403_and_nothing_is_written(world):
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    with psycopg.connect(world, autocommit=True) as c:
        c.execute("update access.grant set status = 'revoked', revoked_at = now() where id = %s", [GRANT])
    r = thumb(svc, turn, "up")
    assert r.status_code == 403 and r.json() == {"error": "grant_inactive"}
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)]


def test_a_paused_turn_is_not_ratable(world):
    cfg = dataclasses.replace(config(), grantee_daily_turns=1)
    svc = http(service(world, FakeAnthropic(), cfg=cfg))
    cid = chat(svc).json()["conversation_id"]
    paused = post(svc, {"conversation_id": cid, "message": "aur"}).json()
    assert paused["turn_id"] is None  # the pause line carries no turn id for the web to rate
    (turn,) = rows(world, "select id::text from twin.twin_turn where guard_outcome = 'paused'")[0]
    r = thumb(svc, turn, "up")
    assert r.status_code == 422 and r.json() == {"error": "turn_not_ratable"}
    assert rows(world, "select count(*) from twin.feedback_event") == [(0,)]


def test_an_erased_turn_is_404(world):
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    with psycopg.connect(world, autocommit=True) as c:
        c.execute("update twin.twin_turn set erased_at = now()")
    assert thumb(svc, turn).status_code == 404


def test_a_thumb_makes_no_model_call(world):
    client = FakeAnthropic()
    svc = http(service(world, client))
    turn = grantee_turn(svc)
    calls = len(client.calls)
    thumb(svc, turn, "down", "off")
    assert len(client.calls) == calls


def test_the_database_refuses_a_reason_on_a_thumb_up_and_an_unknown_reason(world):
    svc = http(service(world, FakeAnthropic()))
    turn = grantee_turn(svc)
    with psycopg.connect(world, autocommit=True) as c:
        as_session(c, claims(OWNER_A, GRANT))
        for args in (("up", "off"), ("down", "not_like_him"), ("sideways", None)):
            with pytest.raises(psycopg.errors.InvalidParameterValue):
                c.execute("select twin.record_thumb(%s, %s, %s, 's', 'n')", [turn, *args])
