"""Rating-only Grants for stranger raters (laadtushar/splinter#146, preregistration H8): the rating and nothing else, refused by
the database (every table and function, as the stranger's own claims) and by every other /v1 route; the notice before the
first item; withdrawal; the loader's group/kind match. Synthetic data; needs Postgres; no network."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from splinter.eval import rating_site  # noqa: E402
from splinter.eval import rating_trials as rt  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from splinter.twin.grantadmin import GrantAdminService  # noqa: E402
from splinter.twin.rating import RatingService  # noqa: E402
from splinter.twin.ratelimit import IpRateLimiter  # noqa: E402
from splinter.twin.review import ReviewService  # noqa: E402

from pg_harness import as_session, claims  # noqa: E402
from test_friend_gate import post, rows, service  # noqa: E402
from test_rating_trials import make_world, roster  # noqa: E402
from test_rls import FRIEND_A, seed_owner  # noqa: E402
from twin_ask_fixtures import JWT_SECRET, FakeAnthropic  # noqa: E402
from twin_fixtures import OWNER_A  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
STRANGER = "00000000-0000-4000-8000-0000000000f1"


@pytest.fixture(scope="module")
def files():
    arms, texts, thread_of, answers, _, _ = make_world({"th0": 250})
    return rt.build(arms, texts, thread_of, answers, roster(1, 1), seed=20261221)[1]


@pytest.fixture()
def world(db_url, files, tmp_path, monkeypatch, capsys):
    """Data in every chat table, one Grantee (FRIEND_A) and one stranger whose trial file is loaded."""
    with psycopg.connect(db_url, autocommit=True) as c:
        seed_owner(c, OWNER_A, grant_id=FRIEND_A, facets=["friends"])
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status, kind)"
                  " values (%s, %s, 'hs', 'Person-ssssssss', 'Stranger', '{}', 'active', 'stranger')", [STRANGER, OWNER_A])
    for rid, data in files.items():
        (tmp_path / f"trials_{rid}.jsonl").write_bytes(data)
    (tmp_path / "owner.json").write_text(json.dumps(claims(OWNER_A)))
    monkeypatch.setenv("DATABASE_URL", db_url)

    def load(assign: str, rid: str):
        code = rating_site.main(["load", "--owner-id", OWNER_A, "--claims-json", str(tmp_path / "owner.json"), "--assign", assign,
                                 str(tmp_path / f"trials_{rid}.jsonl")])
        return code, capsys.readouterr().err

    assert load(f"s0={STRANGER}", "s0")[0] == 0
    return db_url, load


def api(db_url):
    svc = service(db_url, FakeAnthropic())
    app = create_app(svc, verifier=TokenVerifier(legacy_secret=JWT_SECRET), review=ReviewService(svc),
                     grants=GrantAdminService(svc.database, OWNER_A), rating=RatingService(svc.database, svc.config),
                     rate_limiter=IpRateLimiter(per_minute=100000, burst=100000, trusted_hops=1))
    return TestClient(app)


def call(c, path, body=None):
    return post(c, {} if body is None else body, f"/v1/rating/{path}", grant=STRANGER)


def agree(c):
    notice = call(c, "next").json()["notice"]
    return call(c, "agree", {"version": notice["version"]})


def test_the_notice_comes_before_anything_and_the_agreement_is_recorded(world):
    db_url, _ = world
    c = api(db_url)
    first = call(c, "next").json()
    assert first["state"] == "notice" and set(first["notice"]) == {"version", "language", "text"}
    for word in ("research study", "What is stored", "attributed to you", "Withdraw"):
        assert word in first["notice"]["text"]
    assert "{" not in first["notice"]["text"]  # every placeholder filled
    for path, body in (("covariates", {"texting_frequency": 1, "ai_familiarity": 1}), ("answer", {"id": "s0-p001", "ranking": ["o1"]})):
        assert call(c, path, body).json() == {"error": "notice_first"}
    assert call(c, "agree", {"version": "rating-old"}).json()["state"] == "notice"
    assert rows(db_url, "select count(*) from access.consent_record where grant_id = %s", [STRANGER]) == [(0,)]
    with psycopg.connect(db_url, autocommit=True) as conn:  # the database refuses on its own too
        as_session(conn, claims(OWNER_A, STRANGER))
        assert conn.execute("select twin.record_covariates(1, 1)").fetchone() == ("notice_first",)
        assert conn.execute("select twin.record_rating('s0-p001', 'left', 1, null)").fetchone() == ("notice_first",)

    assert agree(c).json() == {"state": "covariates"}
    assert rows(db_url, "select kind, event, notice_version from access.consent_record where grant_id = %s", [STRANGER]) \
        == [("rating", "agreed", first["notice"]["version"])]
    item = call(c, "covariates", {"texting_frequency": 1, "ai_familiarity": 3}).json()["item"]
    ranking = [o["option_id"] for o in item["options"]]
    assert call(c, "answer", {"id": item["id"], "ranking": ranking}).json()["done"] == 1


def test_withdrawal_erases_the_strangers_ratings_and_ends_access(world):
    db_url, _ = world
    c = api(db_url)
    agree(c)
    call(c, "covariates", {"texting_frequency": 2, "ai_familiarity": 2})
    version = rows(db_url, "select notice_version from access.consent_record where grant_id = %s", [STRANGER])[0][0]
    assert post(c, {}, "/v1/withdraw", grant=STRANGER).json() == {"withdrawn": True}
    assert rows(db_url, "select count(*) from twin.rating_item") == [(0,)]
    assert rows(db_url, "select count(*) from twin.rating_rater") == [(0,)]
    assert rows(db_url, "select kind, notice_version from access.consent_record where grant_id = %s and event = 'withdrawn'", [STRANGER]) \
        == [("rating", version)]
    assert call(c, "next").json() == {"error": "grant_inactive"}


def test_every_other_route_refuses_the_stranger_and_nothing_is_written(world):
    db_url, _ = world
    c = api(db_url)
    agree(c)
    bodies = {"/v1/ask": {"conversation_id": None, "message": "hello"}, "/v1/feedback": {"turn_id": FRIEND_A, "thumb": "up"}}
    paths = [r.path for r in c.app.routes if r.path.startswith("/v1/") and not r.path.startswith("/v1/rating/") and r.path != "/v1/withdraw"]
    assert {"/v1/ask", "/v1/feedback", "/v1/review/queue", "/v1/grants/list"} <= set(paths)
    before = rows(db_url, "select (select count(*) from twin.conversation), (select count(*) from twin.twin_turn),"
                          " (select count(*) from twin.feedback_event)")
    for path in paths:
        r = post(c, bodies.get(path, {}), path, grant=STRANGER)
        assert r.status_code == 403 and r.json()["error"] in ("grant_inactive", "forbidden"), (path, r.text)
    assert rows(db_url, "select (select count(*) from twin.conversation), (select count(*) from twin.twin_turn),"
                        " (select count(*) from twin.feedback_event)") == before


def test_sql_with_the_strangers_claims_reads_and_writes_nothing_but_its_own_rating(world):
    db_url, _ = world
    c = api(db_url)
    agree(c)
    own = {"twin.rating_rater": 1, "twin.rating_item": None, "access.consent_record": 1}
    with psycopg.connect(db_url, autocommit=True) as conn:
        tables = [r[0] for r in conn.execute(
            "select n.nspname || '.' || c.relname from pg_class c join pg_namespace n on n.oid = c.relnamespace"
            " where n.nspname in ('access', 'records', 'twin', 'public') and c.relkind in ('r', 'v', 'm', 'p') order by 1")]
        assert {"records.record", "records.unit", "twin.twin_turn", "access.grant", "twin.eval_turn"} <= set(tables)
        for table in tables:
            as_session(conn, claims(OWNER_A, STRANGER))
            try:
                n = conn.execute(f"select count(*) from {table}").fetchone()[0]
            except psycopg.errors.InsufficientPrivilege:
                continue
            if own.get(table, 0) is None:
                assert n > 0, table
            else:
                assert n == own.get(table, 0), table
        as_session(conn, claims(OWNER_A, STRANGER))
        assert conn.execute("select access.active_grant_facets()").fetchone() == (None,)
        assert conn.execute("select * from twin.turns_today(now() - interval '1 day')").fetchone() == (0, 0)
        assert conn.execute("select twin.month_spend(now() - interval '1 day', now() + interval '1 day')").fetchone() == (0,)
        assert conn.execute("select twin.record_thumb(%s, 'up', null, 's', 'n')", [FRIEND_A]).fetchone() == ("grant_inactive",)
        assert conn.execute("select * from access.owner_grants()").fetchall() == []
        assert conn.execute("select * from twin.rating_progress()").fetchall() == []
        insert_consent = ("insert into access.consent_record (owner_id, grant_id, kind, scope_version, notice_version, language, purpose, event)"
                          " values (%s, %s, %s, 's', 'n', 'en', 'p', 'agreed')")
        for sql, args in (
                (insert_consent, [OWNER_A, STRANGER, "twin_chat"]),
                (insert_consent, [OWNER_A, FRIEND_A, "rating"]),
                ("insert into twin.conversation (owner_id, grant_id, notice_version, language, as_of) values (%s, %s, 'n', 'en', now())",
                 [OWNER_A, STRANGER]),
                ("insert into records.record (id, owner_id, event_date, author, thread, text, source_kind, facet_id, quotable, trainable)"
                 " values ('\\x99', %s, now(), 'owner', 't', 'x', 'w', 'friends', true, true)", [OWNER_A])):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(sql, args)
        assert conn.execute("update access.grant set kind = 'grantee', facet_ids = '{friends}' where id = %s", [STRANGER]).rowcount == 0


def test_the_loader_and_the_database_tie_the_rater_group_to_the_grants_kind(world):
    db_url, load = world
    before = rows(db_url, "select count(*) from twin.rating_rater")
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("delete from twin.rating_rater")
    for assign, rid in ((f"s0={FRIEND_A}", "s0"), (f"g0={STRANGER}", "g0")):
        code, err = load(assign, rid)
        assert code == 2 and "kind" in err
    assert rows(db_url, "select count(*) from twin.rating_rater") == [(0,)] and before == [(1,)]
    assert load(f"g0={FRIEND_A}", "g0")[0] == 0


def test_a_rating_only_grant_takes_no_facet_and_is_not_in_the_training_scope(world):
    db_url, _ = world
    owner = OwnerCaller(OWNER_A, claims(OWNER_A))
    r = post(api(db_url), {"grant_id": STRANGER, "facet_ids": ["friends"]}, "/v1/grants/facets", grant=None)
    assert r.status_code == 422 and r.json() == {"error": "rating_only"}
    with psycopg.connect(db_url, autocommit=True) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute("update access.grant set facet_ids = '{friends}' where id = %s", [STRANGER])
        # its empty Facet set must not empty the set every Grant shares (voice.export.scope_of)
        assert [g.id for g in Database.training_export_reader(conn, OWNER_A).read(owner).grants] == [FRIEND_A]
