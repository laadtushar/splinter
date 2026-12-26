"""The rating page's server side (laadtushar/splinter#146): build -> load -> rate over HTTP -> export -> score on synthetic
data, and every refusal: another rater's item, signed out, the Owner, the key file, a second rating, ratings before the
analysis commit. Needs Postgres; no network."""

from __future__ import annotations

import dataclasses
import json
import re
import subprocess
import sys
from collections import Counter

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from splinter.eval import rating_score as rs  # noqa: E402
from splinter.eval import rating_site  # noqa: E402
from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.rating import RatingService  # noqa: E402
from splinter.twin.ratelimit import IpRateLimiter  # noqa: E402

import pg_harness  # noqa: E402
from pg_harness import as_session, claims  # noqa: E402
from test_friend_gate import post, rows, service  # noqa: E402
from test_rating_sittings_topic import build as build_topic, topic_world  # noqa: E402
from test_rating_trials import build, make_world, roster  # noqa: E402
from twin_ask_fixtures import JWT_SECRET, FakeAnthropic, config  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B  # noqa: E402
from file_modes import owner_only  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
G0 = "00000000-0000-4000-8000-0000000000e0"
G1 = "00000000-0000-4000-8000-0000000000e1"
G_NONE = "00000000-0000-4000-8000-0000000000e2"  # an active Grant with no trials
RATERS = {"g0": G0, "g1": G1}
COMMIT = "a" * 40
BLIND_WORDS = re.compile(r'"(arm|real_side|a3_side|task|seed|correct|score|stratum|item_id|dodge)"')


@pytest.fixture(scope="module")
def trials():
    arms, texts, thread_of, answers, _, _ = make_world({"th0": 250, "th1": 250})
    key, files, _ = build(arms, texts, thread_of, answers, roster(2, 0), seed=20261221)
    return key, files


@pytest.fixture()
def world(db_url, trials, tmp_path, monkeypatch, capsys):
    """Three active Grants; the trial files of g0 and g1 loaded by the Owner's command."""
    with psycopg.connect(db_url, autocommit=True) as c:
        for n, grant in enumerate((G0, G1, G_NONE)):
            c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                      " values (%s, %s, %s, 'Person-zzzzzzzz', 'Friend', %s, 'active')", [grant, OWNER_A, f"h{n}", ["general"]])
    key, files = trials
    for rid, data in files.items():
        (tmp_path / f"trials_{rid}.jsonl").write_bytes(data)
    (tmp_path / "key.jsonl").write_bytes(key)
    (tmp_path / "owner.json").write_text(json.dumps(claims(OWNER_A)))
    monkeypatch.setenv("DATABASE_URL", db_url)

    def cli(cmd, *args):
        code = rating_site.main([cmd, "--owner-id", OWNER_A, "--claims-json", str(tmp_path / "owner.json"), *map(str, args)])
        out = capsys.readouterr()
        return code, json.loads(out.out) if code == 0 else out.err

    assert cli("load", "--assign", f"g0={G0}", "--assign", f"g1={G1}", tmp_path / "trials_g0.jsonl", tmp_path / "trials_g1.jsonl") \
        == (0, {"raters": 2, "items": 720})
    return db_url, tmp_path, cli


def api(db_url):
    svc = service(db_url, FakeAnthropic())
    return TestClient(create_app(svc, verifier=TokenVerifier(legacy_secret=JWT_SECRET), rating=RatingService(svc.database, svc.config),
                                 rate_limiter=IpRateLimiter(per_minute=100000, burst=100000, trusted_hops=1)))


def call(c, path, body=None, grant=G0, **auth):
    return post(c, {} if body is None else body, f"/v1/rating/{path}", grant=grant, **auth)


def agree(c, grant=G0):
    r = call(c, "next", grant=grant).json()
    return call(c, "agree", {"version": r["notice"]["version"]}, grant).json() if r["state"] == "notice" else r


def start(c, grant=G0):
    agree(c, grant)
    r = call(c, "covariates", {"texting_frequency": 4, "ai_familiarity": 6}, grant)
    assert r.status_code == 200, r.text
    return r.json()


def answer_for(item, n):
    if item["kind"] == "pool":
        return {"id": item["id"], "ranking": [o["option_id"] for o in reversed(item["options"])]}
    return {"id": item["id"], "choice": "left" if n % 3 else "right", "confidence": n % 5 + 1}


def saved(db_url):
    return rows(db_url, "select count(*) from twin.rating_response")[0][0]


# --- the whole path ------------------------------------------------------------------------------------------------

def test_build_load_rate_release_export_score(world, trials):
    db_url, tmp, cli = world
    c = api(db_url)
    assert call(c, "next").json()["state"] == "notice" and agree(c) == {"state": "covariates"}  # a Grantee is asked too
    state, seen = start(c), []
    while state["state"] == "item":
        item = state["item"]
        assert state["done"] == len(seen) and state["total"] == 360 and state["sessions"] == 4
        assert set(item) == ({"id", "kind", "session", "prompt", "options"} if item["kind"] == "pool"
                             else {"id", "kind", "session", "prompt", "question", "left", "right"})
        assert state["session_started"] == any(s["session"] == item["session"] for s in seen)
        r = call(c, "answer", answer_for(item, len(seen)))
        assert r.status_code == 200 and not BLIND_WORDS.search(r.text), r.text
        seen.append(item)
        state = r.json()
    assert state == {"state": "closing", "done": 360, "total": 360}  # no topic trial here, so no recognition question
    assert call(c, "closing", {"looked_up": False}).json() == {"state": "done", "done": 360, "total": 360}
    assert [s["kind"] for s in seen] == ["pool"] * 60 + ["trial"] * 300  # every ranking pool before any trial
    assert [s["session"] for s in seen] == sorted(s["session"] for s in seen) and {s["session"] for s in seen} == {1, 2, 3, 4}
    assert Counter(s["session"] for s in seen) == {1: 90, 2: 90, 3: 90, 4: 90}
    start(c, G1)  # the second rater, through the same database function, on one connection
    with psycopg.connect(db_url, autocommit=True) as conn:
        as_session(conn, claims(OWNER_A, G1))
        for n, (iid, kind, options) in enumerate(conn.execute("select item_id, kind, options from twin.rating_item order by seq").fetchall()):
            body = answer_for({"id": iid, "kind": kind, "options": options}, n + 1)
            args = [iid, body.get("choice"), body.get("confidence"), json.dumps(body["ranking"]) if kind == "pool" else None]
            assert conn.execute("select twin.record_rating(%s, %s, %s, %s::jsonb)", args).fetchone() == ("recorded",)
    assert cli("progress") == (0, {"raters": [{"rater_id": r, "group": "grantee", "done": 360, "total": 360, "covariates": True} for r in ("g0", "g1")]})
    out, cov = tmp / "ratings.jsonl", tmp / "covariates.jsonl"
    code, err = cli("export", "--out", out)
    assert code == 2 and "not released" in err and not out.exists()
    assert cli("release", "--analysis-commit", COMMIT)[0] == 0
    assert cli("release", "--analysis-commit", "b" * 40)[0] == 2  # the record is not changed
    assert cli("export", "--out", out, "--covariates-out", cov) == (0, {"analysis_commit": COMMIT, "ratings": 720, "raters_with_covariates": 2})
    assert cli("export", "--out", out)[0] == 2 and owner_only(out)
    assert json.loads(cov.read_text().splitlines()[0]) == {"rater_id": "g0", "texting_frequency": 4, "ai_familiarity": 6, "looked_up": False}

    key, files = trials
    joined = rs.join(list(files.values()), key, out.read_bytes())
    assert (len(joined["trials"]), len(joined["pools"])) == (600, 120)
    report = tmp / "report.json"
    assert rs.main(["score", "--trials", str(tmp / "trials_g0.jsonl"), "--trials", str(tmp / "trials_g1.jsonl"), "--key", str(tmp / "key.jsonl"),
                    "--ratings", str(out), "--report-out", str(report), "--reps", "20"]) == 0
    assert {"H1", "H1b", "H4", "H7", "H8"} <= set(json.loads(report.read_text()))
    scored = tmp / "with_covariates.json"
    assert rs.main(["score", "--trials", str(tmp / "trials_g0.jsonl"), "--trials", str(tmp / "trials_g1.jsonl"), "--key", str(tmp / "key.jsonl"),
                    "--ratings", str(out), "--covariates", str(cov), "--report-out", str(scored), "--reps", "20"]) == 0
    assert "covariate_correlations_exploratory" in json.loads(scored.read_text())


def said(n):
    return "yes" if n % 10 == 0 else "unsure" if n % 10 == 5 else "no"


def test_topic_trials_load_rate_and_score(world, tmp_path):
    """A stranger's topic trials go through the database (its session and 'writing' checks), the page's routes and the scorer."""
    db_url, _, cli = world
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("update access.grant set kind = 'stranger', facet_ids = '{}' where id = %s", [G_NONE])
    shared, public = topic_world(31, threads=1)
    key, files, _ = build_topic(shared, [{"rater_id": "s9", "group": "stranger", "threads": []}], public_topics=public)
    (tmp_path / "trials_s9.jsonl").write_bytes(files["s9"])
    assert cli("load", "--assign", f"s9={G_NONE}", tmp_path / "trials_s9.jsonl") == (0, {"raters": 1, "items": 150})
    c = api(db_url)
    state, seen = start(c, G_NONE), []
    while state["state"] == "item":
        seen.append(state["item"])
        item = state["item"]
        state = call(c, "answer", answer_for(item, len(seen)), grant=G_NONE).json()
        if item.get("question") == "writing":  # asked after the choice is saved, with the same texts and never the choice
            assert state == {"state": "seen", "done": len(seen), "total": 150, "item": {k: item[k] for k in ("id", "session", "prompt", "left", "right")}}
            state = call(c, "seen", {"id": item["id"], "seen": said(len(seen))}, grant=G_NONE).json()
        else:
            assert state["state"] == "item"
    assert state == {"state": "closing", "done": 150, "total": 150}
    assert call(c, "closing", {"looked_up": True}, grant=G_NONE).json() == {"state": "done", "done": 150, "total": 150}
    assert Counter(s["session"] for s in seen) == {1: 75, 2: 75}
    assert [s.get("question") for s in seen[-30:]] == ["writing"] * 30
    assert cli("release", "--analysis-commit", COMMIT)[0] == 0
    out = tmp_path / "r.jsonl"
    cov = tmp_path / "c.jsonl"
    assert cli("export", "--out", out, "--covariates-out", cov)[0] == 0
    assert rs.read_lookups(cov.read_bytes()) == {"answered": 1, "looked_up": 1, "unanswered": 0}
    exported = [json.loads(x) for x in out.read_text().splitlines()]
    assert Counter(r.get("seen", "not asked") for r in exported) == {"not asked": 120, "no": 24, "yes": 3, "unsure": 3}
    report = rs.analyse(rs.join([files["s9"]], key, out.read_bytes()), reps=20)
    assert report["H1t"]["raters"] == 1 and report["H1t"]["groups"]["stranger"]["raters"] == 1
    left = report["H1t_not_recognised_sensitivity"]
    assert {s: left["answers"]["A0"][s] + left["answers"]["A3"][s] for s in left["answers"]["A0"]} == {"yes": 3, "no": 24, "unsure": 3, "unanswered": 0}
    assert not any("recognised" in k for k in (*report["secondary_family_input"], *report["secondary_family_not_run"]))


def load_topic(world, tmp_path):
    """A stranger's file cut to its last two topic trials: (client, the two item ids)."""
    db_url, _, cli = world
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("update access.grant set kind = 'stranger', facet_ids = '{}' where id = %s", [G_NONE])
    shared, public = topic_world(31, threads=1)
    _, files, _ = build_topic(shared, [{"rater_id": "s9", "group": "stranger", "threads": []}], public_topics=public)
    (tmp_path / "trials_s9.jsonl").write_bytes(files["s9"])
    assert cli("load", "--assign", f"s9={G_NONE}", tmp_path / "trials_s9.jsonl")[0] == 0
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("delete from twin.rating_item where rater_id = 's9' and seq <= 148")
        ids = [r[0] for r in c.execute("select item_id from twin.rating_item where rater_id = 's9' order by seq")]
    c = api(db_url)
    start(c, G_NONE)
    return c, ids


def test_the_recognition_and_closing_questions_are_asked_once_and_in_order(world, tmp_path):
    db_url, _, cli = world
    c, (one, two) = load_topic(world, tmp_path)
    go = lambda path, body: (lambda r: (r.status_code, r.json()))(call(c, path, body, grant=G_NONE))  # noqa: E731
    pick = lambda i: {"id": i, "choice": "left", "confidence": 3}  # noqa: E731
    assert go("seen", {"id": one, "seen": "no"}) == (404, {"error": "not_found"})  # nothing saved for it yet
    assert go("closing", {"looked_up": False}) == (409, {"error": "out_of_order"})
    assert go("answer", pick(one))[1]["state"] == "seen"
    assert go("next", {})[1]["item"]["id"] == one  # a reload asks it again
    assert go("answer", pick(two)) == (409, {"error": "seen_first"})
    for bad in ({"id": one}, {"id": one, "seen": "maybe"}, {"id": one, "seen": True}, {"seen": "no"}):
        assert go("seen", bad)[0] == 422
    assert go("seen", {"id": one, "seen": "unsure"})[1]["item"]["id"] == two
    assert go("seen", {"id": one, "seen": "no"}) == (409, {"error": "already_answered"})
    assert go("answer", pick(two))[1]["state"] == "seen"
    assert go("closing", {"looked_up": False}) == (409, {"error": "out_of_order"})  # the last recognition question is open
    assert go("seen", {"id": two, "seen": "yes"})[1] == {"state": "closing", "done": 2, "total": 2}
    for bad in ({}, {"looked_up": None}, {"looked_up": "no"}, {"looked_up": 0}):
        assert go("closing", bad)[0] == 422
    assert go("closing", {"looked_up": True})[1]["state"] == "done"
    assert go("closing", {"looked_up": False}) == (409, {"error": "already_answered"})
    assert rows(db_url, "select seen from twin.rating_response order by seen") == [("unsure",), ("yes",)]
    assert rows(db_url, "select looked_up from twin.rating_closing") == [(True,)]
    # the Owner reads neither before the release, another rater never, and nobody writes them past the functions
    with psycopg.connect(db_url, autocommit=True) as conn:
        n = lambda t: conn.execute(f"select count(*) from {t}").fetchone()[0]  # noqa: E731
        as_session(conn, claims(OWNER_A))
        assert (n("twin.rating_closing"), n("twin.rating_response")) == (0, 0)
        as_session(conn, claims(OWNER_A, G1))
        assert (n("twin.rating_closing"), n("twin.rating_response")) == (0, 0)
        assert conn.execute("select twin.record_seen(%s, 'no')", [one]).fetchone()[0] in ("notice_first", "not_found")
        as_session(conn, claims(OWNER_A, G_NONE))
        assert n("twin.rating_closing") == 1
        for sql in ("update twin.rating_closing set looked_up = false", "delete from twin.rating_closing", "update twin.rating_response set seen = 'no'",
                    f"insert into twin.rating_closing (owner_id, rater_id, looked_up) values ('{OWNER_A}', 's9', false)"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(sql)
    assert cli("release", "--analysis-commit", COMMIT)[0] == 0
    with psycopg.connect(db_url, autocommit=True) as conn:
        as_session(conn, claims(OWNER_A))
        assert conn.execute("select looked_up from twin.rating_closing").fetchall() == [(True,)]
    assert post(c, {}, "/v1/withdraw", grant=G_NONE).status_code == 200
    assert rows(db_url, "select count(*) from twin.rating_closing") == [(0,)]


def test_load_refuses_sessions_that_skip_or_run_backwards(world, trials, tmp_path):
    _, _, cli = world
    head, *body = [json.loads(x) for x in trials[1]["g0"].decode().splitlines()]
    for n, change in enumerate(({"session": 5}, {"session": 0}, {"session": True}, {"session": 3}, {"session": 2})):
        bad = [head, body[0] | change, *body[1:]]  # the first row shown: it must be in sitting 1
        (tmp_path / f"bad{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
        code, err = cli("load", "--assign", f"g0={G0}", tmp_path / f"bad{n}.jsonl")
        assert code == 2 and ("session" in err or "field" in err), err


# --- refusals --------------------------------------------------------------------------------------------------------

BODIES = [("next", {}), ("covariates", {"texting_frequency": 1, "ai_familiarity": 1}), ("answer", {"id": "g0-p001", "ranking": ["o1", "o2", "o3", "o4"]}),
          ("seen", {"id": "g0-t001", "seen": "no"}), ("closing", {"looked_up": False})]


@pytest.mark.parametrize("path,body", BODIES)
def test_signed_out_and_the_owner_are_refused(world, path, body):
    db_url, *_ = world
    c = api(db_url)
    assert c.post(f"/v1/rating/{path}", json=body).status_code == 401
    r = call(c, path, body, grant=None)
    assert r.status_code == 403 and r.json() == {"error": "forbidden"}
    assert call(c, path, body, owner_id=OWNER_B).status_code == 403
    assert saved(db_url) == 0


@pytest.mark.parametrize("path,body", BODIES)
def test_a_revoked_grant_is_refused(world, path, body):
    db_url, *_ = world
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute("update access.grant set status = 'revoked', revoked_at = now() where id = %s", [G0])
    r = call(api(db_url), path, body)
    assert r.status_code == 403 and r.json() == {"error": "grant_inactive"} and saved(db_url) == 0


def test_another_raters_item_is_not_found_and_nothing_is_saved(world):
    db_url, *_ = world
    c = api(db_url)
    start(c)
    r = call(c, "answer", {"id": "g1-p001", "ranking": ["o1", "o2", "o3", "o4"]})
    assert r.status_code == 404 and r.json() == {"error": "not_found"} and saved(db_url) == 0
    assert agree(c, G_NONE) == {"state": "not_assigned"}
    r = call(c, "answer", {"id": "g0-p001", "ranking": ["o1", "o2", "o3", "o4"]}, grant=G_NONE)
    assert r.status_code == 404 and r.json() == {"error": "not_assigned"} and saved(db_url) == 0


def test_order_covariates_first_and_a_saved_rating_cannot_change(world):
    db_url, *_ = world
    c = api(db_url)
    first = {"id": "g0-p001", "ranking": ["o1", "o2", "o3", "o4"]}
    assert call(c, "answer", first).json() == {"error": "notice_first"}
    agree(c)
    assert call(c, "answer", first).json() == {"error": "covariates_first"}
    start(c)
    assert call(c, "covariates", {"texting_frequency": 1, "ai_familiarity": 1}).json() == {"error": "already_answered"}
    for iid in ("g0-p002", "g0-t001"):  # not the next item; an opinion trial can never come before the pools
        assert call(c, "answer", {"id": iid, "choice": "left", "confidence": 3}).json() == {"error": "out_of_order"}
    for bad in ({"ranking": ["o1", "o2", "o3"]}, {"ranking": ["o1", "o1", "o3", "o4"]}, {"choice": "left", "confidence": 3}):
        assert call(c, "answer", {"id": "g0-p001"} | bad).json() == {"error": "invalid"}
    for bad in ({"id": "g0-p001"}, {"id": "g0-p001", "choice": "left"}, {"id": "g0-p001", "choice": "left", "confidence": 6},
                {"id": "g0-p001", "choice": "left", "confidence": True}, {"choice": "left", "confidence": 1}):
        assert call(c, "answer", bad).status_code == 422
    assert call(c, "answer", first).status_code == 200
    again = call(c, "answer", first | {"ranking": ["o4", "o3", "o2", "o1"]})
    assert again.status_code == 409 and again.json() == {"error": "already_rated"}
    assert rows(db_url, "select ranking from twin.rating_response") == [(first["ranking"],)]


def test_row_level_security(world):
    db_url, *_ = world
    c = api(db_url)
    start(c)
    assert call(c, "answer", {"id": "g0-p001", "ranking": ["o1", "o2", "o3", "o4"]}).status_code == 200
    with psycopg.connect(db_url, autocommit=True) as conn:
        def n(table):
            return conn.execute(f"select count(*) from {table}").fetchone()[0]

        as_session(conn, claims(OWNER_A, G0))
        assert (n("twin.rating_rater"), n("twin.rating_item"), n("twin.rating_response")) == (1, 360, 1)
        for sql in ("insert into twin.rating_response (owner_id, item_id, choice, confidence) values (%s, 'g0-t001', 'left', 1)",
                    "update twin.rating_response set confidence = 5 where owner_id = %s", "delete from twin.rating_response where owner_id = %s",
                    "insert into twin.rating_release (owner_id, analysis_commit) values (%s, repeat('c', 40))"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(sql, [OWNER_A])
        as_session(conn, claims(OWNER_A, G1))
        assert (n("twin.rating_item"), n("twin.rating_response")) == (360, 0)
        as_session(conn, claims(OWNER_A))  # the Owner: trials yes, saved ratings not before the release
        assert (n("twin.rating_item"), n("twin.rating_response")) == (720, 0)
        for sql in ("update twin.rating_response set confidence = 5", "delete from twin.rating_item"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(sql)
        conn.execute("insert into twin.rating_release (owner_id, analysis_commit) values (%s, %s)", [OWNER_A, COMMIT])
        assert n("twin.rating_response") == 1
        as_session(conn, claims(OWNER_B))
        assert [n(t) for t in ("twin.rating_rater", "twin.rating_item", "twin.rating_response", "twin.rating_release")] == [0, 0, 0, 0]


def test_withdrawal_erases_the_raters_trials_and_ratings(world):
    db_url, *_ = world
    c = api(db_url)
    start(c)
    assert call(c, "answer", {"id": "g0-p001", "ranking": ["o1", "o2", "o3", "o4"]}).status_code == 200
    assert post(c, {}, "/v1/withdraw", grant=G0).status_code == 200
    assert saved(db_url) == 0 and rows(db_url, "select rater_id, count(*) from twin.rating_item group by 1") == [("g1", 360)]
    assert rows(db_url, "select kind, event from access.consent_record where grant_id = %s order by 1, 2", [G0]) \
        == [("rating", "agreed"), ("rating", "withdrawn"), ("twin_chat", "withdrawn")]


def test_no_answer_is_taken_once_the_ratings_are_released(world):
    """Two exports of one study must be the same: after the release every function that saves an answer refuses, over HTTP and
    by SQL. A rater still reads its own rows and can still withdraw."""
    db_url, tmp, cli = world
    c = api(db_url)
    state = start(c)
    for n in range(5):
        state = call(c, "answer", answer_for(state["item"], n)).json()
    agree(c, G1)  # a rater who has not answered the two questions yet
    assert cli("release", "--analysis-commit", COMMIT)[0] == 0
    assert cli("export", "--out", tmp / "look1.jsonl")[1]["ratings"] == 5

    closed = {"error": "rating_closed"}
    for path, body, grant in (("answer", answer_for(state["item"], 5), G0), ("seen", {"id": state["item"]["id"], "seen": "no"}, G0),
                              ("closing", {"looked_up": False}, G0), ("covariates", {"texting_frequency": 1, "ai_familiarity": 1}, G1)):
        r = call(c, path, body, grant)
        assert (r.status_code, r.json()) == (409, closed), path
    with psycopg.connect(db_url, autocommit=True) as conn:
        as_session(conn, claims(OWNER_A, G0))
        for sql in ("select twin.record_covariates(1, 1)", "select twin.record_rating('g0-p006', null, null, '[]'::jsonb)",
                    "select twin.record_seen('g0-t001', 'no')", "select twin.record_closing(false)"):
            assert conn.execute(sql).fetchone() == ("rating_closed",), sql
        assert conn.execute("select count(*) from twin.rating_response").fetchone() == (5,)
    assert saved(db_url) == 5 and rows(db_url, "select count(*) from twin.rating_closing") == [(0,)]
    assert rows(db_url, "select covariates_at from twin.rating_rater where grant_id = %s", [G1]) == [(None,)]
    assert cli("export", "--out", tmp / "look2.jsonl")[1]["ratings"] == 5
    assert (tmp / "look2.jsonl").read_bytes() == (tmp / "look1.jsonl").read_bytes()
    assert call(c, "next").json()["state"] == "item"
    assert post(c, {}, "/v1/withdraw", grant=G0).status_code == 200
    assert saved(db_url) == 0


def test_another_owners_release_closes_nothing(world):
    db_url, *_ = world
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute("insert into twin.rating_release (owner_id, analysis_commit) values (%s, %s)", [OWNER_B, COMMIT])
    start(api(db_url))


def test_the_rating_notice_states_the_age_and_the_last_day_from_the_config(world):
    db_url, *_ = world
    text = call(api(db_url), "next").json()["notice"]["text"]
    assert "You must be 18 or over to take part" in text and "until the study ends on 31 December 2028" in text
    assert "{" not in text


def test_a_changed_last_day_is_a_new_notice():
    first = RatingService(None, config()).notice
    later = RatingService(None, dataclasses.replace(config(), study_ends="2029-06-30")).notice
    assert first.version != later.version and first.text != later.text  # so it is agreed to again


def test_a_trial_file_stripped_by_the_runbooks_command_still_scores(world):
    """A rater who withdrew after an export: the runbook takes the texts out of their trial file, and the file must stay, because
    the scorer refuses a key whose trials are in no file."""
    db_url, tmp, cli = world
    runbook = (pg_harness.ROOT / "docs" / "runbooks" / "withdrawal.md").read_text(encoding="utf-8")
    (script,) = re.findall(r"python3 -c '([^']+)' \"\$PRIV/rating_trials/trials_<CODE>\.jsonl\"", runbook)
    target = tmp / "trials_g1.jsonl"
    subprocess.run([sys.executable, "-c", script, str(target)], check=True)
    assert '"prompt"' not in target.read_text() and '"left"' not in target.read_text()
    key, both = (tmp / "key.jsonl").read_bytes(), [(tmp / f"trials_{r}.jsonl").read_bytes() for r in ("g0", "g1")]
    assert rs.join(both, key, b"")["raters_in_key"] == 2
    with pytest.raises(rs.RatingScoreError, match="do not hold the same trials"):
        rs.join(both[:1], key, b"")


# --- the loader never takes the key ------------------------------------------------------------------------------------

def test_load_refuses_the_key_a_row_with_an_arm_and_a_second_load(world, trials):
    db_url, tmp, cli = world
    key, files = trials
    header, first, *rest = files["g0"].decode().splitlines()
    leaky = tmp / "leaky.jsonl"
    leaky.write_text("\n".join([header, json.dumps(json.loads(first) | {"arm": "A3"}), *rest]) + "\n")
    before = rows(db_url, "select count(*) from twin.rating_item")
    for path in (tmp / "key.jsonl", leaky):
        code, err = cli("load", "--assign", f"g0={G_NONE}", path)
        assert code == 2 and "key file must never be loaded" in err
    code, err = cli("load", "--assign", f"g0={G0}", tmp / "trials_g0.jsonl")
    assert code == 2 and "already loaded" in err
    assert rows(db_url, "select count(*) from twin.rating_item") == before
    assert not BLIND_WORDS.search(json.dumps(rows(db_url, "select * from twin.rating_item"), default=str))
    cols = {r[0] for r in rows(db_url, "select column_name from information_schema.columns where table_schema = 'twin' and table_name like 'rating%%'")}
    assert not cols & {"arm", "real_side", "a3_side", "task", "seed", "correct", "score"}


def test_prepare_refuses_a_missing_or_unused_assignment():
    arms, texts, thread_of, answers, _, _ = make_world({"th0": 250})
    _, files, _ = build(arms, texts, thread_of, answers, roster(1, 1), seed=1)
    g0 = ("g0", files["g0"])
    for named, assign, why in (([g0], [f"g9={G0}"], "no --assign"),
                               ([g0], [f"g0={G0}", f"g9={G1}"], "no trial file"), ([g0], ["g0=nope"], "--assign takes")):
        with pytest.raises(rating_site.RatingSiteError, match=why):
            rating_site.prepare(named, assign)
    raters, items = rating_site.prepare([g0], [f"g0={G0}"])
    assert [i["seq"] for i in items] == list(range(1, len(items) + 1)) and raters[0]["grant_id"] == G0
