"""One example of every reply the web app reads, taken from the real app, in `web/__tests__/service-replies.json`.

The web tests read that file, so a field this service renames fails their type check and tests, not a rater's page. This
test fails when the file no longer matches what the service says; `UPDATE_WEB_REPLIES=1` renews it. The data, the model
answers and the names are invented."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import uuid
from pathlib import Path

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.auth import AuthUnavailable, TokenVerifier  # noqa: E402
from splinter.twin.grantadmin import GrantAdminService  # noqa: E402
from splinter.twin.leak import VaultIndex  # noqa: E402
from splinter.twin.ratelimit import IpRateLimiter  # noqa: E402
from splinter.twin.rating import RatingService  # noqa: E402
from splinter.twin.review import ReviewService  # noqa: E402

from test_friend_gate import GRANT, GRANT_2, chat, post, seed, service  # noqa: E402
from test_owner_grants import world as grants_world  # noqa: E402,F401
from test_rating_site import G0, G1, G_NONE, load_topic, trials, world as rating_world  # noqa: E402,F401
from test_review_queue import BANK, STEPPED  # noqa: E402
from twin_ask_fixtures import JWT_SECRET, FakeAnthropic, config, contract  # noqa: E402
from twin_fixtures import OWNER_A, TEST_OWNER  # noqa: E402

pytestmark = [
    pytest.mark.needs_pgvector_08,
    pytest.mark.skipif(TEST_OWNER == "B", reason="the file holds Owner A's texts and Facets; Owner B's differ"),
]
REPLIES = Path(__file__).resolve().parents[2] / "web" / "__tests__" / "service-replies.json"
RENEW = "UPDATE_WEB_REPLIES"
FIXED_TIME = "2026-12-01T10:00:00+00:00"
VAULT_WORDS = "VAULTWORDS alpha beta gamma delta epsilon zeta eta theta"
VOLATILE = re.compile(
    r"(?P<uuid>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
    r"|(?P<hex>(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f]))"
    r"|(?P<time>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?[+-]\d\d:\d\d)"
)


def neutral_config():
    """Owner A's config under a name that is nobody's: the file sits in `web/`, which may name no Owner."""
    return dataclasses.replace(config(), display_name="the Owner", contact_email="owner@example.com", notice_version="notice-1",
                               consent_scope_version="scope-1",
                               notice_template="You are talking to an AI. Your chats are stored for study. Questions: {contact}.")


def normalise(text: str) -> str:
    """The values that differ from run to run, replaced: ids by numbered ones in order of appearance, times by one time."""
    seen: dict[str, str] = {}

    def sub(m: re.Match) -> str:
        value = m.group()
        if m.lastgroup == "time":
            return FIXED_TIME
        if value in (GRANT, GRANT_2):  # the fixtures' own ids are the same every run
            return value
        if value not in seen:
            n = len(seen) + 1
            seen[value] = f"10000000-0000-4000-8000-{n:012x}" if m.lastgroup == "uuid" else f"{n:064x}"
        return seen[value]

    return VOLATILE.sub(sub, text)


class Collected(dict):
    def add(self, name: str, response, status: int = 200) -> dict:
        assert response.status_code == status, (name, response.text)
        assert name not in self, name
        self[name] = {"status": status, "body": response.json()}
        return response.json()


def app(db_url, client=None, *, frozen=True, cfg=None, vault=None, bank=BANK, limiter=None, verifier=None):
    cfg = cfg or neutral_config()
    kw = {} if frozen else {"frozen": None}
    svc = service(db_url, client or FakeAnthropic(), cfg=cfg, vault=vault, **kw)
    return TestClient(create_app(
        svc, verifier=verifier or TokenVerifier(legacy_secret=JWT_SECRET), review=ReviewService(svc, vignettes=bank, pair_rate=1.0),
        grants=GrantAdminService(svc.database, cfg.owner_id), rating=RatingService(svc.database, cfg),
        rate_limiter=limiter or IpRateLimiter(per_minute=100000, burst=100000, trusted_hops=1)))


def owner(c, path, body=None):
    return post(c, body or {}, path, grant=None)


def collect_grants(out: Collected, db_url):
    c = app(db_url)
    out.add("grants_revoke", owner(c, "/v1/grants/revoke", {"grant_id": GRANT_2}))
    out.add("grants_list", owner(c, "/v1/grants/list"))
    out.add("grants_facets", owner(c, "/v1/grants/facets", {"grant_id": GRANT, "facet_ids": ["general"]}))
    out.add("error_already_revoked", owner(c, "/v1/grants/revoke", {"grant_id": GRANT_2}), 409)
    out.add("error_vault_facet", owner(c, "/v1/grants/facets", {"grant_id": GRANT, "facet_ids": ["vault"]}), 422)


def collect_ask(out: Collected, db_url):
    seed(db_url)
    c = app(db_url, FakeAnthropic(reply="Hello from the Twin"))
    ask = {"conversation_id": None, "message": "hi there"}
    notice = out.add("ask_notice", post(c, ask))
    agreed = ask | {"conversation_id": notice["conversation_id"], "agree": True}
    reply = out.add("ask_reply", post(c, agreed))
    capped = app(db_url, cfg=dataclasses.replace(neutral_config(), grantee_daily_turns=1))
    assert out.add("ask_pause", post(capped, agreed))["turn_id"] is None
    out.add("feedback_recorded", post(c, {"turn_id": reply["turn_id"], "thumb": "up"}, "/v1/feedback"))

    out.add("error_unauthenticated", c.post("/v1/ask", json=ask), 401)
    out.add("error_forbidden", post(c, {}, "/v1/review/queue"), 403)
    out.add("error_grant_inactive", post(c, ask, grant=str(uuid.uuid4())), 403)
    out.add("error_friend_chat_closed", post(app(db_url, frozen=False), ask), 403)
    out.add("error_turn_not_found", post(c, {"turn_id": str(uuid.uuid4()), "thumb": "up"}, "/v1/feedback"), 404)
    out.add("error_invalid_request", post(c, {}), 422)
    out.add("error_upstream_unavailable", owner(app(db_url, FakeAnthropic(gen="not json")), "/v1/ask", ask), 502)

    limited = app(db_url, limiter=IpRateLimiter(per_minute=1, burst=1, trusted_hops=1))
    post(limited, ask)
    out.add("error_rate_limited", post(limited, ask), 429)

    class NoKeys:
        def verify(self, token):
            raise AuthUnavailable("no keys")

    out.add("error_auth_unavailable", post(app(db_url, verifier=NoKeys()), ask), 503)
    out.add("withdrawn", post(c, {}, "/v1/withdraw"))


def collect_review(out: Collected, db_url):
    seed(db_url)
    vault = VaultIndex.from_items(b"synthetic-vault-key-0123456789", [(bytes([1]) * 32, VAULT_WORDS)])
    dodged = chat(app(db_url, FakeAnthropic(reply=VAULT_WORDS), vault=vault), "secret batao").json()["turn_id"]
    model = FakeAnthropic(gen=lambda kw: contract("haan, kal pakka" if kw["model"] == STEPPED else "haan pakka"))
    c = app(db_url, model)
    turn = chat(c, "kal milte hain?").json()["turn_id"]

    out.add("review_pair", owner(c, "/v1/review/pair", {"turn_id": turn}))
    queue = out.add("review_queue", owner(c, "/v1/review/queue"))
    assert queue["turns"] and queue["leak_flags"] and [p["status"] for p in queue["pairs"]] == ["ready"]
    tight = app(db_url, cfg=dataclasses.replace(neutral_config(), monthly_ceiling_usd=0.0001))
    other = owner(tight, "/v1/ask", {"conversation_id": None, "message": "aur?"}).json()["turn_id"]
    out.add("error_budget_paused", owner(tight, "/v1/review/pair", {"turn_id": other}), 409)
    out.add("review_pick", owner(c, "/v1/review/pick", {"turn_id": turn, "position": 1}))
    out.add("review_rewrite", owner(c, "/v1/review/rewrite", {"turn_id": turn, "text": "haan zaroor", "tag": "style"}))
    out.add("review_rewrite_fact", owner(c, "/v1/review/rewrite", {"turn_id": dodged, "text": "The pier moved in 2022.", "tag": "fact"}))

    first = out.add("review_vignette", owner(c, "/v1/review/vignette"))
    out.add("review_decision", owner(c, "/v1/review/decision", {"vignette_id": first["vignette"]["id"], "choice": "b"}))
    while (v := owner(c, "/v1/review/vignette").json()["vignette"]):
        assert owner(c, "/v1/review/decision", {"vignette_id": v["id"], "choice": "a"}).status_code == 200
    out.add("review_vignette_empty", owner(c, "/v1/review/vignette"))

    out.add("error_review_closed", owner(app(db_url, frozen=False), "/v1/review/queue"), 403)
    out.add("error_vignettes_unavailable", owner(app(db_url, bank=None), "/v1/review/vignette"), 404)


def collect_rating(out: Collected, db_url, world, tmp_path):
    c = app(db_url)

    def rate(path, grant, body=None):
        return post(c, body or {}, f"/v1/rating/{path}", grant=grant)

    def agree(grant):
        return rate("agree", grant, {"version": rate("next", grant).json()["notice"]["version"]})

    scales = {"texting_frequency": 4, "ai_familiarity": 6}
    out.add("rating_notice", rate("next", G1))
    out.add("rating_covariates", agree(G1))
    out.add("rating_item_pool", rate("covariates", G1, scales))
    out.add("rating_not_assigned", agree(G_NONE))

    agree(G0)
    assert rate("covariates", G0, scales).status_code == 200
    with psycopg.connect(db_url, autocommit=True) as conn:  # every pool comes before any trial: 60 answers, or none left
        conn.execute("delete from twin.rating_item where rater_id = 'g0' and kind = 'pool'")
    item = out.add("rating_item_trial", rate("next", G0))["item"]
    answer = {"id": item["id"], "choice": "left", "confidence": 3}
    assert rate("answer", G0, answer).status_code == 200
    out.add("error_already_rated", rate("answer", G0, answer), 409)

    _, ids = load_topic(world, tmp_path)  # a stranger with two topic trials left, the kind that asks what was seen before
    for n, iid in enumerate(ids):
        state = rate("answer", G_NONE, {"id": iid, "choice": "left", "confidence": 3})
        if n == 0:
            out.add("rating_seen", state)
        state = rate("seen", G_NONE, {"id": iid, "seen": "no"})
    out.add("rating_closing", state)
    out.add("rating_done", rate("closing", G_NONE, {"looked_up": False}))
    with psycopg.connect(db_url, autocommit=True) as conn:  # the ratings are released: nothing more is saved
        conn.execute("insert into twin.rating_release (owner_id, analysis_commit) values (%s, repeat('a', 40))", [OWNER_A])
    out.add("error_rating_closed", rate("answer", G0, answer), 409)
    out.add("rating_closed", rate("next", G0))


def test_the_web_apps_example_replies_are_what_the_service_says(grants_world, pg_server, request, tmp_path, monkeypatch):
    monkeypatch.setattr("splinter.twin.review.shown_position", lambda *_: 0)  # else a random turn id orders the two candidates
    out = Collected()
    collect_grants(out, grants_world)
    collect_ask(out, pg_server.new_database())
    collect_review(out, pg_server.new_database())
    # Set up only now: its raters' Grants are in the same database, and the Grant list above must not hold them.
    world = request.getfixturevalue("rating_world")
    collect_rating(out, grants_world, world, tmp_path)

    text = normalise(json.dumps(out, sort_keys=True, indent=1, ensure_ascii=False) + "\n")
    if os.environ.get(RENEW):
        REPLIES.write_text(text, encoding="utf-8")
    old = REPLIES.read_text(encoding="utf-8") if REPLIES.exists() else ""
    assert text == old, (f"The service's replies differ from web/__tests__/service-replies.json: run this test with {RENEW}=1, "
                         "then run the web type check and tests.")
