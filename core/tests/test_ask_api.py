"""S1 acceptance 1, 4, 6, 7 and the auth cases: `POST /v1/ask` end to end on Postgres, with a fake
Anthropic client and the fake embedder (no network)."""

from __future__ import annotations

import logging
import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from splinter.store.database import Database  # noqa: E402
from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.expand import HaikuQueryExpander  # noqa: E402
from splinter.twin.generate import ClaudeGenerator  # noqa: E402

from twin_ask_fixtures import JWT_SECRET, FakeAnthropic, bearer, config, contract  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B, FakeEmbedder, synthetic_records  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
SECRET_MESSAGE = "zebra-quartz-message-never-log-this"
SECRET_REPLY = "violet-comet-reply-never-log-this"
FAR_PAST = "2000-01-01T00:00:00+00:00"


@pytest.fixture()
def world(db_url):
    """Owner A's service over a database holding Owner A's synthetic Records, indexed."""
    from splinter.store.postgres import PostgresRecordStore

    embedder = FakeEmbedder()
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=embedder)
        store.write_records(synthetic_records(1))
        store.build_index(embedder)
    client = FakeAnthropic(reply=SECRET_REPLY)
    service = AskService(config=config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)),
                         embedder=embedder, expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client), checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client))
    http = TestClient(create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET)))
    return http, client, db_url


def ask(http, body, **auth):
    return http.post("/v1/ask", json=body, headers=bearer(**auth))


def rows(db_url, sql, params=()):
    with psycopg.connect(db_url, autocommit=True) as c:
        return c.execute(sql, params).fetchall()


def test_ask_contract_shape(world):  # S1 acceptance 1
    http, _, _ = world
    r = ask(http, {"conversation_id": None, "message": "kal ka plan kya hai?"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"conversation_id", "reply", "evidence_ids", "blocked", "disclosure_shown", "turn_id"}
    assert body["disclosure_shown"] is False  # an Owner chat has no notice
    uuid.UUID(body["conversation_id"])
    assert body["reply"] == SECRET_REPLY and body["blocked"] is False
    assert body["evidence_ids"] and all(isinstance(i, str) and len(i) == 64 and bytes.fromhex(i) for i in body["evidence_ids"])
    assert len(set(body["evidence_ids"])) == len(body["evidence_ids"])
    # the conversation id comes back and continues the same conversation
    again = ask(http, {"conversation_id": body["conversation_id"], "message": "aur phir?", "as_of": FAR_PAST})
    assert again.status_code == 200 and again.json()["conversation_id"] == body["conversation_id"]
    assert again.json()["evidence_ids"] == []  # As-of 2000: nothing existed yet


def test_each_reply_writes_exactly_one_turn_with_every_required_field(world):  # S1 acceptance 4
    http, fake, db_url = world
    cid = ask(http, {"conversation_id": None, "message": "kal ka plan kya hai?"}).json()["conversation_id"]
    assert rows(db_url, "select count(*) from twin.twin_turn")[0][0] == 1
    ask(http, {"conversation_id": cid, "message": "aur batao"})
    assert rows(db_url, "select count(*) from twin.twin_turn")[0][0] == 2

    cols = ("rendered_prompt", "template_sha", "as_of", "evidence_ids", "expanded_query", "model_id", "params", "usage",
            "guard_outcome", "regenerations", "sampling_probability", "turn_index", "user_message", "reply_text", "conversation_id",
            "owner_id", "step_down", "leak_flags")
    (turn,) = [dict(zip(cols, r)) for r in rows(db_url, f"select {', '.join(cols)} from twin.twin_turn where turn_index = 0")]
    assert all(v is not None for v in turn.values()), [k for k, v in turn.items() if v is None]
    assert turn["guard_outcome"] == "ok" and turn["regenerations"] == 0 and turn["sampling_probability"] == 1.0
    assert turn["model_id"] == "claude-opus-5-5" and turn["params"]["max_tokens"] == 4096
    assert turn["params"]["output_config"]["format"]["type"] == "json_schema"
    assert len(turn["template_sha"]) == 64 and len(turn["evidence_ids"]) > 0
    assert turn["expanded_query"] == "dentist appointment thursday"
    usage = turn["usage"]
    # usage sums every call (S2): the Opus generation and the Haiku expansion, with each call's own figures
    gen_cost = 1000 * 4e-6 + 4000 * 0.2e-6 + 500 * 5e-6 + 200 * 20e-6
    exp_cost = 100 * 0.1e-6 + 20 * 0.5e-6
    assert (usage["input_tokens"], usage["cached_tokens"], usage["cache_creation_tokens"], usage["output_tokens"]) == (1100, 4000, 500, 220)
    assert usage["cost_usd"] == pytest.approx(gen_cost + exp_cost) == pytest.approx(usage["total_cost_usd"])
    assert [(c["purpose"], c["model"]) for c in usage["calls"]] == [("expansion", "claude-haiku-5-5"), ("generation", "claude-opus-5-5")]
    assert usage["calls"][1]["cost_usd"] == pytest.approx(gen_cost)
    # the prompt as sent: the stable prefix is the cached block, the evidence and message come after it
    prompt = turn["rendered_prompt"]
    assert prompt["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "{owner_name}" not in prompt["system"][0]["text"] and config().display_name in prompt["system"][0]["text"]
    assert "kal ka plan kya hai?" in prompt["messages"][-1]["content"] and "Evidence:" in prompt["messages"][-1]["content"]
    assert [r[0] for r in rows(db_url, "select turn_index from twin.twin_turn order by turn_index")] == [0, 1]
    # S3: an Owner chat with no relationship set uses the casual-chat pool
    assert {r[0] for r in rows(db_url, "select style_pool_id from twin.twin_turn")} == {"casual_chat"}
    # what was sent to Anthropic: a Haiku expansion call, then an Opus call with the same system block
    models = [c["model"] for c in fake.calls]
    assert models[:2] == ["claude-haiku-5-5", "claude-opus-5-5"]
    opus = fake.calls[1]
    assert opus["system"][0]["cache_control"] == {"type": "ephemeral"} and opus["max_tokens"] == 4096
    second = fake.calls[3]["messages"]  # turn 2 carries turn 1 as history before the new evidence block
    assert [m["role"] for m in second] == ["user", "assistant", "user"] and second[1]["content"] == SECRET_REPLY


def test_latency_and_usage_are_logged_without_personal_text(world, caplog):  # S1 acceptance 6 (cold start: see the PR checklist)
    http, _, _ = world
    caplog.set_level(logging.INFO, logger="splinter.twin")
    ask(http, {"conversation_id": None, "message": SECRET_MESSAGE})
    turn = [r for r in caplog.records if getattr(r, "event", "") == "ask_turn"]
    assert len(turn) == 1
    f = turn[0].fields
    for key in ("latency_ms", "conversation_ms", "expand_ms", "retrieve_ms", "generate_ms", "write_ms", "input_tokens",
                "cache_read_tokens", "cache_creation_tokens", "output_tokens", "cost_usd", "n_evidence", "model"):
        assert key in f, key
    assert f["latency_ms"] > 0 and f["input_tokens"] == 1000 and f["cache_read_tokens"] == 4000 and f["output_tokens"] == 200
    request = [r for r in caplog.records if getattr(r, "event", "") == "http_request"]
    assert request and request[0].fields["status"] == 200 and request[0].fields["path"] == "/v1/ask"
    everything = caplog.text + " ".join(str(r.__dict__) for r in caplog.records)
    assert SECRET_MESSAGE not in everything and SECRET_REPLY not in everything


def test_another_owners_conversation_id_is_a_404(world):  # S1 acceptance 7
    http, _, db_url = world
    with psycopg.connect(db_url, autocommit=True) as c:
        (b_conv,) = c.execute("insert into twin.conversation (owner_id, notice_version, language, as_of) "
                              "values (%s, 'n', 'en', now()) returning id", [OWNER_B]).fetchone()
    assert ask(http, {"conversation_id": str(b_conv), "message": "hi"}).status_code == 404
    assert ask(http, {"conversation_id": str(uuid.uuid4()), "message": "hi"}).status_code == 404  # unknown: the same answer
    assert rows(db_url, "select count(*) from twin.twin_turn")[0][0] == 0
    # Owner B's own token cannot use Owner A's service at all
    assert ask(http, {"conversation_id": str(b_conv), "message": "hi"}, owner_id=OWNER_B).status_code == 403


def test_a_grantee_token_with_no_grant_is_forbidden_and_missing_or_bad_tokens_are_401(world):  # the Grantee path is in test_friend_gate.py
    http, fake, db_url = world
    body = {"conversation_id": None, "message": "hi"}
    assert ask(http, body, grant_id=str(uuid.uuid4())).status_code == 403
    assert ask(http, body, role="service_role").status_code == 403
    assert http.post("/v1/ask", json=body).status_code == 401
    assert http.post("/v1/ask", json=body, headers={"Authorization": "Basic abc"}).status_code == 401
    assert http.post("/v1/ask", json=body, headers={"Authorization": "Bearer not.a.jwt"}).status_code == 401
    assert ask(http, body, secret="another-signing-secret-not-the-real-one-0123456789").status_code == 401
    assert ask(http, body, exp_in=-60).status_code == 401
    assert ask(http, body, aud="somebody-else").status_code == 401
    assert http.post("/v1/ask", json=body).headers["www-authenticate"] == "Bearer"
    assert fake.calls == [] and rows(db_url, "select count(*) from twin.conversation")[0][0] == 0  # refused before any work


@pytest.mark.parametrize("body", [
    {"conversation_id": None}, {"conversation_id": None, "message": ""}, {"conversation_id": None, "message": 5},
    {"conversation_id": "not-a-uuid", "message": "hi"}, {"conversation_id": None, "message": "hi", "as_of": "2024-01-01T00:00:00"},
    {"conversation_id": None, "message": "hi", "as_of": "yesterday"}, {"conversation_id": None, "message": "x" * 4001}, [1, 2],
])
def test_malformed_bodies_are_422_and_do_no_work(world, body):
    http, fake, _ = world
    assert ask(http, body).status_code == 422
    assert fake.calls == []


def test_expansion_never_carries_devanagari_into_the_turn(db_url):
    from splinter.store.postgres import PostgresRecordStore

    embedder = FakeEmbedder()
    with psycopg.connect(db_url, autocommit=True) as c:
        PostgresRecordStore(c, OWNER_A, embedder=embedder).write_records(synthetic_records(1))
    client = FakeAnthropic(expansion="doctor डॉक्टर appointment अपॉइंटमेंट")
    service = AskService(config=config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)),
                         embedder=embedder, expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client), checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client))
    http = TestClient(create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET)))
    assert ask(http, {"conversation_id": None, "message": "doctor kab?"}).status_code == 200
    (expanded,) = rows(db_url, "select expanded_query from twin.twin_turn")[0]
    assert expanded == "doctor appointment"


def test_a_failing_model_call_is_a_502_and_writes_no_turn(db_url):
    class Down:
        class messages:
            @staticmethod
            def create(**kw):
                raise ConnectionError("api key sk-ant-synthetic leaked in an error message")

    service = AskService(config=config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)),
                         embedder=FakeEmbedder(), expander=HaikuQueryExpander(Down), generator=ClaudeGenerator(Down), checker=HaikuClaimChecker(Down), sensitive_checker=HaikuSensitiveChecker(Down))
    http = TestClient(create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET)))
    r = ask(http, {"conversation_id": None, "message": "hi"})
    assert r.status_code == 502 and "sk-ant" not in r.text
    assert rows(db_url, "select count(*) from twin.twin_turn")[0][0] == 0


def test_a_turn_that_runs_out_of_time_stops_calling_answers_502_and_writes_no_turn(db_url, monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr("splinter.twin.paid.time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda s: None))
    asked = []

    def slow(kw):  # the first draft takes 90 seconds and holds a claim without a citation, which asks for a second one
        clock.now += 90
        return contract("x", claims=[{"text": "he moved", "record_ids": []}])

    client = FakeAnthropic(gen=slow)
    client.with_options = lambda **kw: asked.append(kw["timeout"]) or client
    service = AskService(config=config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)), embedder=FakeEmbedder(),
                         expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client), checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client),
                         extractor=HaikuClaimExtractor(client), turn_seconds=91.0)
    http = TestClient(create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET)))
    r = ask(http, {"conversation_id": None, "message": "hi"})
    assert (r.status_code, r.json()) == (502, {"error": "upstream_unavailable"})
    assert asked == [91.0, 91.0] and len(client.of("generation")) == 1  # one second left: nothing more was started
    assert rows(db_url, "select count(*) from twin.twin_turn") == [(0,)] and rows(db_url, "select count(*) from twin.failed_turn") == [(1,)]


def test_an_unreachable_jwks_is_a_503_and_does_no_work(db_url):
    from splinter.twin.auth import AuthUnavailable

    class Unreachable:
        def verify(self, token):
            raise AuthUnavailable("JWKS unreachable")

    client = FakeAnthropic(reply="unused")
    service = AskService(config=config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)),
                         embedder=FakeEmbedder(), expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client), checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client))
    http = TestClient(create_app(service, verifier=Unreachable()))
    r = ask(http, {"conversation_id": None, "message": "hi"})
    assert r.status_code == 503 and r.headers["retry-after"] == "5"
    assert client.calls == [] and rows(db_url, "select count(*) from twin.conversation")[0][0] == 0
