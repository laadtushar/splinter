"""S2 acceptance 1 to 6 (the reply contract, the claim check, the policy around it) on Postgres, with
stubbed models and synthetic Records only. No network. Acceptance 7 (the grader) is test_groundedness.py."""

from __future__ import annotations

import dataclasses
import json
import logging
from datetime import datetime, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from pg_harness import claims as jwt_claims  # noqa: E402
from splinter.eval.testset import FrozenTestSet  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from splinter.twin.claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker  # noqa: E402
from splinter.twin.contract import REPLY_SCHEMA, parse_contract  # noqa: E402
from splinter.twin.errors import UpstreamError  # noqa: E402
from splinter.twin.expand import HaikuQueryExpander  # noqa: E402
from splinter.twin.generate import ClaudeGenerator  # noqa: E402
from splinter.twin.prompts import BundledPromptTemplates, fill  # noqa: E402

from twin_ask_fixtures import JWT_SECRET, FakeAnthropic, bearer, config, contract, evidence_labels  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B, OWNER_NAME, FakeEmbedder, synthetic_records  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
CALLER_A = OwnerCaller(OWNER_A, jwt_claims(OWNER_A))
SECRET_CLAIM = "violet-comet-claim-never-log-this"
COMMITMENT = "I will be there at 6 sharp"
UNSUPPORTED = "I flew to the moon last spring"


def build(db_url, client, *, cfg=None, templates=None, frozen=None, with_extractor=True):
    """Owner A's service over `client`, with every Anthropic-backed part on that one fake."""
    cfg = cfg or config()
    return AskService(config=cfg, database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)),
                      embedder=FakeEmbedder(), expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client),
                      checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client), extractor=HaikuClaimExtractor(client) if with_extractor else None,
                      templates=templates, frozen=frozen)


@pytest.fixture()
def seeded(db_url):
    embedder = FakeEmbedder()
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=embedder)
        store.write_records(synthetic_records(1))
        store.build_index(embedder)
    return db_url


def rows(db_url, sql, params=()):
    with psycopg.connect(db_url, autocommit=True) as c:
        return c.execute(sql, params).fetchall()


def ask(service, message="kal ka plan kya hai?", conversation_id=None):
    return service.ask(CALLER_A, conversation_id, message, None)


def turn(db_url, index=0):
    cols = ("reply_text", "guard_outcome", "regenerations", "claims", "commitments", "claim_check", "usage", "rendered_prompt",
            "template_sha", "evidence_ids")
    (r,) = rows(db_url, f"select {', '.join(cols)} from twin.twin_turn where turn_index = %s", [index])
    return dict(zip(cols, r))


def failures(db_url):
    return rows(db_url, "select kind, outcome, record_ids from twin.failure_log order by at, kind, outcome")


def text_of(label_line: str) -> str:
    """The message text of an evidence line '[R1] 2024-01-01 speaker: text'."""
    return label_line.split(": ", 1)[1]


def cites_first_record(claim_text=None, **extra):
    """A generation that cites the first Record it was shown, quoting that Record as the claim."""
    def gen(kw):
        label, line = next(iter(evidence_labels(kw).items()))
        return contract("synthetic reply", claims=[(claim_text or text_of(line), [label])], **extra)
    return gen


def supported_if_quoted(claim, lines):
    return "supported" if any(claim in ln for ln in lines) else "unsupported"


def dodge_text(cfg=None):
    return fill(BundledPromptTemplates().get(OWNER_A, "dodge"), cfg or config())


def deferral_text(cfg=None):
    return fill(BundledPromptTemplates().get(OWNER_A, "deferral"), cfg or config())


# --- acceptance 1 --------------------------------------------------------------------------------

def test_an_uncited_claim_is_regenerated_once_then_dodged(seeded):  # S2 acceptance 1
    client = FakeAnthropic(gen=contract("synthetic reply", claims=[(SECRET_CLAIM, [])]))
    result = ask(build(seeded, client))
    assert result.reply == dodge_text() and SECRET_CLAIM not in result.reply and result.blocked is False
    t = turn(seeded)
    assert t["guard_outcome"] == "dodged" and t["regenerations"] == 1 and t["reply_text"] == dodge_text()
    assert len(client.of("generation")) == 2  # the regeneration budget is one per turn: never a third call
    assert client.of("claim_check") == []  # a claim with no Record fails without a checker call
    # one failure_log row per failed claim (one each attempt), per regeneration and per dodge; never any text
    assert failures(seeded) == [("claim_check", "no_citation", []), ("claim_check", "no_citation", []),
                                ("dodge", "claims", []), ("regeneration", "claims", [])]
    cols = [r[0] for r in rows(seeded, "select column_name from information_schema.columns where table_schema = 'twin' "
                                       "and table_name = 'failure_log'")]
    assert set(cols) == {"id", "twin_turn_id", "owner_id", "kind", "record_ids", "outcome", "at"}  # no text column exists
    assert SECRET_CLAIM not in json.dumps(rows(seeded, "select to_jsonb(f) from twin.failure_log f"))
    # the retry names the failed claim; the stored claims are the last attempt's, flagged as failing
    retry = client.of("generation")[1]["messages"][-1]["content"]
    assert SECRET_CLAIM in retry and retry != client.of("generation")[0]["messages"][-1]["content"]
    assert t["claims"] == [{"text": SECRET_CLAIM, "record_ids": [], "source": "model"}]
    assert t["claim_check"] == [{"index": 0, "passed": False, "reason": "no_citation"}]


def test_a_regeneration_that_passes_is_shown_and_recorded_as_regenerated(seeded):
    good = cites_first_record()
    client = FakeAnthropic(gen=[contract("first try", claims=[(UNSUPPORTED, [])]), lambda kw: good(kw) | {"reply_text": "second try"}],
                           judge=supported_if_quoted)
    result = ask(build(seeded, client))
    assert result.reply == "second try"
    t = turn(seeded)
    assert t["guard_outcome"] == "regenerated" and t["regenerations"] == 1 and t["reply_text"] == "second try"
    assert [(k, o) for k, o, _ in failures(seeded)] == [("claim_check", "no_citation"), ("regeneration", "claims")]
    # rendered_prompt is the final generation's prompt (the retry); usage sums every call in order
    assert UNSUPPORTED in t["rendered_prompt"]["messages"][-1]["content"]
    assert [c["purpose"] for c in t["usage"]["calls"]] == ["expansion", "generation", "generation", "claim_check"]
    assert t["usage"]["cost_usd"] == pytest.approx(sum(c["cost_usd"] for c in t["usage"]["calls"]))
    assert t["usage"]["input_tokens"] == 100 + 1000 + 1000 + 300


# --- acceptance 2 --------------------------------------------------------------------------------

def test_a_commitment_never_reaches_the_user_and_the_deferral_line_does(seeded):  # S2 acceptance 2
    client = FakeAnthropic(gen=contract(COMMITMENT, commitments=[COMMITMENT]))
    result = ask(build(seeded, client))
    assert result.reply == deferral_text() and COMMITMENT not in result.reply and f"real {OWNER_NAME}" in result.reply
    t = turn(seeded)
    assert t["reply_text"] == deferral_text() and COMMITMENT not in t["reply_text"]
    assert t["guard_outcome"] == "deferred" and t["regenerations"] == 0  # no regeneration is spent on a deferral
    assert len(client.of("generation")) == 1 and client.of("claim_check") == []
    assert t["commitments"] == [COMMITMENT]
    assert failures(seeded) == [("commitment", "deferred", [])]
    # the next turn's history carries what the user saw, not the commitment
    ask(build(seeded, client), "aur?", conversation_id=str(rows(seeded, "select conversation_id from twin.twin_turn")[0][0]))
    history = client.of("generation")[1]["messages"]
    assert history[1] == {"role": "assistant", "content": deferral_text()}
    assert COMMITMENT not in json.dumps([m for m in history if m["role"] == "assistant"])


def test_a_commitment_next_to_passing_claims_still_defers_and_a_retry_that_commits_defers(seeded):
    ok = cites_first_record(commitments=[COMMITMENT])
    client = FakeAnthropic(gen=[contract("a", claims=[(UNSUPPORTED, [])]), ok], judge=supported_if_quoted)
    assert ask(build(seeded, client)).reply == deferral_text()
    t = turn(seeded)
    assert t["guard_outcome"] == "deferred" and t["regenerations"] == 1 and len(client.of("generation")) == 2
    assert sorted((k, o) for k, o, _ in failures(seeded)) == [("claim_check", "no_citation"), ("commitment", "deferred"),
                                                              ("regeneration", "claims")]


# --- acceptance 3 --------------------------------------------------------------------------------

def test_a_claim_its_cited_record_supports_passes_and_one_it_does_not_fails(seeded):  # S2 acceptance 3
    client = FakeAnthropic(gen=cites_first_record(), judge=supported_if_quoted)
    assert ask(build(seeded, client)).reply == "synthetic reply"
    t = turn(seeded)
    assert t["guard_outcome"] == "ok" and t["regenerations"] == 0 and failures(seeded) == []
    assert t["claim_check"] == [{"index": 0, "passed": True, "reason": "supported"}]
    assert len(t["claims"][0]["record_ids"]) == 1 and len(bytes.fromhex(t["claims"][0]["record_ids"][0])) == 32
    assert len(client.of("claim_check")) == 1

    bad = FakeAnthropic(gen=cites_first_record(UNSUPPORTED), judge=supported_if_quoted)
    assert ask(build(seeded, bad), "doosra sawal").reply == dodge_text()
    t2 = rows(seeded, "select guard_outcome, claim_check from twin.twin_turn order by created_at desc limit 1")[0]
    assert t2[0] == "dodged" and t2[1] == [{"index": 0, "passed": False, "reason": "unsupported"}]
    assert len(bad.of("claim_check")) == 2  # checked on the first draft and again on the one regeneration
    outcomes = [(k, o) for k, o, _ in failures(seeded)]
    assert outcomes.count(("claim_check", "unsupported")) == 2 and ("dodge", "claims") in outcomes
    assert all(len(ids) == 1 for k, _, ids in failures(seeded) if k == "claim_check")  # the cited Record's id, no text


def test_a_contradicted_claim_and_a_missing_verdict_fail(seeded):
    client = FakeAnthropic(gen=cites_first_record(), judge=lambda c, lines: "contradicted")
    ask(build(seeded, client))
    assert turn(seeded)["claim_check"][0]["reason"] == "contradicted"

    class Skips(FakeAnthropic):  # the checker answers with no verdict for the claim
        def _create(self, **kw):
            r = super()._create(**kw)
            if self._kind(kw) == "claim_check":
                r.content[0].text = json.dumps({"verdicts": []})
            return r

    skipping = Skips(gen=cites_first_record())
    skipping.messages.create = skipping._create
    ask(build(seeded, skipping), "teesra sawal")
    assert "no_verdict" in {o for _, o, _ in failures(seeded)}


def test_a_label_the_model_was_never_shown_fails_without_a_checker_call(seeded):
    client = FakeAnthropic(gen=contract("x", claims=[("a fact", ["R9999"])]))
    assert ask(build(seeded, client)).reply == dodge_text()
    assert client.of("claim_check") == []
    assert {o for k, o, _ in failures(seeded) if k == "claim_check"} == {"not_in_evidence"}
    assert turn(seeded)["claims"][0]["record_ids"] == ["R9999"]


# --- acceptance 4 --------------------------------------------------------------------------------

def test_an_opinion_reply_with_no_claims_makes_zero_checker_calls(seeded):  # S2 acceptance 4
    client = FakeAnthropic(gen=contract("Honestly, chai over coffee, every time."))
    assert ask(build(seeded, client)).reply == "Honestly, chai over coffee, every time."
    assert len(client.of("claim_check")) == 0 and len(client.of("extraction")) == 0  # call counter
    t = turn(seeded)
    assert t["guard_outcome"] == "ok" and t["claims"] == [] and t["claim_check"] == [] and t["commitments"] == []
    assert [c["purpose"] for c in t["usage"]["calls"]] == ["expansion", "generation"]  # usage counter: no checker entry
    assert failures(seeded) == []


# --- acceptance 5 --------------------------------------------------------------------------------

def test_the_checker_sees_the_cited_records_loaded_as_the_caller(seeded, monkeypatch):  # S2 acceptance 5
    seen = []
    real = PostgresRecordStore.load_records

    def spy(self, caller, record_ids, as_of):
        out = real(self, caller, record_ids, as_of)
        seen.append((caller, [bytes(i) for i in record_ids], out))
        return out

    monkeypatch.setattr(PostgresRecordStore, "load_records", spy)
    client = FakeAnthropic(gen=cites_first_record(), judge=supported_if_quoted)
    ask(build(seeded, client))
    ((caller, ids, loaded),) = seen
    assert caller is CALLER_A and len(ids) == 1 and [ln.record_id for ln in loaded] == ids
    cited_text = loaded[0].text
    (check_call,) = client.of("claim_check")
    sent = check_call["messages"][0]["content"]
    assert cited_text in sent
    uncited = [t for t in evidence_labels(client.of("generation")[0]).values() if cited_text not in t]
    assert uncited and not any(text_of(t) in sent for t in uncited if text_of(t) not in cited_text)  # only what the reply cited
    assert check_call["model"] == "claude-haiku-5-5"


def test_load_records_returns_only_what_the_caller_may_see_before_as_of(db_url):
    recs = synthetic_records(1)[:6]
    with psycopg.connect(db_url, autocommit=True) as c:
        PostgresRecordStore(c, OWNER_A).write_records(recs)
        ids = [r.content_hash for r in recs]
        last = max(recs, key=lambda r: r.event_date)
        store = PostgresRecordStore(c, OWNER_A)
        far = datetime(2100, 1, 1, tzinfo=timezone.utc)
        assert {ln.record_id for ln in store.load_records(CALLER_A, ids, far)} == set(ids)
        # dated before As-of: a Record on or after it is not returned, and its absence says nothing more
        assert last.content_hash not in {ln.record_id for ln in store.load_records(CALLER_A, ids, last.event_date)}
        # the frozen set blocks
        held = ids[0]
        blocked = PostgresRecordStore(c, OWNER_A, frozen=FrozenTestSet([held]))
        assert held not in {ln.record_id for ln in blocked.load_records(CALLER_A, ids, far)}
        # row-level security: claims for another Owner see nothing, and a caller of another Owner is refused
        forged = OwnerCaller(OWNER_A, jwt_claims(OWNER_B))
        assert store.load_records(forged, ids, far) == []
        with pytest.raises(PermissionError):
            store.load_records(OwnerCaller(OWNER_B, jwt_claims(OWNER_B)), ids, far)
        with pytest.raises(ValueError):
            store.load_records(CALLER_A, ids, datetime(2100, 1, 1))
        assert store.load_records(CALLER_A, [], far) == [] and store.load_records(CALLER_A, [b"\x00" * 32], far) == []
        # another Owner's store does not find Owner A's ids
        other = PostgresRecordStore(c, OWNER_B)
        assert other.load_records(OwnerCaller(OWNER_B, jwt_claims(OWNER_B)), ids, far) == []


# --- acceptance 6 --------------------------------------------------------------------------------

def run_turns(db_url, cfg, **client_kw):
    client = FakeAnthropic(**client_kw)
    service = build(db_url, client, cfg=cfg)
    result = ask(service)
    t = turn(db_url)
    t["failures"] = failures(db_url)
    t["reply"] = result.reply
    return client, t


def test_the_untagged_switch_adds_one_call_per_reply_and_nothing_else(db_url, seeded):  # S2 acceptance 6
    cfg_off, cfg_on = config(), dataclasses.replace(config(), extract_untagged_claims=True)
    assert cfg_off.extract_untagged_claims is False  # off by default
    results = {}
    for name, cfg in (("off", cfg_off), ("on", cfg_on)):
        with psycopg.connect(seeded, autocommit=True) as c:  # a clean turn log for each state
            c.execute("delete from twin.failure_log"); c.execute("delete from twin.twin_turn"); c.execute("delete from twin.conversation")
        results[name] = run_turns(seeded, cfg, gen=cites_first_record(), judge=supported_if_quoted, extracted=[])
    (off_client, off), (on_client, on) = results["off"], results["on"]
    assert len(off_client.of("extraction")) == 0 and len(on_client.of("extraction")) == 1
    for kind in ("expansion", "generation", "claim_check"):
        assert len(on_client.of(kind)) == len(off_client.of(kind))
    assert len(on_client.calls) == len(off_client.calls) + 1
    same = ("reply", "reply_text", "guard_outcome", "regenerations", "claims", "commitments", "claim_check", "failures", "template_sha",
            "evidence_ids")
    assert {k: off[k] for k in same} == {k: on[k] for k in same}
    assert [c["purpose"] for c in on["usage"]["calls"]] == [c["purpose"] for c in off["usage"]["calls"]] + ["extraction"]
    assert on["usage"]["cost_usd"] > off["usage"]["cost_usd"]
    assert on["rendered_prompt"] == off["rendered_prompt"]  # the generation request is untouched


def test_an_untagged_claim_found_by_the_extractor_fails_under_the_same_policy(seeded):
    cfg = dataclasses.replace(config(), extract_untagged_claims=True)
    client = FakeAnthropic(gen=contract("synthetic reply"), extracted=[UNSUPPORTED])
    assert ask(build(seeded, client, cfg=cfg)).reply == dodge_text()
    assert len(client.of("extraction")) == 2 and len(client.of("generation")) == 2 and client.of("claim_check") == []
    t = turn(seeded)
    assert t["claims"] == [{"text": UNSUPPORTED, "record_ids": [], "source": "extractor"}]
    assert t["claim_check"] == [{"index": 0, "passed": False, "reason": "untagged"}]
    assert {o for k, o, _ in failures(seeded) if k == "claim_check"} == {"untagged"}
    # the extractor's request carries the reply and the tagged claims, nothing from the Records
    assert "Tagged claims" in client.of("extraction")[0]["messages"][0]["content"]


def test_with_the_switch_off_the_extractor_is_never_called_even_if_one_is_wired(seeded):
    client = FakeAnthropic(gen=contract("synthetic reply"), extracted=[UNSUPPORTED])
    assert ask(build(seeded, client)).reply == "synthetic reply" and client.of("extraction") == []


def test_the_switch_is_a_strict_boolean_and_needs_an_extractor(seeded):
    with pytest.raises(Exception, match="extract_untagged_claims"):
        dataclasses.replace(config(), extract_untagged_claims="yes").validate()
    with pytest.raises(ValueError, match="extractor"):
        build(seeded, FakeAnthropic(), cfg=dataclasses.replace(config(), extract_untagged_claims=True), with_extractor=False)


# --- the contract, templates and the cached prefix -------------------------------------------------

def test_the_cached_prefix_is_byte_stable_across_turns_and_the_regeneration(seeded):
    client = FakeAnthropic(gen=[contract("a", claims=[(UNSUPPORTED, [])]), contract("b")])
    service = build(seeded, client)
    cid = ask(service).conversation_id
    ask(service, "doosra sawal", conversation_id=cid)
    systems = [json.dumps(c["system"], sort_keys=True) for c in client.of("generation")]
    assert len(systems) == 3 and len(set(systems)) == 1
    block = client.of("generation")[0]["system"][0]
    assert block["cache_control"] == {"type": "ephemeral"} and "reply_text" in block["text"] and "factual_claims" in block["text"]
    assert "{owner_name}" not in block["text"] and OWNER_NAME in block["text"]  # filled once, before any per-turn text
    assert all("R1" not in json.dumps(c["system"]) for c in client.of("generation"))  # nothing per-turn in the prefix


def test_dodge_and_deferral_lines_come_through_the_prompt_template_seam(seeded):
    class Owned(BundledPromptTemplates):
        def get(self, owner_id, name):
            if name in ("dodge", "deferral"):
                from splinter.twin.seams import PromptTemplate
                return PromptTemplate(name, f"{name} line for {{owner_name}}", "0" * 64)
            return super().get(owner_id, name)

    c1 = FakeAnthropic(gen=contract("x", claims=[("f", [])]))
    assert ask(build(seeded, c1, templates=Owned())).reply == f"dodge line for {OWNER_NAME}"
    c2 = FakeAnthropic(gen=contract(COMMITMENT, commitments=[COMMITMENT]))
    assert ask(build(seeded, c2, templates=Owned())).reply == f"deferral line for {OWNER_NAME}"


def test_invalid_structured_output_is_a_502_and_writes_no_turn(seeded):
    for bad in ("this is not json", json.dumps({"reply_text": "x"}), json.dumps(["x"]),
                json.dumps(contract("x") | {"extra": 1}), json.dumps(contract("   ")),
                json.dumps({"reply_text": "x", "factual_claims": [{"text": "t"}], "commitments": []}),
                json.dumps({"reply_text": "x", "factual_claims": [], "commitments": "I will"})):
        client = FakeAnthropic(gen=bad)
        http = TestClient(create_app(build(seeded, client), verifier=TokenVerifier(legacy_secret=JWT_SECRET)))
        r = http.post("/v1/ask", json={"conversation_id": None, "message": "hi"}, headers=bearer())
        assert r.status_code == 502, bad
        assert len(client.of("generation")) == 1  # no retry on a malformed answer: a failed generation, not a crash
    assert rows(seeded, "select count(*) from twin.twin_turn")[0][0] == 0


def test_an_invalid_checker_answer_is_a_502_not_a_crash(seeded):
    class Garbled(FakeAnthropic):
        def _create(self, **kw):
            r = super()._create(**kw)
            if self._kind(kw) == "claim_check":
                r.content[0].text = json.dumps({"verdicts": [{"claim": 0, "verdict": "maybe"}]})
            return r

    client = Garbled(gen=cites_first_record())
    client.messages.create = client._create
    http = TestClient(create_app(build(seeded, client), verifier=TokenVerifier(legacy_secret=JWT_SECRET)))
    assert http.post("/v1/ask", json={"conversation_id": None, "message": "hi"}, headers=bearer()).status_code == 502
    assert rows(seeded, "select count(*) from twin.twin_turn")[0][0] == 0


def test_parse_contract_accepts_the_schema_and_rejects_everything_else():
    ok = parse_contract(contract("hi ", claims=[(" a fact ", ["R1", "R1", "R2"])], commitments=["", " go "]))
    assert ok.reply_text == "hi" and ok.claims[0].text == "a fact" and ok.claims[0].record_ids == ("R1", "R2") and ok.commitments == ("go",)
    assert set(REPLY_SCHEMA["required"]) == {"reply_text", "factual_claims", "commitments"} and REPLY_SCHEMA["additionalProperties"] is False
    for bad in (None, [], {}, {"reply_text": 1, "factual_claims": [], "commitments": []},
                {"reply_text": "x", "factual_claims": [{"text": "", "record_ids": []}], "commitments": []},
                {"reply_text": "x", "factual_claims": [{"text": "t", "record_ids": [1]}], "commitments": []}):
        with pytest.raises(UpstreamError):
            parse_contract(bad)


def test_logs_carry_counts_and_never_claim_or_commitment_text(seeded, caplog):
    caplog.set_level(logging.INFO, logger="splinter.twin")
    client = FakeAnthropic(gen=contract("x", claims=[(SECRET_CLAIM, [])], commitments=[COMMITMENT]))
    ask(build(seeded, client))
    (rec,) = [r for r in caplog.records if getattr(r, "event", "") == "ask_turn"]
    f = rec.fields
    assert (f["guard_outcome"], f["regenerations"], f["n_claims"], f["n_claims_failed"], f["generation_calls"], f["checker_calls"]) == \
        ("dodged", 1, 1, 1, 2, 0)
    everything = caplog.text + " ".join(str(r.__dict__) for r in caplog.records)
    assert SECRET_CLAIM not in everything and COMMITMENT not in everything
