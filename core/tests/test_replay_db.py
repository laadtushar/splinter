"""S9 eval replay on Postgres: a replayed frozen-set item is an Owner turn marked `replay`, its cost counts toward the
Owner's month, and it never reaches Grantee caps, the S7 review queue, the S8 preference export or the live S2
grader. Stubbed models (FakeAnthropic), synthetic Records only, no network."""

from __future__ import annotations

import dataclasses
import io
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from pg_harness import as_session, claims  # noqa: E402
from splinter.eval import replay as rp  # noqa: E402
from splinter.eval.testset import FrozenTestSet  # noqa: E402
from splinter.feedback.build import build_export  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.budget import month_bounds, month_of  # noqa: E402
from splinter.twin.caller import GrantCaller, OwnerCaller  # noqa: E402
from splinter.twin.claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker  # noqa: E402
from splinter.twin.errors import TurnNotFound  # noqa: E402
from splinter.twin.expand import HaikuQueryExpander  # noqa: E402
from splinter.twin.generate import ClaudeGenerator  # noqa: E402
from splinter.twin.review import ReviewService  # noqa: E402

from twin_ask_fixtures import JWT_SECRET, FakeAnthropic, _response, bearer, config, contract, evidence_labels  # noqa: E402
from twin_fixtures import CLASS_1, OWNER_A, PERSON_1, FakeEmbedder, synthetic_records  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
CALLER_A = OwnerCaller(OWNER_A, claims(OWNER_A))
GRANT = "00000000-0000-4000-8000-0000000000d1"
AS_OF = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
UNSUPPORTED = "I sailed across the bay on a paper boat"


def item_ids():
    """Two synthetic Records stand in for frozen test items: retrieval blocks them, the replay names them."""
    recs = synthetic_records(1)
    return [r.content_hash.hex() for r in recs[:2]]


def frozen() -> FrozenTestSet:
    return FrozenTestSet(item_ids(), sha256="d" * 64)


@pytest.fixture()
def seeded(db_url):
    embedder = FakeEmbedder()
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=embedder)
        store.write_records(synthetic_records(1))
        store.build_index(embedder)
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                  " values (%s, %s, 'h' || %s, 'Person-rrrrrrrr', 'Pat', '{general}', 'active')", [GRANT, OWNER_A, GRANT])
    return db_url


def build(db_url, client, *, cfg=None, embedder=None):
    return AskService(config=cfg or config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)),
                      embedder=embedder or FakeEmbedder(), expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client),
                      checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client), extractor=HaikuClaimExtractor(client), frozen=frozen())


def rows(db_url, sql, params=()):
    with psycopg.connect(db_url, autocommit=True) as c:
        return c.execute(sql, params).fetchall()


def replay(svc, message="kal ka plan kya hai?"):
    return svc.ask(CALLER_A, None, message, AS_OF, replay=True)


def month_spend(db_url, svc) -> float:
    start, end = month_bounds(month_of(datetime.now(timezone.utc)))
    with svc.database.session() as conn:
        return svc.database.budget_store(conn, OWNER_A).month_spend(CALLER_A, start, end)


def test_a_replay_is_an_owner_turn_marked_replay_whose_cost_counts_toward_the_month(seeded):
    svc = build(seeded, FakeAnthropic())
    before = month_spend(seeded, svc)
    res = replay(svc)
    ((grant, flag, as_of, cost),) = rows(seeded, "select grant_id, replay, as_of, (usage ->> 'cost_usd')::float8 from twin.twin_turn "
                                                 "where id = %s", [res.turn_id])
    assert grant is None and flag is True and as_of == AS_OF and cost > 0
    assert month_spend(seeded, svc) == pytest.approx(before + cost)  # replays are real spend
    normal = svc.ask(CALLER_A, None, "aur kya?", None)
    assert rows(seeded, "select replay from twin.twin_turn where id = %s", [normal.turn_id]) == [(False,)]


def test_only_the_owner_can_replay(seeded):
    svc = build(seeded, FakeAnthropic())
    with pytest.raises(ValueError, match="Owner"):
        svc.ask(GrantCaller(OWNER_A, GRANT, claims(OWNER_A, GRANT)), None, "hi", None, replay=True)
    with pytest.raises(ValueError, match="Owner"):
        rp.TwinReplayBackend(svc, GrantCaller(OWNER_A, GRANT, claims(OWNER_A, GRANT)))
    assert rows(seeded, "select count(*) from twin.twin_turn") == [(0,)]


def test_replays_do_not_use_up_the_daily_caps_of_grantees(seeded):
    cfg = dataclasses.replace(config(), owner_daily_turns=2, ip_requests_per_minute=600_000, ip_burst=100_000)
    svc = build(seeded, FakeAnthropic(), cfg=cfg)
    for n in range(3):
        replay(svc, f"replayed item {n}")
    with psycopg.connect(seeded, autocommit=True) as c:
        as_session(c, claims(OWNER_A, GRANT))
        assert c.execute("select * from twin.turns_today('2000-01-01')").fetchone() == (0, 0)
    http = TestClient(create_app(svc, verifier=TokenVerifier(legacy_secret=JWT_SECRET)))

    def post(body):
        return http.post("/v1/ask", json=body, headers=bearer(grant_id=GRANT)).json()

    first = post({"conversation_id": None, "message": "weekend ka plan"})
    reply = post({"conversation_id": first["conversation_id"], "message": "weekend ka plan", "agree": True})
    assert reply["reply"] == "synthetic reply"  # three replays did not pause the Grantee at owner_daily_turns=2
    svc.ask(CALLER_A, None, "a real Owner chat", None)  # a live Owner turn does count: the Owner-wide total is now 2
    assert post({"conversation_id": first["conversation_id"], "message": "aur"})["reply"] != "synthetic reply"


def test_a_replay_never_enters_the_review_queue(seeded):
    svc = build(seeded, FakeAnthropic())
    live = svc.ask(CALLER_A, None, "a live chat", None).turn_id
    rep = replay(svc).turn_id
    review = ReviewService(svc, pair_rate=1.0)
    ids = [t["turn_id"] for t in review.queue(CALLER_A)["turns"]]
    assert live in ids and rep not in ids
    for route in (lambda: review.pair(CALLER_A, rep), lambda: review.pick(CALLER_A, rep, 0),
                  lambda: review.rewrite(CALLER_A, rep, "a better synthetic reply", "style")):
        with pytest.raises(TurnNotFound):
            route()
    assert rows(seeded, "select count(*) from twin.candidate where twin_turn_id = %s", [rep]) == [(0,)]


def test_a_replay_never_enters_the_preference_export(seeded):
    svc = build(seeded, FakeAnthropic())
    live = svc.ask(CALLER_A, None, "a live chat", None).turn_id
    rep = replay(svc).turn_id
    for t in (live, rep):
        svc.thumb(CALLER_A, t, "up", None)  # even a thumb the Owner puts on a replay must not become a training row
    with Database(seeded).session() as conn:
        source = Database.feedback_export_reader(conn, OWNER_A).read(CALLER_A, frozen())
    built = build_export(source, frozen(), date_basis="created_at", validation_start=datetime(2000, 1, 1, tzinfo=timezone.utc),
                         validation_end=datetime.now(timezone.utc) + timedelta(days=1))
    assert [r.meta["turn_id"] for r in built.rows] == [live]
    assert built.excluded["replay_turn"] == 1


def test_a_replay_is_not_counted_by_the_live_s2_grader(seeded):
    svc = build(seeded, FakeAnthropic())
    svc.ask(CALLER_A, None, "a live chat", None)
    replay(svc)
    with svc.database.session() as conn:
        _, turns = svc.database.owner_stores(conn, OWNER_A, svc.embedder)
        assert len(turns.claims_for_grading(CALLER_A)) == 1


def cite_first(reply):
    def gen(kw):
        label, line = next(iter(evidence_labels(kw).items()))
        return contract(reply, claims=[(line.split(": ", 1)[1], [label])])
    return gen


class _Mentions:
    """The Record store, with every loaded message replaced by one that names a person."""

    def __init__(self, records):
        self._records = records

    def __getattr__(self, name):
        return getattr(self._records, name)

    def load_records(self, *a):
        return [replace(ln, text=f"ask {PERSON_1}") for ln in self._records.load_records(*a)]


def test_the_backend_returns_every_draft_s_verdicts_and_the_evidence_shown(seeded, tmp_path, monkeypatch):
    client = FakeAnthropic(gen=[contract("first", claims=[(UNSUPPORTED, [])]), cite_first("second")],
                           judge=lambda claim, lines: "supported" if any(claim in ln for ln in lines) else "unsupported")
    svc = build(seeded, client)
    backend = rp.TwinReplayBackend(svc, CALLER_A)
    a, b = item_ids()
    items = rp.load_items(json.dumps({"item_id": "i1", "prompt_message": "kal ka plan kya hai?", "as_of": AS_OF.isoformat(),
                                       "record_ids": [a]}).encode(), frozen())
    out = tmp_path / "results.jsonl"
    s = rp.replay_all(items, out, backend=backend, manifest_sha256="d" * 64, run_id="r", code_version="c", log=io.StringIO())
    assert (s.replayed, s.failed, s.stopped) == (1, 0, None) and s.cost_usd > 0
    (row,) = rp.load_results(out)
    assert row["reply_text"] == "second" and row["guard_outcome"] == "regenerated" and row["step_down"] is False
    assert [(c["draft"], c["passed"], c["reason"]) for c in row["claim_checks"]] == [(0, False, "no_citation"), (1, True, "supported")]
    assert [c["draft"] for c in row["claims"]] == [1]  # the shown draft's claims
    assert row["evidence_lines"] and len(row["evidence_lines"]) == len(row["evidence_ids"])
    # a person named inside a message carries the role the saved reply would give them (Amendment 2a item 7)
    real = svc.database.owner_stores
    monkeypatch.setattr(svc.database, "owner_stores", lambda *a, **k: (_Mentions(real(*a, **k)[0]), real(*a, **k)[1]))
    lines = backend.replay(items[0])["evidence_lines"]
    assert lines and all(ln.endswith(f"ask {PERSON_1} ({CLASS_1.replace('_', ' ')})") for ln in lines)
    assert not set(item_ids()) & set(row["evidence_ids"])  # frozen items are never retrieved
    assert rows(seeded, "select replay, as_of from twin.twin_turn where id = %s", [row["turn_id"]]) == [(True, AS_OF)]


def test_the_backend_refuses_an_index_of_another_embedding_model(seeded, tmp_path):
    svc = build(seeded, FakeAnthropic(), embedder=FakeEmbedder(name="fake/embed-v2"))
    backend = rp.TwinReplayBackend(svc, CALLER_A)
    items = rp.load_items(json.dumps({"item_id": "i1", "prompt_message": "hi", "as_of": AS_OF.isoformat(),
                                       "record_ids": [item_ids()[0]]}).encode(), frozen())
    with pytest.raises(rp.IndexNotReady, match="fake/embed-v1"):
        rp.replay_all(items, tmp_path / "r.jsonl", backend=backend, manifest_sha256="d" * 64)
    assert rows(seeded, "select count(*) from twin.twin_turn") == [(0,)]


class ExtractsBadDrafts(FakeAnthropic):
    """The claim extractor reports an unsupported claim in a reply that says "bad draft", so that draft is regenerated once."""

    def _create(self, **kw):
        if self._kind(kw) == "extraction":
            self.calls.append(kw)
            bad = "bad draft" in json.dumps(kw)
            return _response(json.dumps({"untagged_claims": [UNSUPPORTED] if bad else []}), usage=self.extract_usage)
        return super()._create(**kw)


def test_a_batched_local_replay_regenerates_once_per_item_on_real_connections(seeded, tmp_path):
    """The real AskService on Postgres, with threads: a chunk of four turns runs at once, each on its own connection; the
    drafts go out as one batch in item order, and so do the claim check's regenerations, one per item."""
    from splinter.voice import generate as vg
    batches = []

    class Backend:
        @staticmethod
        def done(p):
            return vg.Completion(("good draft" if UNSUPPORTED in p else "bad draft") + "<|endoftext|>", 5, 2)

        def complete(self, prompt, **kw):
            batches.append([prompt])
            return self.done(prompt)

        def complete_batch(self, batch, **kw):
            batches.append(list(batch))
            return [self.done(p) for p in batch]

    def run(batch_size, name):
        batches.clear()
        cfg = dataclasses.replace(config(), extract_untagged_claims=True)
        gen = vg.LocalGenerator("/models/Qwen3-4B-Base", backend=Backend(), batch_size=batch_size)
        client = ExtractsBadDrafts()
        svc = AskService(config=cfg, database=Database(connect=lambda: psycopg.connect(seeded, autocommit=True)), embedder=FakeEmbedder(),
                         expander=HaikuQueryExpander(client), generator=gen, checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client),
                         extractor=HaikuClaimExtractor(client), frozen=frozen())
        items = rp.load_items("\n".join(json.dumps({"item_id": f"i{i}", "prompt_message": f"synthetic question {i}?", "as_of": AS_OF.isoformat(),
                                           "record_ids": [item_ids()[0]]}) for i in range(4)).encode(), frozen())
        out = tmp_path / name
        s = rp.replay_all(items, out, backend=rp.TwinReplayBackend(svc, CALLER_A, arm=rp.ARM_A3), manifest_sha256="d" * 64,
                          run_id="r", code_version="c", log=io.StringIO())
        return s, rp.load_results(out)

    s4, rows4 = run(4, "b4.jsonl")
    assert (s4.replayed, s4.failed) == (4, 0)
    assert [len(b) for b in batches] == [4, 4]  # the four first drafts, then their four regenerations
    for b in batches:
        assert all(f"synthetic question {i}?" in p for i, p in enumerate(b))  # item order
    assert not any(UNSUPPORTED in p for p in batches[0]) and all(UNSUPPORTED in p for p in batches[1])  # the retry carries the failed claim
    # the local model's text is the reply, so neither its persona nor the retry note asks for JSON
    assert not any(w in p for b in batches for p in b for w in ("Answer format", "JSON", "reply_text", "<|im_"))
    assert all("Keep replies short, like a chat message.\n" in p and p.endswith("\nAssistant:") for b in batches for p in b)
    ids = [f"i{i}" for i in range(4)]
    assert [r["item_id"] for r in rows4] == ids and all(r["generator_batches"] == [ids, ids] for r in rows4)
    assert all(r["reply_text"] == "good draft" and r["guard_outcome"] == "regenerated" for r in rows4)
    s1, rows1 = run(1, "b1.jsonl")
    assert [len(b) for b in batches] == [1] * 8
    assert [set(r) | {"generator_batches"} for r in rows1] == [set(r) for r in rows4]
