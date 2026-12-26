"""Spec §11 contract test `owner_chat_as_of`: an Owner chat As-of a date, end to end through `POST /v1/ask`. Nothing
dated at or after As-of reaches the evidence ids, the prompt as sent, or the stored turn's As-of."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from splinter.ingestion.model import content_hash  # noqa: E402
from splinter.privacy.process import RecordOut  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.claimcheck import HaikuClaimChecker, HaikuSensitiveChecker  # noqa: E402
from splinter.twin.expand import HaikuQueryExpander  # noqa: E402
from splinter.twin.generate import ClaudeGenerator  # noqa: E402

from twin_ask_fixtures import JWT_SECRET, FakeAnthropic, bearer, config  # noqa: E402
from twin_fixtures import OWNER_A, FakeEmbedder  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08

FACT_DATE = datetime(2022, 3, 10, 9, 0, tzinfo=timezone.utc)
DECISION_DATE = datetime(2025, 8, 20, 9, 0, tzinfo=timezone.utc)
AS_OF = datetime(2023, 6, 1, 0, 0, tzinfo=timezone.utc)  # between the two
FACT_TEXT = "dentist appointment thursday, the crown fitting is booked: marker orchidfact"
DECISION_TEXT = "dentist appointment thursday, decided to switch clinics: marker walnutdecision"


def record(when: datetime, thread: str, text: str) -> RecordOut:
    return RecordOut("whatsapp", when, "owner", thread, text, True, True, content_hash("whatsapp", thread, "owner", when, text))


def test_owner_chat_as_of_serves_only_records_dated_before_it(db_url):
    embedder = FakeEmbedder()
    fact, decision = record(FACT_DATE, "Person-aaaaaaaa", FACT_TEXT), record(DECISION_DATE, "Person-bbbbbbbb", DECISION_TEXT)
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=embedder)
        store.write_records([fact, decision])
        store.build_index(embedder)
    client = FakeAnthropic(reply="synthetic reply")
    service = AskService(config=config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)), embedder=embedder,
                         expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client), checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client))
    http = TestClient(create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET)))

    def ask(as_of):
        body = {"conversation_id": None, "message": "dentist appointment thursday?"}
        if as_of is not None:
            body["as_of"] = as_of.isoformat()
        r = http.post("/v1/ask", json=body, headers=bearer())
        assert r.status_code == 200, r.text
        return r.json()

    with psycopg.connect(db_url, autocommit=True) as c:
        def last_turn():
            return c.execute("select as_of, rendered_prompt from twin.twin_turn order by created_at desc limit 1").fetchone()

        before = ask(AS_OF)
        assert before["evidence_ids"] == [fact.content_hash.hex()]  # only the earlier Record; the later decision is not evidence
        as_of, prompt = last_turn()
        assert as_of == AS_OF
        sent = repr(prompt)
        assert "orchidfact" in sent  # the earlier fact is in the prompt (not vacuous)
        assert "walnutdecision" not in sent and DECISION_TEXT not in sent

        # not vacuous: with As-of after both, the later Record is served and appears in the prompt
        after = ask(datetime(2026, 1, 1, tzinfo=timezone.utc))
        assert set(after["evidence_ids"]) == {fact.content_hash.hex(), decision.content_hash.hex()}
        _, prompt = last_turn()
        assert "walnutdecision" in repr(prompt)
