"""S2 acceptance 7, the `twin_turn` side: the grader reads stored claims through the store, as the Owner."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from pg_harness import claims as jwt_claims  # noqa: E402
from splinter.eval import groundedness as g  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.twin_log import PostgresTwinStore, TurnRecord  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from twin_fixtures import OWNER_A, OWNER_B  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08


def write(conn, owner, claims, erased=False, guard="ok"):
    caller = OwnerCaller(owner, jwt_claims(owner))
    turns = PostgresTwinStore(conn, owner)
    cid = turns.create_conversation(caller, as_of=datetime(2024, 1, 1, tzinfo=timezone.utc), notice_version="n", style_pool_id="casual_chat")
    tid, _ = turns.write_turn(caller, TurnRecord(conversation_id=cid, user_message="q", as_of=datetime(2024, 1, 1, tzinfo=timezone.utc),
                                                 rendered_prompt={}, template_sha="s" * 64, evidence_ids=[], expanded_query="",
                                                 reply_text="r", model_id="m", params={}, usage={}, claims=claims, style_pool_id="casual_chat",
                                                 guard_outcome=guard))
    if erased:
        conn.execute("update twin.twin_turn set erased_at = now() where id = %s", [tid])


def test_the_untagged_rate_is_computed_from_twin_turn_rows(db_url, tmp_path, monkeypatch, capsys):  # S2 acceptance 7
    cited = {"text": "t", "record_ids": ["ab" * 32], "source": "model"}
    loose = {"text": "u", "record_ids": [], "source": "extractor"}
    with psycopg.connect(db_url, autocommit=True) as c:
        write(c, OWNER_A, [cited, cited, loose])
        write(c, OWNER_A, [])
        write(c, OWNER_A, [cited], erased=True)  # an erased turn is not graded
        write(c, OWNER_A, [loose, loose], guard="dodged")  # the user saw the dodge line, not these claims
        write(c, OWNER_A, [loose], guard="deferred")  # likewise the deferral line
        write(c, OWNER_A, [cited], guard="regenerated")  # a regenerated reply was shown: graded
        write(c, OWNER_B, [loose] * 9)  # another Owner's rows are not visible
        got = PostgresTwinStore(c, OWNER_A).claims_for_grading(OwnerCaller(OWNER_A, jwt_claims(OWNER_A)))
    assert g.count_untagged(got) == (4, 1)
    # the CLI path, as the Owner
    claims_file = tmp_path / "claims.json"
    claims_file.write_text(json.dumps(jwt_claims(OWNER_A)), encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", db_url)
    assert g.main(["--from-db", "--owner-id", OWNER_A, "--claims-json", str(claims_file)]) == 1  # 4 claims cannot bound 5%
    report = json.loads(capsys.readouterr().out)
    assert (report["engineering_metric_self_tagged"]["n"], report["engineering_metric_self_tagged"]["untagged"]) == (4, 1)
