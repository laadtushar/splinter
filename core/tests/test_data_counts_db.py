"""The leak-flag counts read `twin_turn` as the Owner: chats only, erased and paused turns out, another Owner's rows hidden."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from pg_harness import claims as jwt_claims  # noqa: E402
from splinter.eval import data_counts, testset  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.twin_log import PostgresTwinStore, TurnRecord  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
WHEN = datetime(2024, 1, 1, tzinfo=timezone.utc)
RECORD, TEXT = "d" * 64, "invented message text"


def grant(conn, owner, n):
    (gid,) = conn.execute("insert into access.grant (owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status) "
                          "values (%s, %s, 'Person-aaaaaaaa', 'Invented', '{}', 'active') returning id", [owner, f"hash{n}"]).fetchone()
    return str(gid)


def turn(conn, owner, flags=(), grant_id=None, *, guard="ok", replay=False, erased=False):
    caller = OwnerCaller(owner, jwt_claims(owner))
    store = PostgresTwinStore(conn, owner)
    cid = store.create_conversation(caller, as_of=WHEN, notice_version="n", style_pool_id="casual_chat")
    tid, _ = store.write_turn(caller, TurnRecord(
        conversation_id=cid, user_message=TEXT, as_of=WHEN, rendered_prompt={}, template_sha="s" * 64, evidence_ids=[], expanded_query="",
        reply_text=TEXT, model_id="m", params={}, usage={}, style_pool_id="casual_chat", guard_outcome=guard, replay=replay,
        leak_flags=[{"kind": k, "record_ids": [RECORD], "outcome": o} for k, o in flags]))
    conn.execute("update twin.twin_turn set grant_id = %s where id = %s", [grant_id, tid])
    if erased:
        conn.execute("update twin.twin_turn set erased_at = now() where id = %s", [tid])
    return cid, tid


def test_the_command_counts_live_chats_only_and_prints_no_id_or_text(db_url, tmp_path, monkeypatch, capsys):
    name, vault = [("name", "role_swapped")], [("vault", "dodged")]
    with psycopg.connect(db_url, autocommit=True) as conn:
        grants = [grant(conn, OWNER_A, n) for n in range(4)]
        made = [turn(conn, OWNER_A, vault, grants[0], guard="dodged"), turn(conn, OWNER_A, grant_id=grants[1]),
                turn(conn, OWNER_A, name, grants[2]), turn(conn, OWNER_A, name), turn(conn, OWNER_A),
                # none of these counts: a replay, a paused turn, a withdrawn Grantee's turn, another Owner's turns
                turn(conn, OWNER_A, name, replay=True), turn(conn, OWNER_A, grant_id=grants[0], guard="paused"),
                turn(conn, OWNER_A, vault, grants[3], erased=True), turn(conn, OWNER_B, vault, grant(conn, OWNER_B, 9)), turn(conn, OWNER_B, name)]
    manifest = tmp_path / "frozen.json"
    manifest.write_bytes(testset.canonical_bytes({"t": "2026-03", "items": [{"item_id": "i1", "kind": "style_pairwise", "record_ids": ["a" * 64], "context_ids": []}]}))
    who = tmp_path / "claims.json"
    who.write_text(json.dumps(jwt_claims(OWNER_A)), encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", db_url)
    out = tmp_path / "counts.json"
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rc = data_counts.main(["--frozen", str(manifest), "--expect-sha256", sha, "--owner-id", OWNER_A, "--claims-json", str(who), "--out", str(out)])
    printed = capsys.readouterr()
    assert rc == 0, printed.err
    text = out.read_text(encoding="utf-8")
    got = json.loads(text)["leak_flags"]
    g, o = got["grantee"], got["owner"]
    n = lambda b, kind: sum(v["flags"] for v in b["kinds"][kind].values())
    assert (g["turns"], n(g, "vault"), n(g, "name")) == (3, 1, 1)
    assert n(g, "sensitive_third_party") == 0 == g["unknown_flags"]
    assert (o["turns"], n(o, "name")) == (2, 1)
    ids = [x for pair in made for x in pair] + grants + [OWNER_A, OWNER_B, RECORD, TEXT, "Person-", "Invented"]
    assert not any(x in text + printed.out + printed.err for x in ids)


def test_another_owners_claims_see_nothing_and_a_grantee_may_not_count(db_url):
    from splinter.twin.caller import GrantCaller

    with psycopg.connect(db_url, autocommit=True) as conn:
        turn(conn, OWNER_A, [("name", "refused")], guard="refused")
        # RLS, not only the query's filter: the claims name Owner B while the query asks for Owner A
        assert Database.leak_flags(conn, OWNER_A, OwnerCaller(OWNER_A, jwt_claims(OWNER_B))) == []
        assert Database.leak_flags(conn, OWNER_A, OwnerCaller(OWNER_A, jwt_claims(OWNER_A))) == [(None, [("name", "refused")])]
        with pytest.raises(PermissionError):
            Database.leak_flags(conn, OWNER_A, GrantCaller(OWNER_A, "g", jwt_claims(OWNER_A, "g")))
