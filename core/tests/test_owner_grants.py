"""S4, the Owner's Grant page on the server: list, revoke and narrow a Grant over `/v1/grants/*`, end to end on Postgres
with a fake Anthropic client (no network). Synthetic names only. Creating a Grant is not a route (it stays in the CLI)."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from splinter.store.database import Database  # noqa: E402
from splinter.store.grants import PostgresGrantAdmin  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.caller import GrantCaller  # noqa: E402
from splinter.twin.grantadmin import GrantAdminService  # noqa: E402

from pg_harness import claims  # noqa: E402
from test_friend_gate import FRIEND, GRANT, GRANT_2, chat, post, rec, rows, seed, service  # noqa: E402
from twin_ask_fixtures import JWT_SECRET, FakeAnthropic  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B, FakeEmbedder  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
GRANT_OTHER = "00000000-0000-4000-8000-0000000000d1"  # Owner B's Grant
AS_OF = datetime(2030, 1, 1, tzinfo=timezone.utc)
WORKWORD = "Zanzibarwork"  # appears only in the `work` Facet


def api(db_url, client=None, *, connect=None):
    svc = service(db_url, client or FakeAnthropic(), connect=connect)
    return TestClient(create_app(svc, verifier=TokenVerifier(legacy_secret=JWT_SECRET), grants=GrantAdminService(svc.database, svc.config.owner_id)))


def owner(c, path, body=None):
    return post(c, body if body is not None else {}, f"/v1/grants/{path}", grant=None)


@pytest.fixture()
def world(db_url):
    """Owner A: a `general` Facet, a `work` Facet with one distinctive Record, and a `vault` Facet; Grant 1 holds general+work,
    Grant 2 holds general. Owner B has a Grant of its own."""
    seed(db_url, facets=("general", "work"))
    embedder = FakeEmbedder()
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=embedder)
        store.write_records([rec(40.5, FRIEND, f"{WORKWORD} quarterly planning notes for the harbour project")], facet_id="work")
        store.build_index(embedder)
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                  " values (%s, %s, 'hsecond', 'Person-hhhhhhhh', 'Sam', %s, 'active')", [GRANT_2, OWNER_A, ["general"]])
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                  " values (%s, %s, 'hother', 'Person-iiiiiiii', 'Olive', %s, 'active')", [GRANT_OTHER, OWNER_B, ["other"]])
    return db_url


def grant_row(db_url, grant_id):
    return rows(db_url, "select status, revoked_at is not null, facet_ids from access.grant where id = %s", [grant_id])[0]


def visible_to_grantee(db_url, grant_id=GRANT) -> set[str]:
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=FakeEmbedder())
        caller = GrantCaller(OWNER_A, grant_id, claims(OWNER_A, grant_id))
        units = store.retrieve(caller, f"{WORKWORD} quarterly planning notes harbour weekend", AS_OF, 20)
    return {ln.text for u in units for ln in u.lines}


# --- list -----------------------------------------------------------------------------------------------------

def test_the_list_shows_the_owners_grants_and_never_an_email_hash_or_a_pseudonym(world):
    r = owner(api(world), "list")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"grants", "available_facets"}
    assert [g["grant_id"] for g in body["grants"]] == [GRANT, GRANT_2]  # Owner B's Grant is not here
    first = body["grants"][0]
    assert set(first) == {"grant_id", "display_name", "status", "created_at", "revoked_at", "facet_ids"}
    assert (first["display_name"], first["status"], first["revoked_at"], first["facet_ids"]) == ("Pat", "active", None, ["general", "work"])
    assert body["available_facets"] == ["general", "work"]  # the Vault Facet is not offered
    text = r.text
    assert "hsecond" not in text and "h" + GRANT not in text and FRIEND not in text and "Person-hhhhhhhh" not in text
    assert "pseudonym" not in text.lower() and "email" not in text.lower() and "hash" not in text.lower()


# --- Owner only -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path,body", [("list", {}), ("revoke", {"grant_id": GRANT}), ("facets", {"grant_id": GRANT, "facet_ids": ["general"]})])
def test_a_grantee_token_is_403_forbidden_and_nothing_is_read_or_changed(world, path, body):
    from test_friend_gate import Recorder, recording_connect

    seen = recording_connect(world)
    c = api(world, connect=seen)
    r = post(c, body, f"/v1/grants/{path}", grant=GRANT)
    assert r.status_code == 403 and r.json() == {"error": "forbidden"}
    assert Recorder.seen == []  # not one statement reached the database
    assert grant_row(world, GRANT) == ("active", False, ["general", "work"])


def test_the_owner_of_another_twin_is_403_and_no_token_is_401(world):
    c = api(world)
    assert post(c, {}, "/v1/grants/list", grant=None, owner_id=OWNER_B).status_code == 403
    assert c.post("/v1/grants/list", json={}).status_code == 401


def test_another_owners_grant_id_is_404_and_the_grant_is_untouched(world):
    c = api(world)
    for path, body in (("revoke", {"grant_id": GRANT_OTHER}), ("facets", {"grant_id": GRANT_OTHER, "facet_ids": ["general"]}),
                       ("revoke", {"grant_id": str(uuid.uuid4())})):
        r = owner(c, path, body)
        assert r.status_code == 404 and r.json() == {"error": "grant_not_found"}
    assert grant_row(world, GRANT_OTHER) == ("active", False, ["other"])


def test_a_malformed_body_is_422(world):
    c = api(world)
    for path, body in (("revoke", {"grant_id": "nope"}), ("revoke", {}), ("facets", {"grant_id": GRANT}), ("facets", {"grant_id": GRANT, "facet_ids": [1]}),
                       ("facets", {"grant_id": GRANT, "facet_ids": "general"})):
        assert owner(c, path, body).status_code == 422


# --- revoke ---------------------------------------------------------------------------------------------------

def test_revoke_has_the_effect_of_the_cli_revoke_and_the_next_ask_is_403(world):
    svc = api(world)
    cid = chat(svc).json()["conversation_id"]  # the Grantee is chatting
    r = owner(svc, "revoke", {"grant_id": GRANT})
    assert r.status_code == 200 and r.json() == {"revoked": True, "grant_id": GRANT}
    assert grant_row(world, GRANT) == ("revoked", True, ["general", "work"])
    nxt = post(svc, {"conversation_id": cid, "message": "aur?"})
    assert nxt.status_code == 403 and nxt.json() == {"error": "grant_inactive"}
    # the same end state as the CLI's revoke on the other Grant
    with psycopg.connect(world, autocommit=True) as c:
        assert PostgresGrantAdmin(c, OWNER_A).revoke(GRANT_2) is True
    assert grant_row(world, GRANT_2) == grant_row(world, GRANT)[:2] + (["general"],)


def test_revoke_erases_no_transcript_that_is_the_grantees_own_withdrawal(world):
    svc = api(world)
    assert chat(svc).status_code == 200
    before = rows(world, "select count(*), count(*) filter (where reply_text <> '' and erased_at is null) from twin.twin_turn where grant_id = %s", [GRANT])[0]
    assert before[0] >= 1 and before[0] == before[1]
    assert owner(svc, "revoke", {"grant_id": GRANT}).status_code == 200
    assert rows(world, "select count(*), count(*) filter (where reply_text <> '' and erased_at is null) from twin.twin_turn where grant_id = %s", [GRANT])[0] == before
    assert rows(world, "select count(*) from access.erasure_tombstone") == [(0,)]
    assert rows(world, "select count(*) from access.consent_record where event = 'withdrawn'") == [(0,)]


def test_revoking_twice_is_409_and_an_invited_grant_can_be_revoked(world):
    c = api(world)
    with psycopg.connect(world, autocommit=True) as conn:
        conn.execute("update access.grant set status = 'invited' where id = %s", [GRANT_2])
    assert owner(c, "revoke", {"grant_id": GRANT_2}).status_code == 200
    again = owner(c, "revoke", {"grant_id": GRANT_2})
    assert again.status_code == 409 and again.json() == {"error": "already_revoked"}
    listed = {g["grant_id"]: g for g in owner(c, "list").json()["grants"]}
    assert listed[GRANT_2]["status"] == "revoked" and listed[GRANT_2]["revoked_at"] is not None


# --- narrow ---------------------------------------------------------------------------------------------------

def test_narrowing_restricts_the_grantees_retrieval_and_widening_back_restores_it(world):
    assert any(WORKWORD in t for t in visible_to_grantee(world))  # holds `work` now
    c = api(world)
    r = owner(c, "facets", {"grant_id": GRANT, "facet_ids": ["general"]})
    assert r.status_code == 200 and r.json() == {"grant_id": GRANT, "facet_ids": ["general"]}
    assert grant_row(world, GRANT)[2] == ["general"]
    after = visible_to_grantee(world)
    assert after and not any(WORKWORD in t for t in after)  # the removed Facet's rows no longer come back, the rest still do
    assert owner(c, "facets", {"grant_id": GRANT, "facet_ids": ["work", "general", "work"]}).json()["facet_ids"] == ["work", "general"]  # widen back, de-duplicated
    assert any(WORKWORD in t for t in visible_to_grantee(world))
    listed = {g["grant_id"]: g for g in owner(c, "list").json()["grants"]}
    assert listed[GRANT]["facet_ids"] == ["work", "general"] and listed[GRANT_2]["facet_ids"] == ["general"]  # only the named Grant changed


def test_the_grantees_chat_after_narrowing_carries_none_of_the_removed_facet(world):
    client = FakeAnthropic()
    svc = api(world, client)
    owner(svc, "facets", {"grant_id": GRANT, "facet_ids": ["general"]})
    assert chat(svc, "quarterly planning notes for the harbour project").status_code == 200  # the message itself names no Facet word
    assert WORKWORD not in json.dumps(client.calls, default=str)  # the prompt the model saw holds none of it


@pytest.mark.parametrize("name", ["vault", "Vault", " VAULT ", "vault\t"])
def test_the_vault_can_never_be_added(world, name):
    r = owner(api(world), "facets", {"grant_id": GRANT, "facet_ids": ["general", name]})
    assert r.status_code == 422 and r.json() == {"error": "vault_facet"}
    assert grant_row(world, GRANT)[2] == ["general", "work"]
    assert rows(world, "select count(*) from records.record where facet_id = 'vault'")[0][0] > 0  # the Facet exists, and is still not grantable


def test_a_vault_named_facet_already_on_a_grant_cannot_be_kept_by_a_narrowing(world):
    with psycopg.connect(world, autocommit=True) as conn:  # a Grant made by hand before the page existed
        conn.execute("update access.grant set facet_ids = %s where id = %s", [["general", "vault"], GRANT_2])
    c = api(world)
    assert owner(c, "facets", {"grant_id": GRANT_2, "facet_ids": ["general", "vault"]}).json() == {"error": "vault_facet"}
    assert owner(c, "facets", {"grant_id": GRANT_2, "facet_ids": ["general"]}).status_code == 200
    assert grant_row(world, GRANT_2)[2] == ["general"]


def test_an_empty_set_is_refused_and_so_is_a_facet_the_owner_does_not_have(world):
    c = api(world)
    empty = owner(c, "facets", {"grant_id": GRANT, "facet_ids": []})
    assert empty.status_code == 422 and empty.json() == {"error": "empty_facets"}
    for bad in (["nonesuch"], ["general", "other"], ["general", ""], ["general", "General"]):  # `other` is Owner B's Facet
        r = owner(c, "facets", {"grant_id": GRANT, "facet_ids": bad})
        assert r.status_code == 422 and r.json() == {"error": "unknown_facet"}, bad
    assert grant_row(world, GRANT)[2] == ["general", "work"]


def test_a_revoked_grant_cannot_be_narrowed(world):
    c = api(world)
    owner(c, "revoke", {"grant_id": GRANT})
    r = owner(c, "facets", {"grant_id": GRANT, "facet_ids": ["general"]})
    assert r.status_code == 409 and r.json() == {"error": "grant_revoked"}
    assert grant_row(world, GRANT)[2] == ["general", "work"]


def test_a_facet_named_at_creation_before_it_had_records_stays_grantable(world):
    with psycopg.connect(world, autocommit=True) as conn:
        conn.execute("update access.grant set facet_ids = %s where id = %s", [["general", "later"], GRANT_2])
    c = api(world)
    assert owner(c, "facets", {"grant_id": GRANT_2, "facet_ids": ["later"]}).status_code == 200  # it is the Grant's own
    assert owner(c, "facets", {"grant_id": GRANT_2, "facet_ids": ["general"]}).status_code == 200
    assert owner(c, "facets", {"grant_id": GRANT_2, "facet_ids": ["later"]}).json() == {"error": "unknown_facet"}  # gone once dropped: not the Owner's


# --- the role -------------------------------------------------------------------------------------------------

def test_every_grant_page_statement_runs_as_the_authenticated_role_with_the_owners_claims(world):
    probe = {"roles": set(), "owner": set(), "grant": set()}

    class Probe(psycopg.Cursor):
        def execute(self, query, params=None, **kw):
            out = super().execute(query, params, **kw)
            text = query.as_string(self) if hasattr(query, "as_string") else str(query)
            if re.match(r"\s*select (id|facet_id|access\.)", text, re.I):
                probe["roles"].add(self.connection.execute("select current_user").fetchone()[0])
                meta = self.connection.execute("select current_setting('request.jwt.claims', true)::jsonb -> 'app_metadata'").fetchone()[0]
                probe["owner"].add(meta.get("owner_id"))
                probe["grant"].add(meta.get("grant_id"))
            return out

    c = api(world, connect=lambda: psycopg.connect(world, autocommit=True, cursor_factory=Probe))
    assert owner(c, "list").status_code == 200
    assert owner(c, "facets", {"grant_id": GRANT, "facet_ids": ["general"]}).status_code == 200
    assert owner(c, "revoke", {"grant_id": GRANT}).status_code == 200
    assert probe == {"roles": {"authenticated"}, "owner": {OWNER_A}, "grant": {None}}


def test_the_functions_are_security_invoker_and_a_grantee_session_gets_nothing_from_them(world):
    assert rows(world, "select count(*) from pg_proc p join pg_namespace n on n.oid = p.pronamespace "
                       "where n.nspname = 'access' and p.proname like 'owner\\_%%' and p.prosecdef") == [(0,)]
    with psycopg.connect(world, autocommit=True) as c, c.transaction():
        from pg_harness import as_session
        as_session(c, claims(OWNER_A, GRANT))
        assert c.execute("select count(*) from access.owner_grants()").fetchone() == (0,)
        assert c.execute("select count(*) from access.owner_facets()").fetchone() == (0,)
        assert c.execute("select access.owner_revoke_grant(%s)", [GRANT]).fetchone() == ("not_found",)
        assert c.execute("select access.owner_set_grant_facets(%s, %s)", [GRANT, ["general"]]).fetchone() == ("not_found",)
    assert grant_row(world, GRANT) == ("active", False, ["general", "work"])


def test_there_is_no_create_route(world):
    c = api(world)
    for path in ("create", "invite"):
        assert owner(c, path, {"email": "x@example.org", "display_name": "X"}).status_code == 404
