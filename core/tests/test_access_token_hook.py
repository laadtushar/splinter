"""S4b: the Custom Access Token hook (`20261219000800_access_token_hook.sql`), run as `supabase_auth_admin`
on the real migrations. Synthetic addresses only (example.org)."""

from __future__ import annotations

import hashlib
import json
import uuid

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from pg_harness import as_session  # noqa: E402
from splinter.twin.grants import email_hash  # noqa: E402

from twin_fixtures import OWNER_A, OWNER_B  # noqa: E402

GRANT = str(uuid.UUID(int=0xC1))
FRIEND = "pat.friend@example.org"


def add_grant(conn, *, owner=OWNER_A, email=FRIEND, status="invited", grant=GRANT, facets=("friends",)):
    conn.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                 " values (%s, %s, %s, 'Person-aaaaaaaa', 'Pat', %s, %s)", [grant, owner, email_hash(email), list(facets), status])


def event(*, email=FRIEND, app_metadata=None, method="otp", **extra):
    claims = {"aud": "authenticated", "exp": 1, "iat": 0, "sub": str(uuid.uuid4()), "email": email, "phone": "",
              "role": "authenticated", "aal": "aal1", "session_id": str(uuid.uuid4()), "is_anonymous": False,
              "user_metadata": {"note": "kept"}, "app_metadata": {"provider": "email"} | (app_metadata or {})} | extra
    return {"user_id": claims["sub"], "claims": claims, "authentication_method": method}


def run_hook(conn, ev) -> dict:
    """The hook as Supabase Auth calls it: role `supabase_auth_admin`, one jsonb argument."""
    conn.execute("reset role")
    conn.execute("set role supabase_auth_admin")
    try:
        return conn.execute("select access.custom_access_token_hook(%s::jsonb)", [json.dumps(ev)]).fetchone()[0]
    finally:
        conn.execute("reset role")


def meta(out) -> dict:
    return out["claims"]["app_metadata"]


def status(conn, grant=GRANT) -> str:
    return conn.execute("select status from access.grant where id = %s", [grant]).fetchone()[0]


def grantee(owner=OWNER_A, **extra):
    return {"grantee_of": owner} | extra


def test_an_invited_grantee_becomes_active_on_the_first_token_and_gets_both_claims(conn):
    add_grant(conn, status="invited")
    m = meta(run_hook(conn, event(app_metadata=grantee())))
    assert (m["owner_id"], m["grant_id"]) == (OWNER_A, GRANT)
    assert status(conn) == "active"


def test_an_active_grantee_gets_both_claims_and_the_grant_is_unchanged(conn):
    add_grant(conn, status="active")
    m = meta(run_hook(conn, event(app_metadata=grantee(), method="token_refresh")))
    assert (m["owner_id"], m["grant_id"]) == (OWNER_A, GRANT) and status(conn) == "active"


@pytest.mark.parametrize("kind", ["grantee", "stranger"])
def test_the_token_names_the_grants_kind_and_a_stored_one_is_not_believed(conn, kind):
    add_grant(conn, status="invited", facets=("friends",) if kind == "grantee" else ())
    conn.execute("update access.grant set kind = %s", [kind])
    assert meta(run_hook(conn, event(app_metadata=grantee(grant_kind="other"))))["grant_kind"] == kind
    assert "grant_kind" not in meta(run_hook(conn, event(email="nobody@example.com", app_metadata=grantee(grant_kind=kind))))


def test_a_revoked_grantee_gets_an_inert_token_and_stays_revoked(conn):
    add_grant(conn, status="revoked")
    m = meta(run_hook(conn, event(app_metadata=grantee(), method="token_refresh")))
    assert "grant_id" not in m and "owner_id" not in m  # not even owner_id: a token with owner_id and no grant_id is the Owner
    assert status(conn) == "revoked"  # signing in again does not bring a Grant back


def test_a_grantee_with_no_grant_gets_an_inert_token(conn):
    m = meta(run_hook(conn, event(app_metadata=grantee())))
    assert "grant_id" not in m and "owner_id" not in m


def test_a_grant_of_another_owner_or_another_email_is_not_found(conn):
    add_grant(conn, owner=OWNER_B, status="active")
    add_grant(conn, email="someone.else@example.org", status="active", grant=str(uuid.UUID(int=0xC2)))
    m = meta(run_hook(conn, event(app_metadata=grantee(OWNER_A))))  # same email, but the Grant is Owner B's
    assert "grant_id" not in m and "owner_id" not in m
    assert status(conn, str(uuid.UUID(int=0xC2))) == "active"


def test_the_email_is_matched_after_trim_and_lower_case(conn):
    add_grant(conn, status="active")
    m = meta(run_hook(conn, event(email="  Pat.Friend@Example.ORG\t", app_metadata=grantee())))
    assert m["grant_id"] == GRANT


def test_a_stray_grant_id_or_owner_id_in_a_grantees_metadata_grants_nothing(conn):
    other = str(uuid.UUID(int=0xDD))
    m = meta(run_hook(conn, event(app_metadata=grantee(grant_id=other, owner_id=OWNER_B))))  # no Grant for this email
    assert "grant_id" not in m and "owner_id" not in m
    add_grant(conn, status="active")
    m = meta(run_hook(conn, event(app_metadata=grantee(grant_id=other, owner_id=OWNER_B))))
    assert (m["owner_id"], m["grant_id"]) == (OWNER_A, GRANT)  # the stored Grant wins over whatever was written


@pytest.mark.parametrize("marker", ["", "not-a-uuid", "00000000-0000-4000-8000-00000000000"])
def test_a_malformed_grantee_marker_is_inert_and_does_not_raise(conn, marker):
    add_grant(conn, status="active")
    m = meta(run_hook(conn, event(app_metadata={"grantee_of": marker, "owner_id": OWNER_A})))
    assert "grant_id" not in m and "owner_id" not in m


def test_the_owners_own_user_keeps_owner_id_and_never_gets_a_grant_id(conn):
    add_grant(conn, status="active")  # an Owner whose email also holds a Grant is still the Owner, with no grant_id
    out = run_hook(conn, event(app_metadata={"owner_id": OWNER_A, "grant_id": GRANT}))
    assert meta(out)["owner_id"] == OWNER_A and "grant_id" not in meta(out)
    assert status(conn) == "active"


def test_a_user_with_no_metadata_at_all_gets_nothing_and_the_rest_of_the_event_is_untouched(conn):
    ev = event()
    out = run_hook(conn, ev)
    assert meta(out) == {"provider": "email"}
    assert {k: v for k, v in out["claims"].items() if k != "app_metadata"} == {k: v for k, v in ev["claims"].items() if k != "app_metadata"}
    assert set(out) == set(ev)  # Auth requires the standard claims back; only app_metadata is edited
    assert out["claims"]["user_metadata"] == {"note": "kept"} and meta(run_hook(conn, event(app_metadata=grantee())))["provider"] == "email"


def test_minted_claims_drive_row_level_security_and_the_core_caller(conn):
    pytest.importorskip("jwt", reason="needs the `serve` extra")
    from splinter.twin.auth import Forbidden, caller_from_claims
    from splinter.twin.caller import GrantCaller

    add_grant(conn, status="invited")
    live = run_hook(conn, event(app_metadata=grantee()))["claims"]
    assert isinstance(caller_from_claims(live, OWNER_A), GrantCaller)
    as_session(conn, live)
    assert conn.execute("select count(*) from access.grant").fetchone()[0] == 1  # its own Grant, nothing else
    assert conn.execute("select access.active_grant_facets()").fetchone()[0] == ["friends"]
    conn.execute("reset role")
    conn.execute("update access.grant set status = 'revoked' where id = %s", [GRANT])
    dead = run_hook(conn, event(app_metadata=grantee(), method="token_refresh"))["claims"]
    with pytest.raises(Forbidden):  # never an OwnerCaller, never a GrantCaller
        caller_from_claims(dead, OWNER_A)
    as_session(conn, dead)
    assert conn.execute("select count(*) from access.grant").fetchone()[0] == 0
    assert conn.execute("select access.active_grant_facets()").fetchone()[0] is None
    conn.execute("reset role")


# --- least privilege ---------------------------------------------------------------------------------------

def as_role(conn, role):
    conn.execute("reset role")
    conn.execute(f"set role {role}")


@pytest.mark.parametrize("role", ["anon", "authenticated", "service_role"])
def test_only_the_auth_role_may_call_the_hook(conn, role):
    as_role(conn, role)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("select access.custom_access_token_hook(%s::jsonb)", [json.dumps(event())])
    conn.execute("reset role")


def test_the_hook_role_can_only_activate_an_invited_grant_and_read_four_columns(conn):
    add_grant(conn, status="revoked")
    as_role(conn, "supabase_auth_admin")
    assert conn.execute("update access.grant set status = 'active' where id = %s", [GRANT]).rowcount == 0  # RLS: only invited rows
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("update access.grant set facet_ids = '{work}' where id = %s", [GRANT])
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("select grantee_pseudonym from access.grant")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("select count(*) from records.record")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("delete from access.grant")
    conn.execute("reset role")
    assert status(conn) == "revoked"


# --- one hash definition ------------------------------------------------------------------------------------

@pytest.mark.parametrize("email", ["a@b.c", "Pat.Friend@Example.ORG", "  pat@example.org\n", "\tx+tag@example.org ", "UPPER@EXAMPLE.ORG", "o'brien@example.org"])
def test_the_sql_and_python_email_hashes_agree(conn, email):
    (sql_hash,) = conn.execute("select access.email_hash(%s)", [email]).fetchone()
    assert sql_hash == email_hash(email)


def test_the_hash_is_the_documented_sha256_of_the_trimmed_lower_case_address():
    assert email_hash(" A@B.C ") == hashlib.sha256(b"a@b.c").hexdigest()
