"""S4b: the Owner's Grant CLI (`python -m splinter.twin.grants`) with a fake Auth admin API, on Postgres.
Synthetic addresses and keys only. The CLI prints ids and counts, never an email address or a Pseudonym."""

from __future__ import annotations

import io
import re
import uuid

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from splinter.privacy.pseudonyms import PSEUDONYM, Pseudonymiser, normalise_name  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.grants import email_hash, main  # noqa: E402

from served_tree import SERVED_ROOTS, SRC, import_closure  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B, make_record  # noqa: E402

EMAIL = "pat.friend@example.org"
KEY = b"synthetic-pseudonym-key-0123456789"
SERVICE_KEY = "synthetic-service-role-key"  # not a real key


class FakeAuth:
    """Stands in for the Supabase Auth admin API: records calls, can be told to refuse."""

    def __init__(self, status=200, body=None):
        self.calls, self.status, self.body = [], status, {"id": str(uuid.uuid4())} if body is None else body

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, headers, body))
        return self.status, self.body


@pytest.fixture()
def world(db_url, tmp_path, monkeypatch):
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A)
        store.write_records([make_record(1, text="friends note")])  # the default Facet
        store.write_records([make_record(2, text="work note")], facet_id="work")
        store.write_records([make_record(3, text="vault canary")], facet_id="Vault")
        PostgresRecordStore(c, OWNER_B).write_records([make_record(4, text="other owner")], facet_id="other")
    keyfile = tmp_path / "pseudonym.key"
    keyfile.write_bytes(KEY)
    env = {"SPLINTER_OWNER_ID": OWNER_A, "SUPABASE_URL": "https://example.supabase.test", "SUPABASE_SERVICE_ROLE_KEY": SERVICE_KEY}
    return db_url, keyfile, env


def run(world, argv, http=None, *, with_key=True):
    db_url, keyfile, env = world
    out, http = io.StringIO(), http or FakeAuth()
    argv = list(argv) + (["--key-file", str(keyfile)] if with_key and argv[0] == "create" else [])
    code = main(argv, env=env, http=http, database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)), out=out)
    return code, out.getvalue(), http


def grants(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        return c.execute("select id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status "
                         "from access.grant order by created_at").fetchall()


def test_create_inserts_an_invited_grant_over_the_default_facet_alone_and_creates_the_auth_user(world):
    code, out, http = run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"])
    (row,) = grants(world[0])
    assert code == 0 and out == f"created {row[0]} facets=1\nnot included: work (name a Facet with --facets to include it)\n"
    assert (str(row[1]), row[2], row[4], sorted(row[5]), row[6]) == (OWNER_A, email_hash(EMAIL), "Pat", ["general"], "invited")
    assert row[3] == Pseudonymiser(KEY).for_identity("contact:" + normalise_name("Pat")) and PSEUDONYM.fullmatch(row[3])
    (method, url, headers, body), = http.calls
    assert (method, url) == ("POST", "https://example.supabase.test/auth/v1/admin/users")
    assert body == {"email": EMAIL, "email_confirm": True, "app_metadata": {"grantee_of": OWNER_A}}
    assert "owner_id" not in body["app_metadata"]  # that claim is the hook's to add, and only for an active Grant
    assert headers["Authorization"] == f"Bearer {SERVICE_KEY}" and headers["apikey"] == SERVICE_KEY


def test_an_owner_with_nothing_in_the_default_facet_has_to_name_one(world, capsys):
    db_url, keyfile, env = world
    code, out, http = run((db_url, keyfile, env | {"SPLINTER_OWNER_ID": OWNER_B}), ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"])
    assert code == 1 and out == "" and http.calls == [] and grants(db_url) == []
    assert "load Records or pass --facets" in capsys.readouterr().err


def test_a_rating_only_grant_has_no_facet_and_the_same_auth_user(world, capsys):
    code, _, http = run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Sam", "--rating-only", "--facets", "work"])
    assert code == 1 and "no Facets" in capsys.readouterr().err and http.calls == []
    code, out, http = run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Sam", "--rating-only"])
    (row,) = grants(world[0])
    assert code == 0 and out == f"created {row[0]} facets=0\n" and (row[5], row[6]) == ([], "invited")
    assert http.calls[0][3]["app_metadata"] == {"grantee_of": OWNER_A}
    assert run(world, ["list"])[1].splitlines()[0].endswith(" rating-only")


@pytest.mark.parametrize("extra", [[], ["--rating-only"]])
def test_create_without_the_age_confirmation_exits_2_and_writes_nothing(world, capsys, extra):
    http = FakeAuth()
    with pytest.raises(SystemExit) as stopped:
        run(world, ["create", "--email", EMAIL, "--display-name", "Pat", *extra], http)
    assert stopped.value.code == 2 and "--adult" in capsys.readouterr().err
    assert http.calls == [] and grants(world[0]) == []


def test_the_handle_fixes_the_pseudonym_and_explicit_facets_replace_the_default(world):
    code, out, _ = run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Pat", "--handle", "Patricia  Q", "--facets", "work", "work"])
    (row,) = grants(world[0])
    assert code == 0 and out.endswith("facets=1\n") and row[5] == ["work"]
    assert row[3] == Pseudonymiser(KEY).for_identity("contact:" + normalise_name("Patricia Q"))


def test_nothing_the_cli_prints_holds_the_email_the_pseudonym_or_a_key(world, capsys):
    for argv in (["create", "--adult", "--email", EMAIL, "--display-name", "Pat"], ["list"], ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"],
                 ["create", "--adult", "--email", "not an email", "--display-name", "Pat"]):
        code, out, _ = run(world, argv)
        err = capsys.readouterr().err
        for text in (out, err):
            assert EMAIL not in text and "@" not in text and not re.search(PSEUDONYM, text)
            assert SERVICE_KEY not in text and KEY.decode() not in text
    (row,) = grants(world[0])
    assert row[3] not in out + err


def test_a_second_create_for_the_same_email_is_refused_and_calls_nothing(world, capsys):
    run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"])
    code, _, http = run(world, ["create", "--adult", "--email", EMAIL.upper(), "--display-name", "Pat"])
    assert code == 1 and "already exists" in capsys.readouterr().err
    assert http.calls == [] and len(grants(world[0])) == 1


@pytest.mark.parametrize("status,body", [(500, {}), (422, {"error_code": "email_exists", "msg": EMAIL}), (200, {})])
def test_when_the_auth_user_cannot_be_created_no_grant_is_left_behind(world, capsys, status, body):
    code, out, _ = run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"], FakeAuth(status, body))
    assert code == 1 and out == "" and grants(world[0]) == []
    assert EMAIL not in capsys.readouterr().err  # an API body can echo the address: it is never printed


def test_list_shows_ids_status_and_counts_only(world):
    run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"])
    run(world, ["create", "--adult", "--email", "two@example.org", "--display-name", "Two", "--facets", "work"])
    code, out, _ = run(world, ["list"])
    ids = [str(r[0]) for r in grants(world[0])]
    lines = out.splitlines()
    assert code == 0 and lines[-1] == "2 grants" and [l.split()[0] for l in lines[:-1]] == ids
    assert [l.split()[1:3] for l in lines[:-1]] == [["invited", "facets=1"], ["invited", "facets=1"]]


def test_relink_makes_the_auth_user_of_an_existing_grant_again_and_leaves_the_grant_alone(world, capsys):
    run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"])
    before = grants(world[0])
    code, out, http = run(world, ["relink", "--email", f" {EMAIL.upper()} "])
    assert (code, out) == (0, f"relinked {before[0][0]}\n") and grants(world[0]) == before
    [(method, url, _, body)] = http.calls
    assert (method, url) == ("POST", "https://example.supabase.test/auth/v1/admin/users")
    assert body == {"email": EMAIL.upper(), "email_confirm": True, "app_metadata": {"grantee_of": OWNER_A}}
    said = out + "".join(capsys.readouterr())
    assert EMAIL not in said.lower() and before[0][3] not in said and SERVICE_KEY not in said


def test_relink_lets_nobody_in_who_has_no_open_grant(world, capsys):
    run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"])
    gid = str(grants(world[0])[0][0])
    assert run(world, ["relink", "--email", "stranger@example.org"])[2].calls == []
    other = (world[0], world[1], world[2] | {"SPLINTER_OWNER_ID": OWNER_B})
    code, _, http = run(other, ["relink", "--email", EMAIL])  # another Owner's Grant
    assert code == 1 and http.calls == []
    run(world, ["revoke", "--grant-id", gid])
    capsys.readouterr()
    code, _, http = run(world, ["relink", "--email", EMAIL])
    err = capsys.readouterr().err
    assert code == 1 and http.calls == [] and "no active or invited Grant" in err and EMAIL not in err


@pytest.mark.parametrize("status,body,says", [(422, {"error_code": "email_exists", "msg": EMAIL}, "nothing was changed"), (500, {}, "HTTP 500")])
def test_relink_reports_a_refusal_by_the_auth_service(world, capsys, status, body, says):
    run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"])
    code, out, _ = run(world, ["relink", "--email", EMAIL], FakeAuth(status, body))
    err = capsys.readouterr().err
    assert code == 1 and out == "" and says in err and EMAIL not in err


def test_revoke_sets_the_status_once_and_only_for_this_owner(world, capsys):
    run(world, ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"])
    gid = str(grants(world[0])[0][0])
    assert run(world, ["revoke", "--grant-id", gid])[:2] == (0, f"revoked {gid}\n")
    with psycopg.connect(world[0], autocommit=True) as c:
        assert c.execute("select status, revoked_at is not null from access.grant").fetchone() == ("revoked", True)
    assert run(world, ["revoke", "--grant-id", gid])[0] == 1  # already revoked
    assert run(world, ["revoke", "--grant-id", str(uuid.uuid4())])[0] == 1
    assert run(world, ["revoke", "--grant-id", "nope"])[0] == 1
    other_db, key, env = world
    code = main(["revoke", "--grant-id", gid], env=env | {"SPLINTER_OWNER_ID": OWNER_B}, http=FakeAuth(),
                database=Database(connect=lambda: psycopg.connect(other_db, autocommit=True)), out=io.StringIO())
    assert code == 1  # Owner B cannot touch Owner A's Grant


def test_a_missing_key_a_short_key_or_a_missing_service_key_is_a_clear_error(world, capsys, tmp_path):
    argv = ["create", "--adult", "--email", EMAIL, "--display-name", "Pat"]
    assert run(world, argv, with_key=False)[0] == 1 and "SPLINTER_PSEUDONYM_KEY_FILE" in capsys.readouterr().err
    short = tmp_path / "short.key"
    short.write_bytes(b"short")
    assert main(argv + ["--key-file", str(short)], env=world[2], http=FakeAuth(), out=io.StringIO(),
                database=Database(connect=lambda: psycopg.connect(world[0], autocommit=True))) == 1
    assert "too short" in capsys.readouterr().err
    code = main(argv + ["--key-file", str(world[1])], env={k: v for k, v in world[2].items() if k != "SUPABASE_SERVICE_ROLE_KEY"},
                http=FakeAuth(), out=io.StringIO(), database=Database(connect=lambda: psycopg.connect(world[0], autocommit=True)))
    assert code == 1 and "SUPABASE_SERVICE_ROLE_KEY" in capsys.readouterr().err and grants(world[0]) == []


def test_non_ascii_or_malformed_emails_are_refused(world):
    for bad in ("pät@example.org", "a b@example.org", "@example.org", "pat@", "a@b@c"):
        assert run(world, ["create", "--adult", "--email", bad, "--display-name", "Pat"])[0] == 1
    assert grants(world[0]) == []


# --- the served app never touches the service-role key (the check itself is in test_friend_gate.py) ------------

def test_the_walk_finds_the_cli_where_it_holds_the_key_and_the_planted_import_is_caught(tmp_path):
    assert "twin.grants" in import_closure(("twin.grants",)) and "store.grants" in import_closure(("twin.grants",))
    assert re.search(r"SERVICE_ROLE", (SRC / "twin" / "grants.py").read_text())
    assert "twin.grants" not in import_closure(SERVED_ROOTS)
