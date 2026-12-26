"""S10 acceptance 4: the SQL the runbooks tell the Owner to run does what the runbook says, and the runbook text is the tested text.

`docs/runbooks/sql/withdraw-for-grantee.sql` is run with the real `psql` against a database holding a Grantee's real turns (made
through the service, with the fake model), and must leave the same state as the Grantee's own withdraw button.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402

import pg_harness  # noqa: E402
from test_friend_gate import FRIEND_2, GRANT, GRANT_2, chat, http, post, rows, seed, service  # noqa: E402
from twin_ask_fixtures import FakeAnthropic, config  # noqa: E402
from twin_fixtures import OWNER_A  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
RUNBOOKS = pg_harness.ROOT / "docs" / "runbooks"
SQL = RUNBOOKS / "sql" / "withdraw-for-grantee.sql"


@pytest.fixture()
def psql(pg_server):
    tool = pg_server.client_tool("psql")
    if not tool:
        import os

        why = f"psql {pg_server.major} not found: install postgresql-client-{pg_server.major} or set SPLINTER_PG_BIN"
        if os.environ.get("SPLINTER_REQUIRE_DB"):
            pytest.fail(why)
        pytest.skip(why)
    return tool


def run_withdraw_sql(psql, db_url: str, grant: str, owner: str = OWNER_A):
    cfg = config(OWNER_A)
    return subprocess.run(
        [psql, db_url, "-v", "ON_ERROR_STOP=1", "-X", "-A", "-t", "-v", f"owner={owner}", "-v", f"grant={grant}",
         "-v", f"scope={cfg.consent_scope_version}", "-v", f"notice={cfg.notice_version}", "-f", str(SQL)],
        capture_output=True, text=True)


def second_grantee(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                  " values (%s, %s, 'h2', %s, 'Sam', '{general}', 'active')", [GRANT_2, OWNER_A, FRIEND_2])


def state(db_url, grant: str):
    return {
        "grant": rows(db_url, "select status, revoked_at is not null from access.grant where id = %s", [grant]),
        "text": rows(db_url, "select count(*) from twin.twin_turn where grant_id = %s and (user_message <> '' or reply_text <> '' or rendered_prompt::text <> '{}')", [grant]),
        "erased": rows(db_url, "select count(*), count(erased_at) from twin.twin_turn where grant_id = %s", [grant]),
        "events": sorted(rows(db_url, "select event from access.consent_record where grant_id = %s", [grant])),
        "tombstone": rows(db_url, "select conversations, turns, feedback from access.erasure_tombstone where grant_id = %s", [grant]),
    }


def talk(db_url, grant, svc, n=2):
    first = post(svc, {"conversation_id": None, "message": "private question one"}, grant=grant).json()
    for i in range(n):
        post(svc, {"conversation_id": first["conversation_id"], "message": f"private question {i}", "agree": i == 0}, grant=grant)


def test_the_owner_side_withdrawal_leaves_exactly_the_state_of_the_grantees_own_button(db_url, psql):
    seed(db_url)
    second_grantee(db_url)
    svc = http(service(db_url, FakeAnthropic(reply="private reply text")))
    talk(db_url, GRANT, svc)
    talk(db_url, GRANT_2, svc)
    assert post(svc, {}, "/v1/withdraw", grant=GRANT).status_code == 200  # Pat uses the button
    done = run_withdraw_sql(psql, db_url, GRANT_2)  # Sam wrote to the Owner instead
    assert done.returncode == 0, done.stderr
    assert "t" in done.stdout.splitlines()  # withdraw_grant answered true
    pat, sam = state(db_url, GRANT), state(db_url, GRANT_2)
    assert pat == sam and pat["grant"] == [("revoked", True)] and pat["text"] == [(0,)] and pat["events"] == [("agreed",), ("withdrawn",)]
    assert pat["tombstone"] == [(1, 2, 0)] or pat["tombstone"][0][0] == 1
    assert "private" not in json.dumps(rows(db_url, "select * from twin.twin_turn"), default=str)
    assert post(svc, {"conversation_id": None, "message": "hi"}, grant=GRANT_2).status_code == 403  # the next ask is refused, like Pat's


def test_a_grant_the_owner_revoked_first_is_still_erased_and_a_second_run_changes_nothing(db_url, psql):
    seed(db_url)
    svc = http(service(db_url, FakeAnthropic(reply="private reply text")))
    talk(db_url, GRANT, svc)
    rows_before = rows(db_url, "select count(*) from twin.twin_turn where grant_id = %s", [GRANT])
    with psycopg.connect(db_url, autocommit=True) as c:  # what `python -m splinter.twin.grants revoke` does: access ends, text stays
        c.execute("update access.grant set status = 'revoked', revoked_at = now() where id = %s", [GRANT])
    assert state(db_url, GRANT)["text"] != [(0,)]
    first = run_withdraw_sql(psql, db_url, GRANT)
    assert first.returncode == 0, first.stderr
    after = state(db_url, GRANT)
    assert after["text"] == [(0,)] and after["grant"] == [("revoked", True)] and len(after["tombstone"]) == 1
    again = run_withdraw_sql(psql, db_url, GRANT)
    assert again.returncode == 0 and state(db_url, GRANT) == after  # no second tombstone or consent record
    assert rows(db_url, "select count(*) from twin.twin_turn where grant_id = %s", [GRANT]) == rows_before  # rows kept, text gone


def test_the_script_touches_only_the_named_grant_and_refuses_another_owners(db_url, psql):
    seed(db_url)
    second_grantee(db_url)
    svc = http(service(db_url, FakeAnthropic(reply="kept reply")))
    talk(db_url, GRANT, svc)
    talk(db_url, GRANT_2, svc)
    other_owner = "00000000-0000-4000-8000-0000000000ee"
    assert run_withdraw_sql(psql, db_url, GRANT, owner=other_owner).returncode == 0  # the Grant is not that Owner's: a no-op
    assert state(db_url, GRANT)["text"] != [(0,)] and rows(db_url, "select status from access.grant order by id") == [("active",), ("active",)]
    assert run_withdraw_sql(psql, db_url, GRANT).returncode == 0
    assert state(db_url, GRANT_2)["text"] != [(0,)] and rows(db_url, "select status from access.grant where id = %s", [GRANT_2]) == [("active",)]


def test_every_runbook_names_the_files_and_commands_it_relies_on():
    """The runbook is the tested text: the SQL file it runs exists and is the one named, and the commands it gives are the ones the code has."""
    text = (RUNBOOKS / "withdrawal.md").read_text() + (RUNBOOKS / "restore.md").read_text()
    assert "docs/runbooks/sql/withdraw-for-grantee.sql" in text and SQL.exists()
    assert "python -m splinter.twin.grants revoke --grant-id" in text
    restore = (RUNBOOKS / "restore.md").read_text()
    assert 'SPLINTER_OWNER_ID=<OWNER_ID> SPLINTER_ADMIN_DATABASE_URL="$DIRECT_DB_URL" python -m splinter.twin.grants revoke' in restore  # it refuses without both
    assert "create extension if not exists vector" in restore and "create extension if not exists pg_trgm" in restore  # the skipped migrations made them


def test_the_withdrawal_counts_come_from_the_tombstones_the_withdrawal_leaves(db_url, psql):
    """`eval.data_counts` reads them as the Owner; no Grant id comes out."""
    from pg_harness import claims
    from splinter.eval.data_counts import withdrawal_counts
    from splinter.store.database import Database
    from splinter.twin.caller import OwnerCaller

    svc = http(service(db_url, FakeAnthropic(reply="private reply text")))
    seed(db_url)
    talk(db_url, GRANT, svc)
    assert run_withdraw_sql(psql, db_url, GRANT).returncode == 0
    with psycopg.connect(db_url, autocommit=True) as conn:
        got = Database.withdrawals(conn, OWNER_A, OwnerCaller(OWNER_A, claims(OWNER_A)))
    assert [(r[0], r[1]) for r in got] == [("grantee", 1)] and got[0][2] == 2
    assert withdrawal_counts(got) == {"grantees": 1, "strangers": 0, "erased": None}


def commands(name: str) -> list[str]:
    """Every `psql ... -c "..."` statement of a runbook."""
    return re.findall(r'-c "((?:select|update)[^"]*)"', (RUNBOOKS / name).read_text(encoding="utf-8"))


def run_sql(psql, db_url: str, sql: str, **ids) -> str:
    for key, value in {"<OWNER_ID>": OWNER_A, **{f"<{k.upper()}>": v for k, v in ids.items()}}.items():
        sql = sql.replace(key, value)
    done = subprocess.run([psql, db_url, "-v", "ON_ERROR_STOP=1", "-X", "-At", "-c", sql], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_the_tombstone_check_lists_withdrawals_and_the_name_is_blanked_only_after_one(db_url, psql):
    seed(db_url)
    second_grantee(db_url)
    svc = http(service(db_url, FakeAnthropic()))
    talk(db_url, GRANT, svc)
    (check,) = [s for s in commands("withdrawal.md") if s.startswith("select grant_id, at")]
    (blank,) = [s for s in commands("withdrawal.md") if s.startswith("update access.grant set grantee_display_name")]
    assert check in commands("restore.md")
    assert run_sql(psql, db_url, blank, grant_id=GRANT) == "UPDATE 0"  # still active: left alone
    assert post(svc, {}, "/v1/withdraw").status_code == 200
    assert [line.split("|")[0] for line in run_sql(psql, db_url, check).splitlines()] == [GRANT]
    assert run_sql(psql, db_url, blank, grant_id=GRANT).splitlines()[0] == GRANT
    assert rows(db_url, "select grantee_display_name, grantee_email_hash from access.grant where id = %s", [GRANT]) == [("", f"deleted:{GRANT}")]
    assert rows(db_url, "select count(*) from access.consent_record where grant_id = %s", [GRANT]) == [(2,)]
    assert rows(db_url, "select grantee_display_name from access.grant where id = %s", [GRANT_2]) == [("Sam",)]


def test_the_study_end_statements_withdraw_every_grant_and_clear_every_name(db_url, psql):
    seed(db_url)
    second_grantee(db_url)  # never agreed: an invitation nobody took up
    svc = http(service(db_url, FakeAnthropic(reply="private reply text")))
    talk(db_url, GRANT, svc)
    sql = commands("study-end.md")
    agreed, = [s for s in sql if s.startswith("select id from access.grant g")]
    revoke, = [s for s in sql if "set status = 'revoked'" in s]
    blank, = [s for s in sql if s.startswith("update access.grant set grantee_display_name")]
    assert run_sql(psql, db_url, agreed).splitlines() == [GRANT]
    assert run_withdraw_sql(psql, db_url, GRANT).returncode == 0
    run_sql(psql, db_url, revoke)
    run_sql(psql, db_url, blank)
    counts = [run_sql(psql, db_url, s) for s in sql if s.startswith("select count(*)")]
    assert len(counts) == 3 and counts == ["0", "0", "0"]
    assert rows(db_url, "select status, grantee_display_name from access.grant") == [("revoked", "")] * 2
