"""S0 acceptance 3 plus Grantee scope: RLS keyed on the JWT claims, on every table. Needs Postgres.

The JWTs are claims on the session, as PostgREST would set them; the Supabase shim supplies
auth.jwt() (tests/sql/supabase_shim.sql)."""

from __future__ import annotations

import uuid

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from pg_harness import as_session, claims  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402

from twin_fixtures import OWNER_A, OWNER_B, make_record, synthetic_records  # noqa: E402

TABLES = ["records.record", "records.unit", "records.embedding_stage", "access.grant", "access.consent_record",
          "twin.conversation", "twin.twin_turn", "twin.feedback_event", "twin.failure_log"]
FRIEND_A, FRIEND_B = str(uuid.UUID(int=0xA1)), str(uuid.UUID(int=0xB1))


def seed_owner(conn, owner: str, *, grant_id: str, facets: list[str], n_per_facet: int = 6) -> dict[str, list[bytes]]:
    """Records in two Facets, a Grant over `facets`, and one row in every other table."""
    store = PostgresRecordStore(conn, owner)
    ids = {}
    for facet, base in (("friends", 0), ("work", 1000)):
        recs = [make_record(base + i, thread=f"Person-{facet[:3]}aaaaa", text=f"{facet} note {i} from {owner[-1]}") for i in range(n_per_facet)]
        store.write_records(recs, facet_id=facet)
        ids[facet] = [r.content_hash for r in recs]
    conn.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                 " values (%s, %s, 'h' || %s, 'Person-zzzzzzzz', 'Friend', %s, 'active')", [grant_id, owner, owner, facets])
    conn.execute("insert into access.consent_record (owner_id, grant_id, kind, scope_version, notice_version, language, purpose, event)"
                 " values (%s, %s, 'twin_chat', 's1', 'n1', 'en', 'chat', 'agreed')", [owner, grant_id])
    conv = conn.execute("insert into twin.conversation (owner_id, grant_id, notice_version, language, as_of)"
                        " values (%s, %s, 'n1', 'en', now()) returning id", [owner, grant_id]).fetchone()[0]
    turn = conn.execute("insert into twin.twin_turn (conversation_id, owner_id, grant_id, turn_index, user_message, as_of, rendered_prompt,"
                        " template_sha, guard_outcome, reply_text, model_id, params, usage) values (%s, %s, %s, 0, 'hi', now(), '[]',"
                        " 'sha', 'ok', 'hello', 'm', '{}', '{}') returning id", [conv, owner, grant_id]).fetchone()[0]
    conn.execute("insert into twin.feedback_event (twin_turn_id, owner_id, kind, rater_role, rater_grant_id, consent_scope_version, notice_version, thumb)"
                 " values (%s, %s, 'thumb', 'grantee', %s, 's1', 'n1', 'up')", [turn, owner, grant_id])
    conn.execute("insert into twin.failure_log (twin_turn_id, owner_id, kind, outcome) values (%s, %s, 'claim', 'dodged')", [turn, owner])
    conn.execute("insert into records.embedding_stage (owner_id, target, id, embed_model, embedding) values (%s, 'record', %s, 'm', %s)",
                 [owner, ids["friends"][0], "[" + ",".join(["0.1"] * 1024) + "]"])
    return ids


@pytest.fixture()
def two_owners(conn):
    ids_a = seed_owner(conn, OWNER_A, grant_id=FRIEND_A, facets=["friends"])
    ids_b = seed_owner(conn, OWNER_B, grant_id=FRIEND_B, facets=["friends", "work"])
    return conn, ids_a, ids_b


def count(conn, table: str, owner: str | None = None) -> int:
    where = " where owner_id = %s" if owner else ""
    return conn.execute(f"select count(*) from {table}{where}", [owner] if owner else []).fetchone()[0]


def test_every_table_is_seeded_for_both_owners(two_owners):
    conn, *_ = two_owners
    for t in TABLES:
        assert count(conn, t, OWNER_A) >= 1 and count(conn, t, OWNER_B) >= 1, t


@pytest.mark.parametrize("table", TABLES)
def test_owner_a_jwt_reads_zero_rows_of_owner_b_from_every_table(two_owners, table):
    conn, *_ = two_owners
    as_session(conn, claims(OWNER_A))
    assert count(conn, table, OWNER_B) == 0
    assert count(conn, table) == count_as_service(conn, table, OWNER_A)  # and sees all of its own


def count_as_service(conn, table, owner):
    as_session(conn, None, role="service_role")
    n = count(conn, table, owner)
    as_session(conn, claims(OWNER_A))
    return n


@pytest.mark.parametrize("table", TABLES)
def test_owner_a_cannot_see_or_touch_owner_b_in_any_other_way(two_owners, table):
    conn, *_ = two_owners
    as_session(conn, claims(OWNER_A))
    if table != "access.consent_record":  # append-only: no update or delete privilege at all, see its own test
        assert conn.execute(f"update {table} set owner_id = owner_id where owner_id = %s", [OWNER_B]).rowcount == 0
        assert conn.execute(f"delete from {table} where owner_id = %s", [OWNER_B]).rowcount == 0
    as_session(conn, None, role="service_role")
    assert count(conn, table, OWNER_B) >= 1


def test_owner_cannot_write_rows_for_another_owner(two_owners):
    conn, *_ = two_owners
    as_session(conn, claims(OWNER_A))
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("insert into records.record (id, owner_id, event_date, author, thread, text, source_kind, facet_id, quotable, trainable)"
                     " values ('\\x99', %s, now(), 'owner', 't', 'x', 'w', 'friends', true, true)", [OWNER_B])


@pytest.mark.parametrize("claim", [None, {}, {"app_metadata": {}}, {"user_metadata": {"owner_id": OWNER_A}}])
def test_no_owner_claim_means_no_rows_and_user_metadata_is_not_trusted(two_owners, claim):
    conn, *_ = two_owners
    as_session(conn, claim)
    assert [count(conn, t) for t in TABLES] == [0] * len(TABLES)


def test_anon_role_has_no_access(two_owners):
    conn, *_ = two_owners
    as_session(conn, None, role="anon")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        count(conn, "records.record")


def test_grantee_reads_only_records_in_its_grant_facets(two_owners):
    conn, ids_a, ids_b = two_owners
    as_session(conn, claims(OWNER_A, FRIEND_A))
    seen = {bytes(r[0]) for r in conn.execute("select id from records.record")}
    assert seen == set(ids_a["friends"])  # not "work", and nothing of Owner B
    as_session(conn, claims(OWNER_B, FRIEND_B))
    assert {bytes(r[0]) for r in conn.execute("select id from records.record")} == set(ids_b["friends"]) | set(ids_b["work"])


def test_grantee_units_follow_the_same_facet_rule(two_owners):
    conn, ids_a, _ = two_owners
    as_session(conn, claims(OWNER_A, FRIEND_A))
    allowed = set(ids_a["friends"])
    members = {bytes(i) for (ids,) in conn.execute("select record_ids from records.unit") for i in ids}
    assert members and members <= allowed


def test_the_unit_visibility_function_cannot_probe_another_owner(two_owners):
    """Security definer, so it must take Owner and Facets from the JWT, never from its caller."""
    conn, ids_a, ids_b = two_owners
    as_session(conn, claims(OWNER_A, FRIEND_A))
    probe = "select records.unit_visible_to_grantee(%s, %s)"
    assert conn.execute(probe, [OWNER_A, ids_a["friends"][:2]]).fetchone()[0] is True
    assert conn.execute(probe, [OWNER_A, ids_a["work"][:1]]).fetchone()[0] is False
    assert conn.execute(probe, [OWNER_B, ids_b["friends"][:2]]).fetchone()[0] is False
    as_session(conn, claims(OWNER_A))  # the Owner is not a Grantee
    assert conn.execute(probe, [OWNER_A, ids_a["friends"][:2]]).fetchone()[0] is False


def test_a_unit_that_mixes_facets_is_hidden_from_a_grantee_who_lacks_one(conn):
    store = PostgresRecordStore(conn, OWNER_A)
    mixed = [make_record(n, thread="Person-mixedaaa", text="short") for n in range(4)]
    store.write_records(mixed[:2], facet_id="friends")
    store.write_records(mixed[2:], facet_id="work")  # same thread: one exchange unit holds both Facets
    conn.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                 " values (%s, %s, 'h', 'Person-zzzzzzzz', 'F', %s, 'active')", [FRIEND_A, OWNER_A, ["friends"]])
    assert conn.execute("select count(*) from records.unit").fetchone()[0] == 1
    as_session(conn, claims(OWNER_A, FRIEND_A))
    assert conn.execute("select count(*) from records.unit").fetchone()[0] == 0


def test_grantee_cannot_write_records_at_all(two_owners):
    conn, ids_a, _ = two_owners
    as_session(conn, claims(OWNER_A, FRIEND_A))
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("insert into records.record (id, owner_id, event_date, author, thread, text, source_kind, facet_id, quotable, trainable)"
                     " values ('\\x98', %s, now(), 'owner', 't', 'x', 'w', 'friends', true, true)", [OWNER_A])
    assert conn.execute("update records.record set text = 'changed'").rowcount == 0
    assert conn.execute("delete from records.record").rowcount == 0
    assert conn.execute("update records.unit set text = 'changed'").rowcount == 0
    assert conn.execute("delete from records.unit").rowcount == 0
    as_session(conn, None, role="service_role")
    assert count(conn, "records.record", OWNER_A) == 12
    assert conn.execute("select count(*) from records.record where text = 'changed'").fetchone()[0] == 0


def test_grantee_cannot_widen_its_own_grant_or_read_other_grants(two_owners):
    conn, *_ = two_owners
    as_session(conn, claims(OWNER_A, FRIEND_A))
    assert [str(r[0]) for r in conn.execute("select id from access.grant")] == [FRIEND_A]
    assert conn.execute("update access.grant set facet_ids = array['friends', 'work']").rowcount == 0
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("insert into access.grant (owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids)"
                     " values (%s, 'x', 'p', 'n', array['work'])", [OWNER_A])


def test_grantee_reads_only_its_own_conversations_and_turns(two_owners):  # S4a: a Grantee's turn is written as the Grantee
    conn, *_ = two_owners
    as_session(conn, claims(OWNER_A, FRIEND_A))
    for t in ("twin.failure_log", "records.embedding_stage"):
        assert count(conn, t) == 0, t
    assert count(conn, "twin.feedback_event") == 1  # S6: its own thumb, none of Owner A's or of the other Owner's
    assert conn.execute("select count(*) from twin.feedback_event where rater_grant_id = %s", [FRIEND_A]).fetchone()[0] == 1
    assert count(conn, "twin.conversation") == 1 and count(conn, "twin.twin_turn") == 1  # its own, not Owner A's others


@pytest.mark.parametrize("status", ["revoked", "invited"])
def test_a_grant_that_is_not_active_reads_no_records(two_owners, status):
    conn, *_ = two_owners
    as_session(conn, None, role="service_role")
    conn.execute("update access.grant set status = %s where id = %s", [status, FRIEND_A])
    as_session(conn, claims(OWNER_A, FRIEND_A))
    assert count(conn, "records.record") == 0 and count(conn, "records.unit") == 0


def test_a_grantee_jwt_naming_another_owners_grant_gets_nothing(two_owners):
    conn, *_ = two_owners
    as_session(conn, claims(OWNER_A, FRIEND_B))  # B's grant id under A's owner claim
    assert count(conn, "records.record") == 0
    assert count(conn, "access.grant") == 0


def test_owner_with_a_grant_claim_is_a_grantee_not_the_owner(two_owners):
    conn, ids_a, _ = two_owners
    conv = conn.execute("insert into twin.conversation (owner_id, notice_version, language, as_of) values (%s, 'n1', 'en', now()) returning id",
                        [OWNER_A]).fetchone()[0]  # an Owner chat
    conn.execute("insert into twin.twin_turn (conversation_id, owner_id, turn_index, user_message, as_of, rendered_prompt, template_sha,"
                 " guard_outcome, reply_text, model_id, params, usage) values (%s, %s, 0, 'hi', now(), '[]', 'sha', 'ok', 'hello', 'm', '{}', '{}')",
                 [conv, OWNER_A])
    as_session(conn, claims(OWNER_A))
    assert count(conn, "twin.twin_turn") == 2  # the Owner sees both
    as_session(conn, claims(OWNER_A, FRIEND_A))
    assert count(conn, "twin.twin_turn") == 1  # a Grantee sees only its own turn


def test_consent_record_is_append_only_for_everyone(two_owners):
    conn, *_ = two_owners
    as_session(conn, claims(OWNER_A))
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("update access.consent_record set purpose = 'x'")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("delete from access.consent_record")
    as_session(conn, None, role="service_role")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("delete from access.consent_record")


def test_composite_keys_stop_a_row_pointing_at_another_owners_parent(two_owners):
    conn, *_ = two_owners
    grant_b = conn.execute("select id from access.grant where owner_id = %s", [OWNER_B]).fetchone()[0]
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute("insert into twin.conversation (owner_id, grant_id, notice_version, language, as_of) values (%s, %s, 'n', 'en', now())",
                     [OWNER_A, grant_b])
