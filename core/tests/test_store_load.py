"""S0 acceptance 1 and 2: migrations on a clean database, Record load, idempotency. Needs Postgres."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")

from splinter.store.load import main as load_main  # noqa: E402
from splinter.store.postgres import PostgresRecordStore, unit_id  # noqa: E402
from splinter.store.prune import main as prune_main  # noqa: E402

from twin_fixtures import OWNER_A, OWNER_B, make_record, synthetic_records  # noqa: E402

SCHEMAS = ("records", "access", "twin")


def tables(conn):
    return conn.execute(
        "select n.nspname, c.relname, c.relrowsecurity from pg_class c join pg_namespace n on n.oid = c.relnamespace "
        "where c.relkind = 'r' and n.nspname = any(%s) order by 1, 2", [list(SCHEMAS)]).fetchall()


def test_migrations_build_the_schema_and_every_table_has_owner_id_and_rls(conn):
    found = tables(conn)
    assert {f"{s}.{t}" for s, t, _ in found} == {
        "records.record", "records.unit", "records.embedding_stage",
        "access.grant", "access.consent_record", "access.erasure_tombstone",
        "twin.conversation", "twin.twin_turn", "twin.feedback_event", "twin.failure_log", "twin.budget_alert", "twin.candidate", "twin.failed_turn",
        "twin.rating_rater", "twin.rating_item", "twin.rating_response", "twin.rating_release", "twin.rating_closing"}
    assert all(rls for _, _, rls in found), "RLS is off on a table"
    without_owner = conn.execute(
        "select table_schema, table_name from information_schema.tables t where table_schema = any(%s) and table_type = 'BASE TABLE' and not exists "
        "(select 1 from information_schema.columns c where c.table_schema = t.table_schema "
        "and c.table_name = t.table_name and c.column_name = 'owner_id' and c.is_nullable = 'NO')", [list(SCHEMAS)]).fetchall()
    assert without_owner == []


def test_every_table_has_a_policy_and_there_is_no_vault(conn):
    unpoliced = conn.execute(
        "select schemaname || '.' || tablename from pg_tables t where schemaname = any(%s) and not exists "
        "(select 1 from pg_policies p where p.schemaname = t.schemaname and p.tablename = t.tablename)", [list(SCHEMAS)]).fetchall()
    assert unpoliced == []
    assert conn.execute("select count(*) from pg_namespace where nspname ilike '%vault%'").fetchone()[0] == 0
    assert conn.execute("select count(*) from pg_tables where tablename ilike '%vault%'").fetchone()[0] == 0


def test_record_schema_matches_the_spec(conn):
    cols = dict(conn.execute(
        "select column_name, udt_name from information_schema.columns where table_schema = 'records' and table_name = 'record'").fetchall())
    assert {"id", "owner_id", "event_date", "author", "thread", "text", "source_kind", "facet_id", "quotable", "trainable",
            "embedding", "embed_model", "fts", "owner_correction", "created_at"} == set(cols)
    assert cols["fts"] == "tsvector" and cols["id"] == "bytea"
    index_defs = " ".join(r[0] for r in conn.execute("select indexdef from pg_indexes where schemaname = 'records'"))
    assert "gin (fts)" in index_defs and "gin_trgm_ops" in index_defs and "hnsw" in index_defs
    # the FTS config is `simple`: no stemming, so Hinglish and English tokens are indexed as written
    conn.execute("insert into records.record (id, owner_id, event_date, author, thread, text, source_kind, facet_id, quotable, trainable)"
                 " values ('\\x01', %s, now(), 'owner', 't', 'running runs', 'whatsapp', 'general', true, true)", [OWNER_A])
    assert conn.execute("select fts::text from records.record").fetchone()[0] == "'running':1 'runs':2"


def test_synthetic_owner_loads_with_row_counts_equal_to_input(conn):
    recs = synthetic_records(1)
    assert len(recs) > 100
    store = PostgresRecordStore(conn, OWNER_A)
    assert store.write_records(recs) == len(recs)
    assert conn.execute("select count(*) from records.record where owner_id = %s", [OWNER_A]).fetchone()[0] == len(recs)
    # every unit's members exist, each Record is in exactly one exchange unit
    members = [bytes(i) for (ids,) in conn.execute("select record_ids from records.unit") for i in ids]
    assert sorted(members) == sorted(r.content_hash for r in recs)


def test_reloading_adds_no_rows(conn):
    recs = synthetic_records(1)
    store = PostgresRecordStore(conn, OWNER_A)
    store.write_records(recs)
    before = (conn.execute("select count(*) from records.record").fetchone()[0], conn.execute("select count(*) from records.unit").fetchone()[0])
    assert store.write_records(recs) == 0
    assert store.write_records(list(recs) + list(recs[:5])) == 0
    after = (conn.execute("select count(*) from records.record").fetchone()[0], conn.execute("select count(*) from records.unit").fetchone()[0])
    assert before == after


def test_two_owners_can_hold_the_same_record_id(conn):
    recs = synthetic_records(2)[:20]
    PostgresRecordStore(conn, OWNER_A).write_records(recs)
    PostgresRecordStore(conn, OWNER_B).write_records(recs)
    counts = dict(conn.execute("select owner_id::text, count(*) from records.record group by 1").fetchall())
    assert counts == {OWNER_A: 20, OWNER_B: 20}


def test_late_records_recut_units_without_leaving_stale_ones(conn):
    store = PostgresRecordStore(conn, OWNER_A)
    first = [make_record(n, text="word " * 40) for n in range(0, 12, 2)]
    store.write_records(first)
    store.write_records([make_record(n, text="word " * 40) for n in range(1, 12, 2)])
    members = [bytes(i) for (ids,) in conn.execute("select record_ids from records.unit") for i in ids]
    assert len(members) == len(set(members)) == 12
    ids = [bytes(i) for (i,) in conn.execute("select id from records.unit")]
    for (rids, uid) in conn.execute("select record_ids, id from records.unit"):
        assert bytes(uid) == unit_id([bytes(r) for r in rids])


def test_the_load_command_refuses_a_stored_chat_under_another_name_and_loads_nothing(conn, db_url, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPLINTER_ADMIN_DATABASE_URL", db_url)

    def load(*records):
        path = tmp_path / "records.jsonl"
        path.write_text("".join(json.dumps({**asdict(r), "event_date": r.event_date.isoformat(), "content_hash": r.content_hash.hex()}) + "\n"
                                for r in records), encoding="utf-8")
        code = load_main(["--records", str(path), "--owner-id", OWNER_A, "--before-freeze"])
        return code, capsys.readouterr()

    stored = [make_record(n, thread="Person-aaaaaaaa") for n in range(10)]
    code, printed = load(*stored)
    assert code == 0 and json.loads(printed.out)["new"] == 10
    assert load(*stored)[0] == 0  # the same names again: nothing new, nothing refused
    other = [make_record(n, thread="Person-bbbbbbbb") for n in range(100, 120)]
    code, printed = load(*other, *(make_record(n, thread="whatsapp-7") for n in range(15)))
    assert code == 2 and "twice under two names" in printed.err and printed.out == ""
    assert "synthetic message" not in printed.err and "whatsapp-7" not in printed.err
    assert conn.execute("select count(*), count(distinct thread) from records.record").fetchone() == (10, 1)  # `other` was not loaded either
    code, printed = load(*other)
    assert code == 0 and json.loads(printed.out)["new"] == 20


def test_the_load_command_refuses_work_calls_in_the_facet_every_grant_holds(conn, db_url, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPLINTER_ADMIN_DATABASE_URL", db_url)
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps({**asdict(r), "source_kind": kind, "event_date": r.event_date.isoformat(), "content_hash": r.content_hash.hex()}) + "\n"
                            for r, kind in ((make_record(1), "whatsapp"), (make_record(2, thread="Person-bbbbbbbb"), "call"))), encoding="utf-8")
    argv = ["--records", str(path), "--owner-id", OWNER_A, "--before-freeze"]
    assert load_main(argv) == 2 and "never join 'general'" in capsys.readouterr().err
    assert conn.execute("select count(*) from records.record").fetchone()[0] == 0
    assert load_main([*argv, "--facet", "work"]) == 0
    assert conn.execute("select distinct facet_id from records.record").fetchall() == [("work",)]


def test_a_reload_carries_over_a_changed_consent_and_changes_nothing_else(conn):
    store = PostgresRecordStore(conn, OWNER_A)
    recs = [make_record(n) for n in range(6)]
    store.write_records(recs)
    units = conn.execute("select id from records.unit order by id").fetchall()
    assert store.write_records([replace(recs[0], quotable=False, trainable=False), *recs[1:]]) == 0
    flags = {bytes(i): (q, t) for i, q, t in conn.execute("select id, quotable, trainable from records.record")}
    assert flags.pop(recs[0].content_hash) == (False, False) and set(flags.values()) == {(recs[1].quotable, recs[1].trainable)} == {(True, True)}
    assert conn.execute("select id from records.unit order by id").fetchall() == units


def test_prune_takes_out_what_the_files_no_longer_hold_and_no_text_of_it_stays(conn, db_url, tmp_path, monkeypatch, capsys):
    """Somebody from the old chats says no: their messages leave the files, and a load alone would leave them in the store."""
    monkeypatch.setenv("SPLINTER_ADMIN_DATABASE_URL", db_url)

    def file(name, *records):
        path = tmp_path / name
        path.write_text("".join(json.dumps({**asdict(r), "event_date": r.event_date.isoformat(), "content_hash": r.content_hash.hex()}) + "\n"
                                for r in records), encoding="utf-8")
        return ["--records", str(path)]

    def prune(*argv):
        code = prune_main([*argv, "--owner-id", OWNER_A, "--before-freeze"])
        out = capsys.readouterr()
        return code, json.loads(out.out) if out.out else out.err

    asha = [make_record(n, author="Person-aaaaaaaa", text=f"zebra crossing {n}") for n in range(0, 10, 2)]  # in one thread with the Owner's replies
    stay = [make_record(n, author="owner", text=f"plain answer {n}") for n in range(1, 10, 2)]
    ravi = [make_record(n, thread="Person-bbbbbbbb", author="Person-bbbbbbbb") for n in range(50, 53)]
    call = [replace(make_record(n, thread="Person-cccccccc"), source_kind="call") for n in range(70, 74)]
    store = PostgresRecordStore(conn, OWNER_A)
    store.write_records([*asha, *stay, *ravi])
    store.write_records(call, facet_id="work")
    conn.execute("update records.record set facet_id = 'kept' where id = %s", [asha[0].content_hash])  # the Owner moved it to another Facet
    PostgresRecordStore(conn, OWNER_B).write_records(asha)
    conn.execute("insert into records.embedding_stage select owner_id, 'record', id, 'm', array_fill(0::real, array[1024])::extensions.halfvec(1024) "
                 "from records.record where owner_id = %s", [OWNER_A])
    correction = replace(make_record(99, text="my own correction"), source_kind="owner_correction")
    store.write_records([correction])
    conn.execute("update records.record set owner_correction = true where id = %s", [correction.content_hash])

    general, work = file("general.jsonl", *stay, *ravi), file("work.jsonl", *call)
    code, said = prune(*general)
    assert code == 2 and "call" in said and "--drop-kind" in said  # a forgotten file is not a withdrawal
    code, said = prune(*general, *work)
    assert (code, said) == (0, {"stored": 17, "not_in_the_files": 5, "by_kind": {"whatsapp": 5}, "deleted": False})
    assert conn.execute("select count(*) from records.record where owner_id = %s", [OWNER_A]).fetchone()[0] == 18  # only counted
    assert prune(*general, *work, "--delete")[1]["deleted"] is True

    left = {bytes(i) for (i,) in conn.execute("select id from records.record where owner_id = %s", [OWNER_A])}
    assert left == {r.content_hash for r in (*stay, *ravi, *call, correction)}
    for table in ("record", "unit"):
        assert conn.execute(f"select count(*) from records.{table} where owner_id = %s and text like '%%zebra%%'", [OWNER_A]).fetchone()[0] == 0
    members = [bytes(i) for (ids,) in conn.execute("select record_ids from records.unit where owner_id = %s", [OWNER_A]) for i in ids]
    assert sorted(members) == sorted(left)  # what stays is cut into units again
    assert {bytes(i) for (i,) in conn.execute("select id from records.embedding_stage")} == left - {correction.content_hash}
    assert conn.execute("select count(*) from records.record where owner_id = %s", [OWNER_B]).fetchone()[0] == 5  # the other Owner's store is untouched
    assert prune(*general, *work, "--delete")[1]["not_in_the_files"] == 0
    assert prune(*general, "--drop-kind", "call", "--delete")[1]["by_kind"] == {"call": 4}
