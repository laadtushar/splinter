"""Voice training export on Postgres: the reader as the Owner (row-level security), another Owner's rows, Grant facets and status, and
the export end to end from the database. Pure rules are in test_voice_export.py."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from pg_harness import as_session, claims  # noqa: E402
from splinter.privacy.process import RecordOut  # noqa: E402
from splinter.ingestion.model import content_hash  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.caller import GrantCaller, OwnerCaller  # noqa: E402
from splinter.voice import export as ex  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B  # noqa: E402
from voice_fixtures import frozen  # noqa: E402

G1, G2, G3 = (str(uuid.UUID(int=0x700 + i)) for i in range(3))
T = datetime(2026, 3, 1, tzinfo=timezone.utc)


def record(n: int, *, author="owner", thread="Thread-aaaa", text=None, when=None) -> RecordOut:
    when = when or datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=n)
    body = text or f"synthetic voice db message {'first second third fourth fifth'.split()[n - 1]}"
    return RecordOut("whatsapp", when, author, thread, body, True, author == "owner", content_hash("whatsapp", thread, author, when, body))


@pytest.fixture()
def world(db_url):
    c = psycopg.connect(db_url, autocommit=True)
    for o in (OWNER_A, OWNER_B):
        store = PostgresRecordStore(c, o)
        store.write_records([record(1, author="Pia-aaaa"), record(2), record(5, when=T - timedelta(days=3))], facet_id="general")
        store.write_records([record(3, text="work only message")], facet_id="work")
        store.write_records([record(4, text="secret message")], facet_id="vault")
    for g, status, facets in ((G1, "active", ["general", "work"]), (G2, "invited", ["general"]), (G3, "revoked", ["work"])):
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                  " values (%s, %s, 'h' || %s, 'P' || %s, 'Pat', %s, %s)", [g, OWNER_A, g, g[-4:], facets, status])
    yield c
    c.close()


def read(conn, owner=OWNER_A):
    as_session(conn, claims(owner))
    try:
        return Database.training_export_reader(conn, owner).read(OwnerCaller(owner, claims(owner)))
    finally:
        conn.execute("reset role")


def test_the_reader_returns_the_owners_records_and_grants_only(world):
    src = read(world)
    assert len(src.records) == 5 and {r.facet_id for r in src.records} == {"general", "work", "vault"}
    assert {g.id: (g.status, g.facet_ids) for g in src.grants} == {G1: ("active", ("general", "work")), G2: ("invited", ("general",)), G3: ("revoked", ("work",))}
    assert all(len(r.content_hash) == 64 and r.event_date.tzinfo for r in src.records)
    assert not read(world, OWNER_B).grants  # another Owner sees only their own Grants (none here)


def test_a_grantee_or_another_owners_caller_is_refused(world):
    with pytest.raises(PermissionError):
        Database.training_export_reader(world, OWNER_A).read(GrantCaller(OWNER_A, G1, claims(OWNER_A, G1)))
    with pytest.raises(PermissionError):
        Database.training_export_reader(world, OWNER_A).read(OwnerCaller(OWNER_B, claims(OWNER_B)))


def test_from_the_database_only_every_grants_facets_reach_the_set(world):
    src = read(world)
    ts = ex.build_training_set(src.records, src.grants, frozen(ids=["nothing-here"]), T)
    # G3 is revoked, so the scope is general+work intersect general = {general}; the work and Vault messages stay out
    assert ts.scope.facets == frozenset({"general"})
    assert [e["messages"][-1]["content"] for e in ts.examples] == ["synthetic voice db message second", "synthetic voice db message fifth"]
    assert [e["split"] for e in ts.examples] == ["train", "validation"]
    assert ts.pseudonyms == ["Pia-aaaa"] and ts.excluded["vault_facet"] == 1 and ts.excluded["facet_not_in_every_grant"] == 1
    narrower = ex.build_training_set(src.records, src.grants, frozen(ids=["nothing-here"]), T, ex.Settings(include_revoked_grants=True))
    assert narrower.examples == [] and narrower.scope.facets == frozenset()


def test_the_cli_reads_the_database_end_to_end(world, db_url, tmp_path, monkeypatch, capsys):
    from splinter.eval.testset import manifest_hash

    # the Owner said the same words before T and as the test item, which is dated T and so no training Record itself
    said = "kal shaam ko lake pe milte hain"
    early = record(8, when=T - timedelta(days=4), text=said, thread="Thread-yyyy")
    late = record(9, when=T, text=said, thread="Thread-zzzz")
    PostgresRecordStore(world, OWNER_A).write_records([early, late], facet_id="general")
    frozen_manifest = {"version": 4, "t": "2026-03", "items": [{"kind": "style_pairwise", "record_ids": [late.content_hash.hex()]}]}
    (tmp_path / "frozen.json").write_text(json.dumps(frozen_manifest))
    sha = manifest_hash(frozen_manifest)
    claims_file = tmp_path / "claims.json"
    claims_file.write_text(json.dumps(claims(OWNER_A)))
    monkeypatch.setenv("DATABASE_URL", db_url)
    out = tmp_path / "out"
    assert ex.main(["--out", str(out), "--frozen", str(tmp_path / "frozen.json"), "--expect-sha256", sha, "--owner-id", OWNER_A,
                    "--claims-json", str(claims_file)]) == 0
    manifest, examples, _ = ex.load_training_dir(out)
    assert manifest["n_examples"] == len(examples) == 2 and manifest["settings"]["n_grants"] == 2
    assert said not in [e["messages"][-1]["content"] for e in examples] and manifest["excluded_by_reason"]["same_text_as_test_item"] == 1
    counts = json.loads((out / "overlap.json").read_text())["counts"]
    assert counts["removed"]["n"] == 1 and counts["items_compared"]["n"] == 1 and counts["targets_compared"]["n"] == 3
