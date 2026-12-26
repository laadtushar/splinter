"""S8, preference export on Postgres: the reader (as the Owner, RLS), consent and revocation applied at export time,
another Owner's rows, and the CLI end to end. The pure rules are in test_feedback_export.py."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402
from psycopg.types.json import Jsonb  # noqa: E402

from pg_harness import ROOT, as_session, claims  # noqa: E402
from splinter.eval.testset import FrozenTestSet, manifest_hash  # noqa: E402
from splinter.feedback import export as exp  # noqa: E402
from splinter.feedback.build import FrozenSetNotLoaded, build_export  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.caller import GrantCaller, OwnerCaller  # noqa: E402
from splinter.twin.editstats import edit_stats  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B, make_record  # noqa: E402

G_OK, G_WD, G_REV = (str(uuid.UUID(int=0x200 + i)) for i in range(3))
T0 = datetime(2026, 2, 1, 9, 0, tzinfo=timezone.utc)
VAL_START, VAL_END = datetime(2026, 3, 1, tzinfo=timezone.utc), datetime(2026, 4, 1, tzinfo=timezone.utc)
FROZEN_TEXT = "the orchard gate is painted green and nobody remembers why"
FROZEN_REC = make_record(1, text=FROZEN_TEXT)
NEIGHBOUR_REC = make_record(2, text="the neighbour of the frozen item, said the next minute")
PLAIN_REC = make_record(3, text="an ordinary record that no test item touches")


def frozen() -> FrozenTestSet:
    return FrozenTestSet([FROZEN_REC.content_hash], sha256="e" * 64, context_ids=[NEIGHBOUR_REC.content_hash])


class World:
    """Synthetic Owner A (plus a little of Owner B) in a throwaway database. All writes are by the superuser; the
    export reads as Owner A through RLS."""

    def __init__(self, url: str):
        self.url = url
        self.c = psycopg.connect(url, autocommit=True)
        self.n = 0
        for o in (OWNER_A, OWNER_B):
            PostgresRecordStore(self.c, o).write_records([FROZEN_REC, NEIGHBOUR_REC, PLAIN_REC])
        for g, status in ((G_OK, "active"), (G_WD, "active"), (G_REV, "active")):
            self.c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                           " values (%s, %s, 'h' || %s, 'P' || %s, 'Pat', '{general}', %s)", [g, OWNER_A, g, g[-4:], status])

    def conversation(self, owner=OWNER_A, grant=None, agree=True) -> str:
        cid = str(uuid.uuid4())
        self.c.execute("insert into twin.conversation (id, owner_id, grant_id, notice_version, language, as_of, style_pool_id, agreed_at)"
                       " values (%s, %s, %s, 'n1', 'en', %s, 'pool', %s)", [cid, owner, grant, T0, T0 if grant else None])
        if grant and agree:
            self.c.execute("insert into access.consent_record (owner_id, grant_id, kind, scope_version, notice_version, language, purpose, event, conversation_id)"
                           " values (%s, %s, 'twin_chat', 's1', 'n1', 'en', 'study', 'agreed', %s)", [owner, grant, cid])
        return cid

    def turn(self, conv, idx=0, *, owner=OWNER_A, grant=None, user="hello", reply="hi", days=1, guard="ok", evidence=(), claim_check=(),
             candidates=None, tid=None, prob=1.0) -> str:
        tid = tid or str(uuid.uuid4())
        when = T0 + timedelta(days=days)
        self.c.execute(
            "insert into twin.twin_turn (id, conversation_id, owner_id, grant_id, turn_index, user_message, as_of, rendered_prompt, template_sha,"
            " evidence_ids, claim_check, guard_outcome, reply_text, model_id, params, usage, candidate_ids, sampling_probability, created_at)"
            " values (%s, %s, %s, %s, %s, %s, %s, '{}', 'sha', %s, %s, %s, %s, 'm', '{}', '{}', %s, %s, %s)",
            [tid, conv, owner, grant, idx, user, when, [bytes(e) for e in evidence], Jsonb(list(claim_check)), guard, reply, candidates, prob, when])
        return tid

    def pair(self, turn, shown_text, alt_text, *, owner=OWNER_A, prob=0.2) -> list[str]:
        """S7's storage: two `twin.candidate` rows (the shown reply first) and the turn's `candidate_ids`."""
        ids = [str(uuid.uuid4()), str(uuid.uuid4())]
        for cid, source, text in zip(ids, ("shown", "alternative"), (shown_text, alt_text)):
            self.c.execute("insert into twin.candidate (id, twin_turn_id, owner_id, source, status, text) values (%s, %s, %s, %s, 'ready', %s)",
                           [cid, turn, owner, source, text])
        self.c.execute("update twin.twin_turn set candidate_ids = %s::uuid[], sampling_probability = %s where id = %s", [ids, prob, turn])
        return ids

    def event(self, turn, kind="thumb", *, owner=OWNER_A, role="owner", rater_grant=None, **cols) -> str:
        eid = str(uuid.uuid4())
        if kind == "rewrite" and "edit_distance" not in cols:  # S7 requires edit stats on every rewrite
            (shown,) = self.c.execute("select reply_text from twin.twin_turn where id = %s", [turn]).fetchone()
            cols["edit_distance"], cols["edit_class"] = edit_stats(shown, cols["rewrite_text"])
        names = ["id", "twin_turn_id", "owner_id", "kind", "rater_role", "rater_grant_id", "consent_scope_version", "notice_version", *cols]
        self.c.execute(f"insert into twin.feedback_event ({', '.join(names)}) values ({', '.join(['%s'] * len(names))})",
                       [eid, turn, owner, kind, role, rater_grant, "s1", "n1", *cols.values()])
        return eid

    def source(self, *, owner=OWNER_A, caller=None, fz=None):
        caller = caller or OwnerCaller(owner, claims(owner))
        with Database(self.url).session() as conn:
            return Database.feedback_export_reader(conn, owner).read(caller, fz or frozen())

    def build(self, **kw):
        return build_export(self.source(), frozen(), validation_start=VAL_START, validation_end=VAL_END, **kw)

    def ids(self, **kw) -> set[str]:
        return {r.meta["event_id"] for r in self.build(**kw).rows}


@pytest.fixture()
def world(db_url):
    w = World(db_url)
    yield w
    w.c.close()


def populate(w: World) -> dict[str, str]:
    """The Owner's own conversation (a rewrite, a fact rewrite, a pick), a Grantee's (a thumb, one on a failed check),
    a frozen-evidence turn, and Owner B's turn and events."""
    own = w.conversation()
    t1 = w.turn(own, 0, user="plans for saturday?", reply="the market maybe", days=1)
    fact_t = w.turn(w.conversation(), 0, user="where is it?", reply="the market maybe", days=1)  # one rewrite per turn (S7)
    pick_t = w.turn(own, 1, user="and sunday?", reply="a quiet one", days=2)
    shown, _alt = w.pair(pick_t, "a quiet one", "a different reply, perhaps a long walk")
    gc = w.conversation(grant=G_OK)
    g1 = w.turn(gc, 0, grant=G_OK, user="how was the trip?", reply="really good", days=4)
    g2 = w.turn(gc, 1, grant=G_OK, user="any regrets?", reply="a bad claim", days=5, claim_check=[{"index": 0, "passed": False, "reason": "x"}])
    fz = w.turn(w.conversation(), 0, reply="from a frozen item", days=6, evidence=[FROZEN_REC.content_hash])
    ok_ev = w.turn(w.conversation(), 0, reply="from a plain record", days=7, evidence=[PLAIN_REC.content_hash])
    b_conv = w.conversation(owner=OWNER_B)
    b_t = w.turn(b_conv, 0, owner=OWNER_B, reply="b's reply", days=2)
    ids = {
        "rewrite": w.event(t1, "rewrite", rewrite_tag="style", rewrite_text="the market, probably"),
        "fact": w.event(fact_t, "rewrite", rewrite_tag="fact", rewrite_text="no, the harbour"),
        "pick": w.event(pick_t, "pick", pick_position=0, chosen_candidate_id=shown),
        "thumb": w.event(g1, "thumb", role="grantee", rater_grant=G_OK, thumb="up"),
        "failed": w.event(g2, "thumb", role="grantee", rater_grant=G_OK, thumb="up", exclude_from_training=True),
        "frozen": w.event(fz, "rewrite", rewrite_tag="style", rewrite_text="a frozen-evidence rewrite"),
        "plain": w.event(ok_ev, "thumb", thumb="down"),
        "b": w.event(b_t, "thumb", owner=OWNER_B, thumb="up"),
    }
    ids["g1_turn"] = g1
    return ids


def test_reads_as_the_owner_and_builds_the_expected_rows(world):  # also S8 acceptance 5 and the Owner-only scope
    ids = populate(world)
    src = world.source()
    assert {e.owner_id for e in src.events} == {OWNER_A} and {t.owner_id for t in src.turns} == {OWNER_A}
    assert ids["b"] not in {e.id for e in src.events}
    assert FROZEN_TEXT in src.frozen_texts and len(src.frozen_texts) == 2
    b = world.build()
    got = {r.meta["event_id"]: r for r in b.rows}
    assert set(got) == {ids["rewrite"], ids["pick"], ids["thumb"], ids["plain"]}
    assert ids["fact"] not in got and ids["failed"] not in got and ids["frozen"] not in got and ids["b"] not in got
    pick = got[ids["pick"]]
    assert [m["content"] for m in pick.body["chosen"]] == ["a quiet one"]
    assert [m["content"] for m in pick.body["rejected"]] == ["a different reply, perhaps a long walk"]
    assert pick.meta["sampling_probability"] == pytest.approx(0.2)
    assert got[ids["thumb"]].body["label"] is True and got[ids["plain"]].body["label"] is False
    assert b.excluded["fact_rewrite"] == 1 and b.excluded["exclude_from_training"] == 1 and b.excluded["frozen_evidence"] == 1


def test_a_pick_whose_candidate_text_was_erased_is_left_out(world):  # S7 blanks candidate text on withdrawal
    ids = populate(world)
    world.c.execute("update twin.candidate set text = '', erased_at = now() where source = 'alternative'")
    assert ids["pick"] not in {r.meta["event_id"] for r in world.build().rows}


def test_a_revoked_event_disappears_from_a_second_export(world, tmp_path):  # S8 acceptance 2
    ids = populate(world)

    def run(name):
        return exp.export_to_dir(world.source(), frozen(), tmp_path / name, validation_start=VAL_START, validation_end=VAL_END,
                                 code_version="t", exported_at=T0)

    first = run("one")
    world.c.execute("update twin.feedback_event set revoked_at = now() where id = %s", [ids["rewrite"]])
    second = run("two")
    seen = lambda d: {json.loads(line)["event_id"] for p in d.glob("*.meta.jsonl") for line in p.read_text().splitlines()}  # noqa: E731
    assert ids["rewrite"] in seen(tmp_path / "one") and ids["rewrite"] not in seen(tmp_path / "two")
    assert seen(tmp_path / "one") - {ids["rewrite"]} == seen(tmp_path / "two")
    assert second["excluded_by_reason"]["revoked_event"] == first["excluded_by_reason"]["revoked_event"] + 1


def test_a_revoked_grant_and_a_withdrawn_consent_record_drop_the_grantees_rows(world):
    ids = populate(world)
    assert ids["thumb"] in world.ids()
    world.c.execute("update access.grant set status = 'revoked', revoked_at = now() where id = %s", [G_OK])  # the Owner's CLI revoke
    assert ids["thumb"] not in world.ids()
    world.c.execute("update access.grant set status = 'active', revoked_at = null where id = %s", [G_OK])
    assert ids["thumb"] in world.ids()
    world.c.execute("insert into access.consent_record (owner_id, grant_id, kind, scope_version, notice_version, language, purpose, event)"
                    " values (%s, %s, 'twin_chat', 's1', 'n1', 'en', 'study', 'withdrawn')", [OWNER_A, G_OK])
    b = world.build()
    assert ids["thumb"] not in {r.meta["event_id"] for r in b.rows} and b.excluded["consent_withdrawn"] == 1  # the Grantee's other event is already out (flagged)


def test_a_grantee_conversation_without_an_agreed_record_is_left_out(world):
    conv = world.conversation(grant=G_OK, agree=False)
    t = world.turn(conv, 0, grant=G_OK, days=2)
    e = world.event(t, "thumb", role="grantee", rater_grant=G_OK, thumb="up")
    b = world.build()
    assert e not in {r.meta["event_id"] for r in b.rows} and b.excluded["no_agreement"] == 1


def test_real_withdrawal_leaves_nothing_to_export(world):
    ids = populate(world)
    with psycopg.connect(world.url, autocommit=True) as c:
        as_session(c, claims(OWNER_A, G_OK))
        (done,) = c.execute("select access.withdraw_grant('s1', 'n1', 'en', 'study')").fetchone()
    assert done is True
    b = world.build()
    assert ids["thumb"] not in {r.meta["event_id"] for r in b.rows}
    assert not any(t.grant_id == G_OK and not t.erased for t in world.source().turns)  # erased, kept as rows


def test_after_a_withdrawal_the_runbook_finds_the_exports_that_held_the_grantee(world, tmp_path):
    """Withdrawal runbook, step 5: the turn ids outlive the text, name the old exports, lead to the runs trained on them (by the sha256
    the trainer records), and name nothing in a new export."""
    from splinter.voice.train import load_preference_dir

    runbook = (ROOT / "docs" / "runbooks" / "withdrawal.md").read_text(encoding="utf-8")
    sql = re.search(r"select id from twin\.twin_turn where grant_id = '<GRANT_ID>'", runbook)
    assert sql and "manifest_hash(json.load(open(sys.argv[1])))" in runbook and "--include='*.meta.jsonl'" in runbook
    ids = populate(world)
    rewrite = world.event(ids["g1_turn"], "rewrite", rewrite_tag="style", rewrite_text="really good, thanks for asking")  # the Owner corrects a friend's reply

    def run(name):
        exp.export_to_dir(world.source(), frozen(), tmp_path / name, validation_start=VAL_START, validation_end=VAL_END, code_version="t", exported_at=T0)

    def holding(turns):  # what the runbook's grep prints
        return sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*.meta.jsonl") if any(t in p.read_text(encoding="utf-8") for t in turns))

    run("before")
    assert rewrite in (tmp_path / "before" / "dpo.train.meta.jsonl").read_text(encoding="utf-8")
    with psycopg.connect(world.url, autocommit=True) as c:
        as_session(c, claims(OWNER_A, G_OK))
        c.execute("select access.withdraw_grant('s1', 'n1', 'en', 'study')")
    turns = [str(r[0]) for r in world.c.execute(sql[0].replace("<GRANT_ID>", G_OK)).fetchall()]
    assert [(len(turns),)] == world.c.execute("select turns from access.erasure_tombstone where grant_id = %s", [G_OK]).fetchall()
    run("after")
    assert holding(turns) == ["before/dpo.train.meta.jsonl", "before/kto.train.meta.jsonl"]
    recorded = load_preference_dir(tmp_path / "before")[3]
    assert recorded == manifest_hash(json.loads((tmp_path / "before" / "manifest.json").read_text(encoding="utf-8")))


def test_the_reader_is_owner_only_and_row_level_security_hides_another_owner(world):
    populate(world)
    with pytest.raises(PermissionError):  # a Grantee's caller
        world.source(caller=GrantCaller(OWNER_A, G_OK, claims(OWNER_A, G_OK)))
    with pytest.raises(PermissionError):  # Owner B's caller against Owner A's store
        with Database(world.url).session() as conn:
            Database.feedback_export_reader(conn, OWNER_A).read(OwnerCaller(OWNER_B, claims(OWNER_B)), frozen())
    # Owner A's id with Owner B's claims, written into the claims by hand: RLS (not the filter) still returns nothing of A's
    forged = OwnerCaller(OWNER_A, claims(OWNER_B))
    src = world.source(caller=forged)
    assert not src.events and not src.turns and not src.frozen_texts  # nothing of A's is visible, so no frozen text either


def test_the_cli_writes_an_export_from_the_database(world, tmp_path, monkeypatch, capsys):
    ids = populate(world)
    manifest = {"t": "2026-04", "items": [{"record_ids": [FROZEN_REC.content_hash.hex()], "context_ids": [NEIGHBOUR_REC.content_hash.hex()]}]}
    mpath = tmp_path / "frozen.json"
    mpath.write_text(json.dumps(manifest))
    cpath = tmp_path / "claims.json"
    cpath.write_text(json.dumps(claims(OWNER_A)))
    monkeypatch.setenv("DATABASE_URL", world.url)
    out = tmp_path / "private" / "export"
    args = ["--out", str(out), "--frozen", str(mpath), "--expect-sha256", manifest_hash(manifest), "--owner-id", OWNER_A,
            "--claims-json", str(cpath), "--validation-start", "2026-03-01T00:00:00+00:00"]
    assert exp.main([*args, "--validation-end", "2026-04-01T00:00:01+00:00"]) == 1  # one second of the test period
    assert "after T (2026-04)" in capsys.readouterr().err and not out.exists()
    rc = exp.main(args)
    assert rc == 0, capsys.readouterr().err
    m = json.loads((out / "manifest.json").read_text())
    assert m["frozen_manifest_sha256"] == manifest_hash(manifest)
    assert m["parameters"]["validation_end"] == "2026-04-01T00:00:00+00:00"  # the first of the manifest's month T
    assert m["rows"] == {"dpo": {"train": 2, "validation": 0}, "kto": {"train": 2, "validation": 0}}
    assert ids["rewrite"] in (out / "dpo.train.meta.jsonl").read_text()


def test_the_cli_fails_closed_when_the_frozen_manifest_is_not_a_manifest(world, tmp_path, monkeypatch, capsys):
    populate(world)
    bad = tmp_path / "frozen.json"
    bad.write_text("{}")
    cpath = tmp_path / "claims.json"
    cpath.write_text(json.dumps(claims(OWNER_A)))
    monkeypatch.setenv("DATABASE_URL", world.url)
    out = tmp_path / "private" / "export"
    rc = exp.main(["--out", str(out), "--frozen", str(bad), "--expect-sha256", "0" * 64, "--owner-id", OWNER_A, "--claims-json", str(cpath),
                   "--validation-start", "2026-03-01", "--validation-end", "2026-04-01"])
    assert rc == 1 and "frozen" in capsys.readouterr().err and not out.exists()
    with pytest.raises(FrozenSetNotLoaded):
        exp.export_to_dir(world.source(), None, out, validation_start=VAL_START, validation_end=VAL_END)
