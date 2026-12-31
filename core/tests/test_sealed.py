"""Every sealed test item is still in the store, or nothing goes on (`store.sealed`). Invented messages; needs Postgres.

The danger: hide one more name and the same message comes back under a new id, which the test-set guard does not know."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")

from splinter.eval.frozen import FreezeError  # noqa: E402
from splinter.eval.testset import FrozenTestSet, manifest_hash  # noqa: E402
from splinter.store.load import main as load_main  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.store.prune import main as prune_main  # noqa: E402
from splinter.store.sealed import ENV_WITHDRAWN, SealedItemsMissing, owner_at_start, refuse_missing_from_store  # noqa: E402

from twin_fixtures import OWNER_A, OWNER_B, make_record  # noqa: E402

ASHA = "Person-aaaaaaaa"


@pytest.fixture
def world(conn, db_url, tmp_path, monkeypatch, capsys):
    """One chat, stored; the Owner's reply 3 is sealed and Asha's message 2 is its neighbour."""
    monkeypatch.setenv("SPLINTER_ADMIN_DATABASE_URL", db_url)
    monkeypatch.delenv(ENV_WITHDRAWN, raising=False)
    chat = [make_record(n, thread=ASHA, author="owner" if n % 2 else ASHA, text=f"invented line {n}") for n in range(8)]
    PostgresRecordStore(conn, OWNER_A).write_records(chat)
    manifest = {"items": [{"record_ids": [chat[3].content_hash.hex()], "context_ids": [chat[2].content_hash.hex()]}]}
    (tmp_path / "frozen.json").write_text(json.dumps(manifest), encoding="utf-8")

    class World:
        records, frozen = chat, FrozenTestSet.load(tmp_path / "frozen.json")
        withdrawn = tmp_path / "withdrawn.txt"
        seal = ["--frozen", str(tmp_path / "frozen.json"), "--expect-sha256", manifest_hash(manifest)]

        def run(self, main, records, *flags):
            path = tmp_path / "records.jsonl"
            path.write_text("".join(json.dumps({**asdict(r), "event_date": r.event_date.isoformat(), "content_hash": r.content_hash.hex()}) + "\n"
                                    for r in records), encoding="utf-8")
            code = main(["--records", str(path), "--owner-id", OWNER_A, *(flags or self.seal)])
            return code, capsys.readouterr()

        def stored(self):
            return {bytes(i) for (i,) in conn.execute("select id from records.record where owner_id = %s", [OWNER_A])}

    return World()


def cleaned_again(records, n):
    """The same message, one more name hidden: another text, so another id."""
    new = make_record(n + 1000, thread=records[n].thread, author=records[n].author, text="invented [name]")
    return [replace(new, event_date=r.event_date) if i == n else r for i, r in enumerate(records)]


@pytest.mark.parametrize("n", [3, 2], ids=["the item", "its neighbour"])
def test_a_sealed_message_under_a_new_id_stops_the_load_and_prune_and_changes_nothing(world, n):
    changed, before = cleaned_again(world.records, n), world.stored()
    for main, flags in ((load_main, world.seal), (prune_main, world.seal), (prune_main, [*world.seal, "--delete"])):
        code, said = world.run(main, changed, *flags)
        assert code == 2 and said.out == "" and "1 of the 2 sealed test messages" in said.err
        assert world.records[n].content_hash.hex() not in said.err and "invented" not in said.err
    assert world.stored() == before


def test_a_message_that_is_not_sealed_may_change_and_a_file_of_another_kind_is_loaded(world):
    changed = cleaned_again(world.records, 6)
    assert world.run(load_main, changed)[0] == 0 and world.run(prune_main, changed, *world.seal, "--delete")[0] == 0
    assert world.stored() == {r.content_hash for r in changed}
    interview = [replace(make_record(n, thread="interview"), source_kind="interview") for n in range(50, 53)]
    assert world.run(load_main, interview)[0] == 0


@pytest.mark.parametrize("main", [load_main, prune_main])
def test_the_loader_and_prune_need_the_manifest_or_the_word_that_there_is_none(world, main):
    for flags in (["--facet", "general"] if main is load_main else ["--drop-kind", "x"], ["--before-freeze", *world.seal], [*world.seal[:3], "0" * 64]):
        assert world.run(main, world.records, *flags)[0] == 2


def test_the_store_check_reads_one_owner_with_or_without_row_level_security(world, conn):
    for caller in (None, owner_at_start(OWNER_A)):
        refuse_missing_from_store(conn, OWNER_A, world.frozen, caller=caller, environ={})
        with pytest.raises(SealedItemsMissing, match="2 of the 2"):
            refuse_missing_from_store(conn, OWNER_B, world.frozen, caller=caller and owner_at_start(OWNER_B), environ={})
    refuse_missing_from_store(conn, OWNER_B, None)


def test_the_service_check_works_on_a_connection_with_no_rights_of_its_own(world, conn):
    import psycopg

    conn.execute("create role sealed_probe login noinherit; grant authenticated to sealed_probe")
    try:
        conn.execute("set role sealed_probe")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select 1 from records.record")
        refuse_missing_from_store(conn, OWNER_A, world.frozen, caller=owner_at_start(OWNER_A), environ={})
    finally:
        conn.execute("reset role; drop role sealed_probe")


def test_only_the_withdrawn_persons_own_sealed_messages_may_leave_and_every_later_check_knows(world, conn, monkeypatch):
    left = [r for r in world.records if r.author != ASHA]
    allow = [*world.seal, "--withdrawn", ASHA]
    assert world.run(prune_main, left)[0] == 2  # nobody was named
    assert world.run(prune_main, left, *world.seal, "--withdrawn", "Person-bbbbbbbb")[0] == 2
    assert world.run(prune_main, left, *world.seal, "--withdrawn", "owner")[0] == 2
    assert world.run(prune_main, left, *allow)[0] == 0  # only counted
    code, said = world.run(prune_main, left, *allow, "--delete")
    assert code == 2 and ENV_WITHDRAWN in said.err and len(world.stored()) == 8  # nowhere to keep the ids: nothing goes

    monkeypatch.setenv(ENV_WITHDRAWN, str(world.withdrawn))
    code, said = world.run(prune_main, left, *allow, "--delete")
    assert code == 0, said.err
    assert world.withdrawn.read_text().split() == [world.records[2].content_hash.hex()]  # the sealed one, not her other messages
    assert world.stored() == {r.content_hash for r in left}
    refuse_missing_from_store(conn, OWNER_A, world.frozen)
    assert world.run(prune_main, left)[0] == 0 and world.run(load_main, left)[0] == 0
    assert world.run(prune_main, left[:1] + left[2:], *allow, "--delete")[0] == 2  # the Owner's sealed reply still has to be there
    monkeypatch.delenv(ENV_WITHDRAWN)
    with pytest.raises(SealedItemsMissing, match="1 of the 2"):
        refuse_missing_from_store(conn, OWNER_A, world.frozen)
    world.withdrawn.write_text("not an id\n")
    with pytest.raises(FreezeError, match="not a Record id"):
        refuse_missing_from_store(conn, OWNER_A, world.frozen, environ={ENV_WITHDRAWN: str(world.withdrawn)})


@pytest.fixture
def programs(world, db_url, tmp_path, monkeypatch):
    """Each program that serves, embeds, replays or exports with a test set, as a call that raises or returns its error text."""
    pytest.importorskip("anthropic", reason="the service needs the `serve` extra: pip install -e '.[serve]'")
    from splinter.eval import replay
    from splinter.feedback import export as feedback
    from splinter.store import embedding
    from splinter.twin import serve
    from splinter.voice import export as voice
    from twin_fixtures import CONFIG_DIR, FakeEmbedder

    for key, value in {"SPLINTER_OWNER_ID": OWNER_A, "SPLINTER_OWNER_CONFIG_DIR": str(CONFIG_DIR), "DATABASE_URL": db_url, "ANTHROPIC_API_KEY": "not-a-real-key",
                       "SUPABASE_JWT_SECRET": "not-a-real-secret", "SPLINTER_FROZEN_MANIFEST": str(tmp_path / "frozen.json"),
                       "SPLINTER_VAULT_INDEX": "none", "SPLINTER_ALERT_FROM": "none"}.items():
        monkeypatch.setenv(key, value)
    for module in (embedding, serve):
        monkeypatch.setattr(module, "embedder_for", lambda cfg, **kw: FakeEmbedder(cfg.embed_model))
    monkeypatch.setattr(serve, "configure_logging", lambda: None)
    claims = tmp_path / "claims.json"
    claims.write_text(json.dumps(dict(owner_at_start(OWNER_A).claims)), encoding="utf-8")
    return {"service": serve.build_app, "replay": lambda: replay._build_service(OWNER_A, world.frozen),
            "memory replay": lambda: replay._build_service(OWNER_A, world.frozen, evaluation_caller=owner_at_start(OWNER_A)),
            "voice export": lambda: voice._source_from_db(OWNER_A, str(claims), world.frozen),
            "feedback export": lambda: feedback._source_from_db(OWNER_A, str(claims), world.frozen),
            "embedding": lambda: embedding.main(["--owner-id", OWNER_A, *world.seal])}


@pytest.mark.parametrize("name", ["service", "replay", "memory replay", "voice export", "feedback export", "embedding"])
def test_every_program_runs_with_the_sealed_messages_there_and_refuses_without_one(world, programs, conn, capsys, name):
    assert programs[name]() != 2
    capsys.readouterr()
    PostgresRecordStore(conn, OWNER_A).remove_records([world.records[2].content_hash])
    if name == "embedding":
        assert programs[name]() == 2 and "1 of the 2 sealed test messages" in capsys.readouterr().err
    else:
        with pytest.raises(RuntimeError, match="1 of the 2 sealed test messages"):
            programs[name]()
