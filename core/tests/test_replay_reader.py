"""A replayed reply that somebody else will read is written under a friend's rules (`AskService.ask(..., replay=True, reader=)`):
the ask path, the Facet-limited view of the store, and the replay's choice of reader per item. Invented text, stubbed models."""

from __future__ import annotations

import io
import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
import psycopg  # noqa: E402

from splinter.eval import replay as rp  # noqa: E402
from splinter.eval.testset import FrozenTestSet  # noqa: E402
from splinter.store.evaluation import EvaluationDatabase, EvaluationIndexRefused  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.twin.caller import GrantCaller, OwnerCaller  # noqa: E402
from splinter.twin.leak import VaultIndex  # noqa: E402
from splinter.twin.seams import GranteeLabel, Reader  # noqa: E402

from pg_harness import claims  # noqa: E402
from test_friend_gate import GRANT, HEX, MAPPED, MAPPED_ROLE, NOW, http, post, rec, rows, service  # noqa: E402
from twin_ask_fixtures import FakeAnthropic, config, contract  # noqa: E402
from twin_fixtures import OWNER_A, FakeEmbedder  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
CALLER = OwnerCaller(OWNER_A, claims(OWNER_A))
FRIEND = "Person-ffffffff"
CHAT, GROUP, WORK = "Person-threadfff", "Person-threadggg", "Person-threadwww"  # thread labels are not the people's Pseudonyms
LABEL = GranteeLabel(FRIEND, "Quillon")
MESSAGE = "weekend ka plan kya hai"


class StubGuidance:
    def render(self, *a):
        return SimpleNamespace(text="GUIDANCE-BLOCK", facts=lambda: {"text_sha256": "x"})


def records():
    chat = [rec(d, CHAT, f"khana plan number {d} for the weekend trip", author="owner" if d % 2 else FRIEND) for d in range(1, 11)]
    group = [rec(50, GROUP, "ferry weekend plan from one", author=MAPPED), rec(50.001, GROUP, "ferry weekend plan from two", author=FRIEND),
             rec(50.002, GROUP, "ferry weekend plan answered")]
    work = [rec(80, WORK, "WORKCANARY weekend ka plan zyqqolith kya hai"), rec(81, WORK, "what did they say", author=MAPPED),
            rec(10.001, CHAT, "WORKCANARY weekend plan slipped into a shared exchange")]
    return chat + group, work


@pytest.fixture()
def world(db_url):
    general, work = records()
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=FakeEmbedder())
        store.write_records(general)
        store.write_records(work, facet_id="work")
        store.build_index(FakeEmbedder())
    return db_url


def ask(db_url, client, *, reader=None, vault=None, message=MESSAGE, **kw):
    svc = service(db_url, client, vault=vault)
    svc.guidance = StubGuidance()
    return svc.ask(kw.pop("caller", CALLER), kw.pop("conversation_id", None), message, NOW, replay=kw.pop("replay", True), reader=reader)


def sent(client) -> str:
    return json.dumps(client.of("generation"), default=str)


# --- ask -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("reader", [Reader(None), Reader(LABEL)])
def test_with_a_reader_no_guidance_and_no_other_facet_reaches_the_prompt(world, reader):
    client = FakeAnthropic()
    res = ask(world, client, reader=reader)
    assert res.reply == "synthetic reply"
    assert "GUIDANCE-BLOCK" not in sent(client) and "WORKCANARY" not in sent(client) and "khana plan" in sent(client)
    assert all("WORKCANARY" not in t for (t,) in rows(world, "select rendered_prompt::text from twin.twin_turn"))


def test_without_a_reader_the_owner_replay_is_as_before(world):
    client = FakeAnthropic(reply=f"{MAPPED} is pregnant")
    res = ask(world, client)
    assert res.reply == f"{MAPPED_ROLE} is pregnant" and len(client.of("generation")) == 1
    assert "GUIDANCE-BLOCK" in sent(client) and "WORKCANARY" in sent(client)


@pytest.mark.parametrize("reader", [Reader(None), Reader(LABEL)])
def test_with_a_reader_something_sensitive_about_another_person_is_regenerated_once_then_dodged(world, reader):
    client = FakeAnthropic(reply=f"{MAPPED} is pregnant")
    res = ask(world, client, reader=reader)
    assert "pregnant" not in res.reply and len(client.of("generation")) == 2
    assert rows(world, "select guard_outcome, regenerations, replay, grant_id from twin.twin_turn") == [("dodged", 1, True, None)]


def test_the_readers_own_pseudonym_is_their_name_and_nobodys_is_when_anybody_reads(world):
    assert ask(world, FakeAnthropic(reply=f"haan {FRIEND}"), reader=Reader(LABEL)).reply == "haan Quillon"
    anyone = ask(world, FakeAnthropic(reply=f"haan {FRIEND}"), reader=Reader(None))
    assert "Quillon" not in anyone.reply and anyone.blocked  # no name, and the Pseudonym has no class: never shown
    ((pool,),) = rows(world, "select style_pool_id from twin.twin_turn where reply_text = 'haan Quillon'")
    assert pool.startswith("own_thread")  # the friend's own style pool, found by their Pseudonym


def test_with_a_reader_the_vault_index_is_consulted(world):
    canary = "the zebra password is quartz seven nine"
    vault = VaultIndex.from_items(b"synthetic-vault-key-0123456789", [(HEX(1), canary)])
    assert ask(world, FakeAnthropic(reply=canary), reader=Reader(None), vault=vault).reply != canary
    assert ask(world, FakeAnthropic(reply=canary), vault=vault).reply == canary


def test_a_reader_is_refused_outside_a_new_owner_replay(world):
    client = FakeAnthropic()
    first = ask(world, client)
    grantee = GrantCaller(OWNER_A, GRANT, claims(OWNER_A, GRANT))
    for kw in ({"replay": False}, {"caller": grantee}, {"caller": grantee, "replay": False}, {"conversation_id": first.conversation_id}):
        with pytest.raises(ValueError, match="reader|never as a Grantee"):
            ask(world, client, reader=Reader(LABEL), **kw)
    assert rows(world, "select count(*) from twin.twin_turn") == [(1,)]


def test_http_takes_no_reader(world):
    svc = service(world, FakeAnthropic(reply=f"haan {FRIEND}"))
    body = {"conversation_id": None, "message": MESSAGE, "replay": True, "reader": {"pseudonym": FRIEND, "display_name": "Quillon"}}
    out = post(http(svc), body, grant=None)
    assert out.status_code == 200 and "Quillon" not in out.json()["reply"]
    assert rows(world, "select replay from twin.twin_turn") == [(False,)]


def test_the_evaluation_index_writes_nothing_for_a_reader(world):
    svc = service(world, FakeAnthropic(), frozen=FrozenTestSet([]))
    svc = svc.derived(database=EvaluationDatabase(world, caller=CALLER))
    with pytest.raises(EvaluationIndexRefused):
        svc.ask(CALLER, None, MESSAGE, NOW, replay=True, reader=Reader(None))


# --- the store's limited view --------------------------------------------------------------------------------------

# each query is found by one search leg alone: full text (a long query with one rare word), trigram (that word misspelt) and the dense
# leg (no word at all). The one exchange holds a line of each Facet, so a leg that ignored the limit would return its general line
@pytest.mark.parametrize("query, embed", [("zyqqolith aaaa bbbb cccc dddd eeee ffff gggg hhhh iiii jjjj kkkk llll mmmm", False),
                                          ("zyqqolit", False), ("??", True)])
def test_the_limited_view_hides_another_facet_from_every_search_leg(db_url, query, embed):
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=FakeEmbedder() if embed else None)
        store.write_records([rec(1, CHAT, "where is the zyqqolith", author=FRIEND)])
        store.write_records([rec(1.001, CHAT, "WORKCANARY in the drawer")], facet_id="work")
        store.build_index(FakeEmbedder())
        found = lambda s: [ln.text for u in s.retrieve(CALLER, query, NOW, 20) for ln in u.lines]  # noqa: E731
        assert found(store) == ["where is the zyqqolith", "WORKCANARY in the drawer"]
        assert found(store.limited_to({"general"})) == []


def test_the_limited_view_hides_another_facet_from_every_other_read(world):
    general, work = records()
    ids = [r.content_hash for r in general + work]
    with psycopg.connect(world, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A)
        view = store.limited_to({"general"})
        assert store.facets is None  # the store itself is unchanged
        assert {ln.record_id for ln in view.load_records(CALLER, ids, NOW)} == {r.content_hash for r in general}
        assert WORK in store.style_threads(CALLER, NOW, [MAPPED]) and WORK not in view.style_threads(CALLER, NOW, [MAPPED])
        texts = lambda s: [x.line.text for x in s.style_candidates(CALLER, NOW, kinds=["whatsapp"], limit=50)]  # noqa: E731
        assert any("WORKCANARY" in t for t in texts(store)) and texts(view) and not any("WORKCANARY" in t for t in texts(view))
        assert set(view.conversations(CALLER, ids)) == {r.content_hash for r in general}
        assert store.conversations(CALLER, [general[0].content_hash]) == {general[0].content_hash: (CHAT, (FRIEND,))}
        assert not store.limited_to(()).load_records(CALLER, ids, NOW)


# --- the replay ----------------------------------------------------------------------------------------------------

ROSTER = [{"rater_id": "g1", "group": "grantee", "threads": [CHAT]},
          {"rater_id": "s1", "group": "stranger", "threads": []}]


def item(item_id, kind, record=None):
    return rp.ReplayItem(item_id, MESSAGE, NOW + timedelta(seconds=1), () if record is None else (record.content_hash.hex(),), kind=kind)


def items():
    general, _ = records()
    return [item("friend", "style_pairwise", general[0]), item("unrated", "style_pairwise", general[-1]),
            item("topic", "style_topic", general[-1]), item("opinion:1", "opinion"), item("dev", None, general[0])]


def backend(db_url, client, roster=ROSTER):
    svc = service(db_url, client, cfg=config())
    svc.guidance = StubGuidance()
    return rp.TwinReplayBackend(svc, CALLER, roster=roster)


def run(back, out, some=None):
    return rp.replay_all(some or items(), out, backend=back, manifest_sha256="d" * 64, run_id="r", code_version="c", log=io.StringIO())


def test_the_replay_chooses_the_reader_by_kind_and_conversation(world, tmp_path):
    client = FakeAnthropic(reply=f"haan {FRIEND}")
    back = backend(world, client)
    out = tmp_path / "results.jsonl"
    s = run(back, out)
    assert (s.replayed, s.failed) == (5, 0)
    by_id = {r["item_id"]: r for r in rp.load_results(out)}
    assert {i: (r["reader"], r.get("facets")) for i, r in by_id.items()} == {
        "friend": ("friend", ["general"]), "topic": ("anyone", ["general"]), "opinion:1": ("anyone", ["general"]),
        "unrated": (None, None), "dev": (None, None)}
    assert back.readers["friend"] == Reader(GranteeLabel(FRIEND, rp.FRIEND_MARK))  # the friend's Pseudonym is who wrote there, not the thread's label
    assert by_id["friend"]["reply_text"] == f"haan {FRIEND}"  # a live chat would show their name; no real name is on this path
    assert all(FRIEND not in r["reply_text"] for i, r in by_id.items() if i != "friend")
    assert rp.FRIEND_MARK not in out.read_text()
    assert (run(backend(world, client), out).skipped) == 5  # the same readers: it resumes


def test_a_results_file_written_for_other_readers_is_not_resumed(world, tmp_path):
    client = FakeAnthropic()
    out = tmp_path / "results.jsonl"
    run(backend(world, client, roster=None), out)
    n = len(client.calls)
    with pytest.raises(rp.ReplayMismatch, match="3 of these replies written for another reader"):
        run(backend(world, client), out)
    assert len(client.calls) == n


def test_the_replay_refuses_a_conversation_that_is_not_one_friends_own(world, tmp_path):
    general, _ = records()
    group = [{"rater_id": "g1", "group": "grantee", "threads": [GROUP]}]
    two = [*ROSTER, {"rater_id": "g2", "group": "grantee", "threads": [CHAT]}]
    for roster, some, why in ((group, [item("a", "style_pairwise", general[-1])], "not one friend"),
                              (two, [item("a", "style_pairwise", general[0])], "g1, g2"),
                              (ROSTER, [item("a", "style_pairwise", rec(1, CHAT, "never loaded"))], "not in the store")):
        client = FakeAnthropic()
        with pytest.raises(rp.ReplayInputError, match=why) as e:
            run(backend(world, client, roster=roster), tmp_path / "o.jsonl", some)
        assert not client.calls
