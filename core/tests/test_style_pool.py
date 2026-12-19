"""S3 acceptance 1 to 6 (the style pool) on Postgres, with synthetic Records only. No network."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from pg_harness import claims as jwt_claims  # noqa: E402
from splinter.eval.testset import Candidate, FrozenTestSet, exchange_context  # noqa: E402
from splinter.ingestion.model import content_hash  # noqa: E402
from splinter.privacy.process import RecordOut  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.postgres import PostgresRecordStore  # noqa: E402
from splinter.store.twin_log import PostgresTwinStore, TurnRecord  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.caller import OwnerCaller  # noqa: E402
from splinter.twin.claimcheck import HaikuClaimChecker  # noqa: E402
from splinter.twin.expand import HaikuQueryExpander  # noqa: E402
from splinter.twin.generate import ClaudeGenerator  # noqa: E402
from splinter.twin.prompts import BundledPromptTemplates, fill, render_style  # noqa: E402
from splinter.twin.seams import GranteeLabel  # noqa: E402
from splinter.twin.stylepool import CHANNEL_KINDS, POOL_SIZE, RecordStylePool, relationship_of  # noqa: E402

from twin_ask_fixtures import FakeAnthropic, config  # noqa: E402
from twin_fixtures import OWNER_A, OWNER_B, FakeEmbedder  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08
GRANT = "00000000-0000-4000-8000-0000000000c1"
FRIEND = "Person-ffffffff"  # a synthetic Grantee's Pseudonym
OTHER = "Person-oooooooo"
WORK = "Person-wwwwwwww"
HARBOUR = "Person-aaaaaaaa"  # a relationship class member in Owner A's synthetic config ("harbourmate")
DAY0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
AS_OF = DAY0 + timedelta(days=100)
CALLER = OwnerCaller(OWNER_A, jwt_claims(OWNER_A))


@dataclass(frozen=True)
class GrantCaller:
    """What S4's `GrantCaller` will be: the same three members as `Caller`."""

    owner_id: str
    grant_id: str
    claims: dict

    def jwt_claims(self):
        return self.claims


GRANTEE = GrantCaller(OWNER_A, GRANT, jwt_claims(OWNER_A, GRANT))
LABEL = GranteeLabel(FRIEND, "Pat")


def rec(day: float, thread: str, text: str, *, author: str = "owner", kind: str = "whatsapp") -> RecordOut:
    when = DAY0 + timedelta(days=day)
    return RecordOut(kind, when, author, thread, text, True, author == "owner", content_hash(kind, thread, author, when, text))


def thread_of(prefix: str, thread: str, days, *, kind: str = "whatsapp", with_replies: bool = False) -> list[RecordOut]:
    out = []
    for d in days:
        out.append(rec(d, thread, f"{prefix} message {d}", kind=kind))
        if with_replies:
            out.append(rec(d + 0.01, thread, f"reply {prefix} {d}", author=thread, kind=kind))
    return out


def load(conn, records, facet: str = "general", owner: str = OWNER_A) -> None:
    PostgresRecordStore(conn, owner).write_records(records, facet_id=facet)


def grant(conn, facets=("general",), owner: str = OWNER_A) -> None:
    conn.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                 " values (%s, %s, 'h-style', %s, 'Pat', %s, 'active')", [GRANT, owner, FRIEND, list(facets)])


def pool_for(conn, caller=CALLER, *, frozen=None, as_of=AS_OF, grantee=None, relationship=None, owner=OWNER_A):
    store = PostgresRecordStore(conn, owner, frozen=frozen)
    return RecordStylePool(store, config(owner)).choose(caller, as_of, grantee=grantee, relationship=relationship)


def ids(choice) -> set[bytes]:
    return {ln.record_id for ln in choice.examples}


def test_a_friend_with_sixty_messages_gets_only_their_thread_nearest_as_of(conn):  # acceptance 1
    mine = thread_of("friend", FRIEND, range(1, 71), with_replies=True)  # days 1..70; as-of is day 61
    elsewhere = thread_of("other", OTHER, range(1, 71))
    load(conn, mine + elsewhere)
    grant(conn)
    as_of = DAY0 + timedelta(days=61)
    choice = pool_for(conn, GRANTEE, grantee=LABEL, as_of=as_of)
    want = {r.content_hash for r in mine if r.author == "owner" and r.event_date < as_of}
    assert len(want) == 60
    nearest = sorted((r for r in mine if r.content_hash in want), key=lambda r: r.event_date)[-POOL_SIZE:]
    assert ids(choice) == {r.content_hash for r in nearest} and len(choice.examples) == POOL_SIZE
    assert {ln.text.split()[0] for ln in choice.examples} == {"friend"}  # only that friend's thread, owner's own words
    assert all(ln.author == "owner" and ln.event_date < as_of for ln in choice.examples)
    assert choice.pool_id == "own_thread" and not choice.follow_language


def test_a_friend_with_twenty_messages_gets_them_plus_a_channel_type_top_up(conn):  # acceptance 2
    mine = thread_of("friend", FRIEND, range(1, 21))
    casual = thread_of("other", OTHER, range(1, 60))
    pro = thread_of("work", WORK, range(1, 60), kind="gmail_message")
    after = thread_of("later", OTHER, [120, 121])
    load(conn, mine + casual + pro + after)
    grant(conn)
    choice = pool_for(conn, GRANTEE, grantee=LABEL)
    assert choice.pool_id == "own_thread+casual_chat" and choice.own_count == 20 and len(choice.examples) == POOL_SIZE
    assert {r.content_hash for r in mine} <= ids(choice)
    top_up = [ln for ln in choice.examples if not ln.text.startswith("friend")]
    assert len(top_up) == 30 and all(ln.text.startswith("other") for ln in top_up)  # casual chat only, no work mail
    assert {ln.text for ln in top_up} == {f"other message {d}" for d in range(30, 60)}  # the nearest to as-of
    assert all(ln.event_date < AS_OF for ln in choice.examples)
    assert choice.follow_language  # a thin friend's pool is mostly other people's chats


def test_a_professional_thread_is_topped_up_from_professional_messages(conn):
    mine = thread_of("friend", FRIEND, range(1, 11), kind="gmail_message")
    casual = thread_of("other", OTHER, range(1, 60))
    pro = thread_of("work", WORK, range(1, 60), kind="linkedin_message")
    load(conn, mine + casual + pro)
    grant(conn)
    choice = pool_for(conn, GRANTEE, grantee=LABEL)
    assert choice.pool_id == "own_thread+professional"
    assert {ln.text.split()[0] for ln in choice.examples} == {"friend", "work"}


def test_a_new_friend_gets_the_casual_chat_pool_and_the_language_line(conn):  # acceptance 3
    load(conn, thread_of("other", OTHER, range(1, 80)) + thread_of("work", WORK, range(1, 80), kind="gmail_message"))
    grant(conn)
    choice = pool_for(conn, GRANTEE, grantee=LABEL)
    assert choice.pool_id == "casual_chat" and choice.own_count == 0 and len(choice.examples) == POOL_SIZE
    assert {ln.text.split()[0] for ln in choice.examples} == {"other"} and choice.follow_language  # never the work mail
    templates, cfg = BundledPromptTemplates(), config()
    text = render_style(choice, templates.get(OWNER_A, "style"), templates.get(OWNER_A, "language"), cfg)
    assert fill(templates.get(OWNER_A, "language"), cfg) in text
    warm = render_style(pool_for(conn), templates.get(OWNER_A, "style"), templates.get(OWNER_A, "language"), cfg)
    assert fill(templates.get(OWNER_A, "language"), cfg) not in warm  # an Owner chat never carries it


def test_the_language_line_is_filled_only_for_thin_or_new_friends(conn):
    load(conn, thread_of("friend", FRIEND, range(1, 61)) + thread_of("other", OTHER, range(1, 61)))
    grant(conn)
    assert not pool_for(conn, GRANTEE, grantee=LABEL).follow_language
    assert pool_for(conn, GRANTEE, grantee=GranteeLabel("Person-nnnnnnnn", "New")).follow_language


def test_the_pool_is_the_same_every_time_and_ordered_oldest_first(conn):
    load(conn, thread_of("friend", FRIEND, range(1, 30)) + thread_of("other", OTHER, [5] * 1 + list(range(1, 60))))
    grant(conn)
    a, b = pool_for(conn, GRANTEE, grantee=LABEL), pool_for(conn, GRANTEE, grantee=LABEL)
    assert a == b
    assert [ln.event_date for ln in a.examples] == sorted(ln.event_date for ln in a.examples)


def test_a_pool_is_read_under_the_callers_row_level_security(conn):
    visible = thread_of("friend", FRIEND, range(1, 11))
    hidden = [rec(d, FRIEND, f"vaulted-facet message {d}") for d in range(11, 21)]
    load(conn, visible, facet="general")
    load(conn, hidden, facet="work")  # a Facet this Grant does not hold
    load(conn, thread_of("other", OTHER, range(1, 60)), facet="general")
    grant(conn, facets=("general",))
    seen = pool_for(conn, GRANTEE, grantee=LABEL)
    assert not any(ln.text.startswith("vaulted-facet") for ln in seen.examples) and seen.own_count == 10
    owner_sees = pool_for(conn, CALLER, grantee=LABEL)
    assert owner_sees.own_count == 20  # the Owner's own session sees both Facets


def test_another_owners_messages_never_enter_a_pool(conn):
    load(conn, thread_of("friend", FRIEND, range(1, 11)))
    load(conn, thread_of("stranger-owner", FRIEND, range(1, 90)), owner=OWNER_B)
    grant(conn)
    choice = pool_for(conn, GRANTEE, grantee=LABEL)
    assert not any("stranger-owner" in ln.text for ln in choice.examples)


def test_a_grantee_caller_needs_a_label_and_cannot_pick_a_relationship(conn):
    with pytest.raises(ValueError):
        pool_for(conn, GRANTEE)
    with pytest.raises(ValueError):
        pool_for(conn, GRANTEE, grantee=LABEL, relationship="harbourmate")
    with pytest.raises(ValueError):
        pool_for(conn, relationship="not-a-class")


def test_an_owner_chat_uses_casual_chat_unless_a_relationship_is_set(conn):
    load(conn, thread_of("harbour", HARBOUR, range(1, 80)) + thread_of("other", OTHER, range(1, 80))
         + thread_of("work", WORK, range(1, 80), kind="gmail_message"))
    plain = pool_for(conn)
    assert plain.pool_id == "casual_chat" and not plain.follow_language
    assert {ln.text.split()[0] for ln in plain.examples} == {"harbour", "other"}
    related = pool_for(conn, relationship="harbourmate")
    assert related.pool_id == "class:harbourmate" and {ln.text.split()[0] for ln in related.examples} == {"harbour"}
    assert relationship_of(related.pool_id) == "harbourmate" and relationship_of("casual_chat") is None
    assert relationship_of("class:harbourmate+casual_chat") == "harbourmate"
    assert relationship_of("own_thread+professional") is None


def test_a_thin_relationship_class_is_topped_up_and_a_missing_one_falls_back(conn):
    load(conn, thread_of("harbour", HARBOUR, range(1, 6)) + thread_of("other", OTHER, range(1, 80)))
    topped = pool_for(conn, relationship="harbourmate")
    assert topped.pool_id == "class:harbourmate+casual_chat" and topped.own_count == 5
    assert relationship_of(topped.pool_id) == "harbourmate" and not topped.follow_language
    assert pool_for(conn, relationship="ledgerpal").pool_id == "casual_chat"  # nobody of that class has a thread yet


def test_group_threads_and_documents_are_not_the_friends_thread(conn):
    group = [rec(d, "grouptalk", f"group message {d}") for d in range(1, 30)] + [rec(1.5, "grouptalk", "hi", author=FRIEND),
                                                                            rec(1.6, "grouptalk", "hi", author=OTHER)]
    docs = thread_of("doc", FRIEND, range(1, 30), kind="document")
    load(conn, group + docs + thread_of("friend", FRIEND, range(1, 4)))
    choice = pool_for(conn, CALLER, grantee=LABEL)
    assert choice.own_count == 3  # not the group chat the friend also speaks in, not the documents
    assert not any(ln.text.startswith(("doc", "group")) for ln in choice.examples if choice.pool_id == "own_thread")
    assert set(CHANNEL_KINDS) == {"casual_chat", "professional"}


def test_media_only_and_long_messages_are_not_examples(conn):
    recs = [rec(1, FRIEND, "<attached: photo.jpg>"), rec(2, FRIEND, "<Media omitted>"), rec(3, FRIEND, "x" * 500),
            rec(4, FRIEND, "an ordinary short message")]
    load(conn, recs)
    assert [ln.text for ln in pool_for(conn, CALLER, grantee=LABEL).examples][:1] == ["an ordinary short message"]


def test_frozen_records_and_their_exchange_neighbours_never_enter_any_pool(conn):  # acceptance 5
    def bursts(prefix, thread, days):  # three messages 14 minutes apart: one exchange unit per day
        return [rec(d + k * 0.01, thread, f"{prefix} message {d}.{k}") for d in days for k in range(3)]

    mine, other = bursts("friend", FRIEND, range(1, 11)), bursts("other", OTHER, range(1, 40))
    load(conn, mine + other)
    grant(conn)
    cands = [Candidate(r.content_hash.hex(), r.event_date, r.source_kind, "friend", "pool", True, (), r.text, r.thread, n)
             for n, r in enumerate(sorted(mine + other, key=lambda r: (r.thread, r.event_date)))]
    test_items = [mine[4], other[40]]  # the middle of one burst in the friend's thread, one that would be a top-up
    context = exchange_context(cands)
    frozen = FrozenTestSet([r.content_hash for r in test_items], context_ids=[i for r in test_items for i in context[r.content_hash.hex()]])
    blocked = {bytes.fromhex(i) for i in frozen.ids | frozen.context_ids}
    assert len(blocked) == 6  # each item and the two Owner messages of its exchange
    assert {mine[3].content_hash, mine[5].content_hash} <= blocked  # neighbours, not only the items
    for caller, kw in ((GRANTEE, {"grantee": LABEL}), (CALLER, {"grantee": LABEL}), (CALLER, {}), (CALLER, {"relationship": "harbourmate"}),
                       (GRANTEE, {"grantee": GranteeLabel("Person-nnnnnnnn", "New")})):
        before = pool_for(conn, caller, **kw)
        after = pool_for(conn, caller, frozen=frozen, **kw)
        assert not (ids(after) & blocked)
        assert before.examples  # the guard changed the pool, it did not empty it
    assert ids(pool_for(conn, GRANTEE, grantee=LABEL)) & blocked  # without the guard the same Records are chosen
    # a blocked message is replaced by the next nearest one, so the pool stays full
    assert len(pool_for(conn, CALLER, frozen=frozen).examples) == POOL_SIZE


# --- through the service: recording the pool (acceptance 4 and 6) ---------------------------------------

def service(db_url, client, **kw):
    return AskService(config=config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)),
                      embedder=FakeEmbedder(), expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client),
                      checker=HaikuClaimChecker(client), **kw)


def rows(db_url, sql, params=()):
    with psycopg.connect(db_url, autocommit=True) as c:
        return c.execute(sql, params).fetchall()


@pytest.fixture()
def seeded(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        recs = thread_of("harbour", HARBOUR, range(1, 8)) + thread_of("other", OTHER, range(1, 60)) + thread_of("work", WORK, range(1, 30), kind="gmail_message")
        load(c, recs)
    return db_url


def test_every_turn_and_its_conversation_record_a_non_null_pool_id(seeded):  # acceptance 4
    svc = service(seeded, FakeAnthropic())
    first = svc.ask(CALLER, None, "kya chal raha hai?", AS_OF)
    svc.ask(CALLER, first.conversation_id, "aur batao", None)
    other = svc.ask(CALLER, None, "kal milte hai?", AS_OF, relationship="harbourmate")
    svc.ask(CALLER, other.conversation_id, "theek hai", None)  # a continued chat keeps its relationship
    assert rows(seeded, "select count(*) from twin.twin_turn where style_pool_id is null")[0][0] == 0
    assert rows(seeded, "select count(*) from twin.conversation where style_pool_id is null")[0][0] == 0
    by_conv = {str(c): {p for _, p in ps} for c, ps in
               _group(rows(seeded, "select conversation_id, style_pool_id from twin.twin_turn"))}
    assert by_conv[first.conversation_id] == {"casual_chat"}
    assert by_conv[other.conversation_id] == {"class:harbourmate+casual_chat"}
    assert dict(rows(seeded, "select id::text, style_pool_id from twin.conversation")) == {
        first.conversation_id: "casual_chat", other.conversation_id: "class:harbourmate+casual_chat"}


def _group(pairs):
    out: dict = {}
    for c, p in pairs:
        out.setdefault(c, []).append((c, p))
    return out.items()


def test_a_turn_without_a_pool_id_is_refused(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        turns = PostgresTwinStore(c, OWNER_A)
        with pytest.raises(ValueError):
            turns.create_conversation(CALLER, as_of=AS_OF, notice_version="n", style_pool_id="")
        cid = turns.create_conversation(CALLER, as_of=AS_OF, notice_version="n", style_pool_id="casual_chat")
        with pytest.raises(ValueError):
            turns.write_turn(CALLER, TurnRecord(conversation_id=cid, user_message="q", as_of=AS_OF, rendered_prompt={}, template_sha="s",
                                                evidence_ids=[], expanded_query="", reply_text="r", model_id="m", params={}, usage={},
                                                style_pool_id=""))


def test_examples_reach_the_prompt_but_no_example_text_is_stored_elsewhere(seeded, caplog):  # acceptance 6
    caplog.set_level(logging.DEBUG)
    client = FakeAnthropic()
    svc = service(seeded, client)
    svc.ask(CALLER, None, "kya chal raha hai?", AS_OF)
    call = client.of("generation")[0]
    style = call["system"][1]["text"]
    assert "other message 59" in style and "work message" not in style  # the casual pool, newest last
    assert style.index("other message 11") < style.index("other message 59")
    assert [b["cache_control"] for b in call["system"]] == [{"type": "ephemeral"}] * 2  # template block, then style block
    assert "{" not in style.replace("{}", "")  # every placeholder was filled
    (prompt,) = rows(seeded, "select rendered_prompt from twin.twin_turn")[0]
    assert "other message 59" in prompt["system"][1]["text"]  # the prompt is where it lives
    texts = [f"other message {d}" for d in range(10, 60)]
    cols = rows(seeded, "select to_jsonb(t) - 'rendered_prompt' from twin.twin_turn t")
    cols += rows(seeded, "select to_jsonb(c) from twin.conversation c") + rows(seeded, "select to_jsonb(f) from twin.failure_log f")
    blob = " ".join(str(r) for r in cols)
    assert not any(t in blob for t in texts)
    assert not any(t in caplog.text for t in texts)
    (pool_id,) = rows(seeded, "select style_pool_id from twin.twin_turn")[0]
    assert pool_id == "casual_chat"  # an id, never text


def test_the_second_system_block_is_stable_across_turns_so_it_caches(seeded):
    client = FakeAnthropic()
    svc = service(seeded, client)
    first = svc.ask(CALLER, None, "kya chal raha hai?", AS_OF)
    svc.ask(CALLER, first.conversation_id, "aur batao", None)
    a, b = client.of("generation")
    assert a["system"] == b["system"]


def test_the_http_request_may_name_a_relationship_class(seeded):
    pytest.importorskip("starlette")
    pytest.importorskip("jwt")
    from starlette.testclient import TestClient

    from splinter.twin.app import create_app
    from splinter.twin.auth import TokenVerifier
    from twin_ask_fixtures import JWT_SECRET, bearer

    http = TestClient(create_app(service(seeded, FakeAnthropic()), verifier=TokenVerifier(legacy_secret=JWT_SECRET)))
    ok = http.post("/v1/ask", json={"message": "hi", "relationship": "harbourmate", "as_of": AS_OF.isoformat()}, headers=bearer())
    assert ok.status_code == 200
    bad = http.post("/v1/ask", json={"message": "hi", "relationship": "nobody"}, headers=bearer())
    assert bad.status_code == 422
    assert rows(seeded, "select style_pool_id from twin.conversation") == [("class:harbourmate+casual_chat",)]
