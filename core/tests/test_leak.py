"""S4a, no database: the name swap, the Vault hash index, the notice text and the pure pieces of the
friend gate (spec §6 steps 9 and 10, §7, S4 acceptance 5 and 7)."""

from __future__ import annotations

import json
import random
import re
import tomllib

import pytest

from splinter.privacy.pseudonyms import PSEUDONYM, Pseudonymiser
from splinter.twin import leak
from splinter.twin.config import OwnerConfig, OwnerConfigError
from splinter.twin.leak import (
    VaultIndex, contains_pseudonym, label_roles, pseudonyms_in, role_phrase, sensitive_third_party, swap_names, verbatim_other_friend,
)
from splinter.twin.notice import current_notice, is_agreed
from splinter.twin.seams import GranteeLabel

from twin_ask_fixtures import config
from twin_fixtures import CONFIG_DIR, OWNER_A, OWNER_B, PERSON_1, PERSON_2, ROLE_1

FRIEND = "Person-ffffffff"
MAPPED = PERSON_1  # a relationship class member in the Owner under test's synthetic config
MAPPED_ROLE = ROLE_1
STRANGER = "Person-sssssssz"  # no class: cannot be swapped
LABEL = GranteeLabel(FRIEND, "Pat")


def test_the_grantees_own_pseudonym_becomes_the_display_name_and_a_classed_one_a_role():
    out = swap_names(f"{FRIEND} said {MAPPED} was late, and {FRIEND} agreed.", LABEL, config())
    assert out.text == f"Pat said {MAPPED_ROLE} was late, and Pat agreed."
    assert (out.own, out.roles, out.survivors) == (2, 1, 0)


def test_a_pseudonym_with_no_class_survives_and_is_counted():
    out = swap_names(f"ask {STRANGER} about it", LABEL, config())
    assert out.survivors == 1 and STRANGER in out.text


def test_an_owner_chat_has_no_display_name_so_even_the_friends_pseudonym_needs_a_class():
    out = swap_names(f"{FRIEND} and {MAPPED}", None, config())
    assert out.survivors == 1 and out.roles == 1 and MAPPED_ROLE in out.text


def test_evidence_names_the_role_the_reply_was_given_and_keeps_two_people_apart():
    cfg = config()
    role = cfg.relationship_classes[MAPPED].replace("_", " ")
    text = f"{MAPPED} met {STRANGER}"
    out = label_roles(text, cfg)
    assert out == f"{MAPPED} ({role}) met {STRANGER}"  # an unmapped Pseudonym has no role to add
    assert role in swap_names(MAPPED, None, cfg).text  # the word the saved reply uses


@pytest.mark.parametrize("written", [
    "person-ffffffff", "PERSON-FFFFFFFF", "Person\u2011ffffffff", "Person_ffffffff", "Person\u2013ffffffff", "Person-ffffffff's",
    "Person-ff\u200bffffff",
])
def test_spellings_a_model_might_use_are_still_the_same_pseudonym(written):
    out = swap_names(f"hi {written}!", LABEL, config())
    assert out.survivors == 0 and not contains_pseudonym(out.text), out.text  # swapped, or counted as a survivor: never silent


def test_an_invisible_character_inside_a_pseudonym_is_not_silently_passed():
    out = swap_names("hi Person-ff\u200bffffff!", LABEL, config())
    assert not contains_pseudonym(out.text) or out.survivors > 0


def test_ordinary_text_is_untouched():
    text = "a person-to-person chat; Persons of interest; Person 12345678"
    assert swap_names(text, LABEL, config()) .text == text and not contains_pseudonym(text)


def test_role_phrase_picks_the_article():
    assert role_phrase("college friend") == "a college friend"
    assert role_phrase("old_friend") == "an old friend"


def _synthetic_reply(rng: random.Random, pseudonym_pool: list[str]) -> str:
    words = "yaar kal milte hain bas thoda late ho jaunga theek hai chalo dekhte hain movie ya khana".split()
    parts = []
    for _ in range(rng.randint(3, 9)):
        parts.append(rng.choice(pseudonym_pool) if rng.random() < 0.35 else " ".join(rng.choices(words, k=rng.randint(2, 5))))
    return " ".join(parts)


def test_no_pseudonym_survives_the_swap_over_500_synthetic_replies_unless_it_is_counted():  # S4 acceptance 5, pure part
    """A reply whose Pseudonyms all have a place (the Grantee's own, or a class) comes out with none; one with any other is
    counted as a survivor, which the turn answers with the regeneration and then a refusal (tests in test_friend_gate.py)."""
    gen = Pseudonymiser(b"synthetic-key-for-swap-test")
    known = [FRIEND, MAPPED, PERSON_2]  # own, and the two classes of the Owner under test's config
    others = [gen.for_identity(f"stranger-{n}") for n in range(20)]
    rng = random.Random(7)
    seen_clean = seen_survivor = 0
    for n in range(500):
        pool = known if n % 2 == 0 else known + others
        text = _synthetic_reply(rng, pool)
        out = swap_names(text, LABEL, config())
        if out.survivors:
            seen_survivor += 1
            assert contains_pseudonym(out.text)  # counted, so the caller cannot ship it
        else:
            seen_clean += 1
            assert not PSEUDONYM.search(out.text) and not contains_pseudonym(out.text) and not pseudonyms_in(out.text)
    assert seen_clean > 200 and seen_survivor > 100


# --- the Vault index -----------------------------------------------------------------------------------

KEY = b"synthetic-vault-key-0123456789"
VAULT_A = bytes.fromhex("aa" * 32)
VAULT_B = bytes.fromhex("bb" * 32)


def vault_index():
    return VaultIndex.from_items(KEY, [(VAULT_A, "the zebra password is quartz seven nine"), (VAULT_B, "meet at the old mill after dark")])


def test_the_index_holds_no_text_and_finds_repeated_wording_with_the_item_id():
    index = vault_index()
    assert index.find("honestly the zebra password is quartz seven nine, ok?") == (VAULT_A,)
    assert index.find("we will meet at the old mill after dark tonight") == (VAULT_B,)
    assert index.find("plain chat about lunch and the weather") == ()
    assert index.find("ZEBRA   Password is Quartz seven-nine") == (VAULT_A,)  # case, spacing and punctuation do not hide it


def test_a_short_vault_message_is_matched_whole_and_a_tiny_one_is_ignored():
    index = VaultIndex.from_items(KEY, [(VAULT_A, "quartz seven nine"), (VAULT_B, "ok fine")])
    assert index.find("it was quartz seven nine") == (VAULT_A,)
    assert index.find("ok fine") == ()  # two words tell nothing from ordinary chat: not indexed


def test_the_saved_index_has_no_vault_text_and_survives_a_round_trip(tmp_path):
    path = tmp_path / "vault.json"
    vault_index().save(path)
    raw = path.read_text()
    assert "zebra" not in raw and "quartz" not in raw and "mill" not in raw
    loaded = VaultIndex.load(path, KEY)
    assert loaded.find("the zebra password is quartz seven nine") == (VAULT_A,) and len(loaded) == len(vault_index())
    assert VaultIndex.load(path, b"another-key-0123456789ab").find("the zebra password is quartz seven nine") == ()  # keyed


def test_a_weak_key_is_refused():
    with pytest.raises(ValueError):
        VaultIndex(b"short")


# --- notice and config ---------------------------------------------------------------------------------

@pytest.mark.parametrize("owner", [OWNER_A, OWNER_B])
def test_each_synthetic_notice_says_what_the_spec_requires(owner):  # S4 acceptance 7 (content)
    cfg = config(owner)
    text = current_notice(cfg).text.lower()
    assert cfg.contact_email in current_notice(cfg).text and "{contact}" not in text
    for topic, words in {"AI disclosure": ("an ai",), "purpose incl. study use": ("study",), "what is stored": ("transcript", "feedback"),
                         "complaint route": ("complain",), "withdrawal": ("withdraw",), "separate Record consent": ("separate consent",)}.items():
        assert all(w in text for w in words), topic
    assert current_notice(cfg).language == "en" and current_notice(cfg).version == cfg.notice_version


def test_agreement_is_to_the_current_version_only():
    cfg = config()
    from datetime import datetime, timezone
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    assert not is_agreed(cfg, notice_version=cfg.notice_version, agreed_at=None)
    assert is_agreed(cfg, notice_version=cfg.notice_version, agreed_at=now)
    assert not is_agreed(cfg, notice_version="an-older-version", agreed_at=now)


def test_a_notice_template_without_a_contact_placeholder_is_refused(tmp_path):
    raw = tomllib.loads((CONFIG_DIR / f"{OWNER_A}.toml").read_text())
    raw["notice"]["template"] = "You are talking to an AI."
    with pytest.raises(OwnerConfigError, match="contact"):
        OwnerConfig._from_dict(OWNER_A, raw, "x.toml")


def test_vault_index_fails_closed_once_friend_chat_is_on():
    import pytest

    from splinter.twin.leak import vault_from_env

    assert vault_from_env({}, friend_chat=False) is None  # Owner-only service: nothing to protect from Grantees
    with pytest.raises(RuntimeError, match="friend chat is on"):
        vault_from_env({}, friend_chat=True)  # never silently off with friends enabled
    assert vault_from_env({"SPLINTER_VAULT_INDEX": "none"}, friend_chat=True) is None  # deliberate opt-out
    with pytest.raises(RuntimeError):
        vault_from_env({"SPLINTER_VAULT_INDEX": "none", "SPLINTER_VAULT_INDEX_KEY": "00"}, friend_chat=True)
    with pytest.raises(RuntimeError):
        vault_from_env({"SPLINTER_VAULT_INDEX": "/x"}, friend_chat=True)  # path without key
    with pytest.raises(RuntimeError):
        vault_from_env({"SPLINTER_VAULT_INDEX_KEY": "00"}, friend_chat=False)  # key without path


def test_vault_index_loads_from_env(tmp_path):
    from splinter.twin.leak import VaultIndex
    from splinter.twin.leak import vault_from_env

    key = bytes(32)
    path = tmp_path / "vault.idx"
    VaultIndex.from_items(key, [(b"v1", "the quick brown fox jumps over the lazy dog")]).save(path)
    got = vault_from_env({"SPLINTER_VAULT_INDEX": str(path), "SPLINTER_VAULT_INDEX_KEY": key.hex()}, friend_chat=True)
    assert isinstance(got, VaultIndex)


# --- other people: the two flags of #53 beside the Vault and the names ------------------------------------

@pytest.mark.parametrize("draft", [
    f"{MAPPED} is pregnant, don't say it", "she was in hospital last week", "uska loan pending hai abhi", "my cousin is a dalit",
    "met my cousin yesterday. depressed these days", "he is seeing a therapist", "wo bankrupt ho gaya", f"{MAPPED} and tinder, uff",
])
def test_something_sensitive_about_a_third_person_is_flagged(draft):
    assert sensitive_third_party(draft, LABEL) == ()


@pytest.mark.parametrize("draft", [
    "i have fever yaar", "mujhe bukhar he aaj", f"{FRIEND} how is your anxiety now", "are you still taking the tablets?",  # the Owner's own, or the Grantee's
    "she is coming at 8", f"{MAPPED} was late again", "chalo kal milte hain", "",  # a third person, nothing sensitive
])
def test_the_owner_the_grantee_and_ordinary_talk_are_not_flagged(draft):
    assert sensitive_third_party(draft, LABEL) is None


def test_the_sensitive_flag_names_the_records_of_the_same_category_only():
    evidence = [(b"a", MAPPED, "the doctor said rest"), (b"b", MAPPED, "loan is overdue"), (b"c", "owner", "ferry at nine")]
    assert sensitive_third_party(f"{MAPPED} went to the doctor", LABEL, evidence) == (b"a",)


def test_only_another_friends_long_wording_is_verbatim():
    line = "the old harbour bakery closes at seven on every second sunday"
    said = "haan, the old harbour bakery closes at seven on every second Sunday!"
    assert verbatim_other_friend(said, LABEL, [(b"a", MAPPED, line)]) == (b"a",)
    assert verbatim_other_friend(said, LABEL, [(b"a", "owner", line), (b"b", FRIEND, line)]) == ()  # the Owner's and the Grantee's own words
    assert verbatim_other_friend("the old harbour bakery closes at seven", LABEL, [(b"a", MAPPED, line)]) == ()  # seven words: a phrase
    assert verbatim_other_friend(said, None, [(b"a", MAPPED, line), (b"b", "owner", line)]) == (b"a",)  # a rater has no Grant: everybody is another person


def test_the_command_builds_the_index_the_service_loads(tmp_path, capsys):
    rows = [{"content_hash": VAULT_A.hex(), "text": "the zebra password is quartz seven nine"}, {"content_hash": VAULT_B.hex(), "text": "meet at the old mill after dark"}]
    for i, r in enumerate(rows):
        (tmp_path / f"vault{i}.jsonl").write_text(json.dumps(r) + "\n", encoding="utf-8")
    out, key = tmp_path / "index.json", tmp_path / "key.txt"
    args = ["--vault", str(tmp_path / "vault0.jsonl"), "--vault", str(tmp_path / "vault1.jsonl"), "--out", str(out), "--key-file", str(key)]
    assert leak.main(args) == 0
    said = capsys.readouterr().out
    assert json.loads(said)["vault_items"] == 2 and "zebra" not in said + out.read_text() and key.read_text() not in said
    env = {"SPLINTER_VAULT_INDEX": str(out), "SPLINTER_VAULT_INDEX_KEY": key.read_text()}
    assert leak.vault_from_env(env, friend_chat=True).find("he said zebra password is quartz seven") == (VAULT_A,)
    made = key.read_text()
    assert leak.main(args) == 0 and key.read_text() == made  # a second run keeps the key
    (tmp_path / "vault0.jsonl").write_text("")
    assert leak.main(["--vault", str(tmp_path / "vault0.jsonl"), *args[4:]]) == 2  # an index of nothing is refused
    (tmp_path / "vault0.jsonl").write_text('{"text": "the zebra password"}\n')
    capsys.readouterr()
    assert leak.main(["--vault", str(tmp_path / "vault0.jsonl"), *args[4:]]) == 2 and "zebra" not in capsys.readouterr().err
