"""Privacy tests (docs/design/2026-12-05/privacy/tests.md). Synthetic data only."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from splinter.ingestion import RawRecord, ingest
from splinter.privacy import Contact, Detector, Pseudonymiser, process
from splinter.privacy.evaluate import score
from splinter.synthetic import generate

KEY = b"0123456789abcdef-test-key"
WHEN = datetime(2024, 1, 3, tzinfo=ZoneInfo("Asia/Kolkata"))


def _rec(author_role, handle, body, thread="WhatsApp Chat - Rahul Verma"):
    return RawRecord("whatsapp", "x", WHEN, author_role, handle, thread, body)


@pytest.fixture(scope="module")
def detector():
    return Detector([Contact("Rahul Verma", aliases=("Rahulya",)), Contact("Priya Nair")])


def test_pseudonym_stable_and_keyed():
    a, b = Pseudonymiser(KEY), Pseudonymiser(KEY + b"x")
    assert a.for_identity("contact:rahul verma") == a.for_identity("contact:rahul verma")
    assert a.for_identity("contact:rahul verma") != b.for_identity("contact:rahul verma")
    with pytest.raises(ValueError):
        Pseudonymiser(b"short")


def test_handle_first_name_and_alias_share_a_pseudonym(detector):
    spans = [detector.find(t)[0].identity for t in ("Rahul Verma said", "kal Rahul aayega", "Rahulya kidhar hai")]
    assert len(set(spans)) == 1


def test_indian_and_uk_phones_and_email(detector):
    kinds = [s.kind for s in detector.find("call +91 98765 43210 or 07700 900123, mail rv@example.in")]
    assert kinds == ["phone", "phone", "email"]


def test_pin_codes_and_dates_are_not_phones(detector):
    assert detector.find("pin 110001, flat 302, 2023-11-04 ko milte") == []


def test_dictionary_only_leaves_hinglish_words_alone(detector):
    assert detector.find("haan pakka, kal milte hai") == []


def _run(records, consent, detector, vault=None):
    out = []
    sink = [] if vault is None else vault
    report = process(records, detector=detector, pseudonyms=Pseudonymiser(KEY), consent=consent,
                     write=out.append, vault=sink.append)
    return report, out


def test_consent_none_drops_their_words_keeps_owner_side(detector):
    recs = [_rec("owner", "Me", "kal Rahul aayega?"), _rec("counterpart", "Rahul Verma", "haan, pakka")]
    report, out = _run(recs, {}, detector)
    assert report.dropped_by_consent == 1
    assert [r.author for r in out] == ["owner"]
    assert "Rahul" not in out[0].text and out[0].text.startswith("kal Person-")


def test_context_only_flags(detector):
    rid = Contact("Rahul Verma").identity
    _, out = _run([_rec("counterpart", "Rahul Verma", "theek hai")], {rid: "context-only"}, detector)
    assert (out[0].quotable, out[0].trainable) == (False, False)
    assert out[0].author.startswith("Person-")


def test_thread_label_pseudonymised(detector):
    _, out = _run([_rec("owner", "Me", "hi")], {}, detector)
    assert "Rahul" not in out[0].thread


def test_no_contact_name_survives_on_synthetic_corpus(tmp_path):
    m = generate(tmp_path, seed=5, messages_per_chat=60)
    contacts = [Contact(p["handle"]) for p in m["counterparts"]]
    consent = {Contact(p["handle"]).identity: p["consent"] for p in m["counterparts"]}
    raw = []
    for path in sorted(tmp_path.glob("*.txt")):
        ingest(path, owner_handles=[m["owner"]["handle"]], tz=ZoneInfo("Asia/Kolkata"), seen_hashes=set(), write=raw.append)
    _, out = _run(raw, consent, Detector(contacts))
    names = {p["first_name"] for p in m["counterparts"]} | {p["handle"] for p in m["counterparts"]}
    leaked = [(r.text, n) for r in out for n in names if n in r.text or n in r.thread]
    assert leaked == []


def test_dictionary_recall_on_synthetic(tmp_path):
    m = generate(tmp_path, seed=5, messages_per_chat=60)
    s = score(Detector([Contact(p["handle"]) for p in m["counterparts"]]), m["messages"])
    assert s["recall"]["name"] == 1.0 and s["recall"]["email"] == 1.0
    assert s["recall"]["phone"] == 1.0
    assert s["false_positives"] == {}


def test_owner_media_only_record_is_not_trainable(detector):
    _, out = _run([_rec("owner", "Me", ""), _rec("owner", "Me", "theek hai")], {}, detector)
    assert [r.trainable for r in out] == [False, True]


# Vault routing and special-category removal (privacy/tests.md: owner_secret_to_vault,
# third_party_health_removed). Text is invented.

def test_owner_health_secret_vice_and_dating_go_to_vault_not_records(detector):
    lines = ["doctor ne bola BP high hai", "kisi ko mat batana yaar", "kal bahut daaru pi li",
             "tinder pe ek match aaya", "kal Rahul aayega?"]
    vault = []
    report, out = _run([_rec("owner", "Me", t) for t in lines], {}, detector, vault)
    assert [v.kinds for v in vault] == [("health",), ("secret",), ("vice",), ("intimate",)]
    assert [r.text for r in out] == ["kal Person-" + out[0].text.split("Person-")[1]]
    assert (report.vault_items, report.records_written) == (4, 1)


def test_vault_item_is_pseudonymised(detector):
    vault = []
    _run([_rec("owner", "Me", "Rahul ko mat batana, doctor ne mana kiya")], {}, detector, vault)
    assert "Rahul" not in vault[0].text and "Rahul" not in vault[0].thread


def test_counterpart_special_category_dropped_even_with_full_consent(detector):
    rid = Contact("Rahul Verma").identity
    report, out = _run([_rec("counterpart", "Rahul Verma", "my therapist thinks it's anxiety"),
                        _rec("counterpart", "Rahul Verma", "theek hai")], {rid: "full"}, detector)
    assert [r.text for r in out] == ["theek hai"] and report.dropped_by_rule == 1


def test_lexicon_word_boundaries():
    from splinter.privacy.sensitive import classify
    assert classify("Dr Sharma se milna hai") == ("health",)
    assert classify("rumour hai ki wo aa raha") == ()        # "rum" inside a word
    assert classify("bfast kar liya") == ()                  # "bf" inside a word
    assert classify("pegasus wali movie") == ()              # "peg" inside a word
    assert classify("HANGOVER se mar raha hu") == ("vice",)


def test_synthetic_sensitive_lines_routed(tmp_path):
    m = generate(tmp_path, seed=5, messages_per_chat=60)
    contacts = [Contact(p["handle"]) for p in m["counterparts"]]
    consent = {c.identity: "full" for c in contacts}
    raw = []
    for path in sorted(tmp_path.glob("*.txt")):
        ingest(path, owner_handles=[m["owner"]["handle"]], tz=ZoneInfo("Asia/Kolkata"), seen_hashes=set(), write=raw.append)
    vault = []
    _, out = _run(raw, consent, Detector(contacts), vault)
    sensitive = ("BP is high", "the loan", "too many drinks", "antidepressants", "therapist")
    assert not [r.text for r in out if any(s in r.text for s in sensitive)]
    assert vault and all(v.kinds for v in vault)


# Gaps found on the first real chat (2026-12-05); text invented.

def test_contact_surname_hidden_with_its_own_identity():
    det = Detector([Contact("Rohan")])
    spans = det.find("[Name] Rohan Kapoor Uk")
    assert [(s.kind, s.start, s.end) for s in spans] == [("name", 7, 19)]
    assert spans[0].identity != Contact("Rohan").identity
    assert [(s.start, s.end) for s in det.find("Rohan Bhai aa gaya")] == [(0, 5)]


def test_shared_password_dropped_whoever_sent_it(detector):
    recs = [_rec("owner", "Me", "someone@example.com ⏎ Zq7!mPx2-wR9"),
            _rec("owner", "Me", "mail me at someone.else@example.com, link https://ex.com/a?B=9xQ_7"),]
    vault = []
    report, out = _run(recs, {}, detector, vault)
    assert report.dropped_by_rule == 1 and vault == [] and len(out) == 1


def test_gp_and_swiping_routed():
    from splinter.privacy.sensitive import classify
    assert classify("GP ka call aaya?") == ("health",)
    assert classify("right swipe karke dekh") == ("intimate",)
    assert classify("me drunkkkk") == ("vice",)
    assert classify("Achaaa ok") == ()
