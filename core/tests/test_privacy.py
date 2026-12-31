"""Privacy tests (docs/design/2026-12-05/privacy/tests.md). Synthetic data only."""

from __future__ import annotations

import json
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
    spans = detector.find("pin 110001, flat 302, 2023-11-04 ko milte")
    assert [s.kind for s in spans] == ["address"]  # an address, not a phone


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


def test_two_texts_that_become_the_same_text_keep_separate_hashes(detector):
    """Two addresses sent in one minute are both `<email>` afterwards; the store and the freeze keep one Record per hash."""
    recs = [_rec("owner", "Me", b) for b in ("one@example.com", "two@example.com", "hello")]
    _, out = _run(recs, {}, detector)
    assert [r.text for r in out] == ["<email>", "<email>", "hello"]
    assert len({r.content_hash for r in out}) == 3
    assert [r.content_hash for r in _run(recs, {}, detector)[1]] == [r.content_hash for r in out]  # a re-run gives the same hashes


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


# Gaps found on the full real run (2026-12-06); text invented.

@pytest.mark.parametrize("text, end", [
    ("Neha  verma ko bol diya", 11),                   # lowercase, two spaces
    ("neha-verma-4a5b6c7d.vcf", 10),                   # file name
    ("Thanks,\nNeha\nVerma\nMobile", 18),              # contact card, one word a line
    ("Partners: Neha\n- Verma, Director", 22),          # list layout
])
def test_contacts_own_surname_next_to_them_is_hidden(text, end):
    det = Detector([Contact("Neha Verma")])
    spans = [s for s in det.find(text) if s.kind == "name"]
    assert [s.end for s in spans] == [end]
    assert spans[0].identity == Contact("Neha Verma").identity


@pytest.mark.parametrize("link, page, who", [
    ("https://www.linkedin.com/in/neha-verma-4a5b6c7d/", "neha-verma-4a5b6c7d", "contact:neha verma"),
    ("see linkedin.com/in/neha-kapoor-12.", "neha-kapoor-12", "name:neha-kapoor-12"),     # another Neha, the full stop stays
    ("(https://uk.linkedin.com/in/zubi%C3%A9?trk=x)", "zubi%C3%A9", "name:zubi%c3%a9"),
    ("https://instagram.com/nehaverma_x?igsh=1", "nehaverma_x", "contact:neha verma"),      # a known username
    ("https://www.instagram.com/some.body/", "some.body", "name:some.body"),
])
def test_a_link_to_a_persons_page_is_hidden_whole(link, page, who):
    det = Detector([Contact("Neha Verma", ("nehaverma_x",))], own_profiles=["Owner-A"])
    [span] = det.find(link)
    assert (link[span.start:span.end], span.kind, span.identity) == (page, "name", who)


def test_links_to_posts_companies_and_the_owners_own_page_stay():
    det = Detector([Contact("Neha Verma")], own_profiles=["Owner-A"])
    for text in ("linkedin.com/in/owner-a/", "linkedin.com/company/acme", "instagram.com/p/Cxyz1/", "instagram.com/reel/Cxyz1",
                 "instagram.com/stories/", "linkedin.com/in/"):
        assert det.find(text) == [], text


def test_full_name_without_the_nickname_in_the_handle_is_found():
    det = Detector([Contact("Tinu Neha Verma")])
    spans = det.find("Thanks\n\nNeha Verma\nRecruiter")
    assert [(s.start, s.end, s.identity) for s in spans] == [(8, 18, Contact("Tinu Neha Verma").identity)]


def test_a_shared_first_name_takes_the_surname_of_whichever_contact_it_is():
    neha_verma, neha_rao = Contact("Neha Verma"), Contact("Neha Rao")
    det = Detector([neha_verma, neha_rao, Contact("Neha")])
    for text, contact in (("Neha  verma ko bol", neha_verma), ("Thanks,\nNeha\nRao", neha_rao)):
        span = [s for s in det.find(text) if s.kind == "name"][0]
        assert (text[span.start:span.end].split()[-1].lower(), span.identity) == (
            contact.handle.split()[-1].lower(), contact.identity)


def test_another_persons_surname_is_not_taken_from_a_contact():
    det = Detector([Contact("Asha Mehta")])
    assert [(s.start, s.end) for s in det.find("Kalpana mehta was an astronaut")] == []
    assert [(s.start, s.end) for s in det.find("Asha aur kalpana")] == [(0, 4)]


# Gap found building the first Twin (2026-12-18): a contact called Will hid every "will".

@pytest.mark.parametrize("text, found", [
    ("I will send it tomorrow", []),
    ("sara din kaam", []),
    ("Will said hi", ["Will"]),
    ("ask will smith", ["will smith"]),
])
def test_a_name_that_is_an_everyday_word_is_the_word_in_lowercase(text, found):
    det = Detector([Contact("Will Smith"), Contact("Sara")])
    assert [text[s.start:s.end] for s in det.find(text) if s.kind == "name"] == found


def test_shared_password_dropped_whoever_sent_it(detector):
    recs = [_rec("owner", "Me", "someone@example.com ⏎ Zq7!mPx2-wR9"),
            _rec("owner", "Me", "mail me at someone.else@example.com, link https://ex.com/a?B=9xQ_7"),]
    vault = []
    report, out = _run(recs, {}, detector, vault)
    assert report.dropped_by_rule == 1 and vault == [] and len(out) == 1


def test_hand_picked_password_shapes_are_credentials():
    from splinter.privacy.sensitive import looks_like_credential as cred
    assert cred("Testname@123*")
    assert cred("Mail: someone@example.com\nTestcity#2024")
    assert cred("Wifi password\nTestnetwork999")
    assert cred("Testname999 password")
    assert cred("Password - testuser123")
    assert cred("Ab12cd3456")


def test_words_with_punctuation_are_not_credentials():
    from splinter.privacy.sensitive import looks_like_credential as cred
    for text in ["Loved working end-to-End/ML-Ops with you", "Chicken McDonald's tonight",
                 "Check out ExampleApp.ai", "#OpenToWork #DataEngineering", "I reset my password",
                 "Mera password yaad nahi", "someone@example.com", "Ver 2.10 is out", "Rs.500 de do",
                 "Room no 304 hai", "iPhone15 lena hai", "sent Final_Draft_V2_ReportEdit.docx",
                 "using GPT-4/ClaudeOpus4/Gemini", "https://ex.com/aB3dE5fG7hJ"]:
        assert not cred(text), text


def test_gp_and_swiping_routed():
    from splinter.privacy.sensitive import classify
    assert classify("GP ka call aaya?") == ("health",)
    assert classify("right swipe karke dekh") == ("intimate",)
    assert classify("me drunkkkk") == ("vice",)
    assert classify("Achaaa ok") == ()


# Postal addresses (privacy/address.py). All addresses below are made up.

def test_address_found_by_postcode_or_pin_and_replaced_whole(detector):
    from splinter.privacy.address import find_addresses
    uk = "send it here:\nFlat 4, 17 Example Road,\nTestford ZZ9 9ZZ\nthanks"
    (a, b), = find_addresses(uk)
    assert uk[a:b] == "Flat 4, 17 Example Road,\nTestford ZZ9 9ZZ"
    india = "mera address B-14, Shanti Apts, Test Nagar, Pune 411000 hai"
    (a, b), = find_addresses(india)
    assert india[a:b] == "mera address B-14, Shanti Apts, Test Nagar, Pune 411000"  # runs from the clause start
    assert find_addresses("Rahul Verma, 3 Mock Lane, Sampleton, ZZ1 2AB") == [(0, 44)]


def test_address_shapes_that_are_not_addresses(detector):
    from splinter.privacy.address import find_addresses
    for text in ["enter my invite code: *T123PB*", "Your OTP is 482913. Don't share it",
                 "https://jobs.example.com/job?jobid=R-482913&title=Analyst", "G713IC-HN033T Gaming Laptop",
                 "Rs 250000 bhej diye", "call 98765 43210", "ZZ9 9ZZ"]:
        assert find_addresses(text) == [], text


@pytest.mark.parametrize("place", [
    "https://maps.google.com/?q=12.9716,77.5946", "https://maps.app.goo.gl/InventedCode123", "https://goo.gl/maps/InventedCode", "maps.apple.com/?ll=12.9716,77.5946",
    "https://www.google.co.in/maps/place/Invented+Cafe/@12.9716,77.5946,17z", "12.9716, 77.5946", "-33.86882,151.20929",
])
def test_a_place_on_a_map_is_hidden_like_an_address_in_every_country(place):
    from splinter.privacy.address import find_addresses
    text = f"come to {place} at 6"
    (a, b), = find_addresses(text, ())
    assert text[a:b] == place


def test_numbers_and_links_that_are_no_place_stay():
    from splinter.privacy.address import find_addresses
    for text in ["it is 12.97, 77.59 or so", "version 3.14159, 2 days", "https://www.google.com/search?q=maps", "google maps pe dekh", "0.12345 and 0.67891"]:
        assert find_addresses(text) == [], text


def test_process_replaces_address_and_the_name_inside_it(detector):
    out = []
    report = process([_rec("owner", "Me", "Rahul Verma, 3 Mock Lane, Sampleton, ZZ1 2AB pe aa jana")],
                     detector=detector, pseudonyms=Pseudonymiser(KEY), consent={}, write=out.append,
                     vault=lambda v: None)
    assert out[0].text == "<address> pe aa jana"
    assert report.spans_replaced["address"] == 1  # the one name counted is the thread label


# Context judge (privacy/judge.py): a second layer that reads the whole thread.

def test_judge_flags_a_reply_the_word_list_misses(detector):
    lines = ["kal kya scene hai", "pichle hafte se neend nahi aa rahi", "kab se?", "haan wahi"]
    seen = []

    def judge(turns):
        seen.append(list(turns))
        return [(), ("health",), ("health",), ()]

    vault = []
    _, out = _run_judged([_rec("owner", "Me", t) for t in lines], {}, detector, vault, judge)
    assert [v.text for v in vault] == ["pichle hafte se neend nahi aa rahi", "kab se?"]
    assert [o.text for o in out] == ["kal kya scene hai", "haan wahi"]
    assert len(seen) == 1 and [s for s, _ in seen[0]] == ["owner"] * 4


def test_judge_sees_pseudonyms_and_no_unconsented_or_credential_text(detector):
    recs = [_rec("owner", "Me", "Rahul ko bolna"), _rec("counterpart", "Priya Nair", "mera number 98765 43210"),
            _rec("counterpart", "Stranger", "hello"), _rec("owner", "Me", "pw: Xk9#mQ2$vL7!")]
    seen = []

    def judge(turns):
        seen.extend(turns)
        return [() for _ in turns]

    _run_judged(recs, {"contact:priya nair": "full"}, detector, [], judge)
    joined = " ".join(f"{s} {t}" for s, t in seen)
    assert len(seen) == 2 and "Rahul" not in joined and "Priya" not in joined and "98765" not in joined
    assert "<phone>" in joined and "hello" not in joined and "Xk9" not in joined


def test_judge_decides_over_the_word_list_and_counterpart_still_dropped(detector):
    # A degree subject names a topic, not a disclosure: the word list hits it, the judge clears it.
    recs = [_rec("owner", "Me", "psychology ka syllabus bhej do"), _rec("counterpart", "Rahul Verma", "haan sahi")]
    vault = []
    report, out = _run_judged(recs, {"contact:rahul verma": "full"}, detector, vault, lambda t: [(), ("health",)])
    assert [o.text for o in out] == ["psychology ka syllabus bhej do"]
    assert vault == [] and report.dropped_by_rule == 1


def test_judge_is_called_once_per_thread(detector):
    recs = [_rec("owner", "Me", "a", thread="T1"), _rec("owner", "Me", "b", thread="T2"), _rec("owner", "Me", "c", thread="T1")]
    calls = []
    _run_judged(recs, {}, detector, [], lambda t: calls.append([x for _, x in t]) or [() for _ in t])
    assert sorted(calls) == [["a", "c"], ["b"]]


def test_judge_wrong_length_is_an_error(detector):
    with pytest.raises(ValueError):
        _run_judged([_rec("owner", "Me", "a"), _rec("owner", "Me", "b")], {}, detector, [], lambda t: [()])


def _run_judged(records, consent, detector, vault, judge):
    out = []
    report = process(records, detector=detector, pseudonyms=Pseudonymiser(KEY), consent=consent,
                     write=out.append, vault=vault.append, judge=judge)
    return report, out


class _FakeClient:
    """Answers like the Anthropic SDK: one canned verdict list per request, in order."""

    def __init__(self, answers, stop="end_turn"):
        self.answers, self.stop, self.bodies = list(answers), stop, []
        self.messages = self

    def create(self, **kw):
        from types import SimpleNamespace as NS
        self.bodies.append(kw["messages"][0]["content"])
        text = json.dumps({"sensitive": self.answers.pop(0)})
        return NS(stop_reason=self.stop, content=[NS(type="text", text=text)])


def test_claude_judge_chunks_with_context_and_keeps_in_chunk_labels():
    from splinter.privacy import claude_judge
    turns = [("owner", f"m{i}") for i in range(5)]
    # Second answer also names message 1, which is context there: it must be ignored.
    client = _FakeClient([[{"i": 1, "kinds": ["vice", "health"]}], [{"i": 1, "kinds": ["secret"]}, {"i": 3, "kinds": ["intimate"]}]])
    got = claude_judge(client, chunk=3, before=2, after=1)(turns)
    assert got == [(), ("health", "vice"), (), ("intimate",), ()]
    assert "[3] owner: m3" in client.bodies[1] and "[1] owner (context only, do not label): m1" in client.bodies[1]
    assert "[3] owner (context only, do not label): m3" in client.bodies[0]


def test_claude_judge_workers_label_every_chunk_in_place():
    from types import SimpleNamespace as NS

    from splinter.privacy import claude_judge

    class ByChunk:
        """Answers by the chunk named in the request, whatever order the requests arrive in."""

        def __init__(self):
            self.messages, self.calls = self, 0

        def create(self, **kw):
            self.calls += 1
            first = int(kw["messages"][0]["content"].split()[2])
            text = json.dumps({"sensitive": [{"i": first + 1, "kinds": ["secret"]}]})
            return NS(stop_reason="end_turn", content=[NS(type="text", text=text)])

    client = ByChunk()
    got = claude_judge(client, chunk=3, workers=4)([("owner", f"m{i}") for i in range(10)])
    assert client.calls == 4
    assert [n for n, k in enumerate(got) if k] == [1, 4, 7]
    assert all(k in ((), ("secret",)) for k in got)


def test_claude_judge_refuses_a_truncated_answer():
    from splinter.privacy import claude_judge
    with pytest.raises(RuntimeError):
        claude_judge(_FakeClient([[]], stop="max_tokens"))([("owner", "x")])


def test_pseudonyms_are_not_credentials():
    from splinter.privacy import Pseudonymiser
    from splinter.privacy.sensitive import looks_like_credential
    p = Pseudonymiser(b"k" * 32)
    names = [p.for_identity(f"contact:person {i}") for i in range(40)]
    assert not any(looks_like_credential(f"kal {n} bola tha") for n in names)
    assert not any(looks_like_credential(n) for n in names)
    assert looks_like_credential(f"{names[0]} ka password Xk9mPq2vL7")


def test_a_ticked_name_joins_a_known_person_only_when_it_can_mean_one():
    from splinter.privacy import with_ticked

    known = [Contact("Neha Verma"), Contact("Aru Sen"), Contact("Aru Das")]
    out = with_ticked(known, [Contact("neha", ("neh",)), Contact("aru"), Contact("zubi"), Contact("zubi", ("zub",))])
    assert out[0] == Contact("Neha Verma", ("neha", "neh"))
    assert out[1:3] == known[1:]  # two people are called Aru, so the line stays a person of its own
    assert out[3:] == [Contact("aru"), Contact("zubi", ("zub",))]


def test_finding_names_and_numbers_loads_and_downloads_no_language_model(monkeypatch):
    import spacy

    def refuse(*args, **kwargs):
        raise AssertionError(f"a language model was asked for: {args}")

    monkeypatch.setattr(spacy, "load", refuse)
    monkeypatch.setattr(spacy.cli, "download", refuse)
    found = Detector([Contact("Neha Verma")]).find("Neha Verma ka number +91 98765 43210, mail neha@example.com")
    assert [s.kind for s in found] == ["name", "phone", "email"]
