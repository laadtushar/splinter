"""Name proposals: whole-chat aggregation, the tick list, and feeding ticked names to the
Detector. The finder is a stub; names are invented."""

from splinter.privacy import Detector, propose_names, read_review, readable_names, write_review


def stub(table):
    """Flags each word of `table` with its score wherever it appears."""
    def find(text):
        return [(w, s) for w, s in table.items() if w in text.lower().split()]
    return find


CHAT = ["ravi bhai aaya?", "thike", "thike bhai", "ravi ne bola thike", "kal ravi se milna"]


def test_keeps_consistently_flagged_names_and_drops_one_off_filler():
    # "thike" appears 4 times but is flagged only when alone: 1/4 < min_rate
    def find(text):
        hits = [("ravi", 0.9)] if "ravi" in text else []
        return hits + ([("thike", 0.95)] if text == "thike" else [])
    got = propose_names(CHAT, find, min_rate=0.5)
    assert [c.text for c in got] == ["ravi"]
    assert (got[0].flagged, got[0].occurrences) == (3, 3)


def test_min_score_and_common_words_filter():
    find = stub({"ravi": 0.9, "kal": 0.95, "bhai": 0.4})
    assert [c.text for c in propose_names(CHAT, find, min_rate=0)] == ["kal", "ravi"]
    common = frozenset({"kal"})
    assert [c.text for c in propose_names(CHAT, find, min_rate=0, common=common)] == ["ravi"]


def test_ranked_by_score():
    find = stub({"ravi": 0.8, "kal": 0.95})
    assert [c.text for c in propose_names(CHAT, find, min_rate=0)] == ["kal", "ravi"]


def test_only_ticked_names_reach_the_detector(tmp_path):
    path = tmp_path / "review.md"
    write_review(propose_names(CHAT, stub({"ravi": 0.9, "kal": 0.95}), min_rate=0), path)
    text = path.read_text().replace("- [ ] ravi", "- [x] ravi, ravindra")
    path.write_text(text)
    people = read_review(path)
    assert [(p.handle, p.aliases) for p in people] == [("ravi", ("ravindra",))]
    spans = Detector(people).find("Ravi aur Ravindra kal aayenge")
    assert [(s.start, s.end, s.identity) for s in spans] == [(0, 4, "contact:ravi"), (9, 17, "contact:ravi")]


def test_a_known_person_who_is_still_readable_is_found():
    texts = ["Best,\nZubin\nRao", "Dear Zubin,", "Person-abcd2345 told Person-bcde2345", "will zubi come? Will ko bolo",
             "I will", "zubin, rao aur main"]
    got = {c.text: (c.flagged, c.occurrences) for c in readable_names(texts, ["Zubin Rao", "Will Smith", "Al", "Person", ""])}
    assert got.pop("person") == (2, 2)  # only because somebody is called that here
    assert got == {"zubin rao": (1, 2), "zubin": (1, 1), "will": (1, 3)}


def test_a_hidden_person_is_not_reported():
    from splinter.privacy import Pseudonymiser
    from splinter.privacy.detect import Contact
    from splinter.privacy.process import PrivacyReport, pseudonymise
    det, key = Detector([Contact("Zubin Rao")]), Pseudonymiser(b"k" * 32)
    texts = [pseudonymise(t, det, key, PrivacyReport()) for t in ("Best,\nZubin\nRao", "zubin aaya?", "linkedin.com/in/zubin-rao-1a2b")]
    assert readable_names(texts, ["Zubin Rao"]) == []
