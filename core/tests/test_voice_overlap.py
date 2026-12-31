"""The training text against the frozen test set (`voice/overlap.py`, pre-registration Amendment 2i item 5). Invented text only."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

from splinter.voice import overlap as ov


def item(item_id, text, relationship="friend", kind="style_pairwise"):
    return ov.TestItem(item_id, text, relationship, kind)


def test_case_spacing_unicode_form_and_pseudonyms_are_evened_out():
    assert ov.normalise("  HeY\tPerson-abcdefgh,\n see   you ") == "hey , see you"
    assert ov.normalise("ｆｕｌｌ ｗｉｄｔｈ Straße") == "full width strasse"
    got = ov.compare({"t": "Person-abcdefgh are you coming to the Lake today"},
                     [item("i", "are  you coming to the lake Person-qrstuvwx today")])
    assert got.removed == {"t"} and got.flagged == []


def test_five_words_are_removed_and_four_are_kept_and_counted():
    targets = {"four": "see you there then", "five": "see you there then okay"}
    got = ov.compare(targets, [item("a", "See you there then"), item("b", "see you there then OKAY")])
    assert got.removed == {"five"} and got.short_exact == {"four"}
    assert got.near == frozenset()  # "four" is too short to be near anything, and "five" has left


def _pair(extra: int) -> tuple[str, str]:
    """A five-word text whose n-grams are all distinct, and it with `extra` more distinct characters."""
    base = "ab cd ef gh ij"
    return base, base + "".join(chr(0x3B1 + k) for k in range(extra))


def test_a_reply_sent_again_inside_a_longer_message_is_near_and_a_short_message_inside_a_long_reply_is_not():
    reply = "we can meet near the old bridge at noon"
    longer = "forgot to say about tomorrow and the tickets, " + reply + ", bring the blue folder and your brother if he is free that day"
    assert len(ov.grams(reply) & ov.grams(longer)) / len(ov.grams(reply) | ov.grams(longer)) < 0.5
    assert ov.compare({"t": longer}, [item("i", reply)]).near == {("t", "i")}
    assert ov.compare({"t": reply}, [item("i", longer)]).near == frozenset()


def test_an_item_is_flagged_when_an_earlier_record_already_holds_its_text_and_not_for_a_later_one():
    at, reply = datetime(2026, 5, 1, tzinfo=timezone.utc), "we can meet near the old bridge at noon"
    of = ov.TestItem("i", reply, "friend", "style_pairwise", at)
    for text in (reply, reply + " ok", "so about tomorrow and the tickets and the rest of it, " + reply):
        assert ov.earlier_copies({"r": (at - timedelta(days=1), text)}, [of]) == ["i"]
        assert ov.earlier_copies({"r": (at, text)}, [of]) == []  # itself, or a paragraph of the same document
    assert ov.earlier_copies({"r": (at - timedelta(days=1), "see you there then")}, [ov.TestItem("i", "see you there then", "friend", "k", at)]) == []


def test_near_is_a_jaccard_of_a_half_or_more():
    text, longer = _pair(len(ov.grams("ab cd ef gh ij")))
    assert len(ov.grams(longer)) == 2 * len(ov.grams(text))  # exactly 0.5
    got = ov.compare({"t": text}, [item("i", longer)])
    assert got.near == {("t", "i")} and got.flagged == ["i"] and got.removed == frozenset()
    text, longer = _pair(len(ov.grams("ab cd ef gh ij")) + 1)  # just below
    assert ov.compare({"t": text}, [item("i", longer)]).near == frozenset()


def test_an_item_with_only_an_exact_match_is_not_flagged_and_one_that_also_has_a_near_one_is():
    reply = "we can meet near the old bridge at noon"
    assert ov.compare({"same": reply}, [item("i", reply)]).flagged == []
    got = ov.compare({"same": reply, "near": reply + " ok"}, [item("i", reply)])
    assert got.removed == {"same"} and got.near == {("near", "i")} and got.flagged == ["i"]


def test_a_removed_target_flags_no_other_item():
    reply = "we can meet near the old bridge at noon"
    assert ov.compare({"t": reply}, [item("a", reply), item("b", reply + " ok")]).flagged == []


def test_hinglish_and_devanagari_words_are_whitespace_tokens():
    four, five = "मैं नहीं आऊँगी आज", "मैं आज घर नहीं आऊँगी"
    got = ov.compare({"four": four, "five": five, "hi": "Haan yaar kal pakka milte hain"},
                     [item("a", four), item("b", five), item("c", "haan yaar kal pakka milte hai")])
    assert got.short_exact == {"four"} and got.removed == {"five"}  # `\w+` would count far more than four words in the first
    assert got.near == {("hi", "c")}


def test_the_prefix_filter_finds_what_comparing_every_pair_finds():
    rng = random.Random(3)
    words = ["kal", "aaj", "chai", "lake", "milte", "hain", "station", "ok"]
    text = lambda: " ".join(rng.choice(words) for _ in range(rng.randint(3, 8)))  # noqa: E731
    targets, items = {f"t{k}": text() for k in range(300)}, [item(f"i{k}", text()) for k in range(80)]
    got = ov.compare(targets, items)
    want = set()
    for t, a in targets.items():
        for it in items:
            if t not in got.removed and a != it.text and min(len(a.split()), len(it.text.split())) >= 5:
                x, y = ov.grams(a), ov.grams(it.text)
                if len(x & y) / len(x | y) >= 0.5 or len(x & y) / len(y) >= 0.8:
                    want.add((t, it.item_id))
    assert want and got.near == want
    assert ov.compare(dict(reversed(targets.items())), items[::-1]) == got


def test_counts_hold_bands_classes_and_kinds_and_no_text():
    reply = "we can meet near the old bridge at noon"
    targets = {"same": reply, "near": reply + " ok", "short": "haan"}
    items = [item("a", reply, "work", "style_topic"), item("b", "haan")]
    c = ov.compare(targets, items)
    got = ov.counts(targets, items, c)
    assert got["targets_compared"] == {"n": 3, "by_words": {"1-4": 1, "5-9": 1, "10-19": 1, "20+": 0}}
    assert got["removed"]["by_words"]["5-9"] == 1 and got["short_exact_kept"]["by_words"]["1-4"] == 1
    assert got["near_pairs"]["by_words"]["10-19"] == 1
    assert got["flagged_items"] == {"n": 1, "by_words": {"1-4": 0, "5-9": 1, "10-19": 0, "20+": 0},
                                    "by_relationship_class": {"work": 1}, "by_kind": {"style_topic": 1}}
    assert got["items_with_an_earlier_copy"]["n"] == 0
    assert ov.counts(targets, items, c, ["b"])["flagged_items"]["n"] == 2
    assert "bridge" not in str(got)


def test_of_a_text_sent_several_times_only_the_first_is_kept():
    letter = "Hi {}, I got an offer to study at the {} and would like to ask you a few questions about the course"
    sent = [("first", letter.format("Person-abcdefgh", "University of Leeds")),
            ("again", letter.format("Person-qrstuvwx", "University of  LEEDS")),  # another name and spacing: the same text
            ("near", letter.format("Person-abcdefgh", "University of Bath")),  # one word changed
            ("other", "Hi Person-abcdefgh, are you free on Sunday to look at the flat with me and my brother"),
            ("ok1", "ok see you there"), ("ok2", "ok see you there"), ("ok3", "Ok see you there")]  # short: as often as they were sent
    assert ov.repeated(sent) == {"again", "near"}
    assert ov.repeated(sent[1:]) == {"near"}  # the first that is there stays, whichever it is
    assert ov.repeated([]) == frozenset()


def test_a_repeat_is_a_jaccard_of_four_fifths_or_more_with_a_text_that_stays():
    base = "ab cd ef gh ij kl mn op"  # 19 distinct grams
    assert len(ov.grams(base)) == 19
    four, five = base + "αβγδ", base + "αβγδε"  # 19 of 23 and 19 of 24 grams shared: .83 and .79
    assert ov.repeated([("a", base), ("b", four)]) == {"b"} and ov.repeated([("a", base), ("b", five)]) == frozenset()
    chain = [("a", base), ("b", four), ("c", four + "εζηθ")]  # c is near b (.85), which left, and not near a (.70)
    assert ov.repeated(chain) == {"b"}


def test_the_repeats_found_are_those_of_comparing_every_pair():
    rng = random.Random(3)
    words = "we can meet near the old bridge at noon bring your blue folder please call me when train leaves tomorrow".split()
    texts = [" ".join(rng.choices(words, k=rng.randint(3, 12))) for _ in range(120)]
    for n in range(120, 260):
        w = texts[rng.randrange(120)].split()
        w[rng.randrange(len(w))] = rng.choice(words)
        texts.append(" ".join(w))
    stay, again = [], set()
    for n, t in enumerate(texts):
        g = ov.grams(t)
        if len(t.split()) < ov.MIN_WORDS:
            continue
        if any(len(g & h) / len(g | h) >= ov.REPEAT for h in stay):
            again.add(n)
        else:
            stay.append(g)
    assert ov.repeated(list(enumerate(texts))) == again and 20 < len(again) < 140
