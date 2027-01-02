"""Rating trials and their scorer: the builder's registered counts and balance, the blind/key split, the key's hash check, the tests on a hand
example, and a synthetic dry run (a planted effect is recovered; a null data set rarely passes). Synthetic data only: every text is invented."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from splinter.eval import mixed_model, opinions
from splinter.eval import rating_score as rs
from splinter.eval import rating_trials as rt
from splinter.eval.testset import canonical_bytes, manifest_hash
from file_modes import owner_only

ARMS = ("A0", "A0o", "A1", "A2", "A3", "A3o")
AS_OF = "2026-12-01T09:00:00+00:00"
REL = ("friend_one_to_one", "friend_group", "professional")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_world(threads: dict[str, int], *, opinion: int = 60, skip: dict | None = None):
    """threads: thread -> number of style items. Returns (arms, texts, thread_of, answers, manifest) with all six arms replying to every
    style item and A0, A2, A3 to every opinion item. skip: {(arm, item_id)} replies left out."""
    skip = skip or {}
    items, texts, thread_of = [], {}, {}
    manifest = {"seed": 1, "items": []}
    for th, n in threads.items():
        for i in range(n):
            rec = f"rec-{th}-{i:03d}"
            texts[rec], thread_of[rec] = f"real reply {th} {i}", th
            manifest["items"].append({"kind": "style_pairwise", "record_ids": [rec], "context_ids": []})
            items.append((f"manifest:{len(items)}", rec, th, REL[i % 3]))
    msha = manifest_hash(manifest)
    arms = {a: {} for a in ARMS}
    for item, rec, th, rel in items:
        for a in ARMS:
            if (a, item) in skip:
                continue
            arms[a][item] = {"item_id": item, "arm": a, "manifest_sha256": msha, "kind": "style_pairwise", "record_ids": [rec], "relationship": rel,
                             "prompt_message": f"prompt {item}", "reply_text": f"{a} reply {item}", "evidence_lines": [], "claim_checks": [],
                             "guard_outcome": "dodged" if (a == "A3" and item.endswith("7")) else "ok"} | generator(a) | reader(a, "friend")
    om, om_sha = opinion_manifest(opinion)
    answers = {}
    for k in range(opinion):
        item = opinions.item_id(f"opinion prompt {k}")
        answers[item] = f"real opinion {k}"
        for a in ("A0", "A2", "A3"):
            arms[a][item] = {"item_id": item, "arm": a, "manifest_sha256": msha, "kind": "opinion", "record_ids": [], "relationship": None,
                             "prompt_message": f"opinion prompt {k}", "reply_text": f"{a} opinion {k}", "evidence_lines": [], "claim_checks": [],
                             "as_of": AS_OF, "opinion_manifest_sha256": om_sha} | generator(a) | reader(a, "anyone")
    return arms, texts, thread_of, answers, manifest, msha


def generator(arm: str) -> dict:
    """A3 and A1 are one local model and adapter (Amendment 2e): `build` refuses their rows otherwise."""
    return {"generator": {"model_id": "local:synthetic+lora", "adapter_sha256": "ad" * 32, "seed": 7}} if arm in ("A3", "A1") else {}


def reader(arm: str, who: str) -> dict:
    """What `replay run --roster` puts on a row of the arms that read Records."""
    return {"reader": who} if arm in ("A2", "A3", "A3o") else {}


def opinion_manifest(n: int = 60):
    m, _ = opinions.build_manifest([{"prompt": f"opinion prompt {k}", "answer": f"real opinion {k}"} for k in range(n)], AS_OF, count=n)
    return m, manifest_hash(m)


def plan(arms: dict, thread_of: dict, roster_rows, *, seed: int, h4_pairs: int = 20):
    """The assignment `rating_trials assign` would make over the made world's style items."""
    style = {i: {"thread": thread_of[r["record_ids"][0]], "stratum": r["relationship"], "prompt": r["prompt_message"],
                 "real": f"real reply {i}", "record_id": r["record_ids"][0], "top_up": False, "replay": {"item_id": i}}
             for i, r in arms["A0"].items() if r["kind"] == "style_pairwise"}
    return rt.assign(style, roster_rows, seed=seed, h4_pairs=h4_pairs)


def build(arms, texts, thread_of, answers, roster_rows, *, seed: int, **kw):
    return rt.build(arms, texts, answers, roster_rows, plan(arms, thread_of, roster_rows, seed=seed), seed=seed, **kw)


def roster(n_grantees: int, n_strangers: int, per_thread: dict | None = None):
    return ([{"rater_id": f"g{i}", "group": "grantee", "threads": [f"th{i}"]} for i in range(n_grantees)]
            + [{"rater_id": f"s{i}", "group": "stranger", "threads": []} for i in range(n_strangers)])


@pytest.fixture(scope="module")
def built():
    arms, texts, thread_of, answers, manifest, msha = make_world({f"th{i}": 250 for i in range(9)})
    key, files, counts = build(arms, texts, thread_of, answers, roster(9, 6), seed=20261221)
    return {"arms": arms, "texts": texts, "thread_of": thread_of, "answers": answers, "key": key, "files": files, "counts": counts}


def key_rows(key: bytes):
    return [json.loads(x) for x in key.decode().splitlines()]


# --- the builder -------------------------------------------------------------------------------------------------------

def test_the_roster_takes_the_runbooks_example_and_refuses_a_line_the_study_could_not_use():
    text = (Path(__file__).parents[2] / "docs" / "runbooks" / "freeze-day.md").read_text(encoding="utf-8")
    example = re.search(r"^```json\n(\{\"rater_id\".*?)^```", text, flags=re.S | re.M).group(1)
    assert [(r["rater_id"], r["group"], len(r["threads"])) for r in rt.load_roster(example.encode())] == [
        ("g1", "grantee", 1), ("g2", "grantee", 2), ("s1", "stranger", 0)]
    good = {"rater_id": "g1", "group": "grantee", "threads": ["Person-aaaaaaaa"]}
    for bad, why in (({"rater_id": "Zara Quill"}, "rater_id"), ({"group": "friend"}, "group"), ({"threads": []}, "non-empty threads"),
                     ({"threads": "Person-aaaaaaaa"}, "non-empty threads"), ({"group": "stranger"}, "a stranger has no threads"),
                     ({"name": "Zara Quill"}, "besides rater_id, group and threads")):
        with pytest.raises(rt.RatingTrialError, match=why) as e:
            rt.load_roster(json.dumps(good | bad).encode())
        assert "Zara" not in str(e.value)  # a name in the file is not printed
    with pytest.raises(rt.RatingTrialError, match="line 2: rater_id missing, repeated"):
        rt.load_roster((json.dumps(good) + "\n" + json.dumps(good)).encode())
    with pytest.raises(rt.RatingTrialError, match="empty"):
        rt.load_roster(b"\n")


def test_registered_counts_distinct_prompts_and_own_conversation(built):
    rows = key_rows(built["key"])
    for rid in (f"g{i}" for i in range(9)):
        mine = [r for r in rows if r.get("type") == "trial" and r["rater_id"] == rid]
        style = Counter(r["arm"] for r in mine if r["task"] == "style")
        assert style == Counter(A0=50, A3=50, A1=30, A2=30, A3o=30, A0o=30)
        assert sum(r["task"] == "h4" for r in mine) == 20
        assert Counter(r["arm"] for r in mine if r["task"] == "opinion") == Counter(A0=30, A3=30)
        items = [r["item_id"] for r in mine]
        assert len(items) == len(set(items)) == 220 + 20 + 60  # no prompt twice for the rater
        assert all(i.startswith("opinion:") or built["thread_of"][built["arms"]["A3"][i]["record_ids"][0]] == f"th{rid[1:]}" for i in items)
    for rid in (f"s{i}" for i in range(6)):
        mine = [r for r in rows if r.get("type") == "trial" and r["rater_id"] == rid]
        assert {r["task"] for r in mine} == {"opinion"} and len(mine) == 60  # strangers: Owner-written prompts only
    pools = [r for r in rows if r.get("type") == "pool" and r["rater_id"] == "s0"]
    assert len(pools) == 60 and all(sorted(p["options"].values()) == ["A0", "A2", "A3", "real"] for p in pools)


def test_sides_balanced_within_rater_and_arm_and_strata_spread(built):
    rows = [r for r in key_rows(built["key"]) if r.get("type") == "trial"]
    by = defaultdict(list)
    for r in rows:
        by[(r["rater_id"], r["task"], r["arm"])].append(r["a3_side"] if r["task"] == "h4" else r["real_side"])
    for k, sides in by.items():
        assert abs(sides.count("left") - sides.count("right")) <= 1, k
    for rid in ("g0", "g4"):
        cell = Counter((r["stratum"], r["arm"]) for r in rows if r["rater_id"] == rid and r["task"] != "opinion")
        strata = Counter(r["stratum"] for r in rows if r["rater_id"] == rid and r["task"] != "opinion")
        arm_n = Counter(r["arm"] for r in rows if r["rater_id"] == rid and r["task"] != "opinion")
        total = sum(strata.values())
        for (s, a), n in cell.items():
            assert abs(n - arm_n[a] * strata[s] / total) <= 3, (s, a)


def test_blind_files_carry_no_arm_and_the_key_hash(built):
    key_sha = sha(built["key"])
    words = ("A0", "A1", "A2", "A3", "real_side", "arm", "stratum", "item_id", "seed")
    for rid, data in built["files"].items():
        text = data.decode()
        header = json.loads(text.splitlines()[0])
        assert header["key_sha256"] == key_sha and header["rater_id"] == rid
        body = "\n".join(text.splitlines()[1:])
        for t in json.loads("[" + ",".join(text.splitlines()[1:]) + "]"):
            assert set(t) <= {"type", "trial_id", "session", "position", "question", "prompt", "left", "right", "pool_id", "options"}
        assert '"arm"' not in body and "real_side" not in body and "a3_side" not in body
    assert b"seed" in built["key"] and all(b"seed" not in d for d in built["files"].values())
    assert words  # the key alone names the arm


def test_deterministic_and_seed_changes_it():
    w = make_world({"th0": 250})
    a = build(w[0], w[1], w[2], w[3], roster(1, 0), seed=1)
    b = build(w[0], w[1], w[2], w[3], roster(1, 0), seed=1)
    c = build(w[0], w[1], w[2], w[3], roster(1, 0), seed=2)
    assert a[0] == b[0] and a[1] == b[1] and a[0] != c[0]


# --- a short Grantee (Amendment 1y) --------------------------------------------------------------------------------

def test_the_allocation_is_exact_for_every_n():
    full = {"A0": 50, "A3": 50, "A1": 30, "A2": 30, "A3o": 30, "A0o": 30, "H4": 20}
    before = dict.fromkeys(full, 0)
    for n in range(241):
        got = rt.allocation(n)
        assert list(got) == list(full) and sum(got.values()) == n and all(0 <= got[a] <= full[a] for a in full), n
        assert got == rt.allocation(n)
        if n >= 150:  # only A0o, A1 and A2 are short, evenly (equal sizes)
            assert all(got[a] == full[a] for a in ("A0", "A3", "A3o", "H4")) and max(got["A0o"], got["A1"], got["A2"]) - min(got["A0o"], got["A1"], got["A2"]) <= 1, n
        elif n >= 100:  # then A3o and the H4 pairs, pro rata 30:20
            assert got["A0"] == got["A3"] == 50 and got["A0o"] == got["A1"] == got["A2"] == 0 and abs(got["A3o"] - (n - 100) * 0.6) < 1, n
        else:  # only A0 and A3, equally
            assert got["A0"] + got["A3"] == n and abs(got["A0"] - got["A3"]) <= 1 and got["A0"] >= got["A3"], n
        assert all(got[a] >= before[a] - (1 if a in ("A0", "A3") else 0) for a in full), n
        before = got
    assert rt.allocation(10_000) == rt.allocation(240) == full
    table = {n: list(rt.allocation(n).values()) for n in (240, 180, 140, 100, 80)}
    assert table == {240: [50, 50, 30, 30, 30, 30, 20], 180: [50, 50, 10, 10, 30, 10, 20], 140: [50, 50, 0, 0, 24, 0, 16],
                     100: [50, 50, 0, 0, 0, 0, 0], 80: [40, 40, 0, 0, 0, 0, 0]}


def test_a_short_grantee_gets_the_allocation_and_is_not_dropped():
    w = make_world({"th0": 180, "th1": 3})
    key, _, counts = build(w[0], w[1], w[2], w[3], roster(2, 0), seed=1)
    for rid, n in (("g0", 180), ("g1", 3)):
        mine = [r for r in key_rows(key) if r.get("type") == "trial" and r["rater_id"] == rid and r["task"] != "opinion"]
        got = Counter("H4" if r["task"] == "h4" else r["arm"] for r in mine)
        assert got == Counter({a: k for a, k in rt.allocation(n).items() if k}) and len({r["item_id"] for r in mine}) == n
    assert counts["lost"] == {} and counts["trials_per_rater"] == {"g0": 240, "g1": 63}
    w = make_world({"th0": 250}, opinion=59)
    with pytest.raises(rt.RatingTrialError, match="59 usable opinion"):
        build(w[0], w[1], w[2], w[3], roster(1, 0), seed=1)


def test_an_unusable_reply_loses_that_trial_only():
    w = make_world({"th0": 250})
    assigned = plan(w[0], w[2], roster(1, 0), seed=5)
    a1 = next(a["item_id"] for a in assigned if a["arm"] == "A1")
    h4 = next(a["item_id"] for a in assigned if a["arm"] == "H4")
    other = next(a["item_id"] for a in assigned if a["arm"] == "A0")
    before = rt.build(w[0], w[1], w[3], roster(1, 0), assigned, seed=5)[0]
    w[0]["A1"][a1]["reply_text"] = ""
    w[0]["A2"][h4]["guard_outcome"] = "paused"
    w[0]["A3"][other]["reply_text"] = ""  # an arm the item is not assigned to: no effect
    key, _, counts = rt.build(w[0], w[1], w[3], roster(1, 0), assigned, seed=5)
    assert counts["lost"] == {"g0": {"A1": 1, "H4": 1}} and key_rows(key)[0]["lost"] == counts["lost"]
    items = lambda k: {r["item_id"] for r in key_rows(k) if r.get("type") == "trial"}  # noqa: E731
    assert items(before) - items(key) == {a1, h4} and not items(key) - items(before)
    del w[0]["A1"][a1]  # no reply row at all: the replay did not finish
    with pytest.raises(rt.RatingTrialError, match="--accept-missing.*A1 1"):
        rt.build(w[0], w[1], w[3], roster(1, 0), assigned, seed=5)
    assert rt.build(w[0], w[1], w[3], roster(1, 0), assigned, seed=5, accept_missing=True)[2]["lost"] == counts["lost"]


def test_a_prompt_several_items_share_is_used_once():
    # the Owner answered one message with three: three items, one prompt (case and spacing apart)
    w = make_world({"th0": 250})
    for arm in ARMS:
        for n, text in ((3, "Same prompt"), (4, "same  prompt"), (5, "same prompt ")):
            w[0][arm][f"manifest:{n}"]["prompt_message"] = text
    drawn = set()
    for seed in range(12):
        _, files, _ = build(w[0], w[1], w[2], w[3], roster(1, 0), seed=seed)
        prompts = [rt.prompt_key(r["prompt"]) for r in key_rows(files["g0"]) if r["type"] == "trial"]
        assert len(prompts) == len(set(prompts)) == 300
        items = rt.one_per_prompt({f"i{n}": {"prompt": "p"} for n in range(3)}, rt._rng(seed, "g0", "prompt"))
        drawn |= set(items)
        assert len(items) == 1
    assert drawn == {"i0", "i1", "i2"}  # any of them can be the one
    w = make_world({"th0": 241})
    for arm in ARMS:
        for n in (3, 4, 5):
            w[0][arm][f"manifest:{n}"]["prompt_message"] = "same prompt"
    assert sum(a["arm"] != "" for a in plan(w[0], w[2], roster(1, 0), seed=1)) == 239


# --- what a rater may be shown -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["ask Person-abcdefgh", "ask person_ABCDEFGH", "ring <phone>", "write <email>", "at <address>",
                                  "pin <password removed>"])
def test_a_hidden_name_code_or_a_placeholder_is_not_showable(text):
    assert not rt.showable("a prompt", text) and not rt.showable(text, "a reply")
    assert rt.showable("a prompt", "a reply about a person-to-person call")


def test_an_item_that_is_not_showable_is_assigned_to_nobody():
    style = {f"i{n}": {"thread": "th0", "stratum": "s", "prompt": f"prompt {n}", "real": f"reply {n}", "record_id": f"r{n}", "top_up": False}
             for n in range(6)}
    style["i0"]["prompt"], style["i1"]["real"] = "ask Person-abcdefgh", "ring <phone>"
    assert {r["item_id"] for r in rt.assign(style, roster(1, 0), seed=1)} == {"i2", "i3", "i4", "i5"}


@pytest.mark.parametrize("arm, row", [("A3", "friend"), ("A2", "friend"), ("A3o", "friend"), ("A3", "opinion"), ("A2", "opinion")])
def test_a_reply_written_with_the_owners_full_access_is_refused(arm, row):
    w = make_world({"th0": 250})
    assigned = plan(w[0], w[2], roster(1, 0), seed=5)
    if row == "friend":
        item = next(a["item_id"] for a in assigned if arm in (a["arm"], *(("A3", "A2") if a["arm"] == "H4" else ())))
    else:
        item = next(i for i, r in w[0][arm].items() if r["kind"] == "opinion")
    for wrong in (None, "anyone" if row == "friend" else "friend"):
        w[0][arm][item]["reader"] = wrong
        with pytest.raises(rt.RatingTrialError, match=f"the {arm} reply was not written for reader"):
            rt.build(w[0], w[1], w[3], roster(1, 0), assigned, seed=5)


def test_a_reply_with_a_placeholder_or_the_friends_own_code_is_not_shown_and_counts_as_given_away():
    w = make_world({"th0": 250})
    assigned = plan(w[0], w[2], roster(1, 0), seed=5)
    a1 = next(a["item_id"] for a in assigned if a["arm"] == "A1")
    w[0]["A1"][a1]["reply_text"] = "call <phone>"
    a3 = next(a["item_id"] for a in assigned if a["arm"] == "A3")
    h4 = next(a["item_id"] for a in assigned if a["arm"] == "H4")
    w[0]["A3"][h4]["reply_text"] = "call <phone>"  # no real reply to choose in an H4 pair: it is lost, not spotted
    w[0]["A3"][a3]["reply_text"] = "haan Person-abcdefgh"  # the replay keeps the friend's Pseudonym: no real reply shown names them either
    op = opinions.item_id("opinion prompt 3")
    w[0]["A2"][op]["reply_text"] = "write to <email>"  # no forced-choice trial shows A2: only the ranking pool is lost
    w[0]["A3"][opinions.item_id("opinion prompt 4")]["reply_text"] = "at <address>"
    key, files, counts = rt.build(w[0], w[1], w[3], roster(1, 1), assigned, seed=5)
    lost, away = counts["lost"]["g0"], [r for r in key_rows(key) if r.get("type") == "given_away"]
    assert lost == {"H4:not_showable": 1, "ranking:not_showable": 2} and counts["lost"]["s0"]["ranking:not_showable"] == 2
    assert {(r["task"], r["arm"], r["item_id"]) for r in away if r["rater_id"] == "g0" and r["task"] == "style"} == {("style", "A1", a1), ("style", "A3", a3)}
    assert counts["given_away"]["g0"]["style/A1"] == counts["given_away"]["g0"]["style/A3"] == 1
    assert all(r["arm"] == "A3" and r["item_id"] == opinions.item_id("opinion prompt 4") for r in away if r["task"] == "opinion")
    assert all(json.loads(d.decode().splitlines()[0])["pools"] == 58 for d in files.values())
    assert not any(p in d.decode() for d in files.values() for p in ("<phone>", "<email>", "<address>", "abcdefgh"))
    assert not {a1, a3} & {r["item_id"] for r in key_rows(key) if r.get("type") == "trial"}


@pytest.mark.parametrize("change", ["real", "prompt", "opinion_answer", "opinion_prompt"])
def test_a_code_or_placeholder_anywhere_a_rater_would_see_it_refuses_the_build(change):
    w = make_world({"th0": 250})
    assigned = plan(w[0], w[2], roster(1, 0), seed=5)
    a = next(a for a in assigned if a["arm"] == "A1")
    opinion = next(iter(w[3]))
    if change == "real":
        w[1][a["record_id"]] = "ring <phone>"
    elif change == "prompt":
        a["prompt"] = w[0]["A1"][a["item_id"]]["prompt_message"] = "ask Person-abcdefgh"
    elif change == "opinion_answer":
        w[3][opinion] = "ask Person-abcdefgh"
    else:
        for arm in ("A0", "A2", "A3"):
            w[0][arm][opinion]["prompt_message"] = "at <address>"
    with pytest.raises(rt.RatingTrialError, match="hidden-name code or a placeholder") as e:
        rt.build(w[0], w[1], w[3], roster(1, 0), assigned, seed=5)
    assert "abcdefgh" not in str(e.value)


def test_cli_assign_then_build_never_overwrites_and_keeps_the_key_apart(tmp_path, capsys):
    arms, texts, thread_of, answers, manifest, msha = make_world({"th0": 250})
    d = tmp_path / "in"
    d.mkdir()
    (d / "m.json").write_text(json.dumps(manifest))
    records = []
    for n, (r, t) in enumerate(texts.items()):  # each reply follows a Counterpart message, `prompt manifest:<n>`
        records += [{"content_hash": f"cp-{n}", "text": f"prompt manifest:{n}", "thread": thread_of[r], "order": 2 * n, "author": "Person-x"},
                    {"content_hash": r, "text": t, "thread": thread_of[r], "order": 2 * n + 1, "author": "owner", "event_date": AS_OF}]
    (d / "rec.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (d / "roster.jsonl").write_text(json.dumps(roster(1, 1)[0]) + "\n" + json.dumps(roster(1, 1)[1]) + "\n")
    (d / "ans.jsonl").write_text("".join(json.dumps({"item_id": i, "real_answer": a}) + "\n" for i, a in answers.items()))
    om, om_sha = opinion_manifest()
    common = ["--manifest", d / "m.json", "--expect-sha256", msha, "--records", d / "rec.jsonl", "--roster", d / "roster.jsonl"]
    assign = [str(x) for x in ["assign", *common, "--out-dir", tmp_path / "assignment"]]
    assert rt.main(assign) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed)["allocation"]["g0"] == rt.allocation(240) and json.loads(printed)["not_showable"] == {"g0": 0}
    assert not any(w in printed for w in ("prompt manifest", "real reply", "th0", "manifest:"))
    made = {p.name: p for p in (tmp_path / "assignment").iterdir()}
    # no top-up in this manifest: the arms that answered the whole sample need no items file
    assert set(made) == {"assignment.jsonl", "items_A0o.jsonl", "items_A1.jsonl"} and len(made["items_A1.jsonl"].read_text().splitlines()) == 30
    assert all(owner_only(p) for p in made.values())
    assert rt.main(assign) == 2 and "never overwritten" in capsys.readouterr().err
    (d / "om.json").write_bytes(canonical_bytes(om))
    args = ["build", "--opinion-manifest", d / "om.json", "--expect-opinion-sha256", om_sha, *common,
            "--assignment", tmp_path / "assignment" / "assignment.jsonl",
            "--opinion-answers", d / "ans.jsonl", "--out-dir", tmp_path / "trials", "--key-out", tmp_path / "key" / "k.jsonl"]
    for a in ARMS:  # an arm's style and opinion replies are two files, as `replay run` writes them
        for name, opinion in ((f"r_{a}", False), (f"r_opinion_{a}", True)):
            rows = [r for r in arms[a].values() if (r["kind"] == "opinion") == opinion]
            if rows:
                p = d / f"{name}.jsonl"
                p.write_text("".join(json.dumps(r) + "\n" for r in rows))
                args += ["--results", f"{a}={p}"]
    assert rt.main([str(x) for x in args]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["key_sha256"] == sha((tmp_path / "key" / "k.jsonl").read_bytes())
    head = json.loads((tmp_path / "key" / "k.jsonl").read_text().splitlines()[0])
    hashes = head["provenance"]["inputs_sha256"]
    assert hashes["results_A0"] == sha((d / "r_A0.jsonl").read_bytes()) and hashes["results_A0_2"] == sha((d / "r_opinion_A0.jsonl").read_bytes())
    assert hashes["opinion_manifest"] == om_sha and report["opinion_items_usable"] == 60 and report["lost"] == {}
    assert hashes["assignment"] == sha(made["assignment.jsonl"].read_bytes())
    seed = json.loads((tmp_path / "key" / "k.jsonl").read_text().splitlines()[0])["seed"]
    assert "seed" not in report and str(seed) not in json.dumps(report)  # with the seed and the replies anyone could rebuild the key
    assert not list((tmp_path / "trials").glob("k.jsonl"))
    assert owner_only(tmp_path / "key" / "k.jsonl")
    assert rt.main([str(x) for x in args]) == 2  # never overwrites
    bad = [str(x) for x in args]
    bad[bad.index("--key-out") + 1] = str(tmp_path / "trials" / "k.jsonl")
    bad[bad.index("--out-dir") + 1] = str(tmp_path / "t2")
    bad[bad.index("--key-out") + 1] = str(tmp_path / "t2" / "k.jsonl")
    assert rt.main(bad) == 2 and "outside the trial directory" in capsys.readouterr().err
    def refused(change, why, name):
        argv = [str(x) for x in args]
        argv[argv.index("--out-dir") + 1] = str(tmp_path / f"t-{name}")
        argv[argv.index("--key-out") + 1] = str(tmp_path / f"k-{name}.jsonl")
        change(argv)
        assert rt.main(argv) == 2
        err = capsys.readouterr().err
        assert why in err and "real opinion" not in err and not (tmp_path / f"t-{name}").exists()

    refused(lambda a: a.extend(["--results", f"A0={d / 'r_opinion_A0.jsonl'}"]), "two files hold the same item", "twice")
    refused(lambda a: a.extend(["--results", "A0"]), "takes ARM=PATH", "spec")
    refused(lambda a: a.extend(["--results", f"A1o={d / 'r_A1.jsonl'}"]), "arm A1o has no rating trials", "a1o")
    a1 = (d / "r_A1.jsonl").read_text()
    (d / "r_A1.jsonl").write_text(a1.replace("ad" * 32, "be" * 32))
    refused(lambda a: None, "generated differently", "adapter")
    (d / "r_A1.jsonl").write_text(a1)
    (d / "roster2.jsonl").write_text((d / "roster.jsonl").read_text() + "\n")
    refused(lambda a: a.__setitem__(a.index("--roster") + 1, str(d / "roster2.jsonl")), "assignment is of another", "roster")
    (d / "ans2.jsonl").write_text((d / "ans.jsonl").read_text().replace("real opinion 7", "real opinion edited"))
    refused(lambda a: a.__setitem__(a.index("--opinion-answers") + 1, str(d / "ans2.jsonl")), "not the one the manifest sealed", "edited")
    (d / "ans3.jsonl").write_text("".join((d / "ans.jsonl").read_text().splitlines(True)[1:]))
    refused(lambda a: a.__setitem__(a.index("--opinion-answers") + 1, str(d / "ans3.jsonl")), "not for exactly", "missing")
    refused(lambda a: a.__setitem__(a.index("--expect-opinion-sha256") + 1, "0" * 64), "refusing to run", "sha")
    original = (d / "r_opinion_A2.jsonl").read_text()
    for name, change in (("manifest", (om_sha, "0" * 64)), ("asof", (AS_OF, "2026-12-02T09:00:00+00:00")),
                         ("prompt", ("opinion prompt 3\"", "opinion prompt changed\""))):
        (d / "r_opinion_A2.jsonl").write_text(original.replace(*change))
        refused(lambda a: None, "not one of this opinion manifest", name)
    (d / "r_opinion_A2.jsonl").write_text(original)
    wrong = [str(x) for x in args]
    wrong[wrong.index("--expect-sha256") + 1] = "0" * 64
    wrong[wrong.index("--out-dir") + 1] = str(tmp_path / "t3")
    wrong[wrong.index("--key-out") + 1] = str(tmp_path / "k3.jsonl")
    assert rt.main(wrong) == 2


# --- the statistics ----------------------------------------------------------------------------------------------------

def test_t_distribution_against_scipy():
    st = pytest.importorskip("scipy.stats")
    for df in (1, 2, 5, 8, 30, 12.7):
        for t in (-3.1, -0.4, 0.0, 0.9, 2.3, 7.0):
            assert rs.t_sf(t, df) == pytest.approx(st.t.sf(t, df), abs=1e-9)
        for q in (0.01, 0.05, 0.5, 0.95, 0.975):
            assert rs.t_ppf(q, df) == pytest.approx(st.t.ppf(q, df), abs=1e-6)
    a, b = [0.7, 0.65, 0.8, 0.6, 0.72], [0.5, 0.55, 0.45, 0.6]
    w = rs.welch_t(a, b)
    ref = st.ttest_ind(a, b, equal_var=False)
    assert w["t"] == pytest.approx(ref.statistic) and w["p"] == pytest.approx(ref.pvalue, abs=1e-9)
    p = rs.paired_t([0.8, 0.7, 0.75, 0.9], [0.6, 0.65, 0.7, 0.7], "greater")
    assert p["p"] == pytest.approx(st.ttest_rel([0.8, 0.7, 0.75, 0.9], [0.6, 0.65, 0.7, 0.7], alternative="greater").pvalue, abs=1e-9)
    xs = [0.52, 0.48, 0.55, 0.47, 0.51, 0.5, 0.53, 0.49, 0.46]
    t = rs.tost(xs)
    lo = st.ttest_1samp(xs, 0.4, alternative="greater").pvalue
    hi = st.ttest_1samp(xs, 0.6, alternative="less").pvalue
    assert t["p"] == pytest.approx(max(lo, hi), abs=1e-9) and t["equivalent"]
    assert not rs.tost([0.7, 0.72, 0.68, 0.75])["equivalent"]


def test_auc_dprime_holm():
    assert rs.auc([2, 3], [1, 2]) == pytest.approx((1 + 1 + 0.5 + 1) / 4)
    assert rs.auc([1], []) is None
    assert rs.dprime(50, 100) == pytest.approx(0.0) and rs.dprime(100, 100) < 5
    out = rs.holm_family({"H1": 0.01, "H2a": 0.02, "H3a": 0.03, "H5": 0.04}, "primary")
    assert out["adjusted"] == {"H1": 0.04, "H2a": 0.06, "H3a": 0.06, "H5": 0.06} and out["reject_at_0.05"] == ["H1"]
    assert out["level"] == pytest.approx({"H1": 0.05 / 4, "H2a": 0.05 / 3, "H3a": 0.05 / 2, "H5": 0.05})  # H2a's bound is read at its own step
    assert rs.holm_family({"H1": 0.01}, "primary")["not_run"] == ["H2a", "H3a", "H5"]
    with pytest.raises(rs.RatingScoreError):
        rs.holm_family({"H9": 0.01}, "primary")


# --- the scorer's refusals -----------------------------------------------------------------------------------------------

def simulate(key: bytes, acc: dict[str, float], *, seed: int, rater_sd=0.35, item_sd=0.5, h4=0.6, stranger=None, real_first=0.35) -> bytes:
    rng = random.Random(seed)
    eff, rows = {}, []
    logit = lambda p: math.log(p / (1 - p))  # noqa: E731
    for k in key_rows(key):
        if k.get("type") == "trial":
            e = eff.setdefault(k["rater_id"], rng.gauss(0, rater_sd))
            if k["task"] == "h4":
                ok = rng.random() < 1 / (1 + math.exp(-(logit(h4) + e + rng.gauss(0, item_sd))))
                choice = k["a3_side"] if ok else ("left" if k["a3_side"] == "right" else "right")
            else:
                base = (stranger or acc)[k["arm"]] if k["group"] == "stranger" or k["task"] == "opinion" else acc[k["arm"]]
                ok = rng.random() < 1 / (1 + math.exp(-(logit(base) + e + rng.gauss(0, item_sd))))
                choice = k["real_side"] if ok else ("left" if k["real_side"] == "right" else "right")
            rows.append({"rater_id": k["rater_id"], "trial_id": k["trial_id"], "choice": choice, "confidence": rng.randint(1, 5)})
        elif k.get("type") == "pool":
            real = next(o for o, a in k["options"].items() if a == "real")
            rest = [o for o in k["options"] if o != real]
            rng.shuffle(rest)
            order = ([real] + rest) if rng.random() < real_first else (rest[:1] + [real] + rest[1:])
            rows.append({"rater_id": k["rater_id"], "pool_id": k["pool_id"], "ranking": order})
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


ACC = {"A0": 0.75, "A3": 0.60, "A1": 0.8, "A2": 0.7, "A3o": 0.55, "A0o": 0.7}


def test_scorer_refuses_wrong_key_unknown_duplicate_and_other_rater(built):
    files = list(built["files"].values())
    ratings = simulate(built["key"], ACC, seed=1)
    ok = rs.join(files, built["key"], ratings)
    assert len(ok["trials"]) == 9 * 300 + 6 * 60
    tampered = built["key"].replace(b'"real_side": "left"', b'"real_side": "right"', 1)
    with pytest.raises(rs.RatingScoreError, match="refusing to score"):
        rs.join(files, tampered, ratings)
    lines = ratings.decode().splitlines()
    first = json.loads(lines[0])
    with pytest.raises(rs.RatingScoreError, match="rated twice"):
        rs.join(files, built["key"], ratings + (lines[0] + "\n").encode())
    with pytest.raises(rs.RatingScoreError, match="another rater"):
        rs.join(files, built["key"], (json.dumps(first | {"rater_id": "g8" if first["rater_id"] != "g8" else "g1"}) + "\n").encode())
    with pytest.raises(rs.RatingScoreError, match="not a trial"):
        rs.join(files, built["key"], b'{"rater_id": "g0", "trial_id": "nope", "choice": "left", "confidence": 3}\n')
    with pytest.raises(rs.RatingScoreError, match="confidence 1 to 5"):
        rs.join(files, built["key"], (json.dumps(first | {"confidence": 6}) + "\n").encode())
    with pytest.raises(rs.RatingScoreError, match="same trials"):
        rs.join(files[1:], built["key"], ratings)
    pool = next(r for r in map(json.loads, ratings.decode().splitlines()) if "pool_id" in r)
    with pytest.raises(rs.RatingScoreError, match="ordering"):
        rs.join(files, built["key"], (json.dumps(pool | {"ranking": pool["ranking"][:3]}) + "\n").encode())


# --- the dry run -------------------------------------------------------------------------------------------------------

def test_planted_effect_is_recovered_end_to_end(built):
    files = list(built["files"].values())
    stranger = {"A0": 0.45, "A3": 0.45}
    ratings = simulate(built["key"], ACC, seed=11, stranger=stranger)
    rep = rs.analyse(rs.join(files, built["key"], ratings), reps=200)
    h = rep["H1"]
    assert h["raters"] == 9 and h["p_one_sided"] < rs.ALPHA and not h["falsified"]
    assert h["mean_difference_A0_minus_A3"] == pytest.approx(0.15, abs=0.06)
    lo, hi = h["ci95_two_sided"]
    assert lo < 0.15 < hi
    assert rep["H1_no_dodge_sensitivity"]["mean_difference_A0_minus_A3"] > 0
    assert rep["H7"]["mean_difference_A3o_minus_A3"] == pytest.approx(-0.05, abs=0.08)
    assert not rep["H1b"]["equivalent"]  # A3 at .60 is not within 40-60% by a 90% CI at k=9
    assert set(rep["H4"]["strata"]) == set(REL) and rep["H4"]["pooled"]["share_A3"] > 0.5
    assert rep["H8"]["A3"]["strangers"] == 6 and rep["H8"]["A0"]["stranger_accuracy"] < 0.5
    assert rep["ranking"]["groups"]["grantee"]["share_real_first"] == pytest.approx(0.35, abs=0.1)
    a0o = rep["descriptive"]["A0o_descriptive"]
    assert "p" not in a0o and "p_value" not in a0o and a0o["detection_A0o"] == pytest.approx(0.7, abs=0.06)
    assert "A0o" not in json.dumps({k: v for k, v in rep.items() if k in ("H1", "H1b", "H4", "H7", "H8", "primary_family_input", "secondary_family_input")})
    assert set(rep["primary_family_input"]) == {"H1"} and "H1b" in rep["secondary_family_input"]


def test_a_reply_that_gives_itself_away_counts_as_spotted_and_never_as_a_trial_done():
    w = make_world({f"th{i}": 250 for i in range(6)})
    people = roster(6, 1)
    assigned = plan(w[0], w[2], people, seed=5)
    away = {}
    for g in range(6):
        mine = [a["item_id"] for a in assigned if a["rater_id"] == f"g{g}" and a["arm"] == "A3"][:10]
        away |= dict.fromkeys(mine, g)
        for i in mine:
            w[0]["A3"][i]["reply_text"] = "haan Person-abcdefgh"
    key, files, counts = rt.build(w[0], w[1], w[3], people, assigned, seed=5)
    assert all(counts["given_away"][f"g{g}"] == {"style/A3": 10} for g in range(6)) and "s0" not in counts["given_away"]
    assert counts["trials_per_rater"]["g0"] == 290 and not any("given_away" in f.decode() for f in files.values())
    ratings = simulate(key, ACC, seed=2)
    rows = [json.loads(x) for x in ratings.decode().splitlines()]
    joined = rs.join(list(files.values()), key, ratings)
    rep = rs.analyse(joined, reps=50)
    seen, full = rep["H1_shown_trials_only_sensitivity"], rep["H1"]
    # by hand: 40 shown trials of 50, the other 10 spotted
    assert full["accuracy_A3"] == pytest.approx((40 * seen["accuracy_A3"] + 10) / 50) and full["accuracy_A0"] == pytest.approx(seen["accuracy_A0"])
    assert rep["H1b"]["mean"] == pytest.approx((40 * rep["H1b_shown_trials_only_sensitivity"]["mean"] + 10) / 50)
    assert rep["given_away_trials"] == {"grantee/style/A3": 60}
    assert rep["H1_baseline_given_away_left_out_sensitivity"] == full  # no A0 reply gave itself away here
    a0 = [dict(t, arm="A0") if t.get("given_away") else t for t in joined["trials"]]  # were they A0's, H1 would gain by them and this would not
    other = rs.analyse(joined | {"trials": a0}, reps=50)
    assert other["H1"]["accuracy_A0"] > seen["accuracy_A0"] and other["H1_baseline_given_away_left_out_sensitivity"] == seen
    assert rep["ratings"]["trials_rated"] == sum("trial_id" in r for r in rows) and rep["rater_checks"]["grantee/style/A3"]["trials"] == 240
    assert rep["descriptive"]["grantee/style/A3"]["trials"] == 300
    assert len(mixed_model.rows(joined["trials"])) == 6 * (50 + 40 + 30 * 3)  # nobody saw the other ten, so they have no position
    # a friend who did 15 of the 40 shown A3 trials is below the minimum of 20, whatever gave itself away
    a3 = {r["trial_id"] for r in key_rows(key) if r.get("type") == "trial" and r["rater_id"] == "g0" and (r["task"], r["arm"]) == ("style", "A3")}
    few = [r for r in rows if r.get("trial_id") not in set(sorted(a3)[15:])]
    assert rs.analyse(rs.join(list(files.values()), key, "".join(json.dumps(r) + "\n" for r in few).encode()), reps=50)["H1"]["raters"] == 5
    # one who stopped after 20 of the 40: a fifth of their A3 trials gave themselves away, so a fifth of the score is that, as if they had finished
    half = [r for r in rows if r.get("trial_id") not in set(sorted(a3)[20:])]
    trials = rs.join(list(files.values()), key, "".join(json.dumps(r) + "\n" for r in half).encode())["trials"]
    p = sum(t["correct"] for t in rs.shown(trials) if (t["rater"], t["task"], t["arm"]) == ("g0", "style", "A3")) / 20
    k, n = rs.rater_acc(trials, group="grantee", task="style", arm="A3")["g0"]
    assert k / n == pytest.approx(0.2 + 0.8 * p)
    # a friend who withdrew has no rating, and nothing of theirs is counted
    gone = [r for r in rows if r["rater_id"] != "g0"]
    assert rs.analyse(rs.join(list(files.values()), key, "".join(json.dumps(r) + "\n" for r in gone).encode()), reps=50)["given_away_trials"] == {"grantee/style/A3": 50}


def test_planted_effect_power_and_null_false_positive_rate():
    """Rater-level data as the registered power runs simulate it (rater SD .35, item SD .50 on the logit scale, 9 raters, 50 trials per arm)."""
    shrink = math.sqrt(1 + math.pi * (0.35**2 + 0.5**2) / 8)  # intercept giving the marginal accuracy, as power.py's `beta0_for` (approximately)

    def sim(pa, pb, rng, k=9, n=50):
        """Like power.py: each arm's per-rater accuracies are drawn with their own rater intercepts."""
        a, b = [], []
        for _ in range(k):
            for p, out in ((pa, a), (pb, b)):
                th = math.log(p / (1 - p)) * shrink + rng.gauss(0, 0.35)
                out.append(sum(rng.random() < 1 / (1 + math.exp(-(th + rng.gauss(0, 0.5)))) for _ in range(n)) / n)
        return a, b

    rng = random.Random(20261221)
    sets = 1500
    power = sum(rs.paired_t(*sim(0.75, 0.60, rng), "greater")["p"] < rs.ALPHA for _ in range(sets)) / sets
    null = sum(rs.paired_t(*sim(0.65, 0.65, rng), "greater")["p"] < rs.ALPHA for _ in range(sets)) / sets
    null2 = sum(rs.paired_t(*sim(0.65, 0.65, rng))["p"] < rs.ALPHA for _ in range(sets)) / sets
    print(f"dry run: power {power:.3f}, null one-sided {null:.3f}, null two-sided {null2:.3f}")
    assert 0.85 < power < 0.96  # the registered planning value is .91
    assert 0.03 < null < 0.07 and 0.03 < null2 < 0.07  # near the registered alpha of .05


def test_h1_function_null_rate_on_trial_rows():
    rng = random.Random(7)
    sets, fp = 400, 0
    for _ in range(sets):
        trials = []
        for r in range(9):
            e = rng.gauss(0, 0.35)
            for arm in ("A0", "A3"):
                for _ in range(50):
                    ok = rng.random() < 1 / (1 + math.exp(-(0.6 + e + rng.gauss(0, 0.5))))
                    trials.append({"rater": f"g{r}", "group": "grantee", "task": "style", "arm": arm, "correct": ok, "dodge": False})
        fp += rs.h1(trials)["p_one_sided"] < rs.ALPHA
    assert 0.02 < fp / sets < 0.09


def test_cli_score_and_holm(built, tmp_path, capsys):
    k, r = tmp_path / "key.jsonl", tmp_path / "ratings.jsonl"
    k.write_bytes(built["key"])
    r.write_bytes(simulate(built["key"], ACC, seed=3))
    tfiles = []
    for rid, data in built["files"].items():
        p = tmp_path / f"t_{rid}.jsonl"
        p.write_bytes(data)
        tfiles += ["--trials", str(p)]
    argv = ["score", *tfiles, "--key", str(k), "--ratings", str(r), "--report-out", str(tmp_path / "out" / "rep.json"), "--reps", "50"]
    assert rs.main(argv) == 0
    rep = json.loads((tmp_path / "out" / "rep.json").read_text())
    assert rep["key_sha256"] == sha(built["key"]) and rep["ratings_sha256"] == sha(r.read_bytes())
    assert "g0" not in json.dumps(rep) and "real" not in json.dumps(rep["H1"])
    capsys.readouterr()
    assert rs.main(argv) == 2  # never overwrites
    k.write_bytes(built["key"].replace(b"20261221", b"20261222", 1))
    argv[argv.index("--report-out") + 1] = str(tmp_path / "out" / "rep2.json")
    assert rs.main(argv) == 2 and "refusing to score" in capsys.readouterr().err
    assert rs.main(["holm", "--family", "primary", "--p", "H1=0.01", "--p", "H2a=0.5", "--p", "H3a=0.5", "--p", "H5=0.5"]) == 0
    assert json.loads(capsys.readouterr().out)["adjusted"]["H1"] == pytest.approx(0.04)


def test_the_covariate_correlations_are_spearmans_over_raters_with_no_p_value():
    assert rs.spearman([1, 2, 3, 4], [0.1, 0.4, 0.5, 0.9]) == pytest.approx(1.0)
    assert rs.spearman([1, 1, 2, 3], [3, 4, 2, 1]) == pytest.approx(-0.9486832980505138)  # ties take their mid-rank (scipy.stats.spearmanr)
    assert rs.spearman([2, 2, 2], [1, 2, 3]) is None and rs.spearman([1, 2], [1, 2]) is None
    trials = [{"rater": f"r{n}", "group": "stranger" if n > 2 else "grantee", "task": "opinion", "arm": "A0", "correct": i < 8 + n * 3}
              for n in range(5) for i in range(20)]
    answers = {f"r{n}": {"texting_frequency": n + 1, "ai_familiarity": 7 - n} for n in range(5)}
    out = rs.covariate_correlations(trials, answers, reps=50)
    assert set(out) == {"all/opinion/A0", "grantee/opinion/A0", "stranger/opinion/A0"}
    cell = out["all/opinion/A0"]
    assert cell["texting_frequency"]["spearman"] == pytest.approx(1.0) and cell["ai_familiarity"]["spearman"] == pytest.approx(-1.0)
    assert cell["texting_frequency"]["raters"] == 5 and cell["texting_frequency"]["bootstrap_ci95"] == [pytest.approx(1.0)] * 2
    assert not any(k.startswith("p_") for c in out.values() for v in c.values() for k in v)
    assert rs.read_covariates(b'{"rater_id": "r0", "texting_frequency": 1, "ai_familiarity": 7}') == {"r0": {"texting_frequency": 1, "ai_familiarity": 7}}
    with pytest.raises(rs.RatingScoreError):
        rs.read_covariates(b'{"rater_id": "r0", "texting_frequency": 0, "ai_familiarity": 7}')
