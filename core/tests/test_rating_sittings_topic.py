"""Four rating sittings, and H1t (own-writing topic trials, Amendment 1f): the builder's split, order and draw, the Owner's
public-writing allowlist, and that no topic trial moves a figure of H1, H4, H8 or the other tests. Synthetic data only."""

from __future__ import annotations

import json
import random
from collections import Counter

import pytest

from splinter.eval import rating_score as rs
from splinter.eval import rating_site
from splinter.eval import rating_trials as rt
from splinter.eval.testset import canonical_bytes, manifest_hash

from test_rating_trials import make_world, plan, reader, roster, sha
from file_modes import owner_only

N_TOPIC = 40


def topic_world(n: int = N_TOPIC, threads: int = 2):
    """A made world plus `n` own-writing topic items with A0, A2 and A3 replies: (world, public) where public maps every
    topic item id to its Record."""
    arms, texts, thread_of, answers, manifest, msha = make_world({f"th{i}": 250 for i in range(threads)})
    public = {}
    for k in range(n):
        rec, item = f"own-{k:03d}", f"manifest:{len(manifest['items'])}"
        texts[rec] = f"my own post {k}"
        manifest["items"].append({"kind": "style_topic", "record_ids": [rec], "context_ids": []})
        public[item] = rec
        for a in ("A0", "A2", "A3"):
            arms[a][item] = {"item_id": item, "arm": a, "manifest_sha256": msha, "kind": "style_topic", "record_ids": [rec], "relationship": "own_writing",
                             "prompt_message": f"Write a LinkedIn post about topic {k}.", "reply_text": f"{a} post {k}", "evidence_lines": [],
                             "claim_checks": [], "guard_outcome": "ok"} | reader(a, "anyone")
    return (arms, texts, thread_of, answers, manifest, msha), public


def build(world, roster_rows, *, seed=20261221, **kw):
    arms, texts, thread_of, answers = world[:4]
    return rt.build(arms, texts, answers, roster_rows, plan(arms, thread_of, roster_rows, seed=seed), seed=seed, **kw)


def rows(data: bytes):
    return [json.loads(x) for x in data.decode().splitlines()]


def shown(data: bytes):
    """A trial file's rows in the order the page shows them."""
    got = rows(data)
    return [r for r in got if r["type"] == "pool"] + sorted((r for r in got if r["type"] == "trial"), key=lambda r: r["position"])


@pytest.fixture(scope="module")
def built():
    world, public = topic_world()
    people = roster(2, 3)
    plain = build(world, people)
    topic = build(world, people, public_topics=public)
    return {"world": world, "public": public, "people": people, "plain": plain, "topic": topic}


# --- the sittings --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["plain", "topic"])
def test_a_grantee_has_four_sittings_and_a_stranger_two_of_near_equal_length(built, which):
    _, files, _ = built[which]
    for rid, data in files.items():
        sessions = [r["session"] for r in shown(data)]
        want = 4 if rid.startswith("g") else 2
        sizes = Counter(sessions)
        assert sessions == sorted(sessions) and set(sizes) == set(range(1, want + 1)), rid
        assert max(sizes.values()) - min(sizes.values()) <= 1, (rid, sizes)
        # the registered order rule: every ranking pool before any opinion choice
        kinds = [r["type"] for r in shown(data)]
        assert kinds == sorted(kinds), rid
    assert [len(shown(files[r])) for r in ("g0", "s0")] == ([360, 120] if which == "plain" else [390, 150])


def test_the_sittings_change_no_trial(built, monkeypatch):
    """The same trials, sides and order whatever the number of sittings."""
    blind = lambda files: {rid: [{k: v for k, v in r.items() if k != "session"} for r in shown(d)] for rid, d in files.items()}  # noqa: E731
    monkeypatch.setattr(rt, "SITTINGS", {"grantee": 2, "stranger": 1})
    _, files, _ = build(built["world"], built["people"])
    assert blind(files) == blind(built["plain"][1])


# --- the topic trials ----------------------------------------------------------------------------------------------

def test_without_an_allowlist_no_writing_is_shown(built):
    key, files, counts = built["plain"]
    assert not any(k.get("task", "").startswith("topic") for k in rows(key))
    assert all(b"my own post" not in data for data in files.values())
    assert counts["topic_trials_per_rater"] == dict.fromkeys(files, 0) and counts["topic_items"] == {"public": 0, "usable": 0}


def test_thirty_a_rater_once_per_item_sides_balanced_and_blind(built):
    key, files, counts = built["topic"]
    topic = [k for k in rows(key) if k.get("task", "").startswith("topic")]
    for rid in files:
        mine = [k for k in topic if k["rater_id"] == rid]
        got = Counter(k["arm"] for k in mine)
        assert got == ({"A0": 10, "A3": 10, "A3_vs_A2": 10} if rid.startswith("g") else {"A0": 15, "A3": 15}), rid
        assert len({k["item_id"] for k in mine}) == len(mine) == 30
        for arm in got:
            sides = Counter(k.get("real_side") or k.get("a3_side") for k in mine if k["arm"] == arm)
            assert abs(sides["left"] - sides["right"]) <= 1, (rid, arm)
        assert {k["stratum"] for k in mine} == {"own_writing"}
    assert counts["topic_trials_per_rater"] == dict.fromkeys(files, 30) and counts["topic_items"] == {"public": N_TOPIC, "usable": N_TOPIC}
    assert counts["trials_per_rater"] == {r: (330 if r.startswith("g") else 90) for r in files}
    for data in files.values():
        rating_site.read_trial_file(data, "t")  # only blind fields
        body = data.decode().split("\n", 1)[1]
        assert all(w not in body for w in ('"task"', '"arm"', "real_side", "a3_side", "own-0", '"item_id"'))
        topic_rows = [r for r in shown(data) if r["type"] == "trial" and r["prompt"].startswith("Write a LinkedIn post")]
        assert Counter(r["question"] for r in topic_rows) == ({"writing": 20, "style": 10} if rows(data)[0]["group"] == "grantee" else {"writing": 30})
    assert {r["rater_id"] for r in topic} == set(files)
    # two raters do not get one order: the draw is per rater, from the key's seed
    order = {rid: [k["item_id"] for k in topic if k["rater_id"] == rid] for rid in files}
    assert order["g0"] != order["g1"] != order["s0"]
    again = build(built["world"], built["people"], public_topics=built["public"])
    assert again[0] == key and again[1] == files


def test_topic_trials_come_after_every_other_trial_and_leave_them_untouched(built):
    _, plain, _ = built["plain"]
    _, files, _ = built["topic"]
    blind = lambda r: {k: v for k, v in r.items() if k != "session"}  # noqa: E731
    for rid, data in files.items():
        before = [blind(r) for r in shown(plain[rid])]
        after = [blind(r) for r in shown(data)]
        assert after[: len(before)] == before, rid
        assert all(r["prompt"].startswith("Write a LinkedIn post") for r in after[len(before):]), rid
    key_rows = lambda k: [r for r in rows(k) if r.get("type") in ("trial", "pool") and not r.get("task", "").startswith("topic")]  # noqa: E731
    assert key_rows(built["plain"][0]) == key_rows(built["topic"][0])


def test_only_listed_writing_is_shown(built):
    some = dict(sorted(built["public"].items())[:8])
    key, files, counts = build(built["world"], built["people"], public_topics=some)
    used = {k["item_id"] for k in rows(key) if k.get("task", "").startswith("topic")}
    assert used == set(some) and counts["topic_items"] == {"public": 8, "usable": 8}
    hidden = [f"my own post {int(rec[-3:])}\"" for i, rec in built["public"].items() if i not in some]
    assert not any(h in data.decode() for data in files.values() for h in hidden)


@pytest.mark.parametrize("n, grantee, stranger", [(1, (1, 0, 0), (1, 0)), (12, (6, 6, 0), (6, 6)), (20, (10, 10, 0), (10, 10)),
                                                  (25, (10, 10, 5), (13, 12)), (30, (10, 10, 10), (15, 15)), (99, (10, 10, 10), (15, 15))])
def test_fewer_items_cut_the_h4_pairs_first_and_keep_a0_and_a3_level(n, grantee, stranger):
    g, s = rt.topic_allocation("grantee", n), rt.topic_allocation("stranger", n)
    assert (g["A0"], g["A3"], g["H4"]) == grantee and (s["A0"], s["A3"]) == stranger and "H4" not in s


def test_an_item_with_no_usable_reply_is_left_out_and_a_missing_one_refuses(built):
    world, public = topic_world(12, threads=1)
    first, second = sorted(public)[:2]
    world[0]["A2"][first]["reply_text"] = ""
    _, _, counts = build(world, roster(1, 1), public_topics=public)
    assert counts["topic_items"] == {"public": 12, "usable": 11} and counts["left_out"]["topic_incomplete"] == 1
    del world[0]["A3"][second]
    with pytest.raises(rt.RatingTrialError, match="--accept-missing.*A3 1"):
        build(world, roster(1, 1), public_topics=public)
    assert build(world, roster(1, 1), public_topics=public, accept_missing=True)[2]["topic_items"]["usable"] == 10
    for arm in ("A0", "A2", "A3"):  # an item no arm replayed (its topic was rejected) is not a missing reply
        world[0][arm].pop(second, None)
    _, _, counts = build(world, roster(1, 1), public_topics=public)
    assert counts["topic_items"] == {"public": 12, "usable": 10} and counts["left_out"]["topic_not_replayed"] == 1
    world[0]["A3"][first]["prompt_message"] = "another prompt"
    world[0]["A2"][first]["reply_text"] = "x"
    with pytest.raises(rt.RatingTrialError, match="another Record or prompt"):
        build(world, roster(1, 1), public_topics=public, accept_missing=True)


def test_two_items_with_one_topic_are_shown_once(built):
    world, public = topic_world(12, threads=1)
    a, b = sorted(public)[:2]
    for arm in ("A0", "A2", "A3"):
        world[0][arm][b]["prompt_message"] = world[0][arm][a]["prompt_message"]
    key, _, _ = build(world, roster(0, 1), public_topics=public)
    used = [k["item_id"] for k in rows(key) if k.get("task") == "topic"]
    assert len(used) == 11 and len({a, b} & set(used)) == 1


def test_the_allowlist_names_only_this_manifests_topic_records():
    world, public = topic_world(3, threads=1)
    manifest = world[4]
    assert rt.topic_items(manifest) == public
    text = "# a comment\n\n" + "".join(f"{r}\n" for r in sorted(public.values())[:2]) + "#own-002\n"
    assert rt.read_allowlist(text.encode(), manifest) == {i: r for i, r in public.items() if r != "own-002"}
    with pytest.raises(rt.RatingTrialError, match="line 1.*not an own-writing topic item"):
        rt.read_allowlist(b"rec-th0-000\n", manifest)


def test_the_owners_candidate_list_lists_nothing_until_a_line_is_uncommented(tmp_path, capsys):
    world, public = topic_world(3, threads=1)
    manifest = world[4]
    (tmp_path / "m.json").write_bytes(canonical_bytes(manifest))
    records = [{"content_hash": r, "text": f"my own post\nsecond line {r}", "source_kind": "linkedin_post", "event_date": "2026-11-03T10:00:00+00:00"}
               for r in public.values()]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    out = tmp_path / "public.txt"
    args = ["topic-candidates", "--manifest", tmp_path / "m.json", "--expect-sha256", manifest_hash(manifest), "--records", tmp_path / "r.jsonl",
            "--out", out]
    assert rt.main([str(a) for a in args]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"topic_items": 3, "not_showable": 0, "out_sha256": sha(out.read_bytes())} and owner_only(out)
    assert rt.read_allowlist(out.read_bytes(), manifest) == {}
    lines = out.read_text().splitlines()
    assert any("linkedin_post 2026-11-03: my own post second line own-000" in x for x in lines)
    out.write_text("\n".join(x[1:] if x == "#own-001" else x for x in lines) + "\n")
    assert list(rt.read_allowlist(out.read_bytes(), manifest).values()) == ["own-001"]
    assert rt.main([str(a) for a in args]) == 2  # never overwrites


# --- the scoring -----------------------------------------------------------------------------------------------------

def rated(key: bytes, files, *, p_a0: float, p_a3: float, p_h4: float = 0.5, topic: tuple[float, float] | None = None, seed: int = 3):
    """Ratings of every trial and pool: a rater picks the real side with the arm's probability."""
    rng = random.Random(seed)
    k = {r.get("trial_id") or r.get("pool_id"): r for r in rows(key) if r["type"] != "header"}
    ta0, ta3 = topic or (p_a0, p_a3)
    out = []
    for data in files.values():
        rid = rows(data)[0]["rater_id"]
        for r in shown(data):
            if r["type"] == "pool":
                out.append({"rater_id": rid, "pool_id": r["pool_id"], "ranking": [o["option_id"] for o in r["options"]]})
                continue
            row = k[r["trial_id"]]
            side = row.get("real_side") or row.get("a3_side")
            other = "left" if side == "right" else "right"
            p = p_h4 if "a3_side" in row else ({"A0": ta0, "A3": ta3} if row["task"] == "topic" else {"A0": p_a0, "A3": p_a3}).get(row["arm"], 0.6)
            # its own stream per trial, so that rating more trials changes no other answer
            hit = random.Random(f"{seed}|{r['trial_id']}").random() < p
            out.append({"rater_id": rid, "trial_id": r["trial_id"], "choice": side if hit else other, "confidence": rng.choice((1, 3, 5))})
    return "".join(json.dumps(r) + "\n" for r in out).encode()


def analyse(key, files, ratings):
    return rs.analyse(rs.join(list(files.values()), key, ratings), reps=50)


def steady(data: bytes) -> bytes:
    """The same confidence on every trial, so that a confidence does not depend on how many trials came before it."""
    return "".join(json.dumps(r | ({"confidence": 3 + (r["choice"] == "left")} if "choice" in r else {}), sort_keys=True) + "\n"
                   for r in rows(data)).encode()


def test_h1t_is_reported_apart_and_no_other_figure_moves(built):
    key0, files0, _ = built["plain"]
    key1, files1, _ = built["topic"]
    plain = analyse(key0, files0, steady(rated(key0, files0, p_a0=0.8, p_a3=0.55, topic=(0.95, 0.1))))
    topic = analyse(key1, files1, steady(rated(key1, files1, p_a0=0.8, p_a3=0.55, topic=(0.95, 0.1))))
    for name in ("H1", "H1_no_dodge_sensitivity", "H1b", "H4", "H7", "H8", "confidence", "ranking", "descriptive", "primary_family_input"):
        assert plain[name] == topic[name], name
    extra = {"H1t", "H4:own_writing"}
    assert {k: v for k, v in topic["secondary_family_input"].items() if k not in extra} == plain["secondary_family_input"]
    assert not extra & set(plain["secondary_family_input"]) and extra <= set(topic["secondary_family_input"])
    # Amendment 2b: H1t is a member of the fixed secondary family; when it cannot be computed it says why
    assert plain["secondary_family_not_run"]["H1t"] == "not run: no topic trial was rated" and "H1t" not in topic["secondary_family_not_run"]
    assert topic["h4_strata"] == sorted([*plain["h4_strata"], "own_writing"])
    held = rs.holm_family(topic["secondary_family_input"], "secondary", topic["h4_strata"])
    assert {"H1t", "H4:own_writing"} <= set(held["reject_at_0.05"]) | set(held["adjusted"]) and "H1t" not in held["not_run"]
    h1t = topic["H1t"]
    assert h1t["raters"] == 5 and h1t["accuracy_A0"] > 0.8 and h1t["accuracy_A3"] < 0.3
    assert h1t["p_one_sided"] < 0.01 and h1t["p_one_sided"] == topic["secondary_family_input"]["H1t"]
    assert {g: v["raters"] for g, v in h1t["groups"].items()} == {"grantee": 2, "stranger": 3}
    assert topic["H4_own_writing"]["pairs"] == 20 and topic["H4_own_writing"]["raters"] == 2
    assert topic["ratings"]["trials_rated"] == plain["ratings"]["trials_rated"] + 5 * 30
    assert plain["H1t"]["raters"] == 0 and plain["H1t"]["p_one_sided"] is None and plain["H4_own_writing"]["pairs"] == 0


def test_h1t_needs_five_trials_on_each_arm(built):
    world, public = topic_world(9, threads=1)
    key, files, _ = build(world, roster(1, 1), public_topics=public)  # 5 A0 and 4 A3 each
    out = analyse(key, files, rated(key, files, p_a0=0.9, p_a3=0.5))
    assert out["H1t"]["raters"] == 0 and out["H1t"]["p_one_sided"] is None and "H1t" not in out["secondary_family_input"]
    assert out["secondary_family_not_run"]["H1t"] == "not computable: fewer than 2 values"
    assert rs.TOPIC_MIN_TRIALS == 5


def test_covariate_correlations_take_no_topic_trial(built):
    key, files, _ = built["topic"]
    joined = rs.join(list(files.values()), key, rated(key, files, p_a0=0.8, p_a3=0.6))
    answers = {rid: {"texting_frequency": n + 1, "ai_familiarity": 7 - n} for n, rid in enumerate(sorted(files))}
    got = rs.covariate_correlations(joined["trials"], answers, reps=10, min_trials=5)
    assert got and not any("/topic" in k for k in got)


def test_listed_writing_with_a_code_refuses_and_the_candidate_list_leaves_it_out():
    world, public = topic_world(3, threads=1)
    first = sorted(public)[0]
    world[1][public[first]] = "notes for Person-abcdefgh"
    with pytest.raises(rt.RatingTrialError, match="1 listed piece"):
        build(world, roster(1, 1), public_topics=public)
    records = [{"content_hash": r, "text": world[1][r]} for r in public.values()]
    listed = rt.candidate_list(world[4], records).decode()
    assert public[first] not in listed and all(public[i] in listed for i in sorted(public)[1:])


def test_a_topic_reply_is_left_out_on_a_placeholder_and_refused_without_its_reader():
    world, public = topic_world(3, threads=1)
    first, second = sorted(public)[:2]
    world[0]["A2"][first]["reply_text"] = "call <phone>"
    _, _, counts = build(world, roster(1, 1), public_topics=public)
    assert counts["left_out"]["topic_not_showable"] == 1 and counts["topic_items"] == {"public": 3, "usable": 2}
    del world[0]["A3"][second]["reader"]
    with pytest.raises(rt.RatingTrialError, match="not written for reader 'anyone'"):
        build(world, roster(1, 1), public_topics=public)
