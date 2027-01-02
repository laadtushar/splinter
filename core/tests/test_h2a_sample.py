"""The H2a validation sample (Amendment 1c, item 3) end to end through the CLIs: draw the pre-T style dev set, replay it with
both arms, join the replays, make the annotation sheets and validate; the fallback when the gate fails; and every refusal.
Fake generators and a fake instrument client, invented Records."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from splinter.eval import devset, h2a, h2a_runner as rn, rating_trials, replay as rp, s9_grader
from splinter.eval.frozen import FreezeError, load_verified
from splinter.eval.testset import Candidate, FrozenTestSet, canonical_bytes, manifest_hash, manifest_item, month_of
from test_h2a_runner import FakeClient
from twin_ask_fixtures import OWNER_A
from file_modes import owner_only

T = "2026-07"
PERSON = "Person-abcdefgh"
CELL = ("friend", "whatsapp", "casual_chat")


def rid(name):
    return hashlib.sha256(name.encode()).hexdigest()


def world(threads=18, turns=12):
    """Pre-T threads (Jan to Jun) and post-T ones (Jul on), friend and Owner alternating, a day apart (one exchange each)."""
    out = []
    for side, first, n_threads in (("pre", datetime(2026, 1, 2, tzinfo=timezone.utc), threads), ("post", datetime(2026, 7, 2, tzinfo=timezone.utc), 2)):
        for t in range(n_threads):
            rel = "friend" if t % 2 == 0 else "family"
            for k in range(turns):
                name = f"{side}{t}-{k}"
                out.append(Candidate(rid(name), first + timedelta(days=t + k * 12, hours=t), "whatsapp", rel, "casual_chat", True, (),
                                     f"invented words for {name} and a few more", f"{side}{t}", k, "owner" if k % 2 else PERSON))
    return out


def write_records(path, cands):
    path.write_text("".join(json.dumps({"content_hash": c.content_hash, "event_date": c.event_date.isoformat(), "channel": c.channel,
                                        "relationship_class": c.relationship_class, "style_pool": c.style_pool, "quotable": c.quotable,
                                        "vault_kinds": [], "text": c.text, "thread": c.thread, "order": c.order, "author": c.author}) + "\n"
                            for c in cands), encoding="utf-8")


def frozen_manifest(cands):
    items = [manifest_item("style_pairwise", CELL, [c.content_hash], [], arm_seed=1) for c in cands
             if c.thread.startswith("post") and c.author == "owner"]
    # one pre-T reply is a test item too, and the prompt of another is named by the manifest: neither may be drawn
    items.append(manifest_item("style_pairwise", CELL, [rid("pre0-1")], [], arm_seed=1))
    items.append(manifest_item("style_pairwise", CELL, [rid("pre1-2")], [], arm_seed=1))
    return {"version": 4, "t": T, "seed": 1, "floor": 20, "min_tokens": 3, "items": items}


class Env:
    def __init__(self, tmp, cands=None, manifest=None):
        self.tmp, self.cands = tmp, cands or world()
        self.records, self.manifest, self.claims = tmp / "records.jsonl", tmp / "frozen.json", tmp / "claims.json"
        write_records(self.records, self.cands)
        m = manifest or frozen_manifest(self.cands)
        self.manifest.write_bytes(canonical_bytes(m))
        self.sha = manifest_hash(m)
        self.claims.write_text("{}")

    def draw(self, out="sdev.json", seed=5, size=100):
        path = self.tmp / out
        rc = devset.main(["style-build", "--records", str(self.records), "--manifest", str(self.manifest), "--expect-sha256", self.sha,
                          "--seed", str(seed), "--size", str(size), "--out", str(path)])
        assert rc == 0
        self.sdev, self.sdev_manifest = path, json.loads(path.read_text())
        self.sdev_sha = manifest_hash(self.sdev_manifest)
        return path

    def flags(self):
        return ["--manifest", str(self.manifest), "--expect-sha256", self.sha]

    def sdev_flags(self):
        return ["--style-dev-manifest", str(self.sdev), "--expect-style-dev-sha256", self.sdev_sha]

    def items(self, arm, out=None):
        path = self.tmp / (out or f"sdev_items_{arm}.jsonl")
        assert rp.main(["items", *self.flags(), *self.sdev_flags(), "--records", str(self.records), "--arm", arm, "--out", str(path)]) == 0
        return path

    def run(self, arm, items, out, *, backend=None, extra=()):
        """`replay run` with the style dev flags."""
        local = ["--generator", "local", "--base-model", "/models/invented"] if arm == "A3" else []
        backend = backend or Backend(arm)
        return rp.main(["run", "--arm", arm, *local, *self.flags(), *self.sdev_flags(), *extra, "--items", str(items), "--owner-id", OWNER_A,
                        "--claims-json", str(self.claims), "--out", str(out)], backend_factory=lambda: backend)

    def replay_both(self):
        for arm in ("A3", "A3o"):
            assert self.run(arm, self.items(arm), self.tmp / f"sdev_results_{arm}.jsonl") == 0
        return self.tmp / "sdev_results_A3.jsonl", self.tmp / "sdev_results_A3o.jsonl"

    def join(self, a3, a3o, seed=3, tag="", extra=()):
        paths = [self.tmp / f"{n}{tag}.jsonl" for n in ("v_items", "v_key", "v_recheck")]
        rc = h2a.main(["validation-items", *self.flags(), *self.sdev_flags(), "--a3-results", str(a3), "--a3o-results", str(a3o),
                       "--seed", str(seed), "--items-out", str(paths[0]), "--key-out", str(paths[1]), "--recheck-sheet-out", str(paths[2]), *extra])
        return rc, paths


class Backend:
    """Stands in for the Twin: an invented reply and one evidence line from another person."""

    def __init__(self, arm, evidence=(f"2026-01-01 {PERSON} (friend): invented evidence",), step_down=()):
        self.arm, self.evidence, self.step_down = arm, list(evidence), set(step_down)

    def replay(self, item):
        return {"turn_id": "t", "conversation_id": "c", "model_id": "m", "step_down": item.item_id in self.step_down,
                "guard_outcome": "pass", "blocked": False, "cost_usd": 0.0, "reply_text": f"invented {self.arm} reply to {item.item_id}",
                "evidence_ids": [], "evidence_lines": list(self.evidence), "claims": [], "claim_checks": []}


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def write_rows(path, data):
    path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")


@pytest.fixture()
def env(tmp_path):
    e = Env(tmp_path)
    e.draw()
    return e


# --- the draw ------------------------------------------------------------------------------------------------------

def test_the_draw_is_100_pre_t_owner_replies_balanced_by_arm_and_stratum(env, capsys):
    m, by = env.sdev_manifest, {c.content_hash: c for c in env.cands}
    frozen = FrozenTestSet.load(env.manifest)
    ids = [it["record_ids"][0] for it in m["items"]]
    assert len(ids) == len(set(ids)) == 100 and m["shortfall"] == 0 and m["frozen_manifest_sha256"] == env.sha
    for it in m["items"]:
        c = by[it["record_ids"][0]]
        assert c.author == "owner" and month_of(c) < T and it["kind"] == "style_pairwise" and not frozen.blocks(c.content_hash)
        assert it["as_of"] == c.event_date.isoformat()
    assert rid("pre0-1") not in ids and rid("pre1-3") not in ids and m["excluded"]["prompt_blocked"] == 1
    counts = devset.style_dev_counts(m)
    assert counts["by_arm"] == {"A3": 50, "A3o": 50}
    assert len(counts["by_stratum"]) == 2 and all(abs(c["A3"] - c["A3o"]) <= 1 for c in counts["by_stratum"].values())
    assert owner_only(env.sdev)


def test_the_draw_is_the_same_for_the_same_seed_and_never_overwrites(env, capsys):
    again = env.draw("again.json")
    assert again.read_bytes() == (env.tmp / "sdev.json").read_bytes()
    other = env.draw("other.json", seed=6)
    assert other.read_bytes() != again.read_bytes()
    assert devset.main(["style-build", "--records", str(env.records), *env.flags(), "--seed", "5", "--out", str(again)]) == 2
    assert devset.main(["style-build", "--records", str(env.records), *env.flags(), "--seed", "5",
                        "--out", str(Path(__file__).parent / "sdev.json")]) == 2
    assert devset.main(["style-build", "--records", str(env.records), "--manifest", str(env.manifest), "--expect-sha256", "f" * 64,
                        "--seed", "5", "--out", str(env.tmp / "n.json")]) == 2


def test_a_pool_smaller_than_the_size_is_taken_whole_and_the_shortfall_reported(tmp_path, capsys):
    e = Env(tmp_path, world(threads=2))
    e.draw()
    m = e.sdev_manifest
    by_arm = devset.style_dev_counts(m)["by_arm"]
    assert len(m["items"]) == m["pool"] < 100 and m["shortfall"] == 100 - m["pool"]
    assert abs(by_arm["A3"] - by_arm["A3o"]) <= 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["shortfall"] == m["shortfall"]


# --- the manifest and the replay ------------------------------------------------------------------------------------

@pytest.mark.parametrize("change,why", [
    (lambda m, e: m["items"][0].update(record_ids=[rid("post0-1")]), "blocked"),
    (lambda m, e: m["items"][0].update(context_ids=[rid("post0-1")]), "blocked"),
    (lambda m, e: m["items"][0].update(as_of="2026-07-01T00:00:00+00:00"), "at or after T"),
    (lambda m, e: m["items"][0].update(arm="A1"), "not a style item"),
    (lambda m, e: m["items"][0].update(kind="memory_qa"), "not a style item"),
    (lambda m, e: m["items"][1].update(record_ids=m["items"][0]["record_ids"]), "second item"),
    (lambda m, e: m.update(frozen_manifest_sha256="0" * 64), "another frozen manifest"),
    (lambda m, e: m.update(t="2026-08"), "T differs"),
    (lambda m, e: m.update(kind="dev_set"), "not a style dev manifest"),
])
def test_a_tampered_manifest_is_refused_even_with_its_own_hash(env, tmp_path, change, why):
    m = json.loads(env.sdev.read_text())
    change(m, env)
    bad = tmp_path / "bad.json"
    bad.write_bytes(canonical_bytes(m))
    with pytest.raises(FreezeError, match=why):
        devset.load_verified_style_dev(bad, manifest_hash(m), load_verified(env.manifest, env.sha))


def test_the_manifest_is_refused_under_a_wrong_hash_and_by_the_memory_qa_loader(env):
    freeze = load_verified(env.manifest, env.sha)
    for sha in (None, "f" * 64):
        with pytest.raises(FreezeError):
            devset.load_verified_style_dev(env.sdev, sha, freeze)
    with pytest.raises(FreezeError, match="not a dev manifest"):
        devset.load_verified_dev(env.sdev, env.sdev_sha, freeze)


def test_items_are_one_arms_own_and_the_other_arm_is_refused(env, capsys):
    a3 = env.items("A3")
    assert len(rows(a3)) == 50 and owner_only(a3)
    assert all(r["as_of"] < "2026-07" for r in rows(a3))
    assert env.run("A3o", a3, env.tmp / "r.jsonl") == 2
    assert "assigned to arm A3, not A3o" in capsys.readouterr().err and not (env.tmp / "r.jsonl").exists()


def test_replay_refuses_what_is_not_the_manifests_own_item(env, capsys):
    a3 = env.items("A3")
    # without the flags the items are not frozen test items
    assert rp.main(["run", *env.flags(), "--items", str(a3), "--owner-id", OWNER_A, "--claims-json", str(env.claims),
                    "--out", str(env.tmp / "r.jsonl")], backend_factory=lambda: Backend("A3o")) == 2
    changed = rows(a3)
    changed[0]["as_of"] = "2026-06-30T00:00:00+00:00"
    write_rows(env.tmp / "changed.jsonl", changed)
    assert env.run("A3", env.tmp / "changed.jsonl", env.tmp / "r.jsonl") == 2
    assert env.run("A3", a3, env.tmp / "r.jsonl", extra=["--qa-manifest", str(env.sdev), "--expect-qa-sha256", env.sdev_sha]) == 2
    base = ["items", *env.flags(), *env.sdev_flags(), "--out", str(env.tmp / "i.jsonl")]
    assert rp.main(base + ["--records", str(env.records)]) == 2  # no --arm
    assert rp.main(base + ["--arm", "A3"]) == 2  # no --records
    assert rp.main(["items", *env.flags(), "--records", str(env.records), "--arm", "A3", "--out", str(env.tmp / "i.jsonl")]) == 2
    assert not (env.tmp / "r.jsonl").exists() and not (env.tmp / "i.jsonl").exists()


def test_rows_are_marked_and_a_results_file_never_mixes_them_with_frozen_ones(env, capsys, monkeypatch):
    monkeypatch.setenv("SPLINTER_VAULT_INDEX", "none")  # the frozen style items are read by raters: a roster and the Vault setting
    write_rows(env.tmp / "roster.jsonl", [{"rater_id": "s1", "group": "stranger"}])
    a3, _ = env.replay_both()
    assert {(r["manifest_sha256"], r["style_dev_manifest_sha256"], r["arm"]) for r in rows(a3)} == {(env.sha, env.sdev_sha, "A3")}
    assert env.run("A3", env.items("A3", "again.jsonl"), a3) == 0  # its own file resumes
    frozen_items = env.tmp / "replay_items.jsonl"
    assert rp.main(["items", *env.flags(), "--records", str(env.records), "--out", str(frozen_items)]) == 0
    assert env_run_frozen(env, frozen_items, a3) == 2 and "style dev" in capsys.readouterr().err
    frozen_out = env.tmp / "results.jsonl"
    assert env_run_frozen(env, frozen_items, frozen_out) == 0
    assert env.run("A3o", env.items("A3o", "o.jsonl"), frozen_out) == 2


def env_run_frozen(env, items, out, arm="A3o"):
    return rp.main(["run", *env.flags(), "--items", str(items), "--owner-id", OWNER_A, "--claims-json", str(env.claims), "--out", str(out),
                    "--roster", str(env.tmp / "roster.jsonl")],
                   backend_factory=lambda: Backend(arm))


def test_every_reader_of_frozen_results_refuses_style_dev_rows(env, capsys, monkeypatch):
    a3, _ = env.replay_both()
    with pytest.raises(rp.ReplayInputError, match="not a result"):
        rp.load_results(a3)
    data = a3.read_bytes()
    monkeypatch.setattr(rn, "_make_client", lambda: pytest.fail("a client was made"))
    client = FakeClient()
    for argv in (["h2a", "--results", str(a3), "--extractions-out", str(env.tmp / "x.jsonl")],
                 ["h2b-flags", "--results", str(a3), "--out", str(env.tmp / "f.jsonl"), "--max-cost-usd", "1"],
                 ["h2b-sheet", "--results", str(a3), "--sheet-out", str(env.tmp / "s.jsonl"), "--key-out", str(env.tmp / "k.jsonl")],
                 ["mqa-sheet", "--results", str(a3), "--records", str(env.records), "--sheet-out", str(env.tmp / "s.jsonl"),
                  "--key-out", str(env.tmp / "k.jsonl")]):
        assert s9_grader.main(argv, client_factory=lambda: client) == 2, argv[0]
        assert "not a result" in capsys.readouterr().err
    assert client.calls == []
    with pytest.raises(rating_trials.RatingTrialError, match="not a result"):
        rating_trials.load_arm("A3", data, env.sha)


def test_the_must_abstain_sheet_reads_results_through_the_same_loader():
    """`must_abstain sheet` and `rating_trials` call `load_results` with no `style_dev`: nothing else may ask for it."""
    src = Path(rp.__file__).parent
    asking = {p.name for p in src.glob("*.py") if "style_dev=True" in p.read_text(encoding="utf-8")}
    assert asking == {"replay.py", "h2a_sample.py"}


# --- the join, the sheets, the gate ----------------------------------------------------------------------------------

def test_the_chain_from_draw_to_validate(env, capsys, monkeypatch):
    a3, a3o = env.replay_both()
    capsys.readouterr()
    rc, (items_path, key_path, again_path) = env.join(a3, a3o)
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["replies"] == 100 and report["recheck"] == 20
    items, key = rows(items_path), rows(key_path)
    assert [i["reply_id"] for i in items] == [f"v{n:03d}" for n in range(1, 101)]
    assert all(set(i) == {"reply_id", "prompt_message", "reply_text", "evidence_lines"} for i in items)
    assert [k["reply_id"] for k in key] == [i["reply_id"] for i in items]
    assert sorted(k["arm"] for k in key) == ["A3"] * 50 + ["A3o"] * 50
    assert [k["arm"] for k in key] != sorted(k["arm"] for k in key)  # shuffled
    assert all(f"reply to {k['item_id']}" in i["reply_text"] and k["arm"] in i["reply_text"] for i, k in zip(items, key))
    again = {r["reply_id"]: r for r in rows(again_path)}
    assert len(again) == 20 and all(again[i["reply_id"]] == i | {"human_claims": []} for i in items if i["reply_id"] in again)
    assert list(again) != sorted(again)  # a new order
    assert all(owner_only(p) for p in (items_path, key_path, again_path))
    # same seed, same files; another seed, another order
    assert env.join(a3, a3o, tag="2")[1][0].read_bytes() == items_path.read_bytes()
    assert env.join(a3, a3o, seed=4, tag="3")[1][0].read_bytes() != items_path.read_bytes()
    assert env.join(a3, a3o)[0] == 2  # never overwritten

    monkeypatch.setattr(rn, "_make_client", lambda: FakeClient())
    ext, sheet, adj, judged = (env.tmp / n for n in ("ext.jsonl", "sheet.jsonl", "adj.jsonl", "judged.jsonl"))
    assert h2a.main(["extract", "--items", str(items_path), "--out", str(ext)]) == 0
    assert h2a.main(["annotation-sheets", "--items", str(items_path), "--extractions", str(ext), "--human-out", str(sheet),
                     "--adjudication-out", str(adj), "--judge-verdicts-out", str(judged)]) == 0
    validate = ["validate", "--judge-verdicts", str(judged), "--jsonl", str(env.tmp / "annotations.jsonl")]
    filled = rows(adj)
    for r in filled:
        r["human_claims"] = [{"supported": True}]
        r["instrument_claims"][0]["matches"] = 0
    write_rows(env.tmp / "annotations.jsonl", filled)
    capsys.readouterr()
    h2a.main(validate)
    out = json.loads(capsys.readouterr().out)
    assert out["replies"] == 100 and out["recall"] == 1.0 and out["recheck"] is None
    recheck = [*validate, "--recheck-sheet", str(again_path)]
    assert h2a.main(recheck) == 2 and "second pass" in capsys.readouterr().err
    ids = {r["reply_id"] for r in rows(again_path)}
    write_rows(env.tmp / "annotations.jsonl", [r | {"human_claims": [{"supported": True, "second": r["reply_id"] != min(ids)}]} if r["reply_id"] in ids else r
                                               for r in filled])
    h2a.main(recheck)
    assert (got := json.loads(capsys.readouterr().out)["recheck"])["claims_in_both"] == got["replies"] == 20 and got["alpha"] is not None


def test_the_join_refuses_swapped_arms_foreign_rows_and_missing_replies(env, capsys):
    a3, a3o = env.replay_both()
    assert env.join(a3o, a3)[0] == 2
    short = rows(a3)[:-2]
    write_rows(env.tmp / "short.jsonl", short)
    assert env.join(env.tmp / "short.jsonl", a3o)[0] == 2 and "2 item(s)" in capsys.readouterr().err
    short[0]["step_down"] = True
    write_rows(env.tmp / "short.jsonl", short)
    rc, paths = env.join(env.tmp / "short.jsonl", a3o, extra=["--accept-missing"])
    report = json.loads(capsys.readouterr().out)
    assert rc == 0 and report["replies"] == 97 == len(rows(paths[0]))
    assert report["by_arm"]["A3"] == {"assigned": 50, "replies": 47, "missing": 2, "left_out": {"step_down": 1, "paused": 0}}
    for change in ({"style_dev_manifest_sha256": "0" * 64}, {"manifest_sha256": "0" * 64}, {"arm": "A3o"}, {"item_id": "sdev:9999"},
                   {"record_ids": [rid("post0-1")]}):
        bad = rows(a3)
        bad[0] |= change
        write_rows(env.tmp / "bad.jsonl", bad)
        assert env.join(env.tmp / "bad.jsonl", a3o, tag="bad")[0] == 2, change
        assert "invented" not in capsys.readouterr().err
    frozen_row = {k: v for k, v in rows(a3)[0].items() if k != "style_dev_manifest_sha256"}
    write_rows(env.tmp / "bad.jsonl", [frozen_row])
    assert env.join(env.tmp / "bad.jsonl", a3o, tag="bad", extra=["--accept-missing"])[0] == 2
    assert not (env.tmp / "v_itemsbad.jsonl").exists()


# --- the fallback ----------------------------------------------------------------------------------------------------

def _fallback(tmp_path, n_topic=10, n_pairwise=6):
    cands = world(threads=2)
    items = [manifest_item("style_topic", CELL, [rid(f"topic{n}")], [], arm_seed=1) for n in range(n_topic)]
    items += [manifest_item("style_pairwise", CELL, [rid(f"pair{n}")], [], arm_seed=1) for n in range(n_pairwise)]
    env = Env(tmp_path, cands, {"version": 4, "t": T, "seed": 1, "items": items})
    owner = "2026-01-01 Owner: invented evidence"
    results = [{"item_id": f"manifest:{i}", "arm": "A3", "manifest_sha256": env.sha, "record_ids": it["record_ids"], "prompt_message": "invented topic",
                "reply_text": f"invented reply {i}", "evidence_lines": [owner], "claim_checks": [], "guard_outcome": "pass"}
               for i, it in enumerate(items)]
    path = env.tmp / "results_a3.jsonl"
    write_rows(path, results)
    return env, path, results


def _sheets(env, results, seed=3, tag=""):
    paths = [env.tmp / f"{n}{tag}.jsonl" for n in ("owner", "second", "adj")]
    rc = h2a.main(["fallback-sheets", *env.flags(), "--results", str(results), "--seed", str(seed), "--sheet-out", str(paths[0]),
                   "--recheck-sheet-out", str(paths[1]), "--verdicts-out", str(paths[2])])
    return rc, paths


def _score(paths, *extra):
    return h2a.main(["fallback-score", "--sheet", str(paths[0]), "--verdicts", str(paths[2]), *extra])


def test_the_fallback_sheets_and_score(tmp_path, capsys):
    env, results, _ = _fallback(tmp_path)
    rc, paths = _sheets(env, results)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0 and report["replies"] == 16 and report["recheck"] == 4  # 20% of 16, rounded up
    owner, again, verdicts = map(rows, paths)
    assert len(owner) == 16 and all(r["human_claims"] == [] and "arm" not in r for r in owner)
    ids = {r["reply_id"] for r in again}
    assert len(ids) == len(again) == 4 and ids <= {r["reply_id"] for r in owner}
    assert _sheets(env, results, tag="2")[1][0].read_bytes() == paths[0].read_bytes()
    assert _score(paths) == 2 and "must be lists" in capsys.readouterr().err  # nothing marked yet
    for r in verdicts:
        r["human_claims"] = [{"supported": True}, {"supported": False}]
    write_rows(paths[2], verdicts)
    capsys.readouterr()
    assert _score(paths, "--holm-alpha", "0.0125", "--report-out", str(env.tmp / "h2a.json")) == 1  # half the claims ungrounded
    out = json.loads(capsys.readouterr().out)
    assert out["route"] == "owner" and out["recheck"] is None and out["h2a"] == h2a.score_h2a([(2, 1)] * 16, holm_alpha=0.0125)
    for r in verdicts:
        if r["reply_id"] in ids:
            r["human_claims"] = [{"supported": True, "second": True}, {"supported": False, "second": True}]
    write_rows(paths[2], verdicts)
    assert _score(paths, "--holm-alpha", "0.0125", "--recheck-sheet", str(paths[1])) == 1
    again_out = json.loads(capsys.readouterr().out)
    assert again_out["h2a"] == out["h2a"] and again_out["recheck"]["claims_in_both"] == 8 and again_out["recheck"]["alpha"] < 1
    write_rows(paths[2], verdicts[1:])
    assert _score(paths) == 2
    next(r for r in verdicts if r["reply_id"] not in ids)["human_claims"][0]["second"] = True
    write_rows(paths[2], verdicts)
    assert _score(paths, "--recheck-sheet", str(paths[1])) == 2 and "not on the recheck sheet" in capsys.readouterr().err


def test_the_fallback_refuses_another_arm_or_manifest_and_style_dev_rows(tmp_path, capsys):
    env, path, results = _fallback(tmp_path)
    for change in ({"arm": "A3o"}, {"manifest_sha256": "0" * 64}, {"item_id": "manifest:99"}, {"record_ids": [rid("other")]},
                   {"style_dev_manifest_sha256": "0" * 64}):
        write_rows(path, [results[0] | change, *results[1:]])
        assert _sheets(env, path)[0] == 2, change
        assert "invented" not in capsys.readouterr().err
    assert not (env.tmp / "owner.jsonl").exists()


def test_the_fallback_is_also_scored_without_the_items_the_training_export_flagged(tmp_path, capsys):
    env, results, _ = _fallback(tmp_path)
    _, paths = _sheets(env, results)
    verdicts = [r | {"human_claims": [{"supported": r["reply_id"] != "manifest:1"}]} for r in rows(paths[2])]
    write_rows(paths[2], verdicts)
    flagged = env.tmp / "overlap_flagged_items.txt"
    flagged.write_bytes(b"manifest:1\nmanifest:3\n")
    given = [*env.flags(), "--flagged-items", str(flagged), "--expect-flagged-sha256", hashlib.sha256(flagged.read_bytes()).hexdigest()]
    capsys.readouterr()
    _score(paths, "--holm-alpha", "0.0125", *given)
    out = json.loads(capsys.readouterr().out)
    got = out["h2a_without_flagged_items_sensitivity"]
    assert out["h2a"] == h2a.score_h2a([(1, 1)] + [(1, 0)] * 15, holm_alpha=0.0125)
    assert got["sample"] == h2a.score_h2a([(1, 0)] * 14)["sample"] and (got["flagged_items"], got["replies_left_out"]) == (2, 2)
    assert not any(k.startswith("primary_family_") for k in got)
    assert _score(paths, *given[:-2]) == 2 and "go together" in capsys.readouterr().err
    flagged.write_bytes(b"manifest:99\n")
    given[-1] = hashlib.sha256(flagged.read_bytes()).hexdigest()
    assert _score(paths, *given) == 2 and "not items of this frozen manifest" in capsys.readouterr().err


def test_the_sheets_of_missed_facts_are_blind_seeded_and_scored(tmp_path, capsys):
    env, results, made = _fallback(tmp_path, n_topic=40, n_pairwise=20)
    ext = env.tmp / "extractions.jsonl"
    write_rows(ext, [{"reply_id": r["item_id"], "instrument_sha256": "ab" * 32, "claims": ["LISTED one", "LISTED two"], "supported": [True, False]} for r in made])

    def draw(tag, seed=3, res=results):
        paths = [env.tmp / f"{n}{tag}.jsonl" for n in ("m_sheet", "m_marks", "m_judge")]
        return h2a.main(["missed-sheets", "--extractions", str(ext), "--results", str(res), "--seed", str(seed), "--sheet-out", str(paths[0]),
                         "--annotations-out", str(paths[1]), "--judge-verdicts-out", str(paths[2])]), paths

    rc, paths = draw("")
    report = json.loads(capsys.readouterr().out)
    assert rc == 0 and (report["replies"], report["shortfall"], report["replies_graded"]) == (50, 0, 60) and all(owner_only(p) for p in paths)
    assert "LISTED" not in paths[0].read_text() and "supported" not in paths[1].read_text()
    ids = [[r["reply_id"] for r in rows(p)] for p in paths]
    assert ids[0] == ids[1] == ids[2] and len(set(ids[0])) == 50
    assert draw("2")[1][0].read_bytes() == paths[0].read_bytes() != draw("3", seed=4)[1][0].read_bytes()
    assert draw("")[0] == 2  # never overwrites
    score = ["missed-score", "--annotations", str(paths[1]), "--judge-verdicts", str(paths[2])]
    capsys.readouterr()
    assert h2a.main(score) == 2 and "must be lists" in capsys.readouterr().err  # nothing marked yet
    marks = rows(paths[1])
    for r in marks:  # three facts each: the extractor listed two, and the third has no support
        r["human_claims"] = [{"supported": True}, {"supported": False}, {"supported": False}]
        for i, c in enumerate(r["instrument_claims"]):
            c["matches"] = i
    write_rows(paths[1], marks)
    assert h2a.main([*score, "--report-out", str(env.tmp / "missed.json")]) == 0
    got = json.loads((env.tmp / "missed.json").read_text())["unlisted_facts"]
    assert got["unlisted"]["share"] == pytest.approx(1 / 3) and got["unsupported_among_unlisted"]["share"] == 1.0
    assert got["unsupported_among_listed"]["share"] == 0.5 and "LISTED" not in (env.tmp / "missed.json").read_text()
    write_rows(paths[1], marks[1:])
    assert h2a.main(score) == 2
    other = env.tmp / "a3o.jsonl"
    write_rows(other, [r | {"arm": "A3o"} for r in made])
    capsys.readouterr()
    assert draw("4", res=other)[0] == 2 and "A3 replies only" in capsys.readouterr().err
