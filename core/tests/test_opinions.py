"""The Owner-written opinion prompts: the sealed manifest, the answers file and their replay (#153). Synthetic text only."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from splinter.eval import opinions
from splinter.eval import replay as rp
from splinter.eval.frozen import FreezeError
from splinter.eval.testset import manifest_hash
from file_modes import owner_only

AS_OF = "2026-12-01T09:00:00+05:30"
ARM_FLAGS = {"A2": ("--generator", "local", "--arm", "A2"), "A3": ("--generator", "local")}


def rows(n=60):
    return [{"prompt": f"synthetic prompt {k}", "answer": f"SECRET-ANSWER {k}"} for k in range(n)]


def jsonl(path: Path, data) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in data))
    return path


def build_argv(tmp_path, **change):
    a = {"--authored": tmp_path / "authored.jsonl", "--as-of": AS_OF, "--out": tmp_path / "om.json", "--answers-out": tmp_path / "answers.jsonl"}
    a.update({f"--{k.replace('_', '-')}": v for k, v in change.items()})
    return ["build", *(str(x) for kv in a.items() for x in kv)]


def test_build_seals_the_prompts_and_keeps_the_answers_apart(tmp_path, capsys):
    jsonl(tmp_path / "authored.jsonl", rows())
    assert opinions.main(build_argv(tmp_path)) == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    data = (tmp_path / "om.json").read_text()
    m = json.loads(data)
    assert report["items"] == 60 and report["opinion_manifest_sha256"] == manifest_hash(m) and m["as_of"] == AS_OF
    assert "SECRET-ANSWER" not in data + out and "synthetic prompt" not in out
    answers = [json.loads(x) for x in (tmp_path / "answers.jsonl").read_text().splitlines()]
    assert [a["item_id"] for a in answers] == [it["item_id"] for it in m["items"]] and answers[0]["real_answer"] == "SECRET-ANSWER 0"
    assert all(owner_only(tmp_path / f) for f in ("om.json", "answers.jsonl"))
    assert opinions.load_verified(tmp_path / "om.json", report["opinion_manifest_sha256"]).manifest == m
    assert opinions.main(build_argv(tmp_path)) == 2 and "two new files" in capsys.readouterr().err  # never overwritten
    assert opinions.main(build_argv(tmp_path, count=59, out=tmp_path / "x", answers_out=tmp_path / "x")) == 2


def test_build_writes_the_item_count_and_no_prompt_when_asked(tmp_path, capsys):
    jsonl(tmp_path / "authored.jsonl", rows())
    assert opinions.main(build_argv(tmp_path, counts_out=tmp_path / "answers.jsonl")) == 2 and "a third" in capsys.readouterr().err
    assert not (tmp_path / "answers.jsonl").exists()
    assert opinions.main(build_argv(tmp_path, counts_out=tmp_path / "c.json")) == 0
    sha = json.loads(capsys.readouterr().out)["opinion_manifest_sha256"]
    assert json.loads((tmp_path / "c.json").read_text()) == {"items": 60, "opinion_manifest_sha256": sha}


@pytest.mark.parametrize("data, why", [
    (rows(59), "59 opinion prompts given, 60 needed"),
    (rows(61), "61 opinion prompts given, 60 needed"),
    ([*rows(), {"prompt": "  SYNTHETIC prompt 0 ", "answer": "a"}], "line 61: the prompt repeats"),
    ([*rows(1), {"prompt": " ", "answer": "a"}], "line 2: need a prompt and an answer"),
    ([*rows(1), {"prompt": "p", "answer": ""}], "line 2: need a prompt and an answer"),
    ([*rows(1), {"answer": "SECRET-ANSWER"}], "line 2: need a prompt and an answer"),
    ([*rows(1), "SECRET-ANSWER"], "line 2: not a JSON object"),
])
def test_build_refuses_by_line_without_content(tmp_path, capsys, data, why):
    jsonl(tmp_path / "authored.jsonl", data)
    assert opinions.main(build_argv(tmp_path)) == 2
    err = capsys.readouterr().err
    assert why in err and "SECRET" not in err and "synthetic" not in err.lower()
    assert not (tmp_path / "om.json").exists() and not (tmp_path / "answers.jsonl").exists()


def test_build_refuses_a_time_with_no_zone_a_bad_line_and_the_public_repo(tmp_path, capsys):
    jsonl(tmp_path / "authored.jsonl", rows())
    for bad in ("2026-12-01T09:00:00", "yesterday"):
        assert opinions.main(build_argv(tmp_path, as_of=bad)) == 2 and "with a zone" in capsys.readouterr().err
    inside = Path(opinions.__file__).resolve().parents[4] / "opinions-must-not-exist"
    for flag in ("out", "answers_out"):
        assert opinions.main(build_argv(tmp_path, **{flag: inside})) == 2 and "public repo" in capsys.readouterr().err
    assert not inside.exists() and not (tmp_path / "om.json").exists()
    (tmp_path / "authored.jsonl").write_text('{"prompt": SECRET\n')
    assert opinions.main(build_argv(tmp_path)) == 2
    err = capsys.readouterr().err
    assert "line 1: not JSON" in err and "SECRET" not in err


def test_load_verified_refuses_what_was_not_sealed(tmp_path):
    m, _ = opinions.build_manifest(rows(2), AS_OF, count=2)
    path = tmp_path / "om.json"

    def refused(doc, sha, why):
        path.write_text(json.dumps(doc))
        with pytest.raises(FreezeError, match=why):
            opinions.load_verified(path, sha or manifest_hash(doc))

    with pytest.raises(FreezeError, match="no opinion manifest"):
        opinions.load_verified(None, "0" * 64)
    with pytest.raises(FreezeError, match="cannot be read"):
        opinions.load_verified(tmp_path / "missing", "0" * 64)
    refused(m, "nope", "64 lower-case hex")
    refused(m, "0" * 64, "refusing to run")
    refused(m | {"format": "other"}, None, "not an opinion manifest")
    refused(m | {"count": 3}, None, "count is wrong")
    refused(m | {"as_of": "2026-12-01"}, None, "as_of")
    refused(m | {"items": [m["items"][0], m["items"][0]]}, None, "item 2")
    refused(m | {"items": [m["items"][0] | {"prompt": "edited"}, m["items"][1]]}, None, "item 1")


# --- replay ------------------------------------------------------------------------------------------------------------

class Backend:
    def __init__(self, arm):
        self.arm = arm

    def replay(self, item):
        return {"model_id": "m", "step_down": False, "guard_outcome": "ok", "blocked": False, "cost_usd": 0.0, "reply_text": f"reply {item.item_id}",
                "evidence_ids": [], "evidence_lines": [], "claims": [], "claim_checks": []}


@pytest.fixture()
def replay_world(tmp_path, capsys, monkeypatch):
    """A frozen manifest, a sealed opinion manifest and its items file; the local generator is replaced."""
    monkeypatch.setattr("splinter.voice.generate.LocalGenerator", lambda *a, **k: object())
    frozen = {"items": [{"kind": "style_pairwise", "record_ids": ["a" * 64]}]}
    (tmp_path / "m.json").write_text(json.dumps(frozen))
    jsonl(tmp_path / "authored.jsonl", rows())
    assert opinions.main(build_argv(tmp_path)) == 0
    sha = json.loads(capsys.readouterr().out)["opinion_manifest_sha256"]
    base = ["--manifest", str(tmp_path / "m.json"), "--expect-sha256", manifest_hash(frozen)]
    sealed = ["--opinion-manifest", str(tmp_path / "om.json"), "--expect-opinion-sha256", sha]
    items = tmp_path / "items.jsonl"
    assert rp.main(["items", *base, *sealed, "--out", str(items)]) == 0
    assert json.loads(capsys.readouterr().out) == {"items": 60, "by_kind": {"opinion": 60}, "opinion_manifest_sha256": sha}
    (tmp_path / "claims.json").write_text("{}")
    jsonl(tmp_path / "roster.jsonl", [{"rater_id": "s1", "group": "stranger"}])  # opinion replies are read by others (`--roster`)
    monkeypatch.setenv("SPLINTER_VAULT_INDEX", "none")
    monkeypatch.delenv("SPLINTER_VAULT_INDEX_KEY", raising=False)

    def run(arm, out, *, items=items, sealed=sealed, flags=None):
        flags = ARM_FLAGS.get(arm, ("--arm", arm)) if flags is None else flags
        local = ("--base-model", str(tmp_path)) if "local" in flags else ()
        if arm in rp.READER_ARMS:
            local += ("--roster", str(tmp_path / "roster.jsonl"))
        rc = rp.main(["run", *base, *sealed, "--items", str(items), "--owner-id", "00000000-0000-4000-8000-00000000000a", "--claims-json",
                      str(tmp_path / "claims.json"), "--out", str(tmp_path / out), *flags, *local], backend_factory=lambda: Backend(arm))
        return rc, capsys.readouterr()

    return {"tmp": tmp_path, "base": base, "sealed": sealed, "sha": sha, "items": items, "run": run}


def test_opinion_items_replay_as_of_the_manifest_with_their_provenance(replay_world):
    w = replay_world
    item = json.loads(w["items"].read_text().splitlines()[0])
    assert item == {"item_id": item["item_id"], "prompt_message": "synthetic prompt 0", "as_of": AS_OF, "record_ids": [], "kind": "opinion"}
    for arm in ARM_FLAGS:
        rc, io = w["run"](arm, f"r_{arm}.jsonl")
        assert rc == 0, io.err
        got = rp.load_results(w["tmp"] / f"r_{arm}.jsonl")
        assert len(got) == 60 and {(r["kind"], r["arm"], r["opinion_manifest_sha256"]) for r in got} == {("opinion", arm, w["sha"])}
        assert {datetime.fromisoformat(r["as_of"]) for r in got} == {datetime.fromisoformat(AS_OF)}


def test_opinion_replay_refusals(replay_world):
    w = replay_world
    for arm, flags in (("A3o", ()), ("A1o", ("--arm", "A1o")), ("A0o", ("--arm", "A0o"))):
        rc, io = w["run"](arm, "no.jsonl", flags=flags)
        assert rc == 2 and "arms A0, A2, A3 only" in io.err
    rc, io = w["run"]("A3", "no.jsonl", sealed=[])
    assert rc == 2 and "give --opinion-manifest" in io.err
    first = json.loads(w["items"].read_text().splitlines()[0])
    for change in ({"prompt_message": "edited"}, {"as_of": "2026-12-02T09:00:00+05:30"}, {"item_id": "opinion:other"},
                   {"record_ids": ["a" * 64]}, {"kind": "style_pairwise", "record_ids": ["a" * 64]}):
        rc, io = w["run"]("A3", "no.jsonl", items=jsonl(w["tmp"] / "bad.jsonl", [first | change]))
        assert rc == 2 and "not an item of the verified opinion manifest" in io.err
    rc, io = w["run"]("A3", "no.jsonl", sealed=[*w["sealed"], "--qa-manifest", "x"])
    assert rc == 2 and not (w["tmp"] / "no.jsonl").exists()
    for extra in (["--records", "x"], ["--topics", "x"], ["--authored", "x"]):
        assert rp.main(["items", *w["base"], *w["sealed"], *extra, "--out", str(w["tmp"] / "no.jsonl")]) == 2
    assert not (w["tmp"] / "no.jsonl").exists()


def test_a_results_file_of_other_items_is_never_resumed_as_opinion(replay_world):
    w = replay_world
    rc, io = w["run"]("A3", "r.jsonl")
    assert rc == 0, io.err
    loaded = rp.load_items(w["items"], frozenset())
    with pytest.raises(rp.ReplayMismatch, match="another opinion manifest"):
        rp.replay_all(loaded, w["tmp"] / "r.jsonl", backend=Backend("A3"), manifest_sha256=w["base"][-1], opinion_manifest_sha256="0" * 64)
    with pytest.raises(rp.ReplayMismatch, match="another opinion manifest"):
        rp.replay_all(loaded, w["tmp"] / "r.jsonl", backend=Backend("A3"), manifest_sha256=w["base"][-1])
