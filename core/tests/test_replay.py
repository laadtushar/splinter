"""S9 eval runner, the parts without a database: items checked against the frozen manifest, the resumable
append-only results file, the cost and step-down stops, and the CLI's fail-closed checks. Fake backend, synthetic text."""

from __future__ import annotations

import contextlib
import io
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from splinter.eval import replay as rp
from splinter.eval.frozen import FreezeError
from splinter.eval.testset import FrozenTestSet, manifest_hash

from paid_fixtures import PRICE, pay

A, B, C = "aa" * 32, "bb" * 32, "cc" * 32
FROZEN = FrozenTestSet([A, B], sha256="0" * 64, context_ids=[C])
SHA = "1" * 64


def item_line(item_id="i1", ids=(A,), as_of="2026-03-01T10:00:00+00:00", **kw):
    return json.dumps({"item_id": item_id, "prompt_message": f"synthetic prompt {item_id}", "as_of": as_of, "record_ids": list(ids)} | kw)


class FakeBackend:
    def __init__(self, cost=0.01, fail=(), step_down_on=(), mark="SYNTHETIC-REPLY-TEXT"):
        self.calls, self.cost, self.fail, self.step_down_on, self.mark = [], cost, set(fail), set(step_down_on), mark
        self.preflights = 0

    def preflight(self):
        self.preflights += 1

    def replay(self, item):
        self.calls.append(item.item_id)
        if item.item_id in self.fail:
            raise RuntimeError(f"upstream {self.mark} {item.prompt_message}")
        return {"turn_id": f"t-{item.item_id}", "conversation_id": "c", "model_id": "claude-opus-5-5", "step_down": item.item_id in self.step_down_on,
                "guard_outcome": "ok", "blocked": False, "cost_usd": self.cost, "reply_text": f"{self.mark} {item.item_id}",
                "evidence_ids": [], "evidence_lines": ["2026-02-01 owner: synthetic evidence"], "claims": [], "claim_checks": []}


def jsonl(*lines):
    return "".join(line + "\n" for line in lines).encode("utf-8")


def items(n):
    return rp.load_items(jsonl(*(item_line(f"i{k}", ids=(A if k % 2 else B,)) for k in range(n))), FROZEN)


# --- items ---------------------------------------------------------------------------------------------------------

def test_items_must_name_test_items_of_the_frozen_manifest():
    assert [i.item_id for i in rp.load_items(jsonl(item_line("x", ids=(A, B))), FROZEN)] == ["x"]
    with pytest.raises(FreezeError, match="not a test item"):
        rp.load_items(jsonl(item_line("x", ids=(C,))), FROZEN)  # a neighbour is not a test item
    with pytest.raises(FreezeError):
        rp.load_items(jsonl(item_line("x", ids=("dd" * 32,))), FROZEN)


@pytest.mark.parametrize("line, why", [
    (item_line(as_of="2026-03-01T10:00:00"), "time zone"),
    (item_line(as_of="yesterday"), "ISO"),
    (item_line(ids=()), "record_ids"),
    (json.dumps({"item_id": "x", "as_of": "2026-03-01T10:00:00+00:00", "record_ids": [A]}), "prompt_message"),
    ("not json", "not JSON"),
])
def test_malformed_items_are_refused_by_line_number(line, why):
    with pytest.raises(rp.ReplayInputError, match=why) as e:
        rp.load_items(jsonl(line), FROZEN)
    assert "synthetic prompt" not in str(e.value)


def test_duplicate_items_and_an_empty_file_are_refused():
    with pytest.raises(rp.ReplayInputError, match="duplicate"):
        rp.load_items(jsonl(item_line("x"), item_line("x")), FROZEN)
    with pytest.raises(rp.ReplayInputError, match="no items"):
        rp.load_items(b"", FROZEN)


def test_build_items_prompts_with_the_counterpart_message_before_the_owner_reply():
    t0 = "2026-03-0{}T10:00:00+00:00"
    records = [
        {"content_hash": C, "event_date": t0.format(1), "thread": "Person-zzzzzzzz", "order": 0, "author": "Person-zzzzzzzz", "text": "chalo kal milte hain?"},
        {"content_hash": "ee" * 32, "event_date": t0.format(2), "thread": "Person-zzzzzzzz", "order": 1, "author": "owner", "text": "haan"},
        {"content_hash": A, "event_date": t0.format(3), "thread": "Person-zzzzzzzz", "order": 2, "author": "owner", "text": "the real reply"},
        {"content_hash": B, "event_date": t0.format(4), "thread": "Person-yyyyyyyy", "order": 0, "author": "owner", "text": "opens a thread"},
    ]
    manifest = {"items": [{"kind": "style_pairwise", "record_ids": [A], "strata": {"relationship_class": "harbourmate"}},
                          {"kind": "style_pairwise", "record_ids": [B], "strata": {}},
                          {"kind": "memory_qa", "item_id": "m1", "query": "when is the boat trip?", "as_of": t0.format(5), "record_ids": [B]}]}
    built, skipped = rp.build_items(manifest, records)
    assert built[0] == {"item_id": "manifest:0", "prompt_message": "chalo kal milte hain?", "as_of": t0.format(3), "record_ids": [A],
                        "relationship": "harbourmate", "kind": "style_pairwise"}
    assert built[1]["item_id"] == "m1" and built[1]["prompt_message"] == "when is the boat trip?"
    assert skipped["no_prompt"] == 1  # the thread opener has no earlier message
    assert rp.load_items(jsonl(*(json.dumps(b) for b in built)), FrozenTestSet([A, B]))


# --- the run -------------------------------------------------------------------------------------------------------

def test_every_item_is_written_with_its_provenance_and_a_rerun_resumes(tmp_path):
    out = tmp_path / "results.jsonl"
    b = FakeBackend()
    s = rp.replay_all(items(3), out, backend=b, manifest_sha256=SHA, run_id="r1", code_version="abc")
    assert (s.replayed, s.skipped, s.failed, s.stopped) == (3, 0, 0, None) and b.preflights == 1
    rows = rp.load_results(out)
    assert [r["item_id"] for r in rows] == ["i0", "i1", "i2"]
    assert {(r["run_id"], r["manifest_sha256"], r["code_version"]) for r in rows} == {("r1", SHA, "abc")}
    assert rows[0]["as_of"] == "2026-03-01T10:00:00+00:00" and rows[0]["prompt_message"] == "synthetic prompt i0"
    again = rp.replay_all(items(4), out, backend=b, manifest_sha256=SHA)
    assert (again.replayed, again.skipped) == (1, 3) and b.calls[-1] == "i3"


@pytest.mark.parametrize("changed", [{"prompt_message": "another synthetic prompt"}, {"as_of": "2026-03-02T10:00:00+00:00"}, {"ids": (B,)}])
def test_a_replay_does_not_resume_on_a_changed_question(tmp_path, changed):
    out = tmp_path / "r.jsonl"
    rp.replay_all(items(2), out, backend=FakeBackend(), manifest_sha256=SHA)
    ids = changed.pop("ids", (A,))
    again = rp.load_items(jsonl(item_line("i0", ids=(B,)), item_line("i1", ids=ids, **changed)), FROZEN)
    b = FakeBackend()
    with pytest.raises(rp.ReplayMismatch, match="another version of 1 of these questions") as e:
        rp.replay_all(again, out, backend=b, manifest_sha256=SHA)
    assert "i1" not in str(e.value) and not b.calls and b.preflights == 0


def test_a_failed_item_is_logged_without_text_and_retried_on_the_next_run(tmp_path):
    out, log = tmp_path / "r.jsonl", io.StringIO()
    s = rp.replay_all(items(3), out, backend=FakeBackend(fail={"i1"}), manifest_sha256=SHA, log=log)
    assert (s.replayed, s.failed) == (2, 1)
    assert "item_id=i1" in log.getvalue() and "SYNTHETIC" not in log.getvalue() and "prompt" not in log.getvalue()
    s = rp.replay_all(items(3), out, backend=FakeBackend(), manifest_sha256=SHA)
    assert (s.replayed, s.skipped) == (1, 2)


def test_a_step_down_turn_is_kept_and_stops_the_run(tmp_path):
    out = tmp_path / "r.jsonl"
    s = rp.replay_all(items(4), out, backend=FakeBackend(step_down_on={"i1"}), manifest_sha256=SHA, log=io.StringIO())
    assert s.stopped == "step_down" and s.replayed == 2
    assert [r["step_down"] for r in rp.load_results(out)] == [False, True]


def test_the_cost_cap_stops_before_the_next_item(tmp_path):
    out = tmp_path / "r.jsonl"
    s = rp.replay_all(items(5), out, backend=FakeBackend(cost=0.4), manifest_sha256=SHA, max_cost_usd=1.0)
    assert s.stopped == "max_cost" and s.replayed == 3 and s.cost_usd == pytest.approx(1.2)
    s = rp.replay_all(items(5), out, backend=FakeBackend(cost=0.4), manifest_sha256=SHA, max_cost_usd=1.0)
    assert s.replayed == 0 and s.stopped == "max_cost"  # what earlier runs spent counts too


def test_a_results_file_of_another_manifest_is_refused(tmp_path):
    out = tmp_path / "r.jsonl"
    rp.replay_all(items(1), out, backend=FakeBackend(), manifest_sha256=SHA)
    with pytest.raises(rp.ReplayMismatch):
        rp.replay_all(items(1), out, backend=FakeBackend(), manifest_sha256="2" * 64)


# --- CLI -----------------------------------------------------------------------------------------------------------

def manifest_file(tmp_path):
    m = {"items": [{"kind": "style_pairwise", "record_ids": [A], "context_ids": [C]}, {"kind": "style_pairwise", "record_ids": [B]}]}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m))
    return p, manifest_hash(m)


def test_the_cli_runs_only_on_the_verified_manifest_and_writes_outside_the_repo(tmp_path, capsys):
    from pathlib import Path

    m, sha = manifest_file(tmp_path)
    its = tmp_path / "items.jsonl"
    its.write_text(item_line("x", ids=(A,)) + "\n")
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    base = ["run", "--manifest", str(m), "--items", str(its), "--owner-id", "00000000-0000-4000-8000-00000000000a", "--claims-json", str(claims)]
    built = []
    factory = lambda: built.append(1) or FakeBackend()  # noqa: E731
    assert rp.main(base + ["--expect-sha256", "f" * 64, "--out", str(tmp_path / "o.jsonl")], backend_factory=factory) == 2
    assert "refusing to run" in capsys.readouterr().err and built == []
    repo_out = Path(rp.__file__).resolve().parents[4] / "replay-out.jsonl"
    assert rp.main(base + ["--expect-sha256", sha, "--out", str(repo_out)], backend_factory=factory) == 2
    assert "public repo" in capsys.readouterr().err and not repo_out.exists() and built == []
    assert rp.main(base + ["--expect-sha256", sha, "--out", str(tmp_path / "o.jsonl")], backend_factory=factory) == 0
    assert json.loads(capsys.readouterr().out)["replayed"] == 1
    assert rp.load_results(tmp_path / "o.jsonl")[0]["manifest_sha256"] == sha


def test_items_built_by_the_cli_never_overwrite_a_file(tmp_path, capsys):
    m, sha = manifest_file(tmp_path)
    recs = tmp_path / "records.jsonl"
    recs.write_text(json.dumps({"content_hash": A, "event_date": "2026-03-01T10:00:00+00:00", "thread": "t", "order": 0, "text": "x"}) + "\n")
    out = tmp_path / "items.jsonl"
    assert rp.main(["items", "--manifest", str(m), "--expect-sha256", sha, "--records", str(recs), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["skipped"] == {"no_as_of": 0, "no_prompt": 1, "no_record": 1, "no_topic": 0}
    assert rp.main(["items", "--manifest", str(m), "--expect-sha256", sha, "--records", str(recs), "--out", str(out)]) == 2


def test_replay_items_are_timezone_aware():
    (it,) = rp.load_items(jsonl(item_line("x", as_of="2026-03-01T15:30:00+05:30")), FROZEN)
    assert it.as_of == datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)


# --- what a failed item had cost ------------------------------------------------------------------------------------

class PaysThenFails(FakeBackend):
    def replay(self, item):
        pay()
        return super().replay(item)


class InChunks(PaysThenFails):
    batch_size = 4

    def ordered_batch(self, n):
        return SimpleNamespace(slot=lambda i: contextlib.nullcontext(), calls=[])


@pytest.mark.parametrize("backend", [PaysThenFails, InChunks])
def test_a_failed_item_counts_what_its_calls_had_cost_toward_the_cap(tmp_path, backend):
    log = io.StringIO()
    s = rp.replay_all(items(4), tmp_path / "out.jsonl", backend=backend(cost=0.3, fail=("i0", "i2")), manifest_sha256=SHA, log=log)
    assert (s.replayed, s.failed) == (2, 2) and s.cost_usd == pytest.approx(2 * 0.3 + 2 * PRICE)
    assert f"item_id=i0 error=RuntimeError cost_usd={PRICE:.6f}" in log.getvalue()


def test_failures_alone_reach_the_cost_cap(tmp_path):
    every = PaysThenFails(fail=[f"i{k}" for k in range(9)])
    s = rp.replay_all(items(9), tmp_path / "out.jsonl", backend=every, manifest_sha256=SHA, max_cost_usd=2.5 * PRICE, log=io.StringIO())
    assert (s.stopped, s.failed, len(every.calls)) == ("max_cost", 3, 3)


# --- who else reads the reply ----------------------------------------------------------------------------------------

def test_a_run_of_rated_items_needs_the_roster_with_names_and_the_vault_setting(tmp_path, capsys, monkeypatch):
    m, sha = manifest_file(tmp_path)
    its = tmp_path / "items.jsonl"
    its.write_text(item_line("x", ids=(A,), kind="style_pairwise") + "\n")
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    roster = tmp_path / "roster.jsonl"
    friend = {"rater_id": "g1", "group": "grantee", "threads": ["Person-zzzzzzzz"]}
    built = []

    def run(*extra, out="o.jsonl"):
        argv = ["run", "--manifest", str(m), "--expect-sha256", sha, "--items", str(its), "--owner-id", "00000000-0000-4000-8000-00000000000a",
                "--claims-json", str(claims), "--out", str(tmp_path / out), *extra]
        rc = rp.main(argv, backend_factory=lambda: built.append(1) or FakeBackend())
        return rc, capsys.readouterr().err

    monkeypatch.delenv("SPLINTER_VAULT_INDEX", raising=False)
    monkeypatch.delenv("SPLINTER_VAULT_INDEX_KEY", raising=False)
    rc, err = run()
    assert rc == 2 and "--roster" in err
    roster.write_text(json.dumps(friend) + "\n")
    rc, err = run("--roster", str(roster))
    assert rc == 2 and "SPLINTER_VAULT_INDEX" in err and built == []
    monkeypatch.setenv("SPLINTER_VAULT_INDEX", "none")
    assert run("--roster", str(roster))[0] == 0 and built == [1]
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    rc, err = run("--roster", str(roster), out="m.jsonl")
    assert rc == 2 and "not on Modal" in err and built == [1]
    monkeypatch.delenv("MODAL_TASK_ID")
    rc, err = run("--roster", str(roster), "--arm", "A0o", out="p.jsonl")
    assert rc == 2 and "--roster goes with arms" in err
