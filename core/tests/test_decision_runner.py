"""The decision-arm runner without a database or a model: the reply parse, the items file, the registered-bank check, resume and refusals,
the Clen target read. A stub backend; invented text only."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from elicitation_fixtures import HELDOUT_ROWS, bank_files, write_jsonl
from paid_fixtures import PRICE, pay
from splinter.eval import decision_runner as dr
from splinter.eval import decisions as dec
from splinter.eval import elicitation_arms as ea
from splinter.twin.vignettes import HeldOutSet
from file_modes import owner_only

AS_OF = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
GEN = {"base_model": "fake", "adapter_sha256": "a" * 64}


@pytest.mark.parametrize("reply,want", [("A", "A"), ("B.", "B"), ("(A) because", "A"), ("Option B: stay", "B"), ("\n\nb, since", None),
                                        ("A bit tired", None), ("I would pick A", None), ("", None), ("*A*", "A"), ("Both", None)])
def test_parse_choice(reply, want):
    assert dr.parse_choice(reply) == want


def test_items_are_checked_against_the_published_hash(tmp_path):
    f = bank_files(tmp_path)
    items, sha = dr.load_items(f.items, f.items_sha)
    assert [i.id for i in items] == ["h1", "h2", "h3"] and sha == f.items_sha
    with pytest.raises(dr.DecisionRunnerError, match="not the published"):
        dr.load_items(f.items, "0" * 64)


@pytest.mark.parametrize("bad", [{"id": "x", "scenario": "s"}, {"id": "x", "scenario": "s", "options": {"a": "1"}},
                                 {"id": "x", "scenario": " ", "options": {"a": "1", "b": "2"}}])
def test_a_malformed_item_is_refused(tmp_path, bad):
    p = write_jsonl(tmp_path / "i.jsonl", [bad])
    with pytest.raises(dr.DecisionRunnerError, match="items line 1"):
        dr.load_items(p, ea.file_sha256(p))


def test_a_repeated_id_and_an_empty_file_are_refused(tmp_path):
    p = write_jsonl(tmp_path / "i.jsonl", [HELDOUT_ROWS[0], HELDOUT_ROWS[0]])
    with pytest.raises(dr.DecisionRunnerError, match="repeated id"):
        dr.load_items(p, ea.file_sha256(p))
    q = write_jsonl(tmp_path / "e.jsonl", [])
    with pytest.raises(dr.DecisionRunnerError, match="no item"):
        dr.load_items(q, ea.file_sha256(q))


def test_the_items_must_be_the_registered_bank(tmp_path):
    f = bank_files(tmp_path)
    items, _ = dr.load_items(f.items, f.items_sha)
    manifest = HeldOutSet.load(f.manifest)
    dr.check_registered_bank(items, manifest)
    with pytest.raises(dr.DecisionRunnerError, match="not the registered held-out bank"):
        dr.check_registered_bank(items[:2], manifest)
    changed = [dr.HeldOutItem(i.id, i.scenario + " changed", i.options) for i in items]
    with pytest.raises(dr.DecisionRunnerError, match="not the registered held-out bank"):
        dr.check_registered_bank(changed, manifest)


def test_render_puts_the_options_in_their_stored_order(tmp_path):
    f = bank_files(tmp_path)
    items, _ = dr.load_items(f.items, f.items_sha)
    from splinter.twin.prompts import BundledPromptTemplates

    text = BundledPromptTemplates().get("o", "decision").text
    out = dr.render_decision(text, items[0])
    assert items[0].scenario in out and out.index("run for it") < out.index("take the next one")
    assert "{" not in out


def test_only_the_question_that_ends_the_prompt_is_replaced():
    msgs = [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "x"}, {"role": "user", "content": "Evidence: Q?\n\nQ?"}]
    assert dr.replace_question(msgs, "Q?", "R?") == [*msgs[:2], {"role": "user", "content": "Evidence: Q?\n\nR?"}]
    with pytest.raises(dr.DecisionRunnerError):
        dr.replace_question(msgs, "Z?", "R?")


class Stub:
    def __init__(self, arm="E0", replies=None, fail=(), step_down=()):
        self.arm, self.replies, self.fail, self.step_down = arm, replies or {}, set(fail), set(step_down)
        self.template = SimpleNamespace(sha256="t" * 64)
        self.asked: list[str] = []

    def provenance(self):
        return GEN

    def reply(self, item, as_of):
        self.asked.append(item.id)
        if item.id in self.fail:
            raise RuntimeError("synthetic failure naming invented text")
        return {"reply_text": self.replies.get(item.id, "A. because"), "cost_usd": 0.5, "step_down": item.id in self.step_down}


def items_of(tmp_path):
    f = bank_files(tmp_path)
    items, sha = dr.load_items(f.items, f.items_sha)
    return items, sha


def run(tmp_path, backend, **kw):
    items, sha = items_of(tmp_path)
    return dr.run_decisions(items, tmp_path / "out.jsonl", backend=backend, items_sha256=sha, as_of=AS_OF, run_id="r", code_version="c", **kw)


def test_a_failed_item_counts_what_its_calls_had_cost_toward_the_cap(tmp_path):
    class PaysThenFails(Stub):
        def reply(self, item, as_of):
            pay()
            return super().reply(item, as_of)

    s = run(tmp_path, PaysThenFails(fail=("h1",)))
    assert (s.written, s.failed) == (2, 1) and s.cost_usd == pytest.approx(2 * 0.5 + PRICE)
    (tmp_path / "out.jsonl").unlink()
    blank = PaysThenFails(replies=dict.fromkeys(("h1", "h2", "h3"), " "))  # an empty reply is a failure that was paid for
    s = run(tmp_path, blank, max_cost_usd=1.5 * PRICE)
    assert (s.stopped, s.failed, len(blank.asked)) == ("max_cost", 2, 2)


def test_one_row_per_item_and_a_format_break_is_kept_as_null(tmp_path):
    s = run(tmp_path, Stub(replies={"h2": "Hmm, hard to say"}))
    rows = dr.load_rows(tmp_path / "out.jsonl")
    assert (s.written, s.format_breaks, s.failed) == (3, 1, 0)
    assert {r["id"]: r["choice"] for r in rows} == {"h1": "A", "h2": None, "h3": "A"}
    assert rows[1]["text"] == "Hmm, hard to say" and rows[0]["generator"] == GEN and rows[0]["decision_template_sha256"] == "t" * 64
    assert owner_only(tmp_path / "out.jsonl")


def test_a_failed_item_writes_no_row_and_a_rerun_retries_only_it(tmp_path, capsys):
    s = run(tmp_path, Stub(fail={"h2"}))
    assert (s.written, s.failed) == (2, 1)
    assert "invented text" not in capsys.readouterr().err
    b = Stub()
    s2 = run(tmp_path, b)
    assert (s2.skipped, s2.written) == (2, 1) and b.asked == ["h2"]


@pytest.mark.parametrize("backend,match", [(Stub(arm="E1"), "another arm"), (None, None)])
def test_a_results_file_of_another_arm_is_refused(tmp_path, backend, match):
    run(tmp_path, Stub())
    if backend is not None:
        with pytest.raises(dr.DecisionRunnerError, match=match):
            run(tmp_path, backend)


def test_other_generator_prompt_asof_and_items_are_refused(tmp_path):
    run(tmp_path, Stub())
    other = Stub()
    other.provenance = lambda: {"base_model": "other"}
    with pytest.raises(dr.DecisionRunnerError, match="another generator"):
        run(tmp_path, other)
    other = Stub()
    other.template = SimpleNamespace(sha256="u" * 64)
    with pytest.raises(dr.DecisionRunnerError, match="another decision prompt"):
        run(tmp_path, other)
    items, sha = items_of(tmp_path)
    with pytest.raises(dr.DecisionRunnerError, match="As-of another date"):
        dr.run_decisions(items, tmp_path / "out.jsonl", backend=Stub(), items_sha256=sha, as_of=AS_OF.replace(day=16))
    with pytest.raises(dr.DecisionRunnerError, match="another item set"):
        dr.run_decisions(items, tmp_path / "out.jsonl", backend=Stub(), items_sha256="9" * 64, as_of=AS_OF)


def test_the_cost_ceiling_and_a_step_down_stop_the_run(tmp_path):
    s = run(tmp_path, Stub(), max_cost_usd=1.0)
    assert (s.written, s.stopped) == (2, "max_cost")


def test_a_step_down_reply_stops_the_run(tmp_path):
    s = run(tmp_path, Stub(step_down={"h1"}))
    assert (s.written, s.stopped) == (1, "step_down")


def test_an_unknown_arm_and_a_naive_as_of_are_refused(tmp_path):
    items, sha = items_of(tmp_path)
    with pytest.raises(dr.DecisionRunnerError, match="unknown arm"):
        dr.run_decisions(items, tmp_path / "o.jsonl", backend=Stub(arm="Z9"), items_sha256=sha, as_of=AS_OF)
    with pytest.raises(dr.DecisionRunnerError, match="time zone"):
        dr.run_decisions(items, tmp_path / "o.jsonl", backend=Stub(), items_sha256=sha, as_of=datetime(2026, 1, 15))


def test_clen_targets_come_from_e3s_rows_and_every_item_must_have_one(tmp_path):
    items, sha = items_of(tmp_path)
    rows = [{"id": i.id, "arm": "E3", "items_sha256": sha, "text": "A", "choice": "A", "context": {"e3_added_tokens": 10 + n}}
            for n, i in enumerate(items)]
    p = write_jsonl(tmp_path / "e3.jsonl", rows)
    assert dr.clen_targets(p, items, sha) == {"h1": 10, "h2": 11, "h3": 12}
    with pytest.raises(dr.DecisionRunnerError, match="not an E3 results file"):
        dr.clen_targets(p, items, "1" * 64)
    q = write_jsonl(tmp_path / "e3b.jsonl", rows[:2])
    with pytest.raises(dr.DecisionRunnerError, match="no added-token count for 1"):
        dr.clen_targets(q, items, sha)


def test_the_choice_file_shape_is_what_decisions_reads(tmp_path):
    run(tmp_path, Stub(replies={"h3": "B"}))
    rows = [json.loads(x) for x in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert all(r["choice"] in ("A", "B", None) and isinstance(r["id"], str) for r in rows)
    assert dec.ARMS and "E0" in dec.ARMS
