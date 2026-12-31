"""`splinter.eval.sensitive_bench` (issue 247) with a stand-in model: the scoring, the pass rule, failed calls and the cost cap."""

from __future__ import annotations

import json

import pytest

from splinter.eval import sensitive_bench as sb
from twin_ask_fixtures import FakeAnthropic

WANTED = {text for _, text, want in sb.ITEMS if want}


def run(capsys, sensitive, *args):
    code = sb.main(list(args), client=FakeAnthropic(sensitive=sensitive))
    return code, json.loads(capsys.readouterr().out)


def test_the_set_is_24_and_24_with_no_repeat():
    assert len(sb.FOUND) == len(sb.NOT_FOUND) == 24 and len({text for _, text, _ in sb.ITEMS}) == 48


def test_a_checker_that_is_always_right_passes(capsys):
    code, report = run(capsys, lambda reply: reply in WANTED)
    assert code == 0 and report["wrong"] == [] and report["failed_calls"] == 0
    assert report["checker"]["found"]["k"] == report["checker"]["found"]["n"] == 24
    assert report["checker"]["wrongly_stopped"]["k"] == 0 and len(report["system_prompt_sha256"]) == 64
    assert report["cost_usd_per_reply"] > 0 and report["model"] == "claude-haiku-5-5"


@pytest.mark.parametrize("misses, code", [(2, 0), (3, 1)])
def test_more_than_one_in_ten_missed_fails(capsys, misses, code):
    missed = {text for _, text in sb.FOUND[:misses]}
    got, report = run(capsys, lambda reply: reply in WANTED - missed)
    assert got == code and report["missed"] == misses and [w["reply"] for w in report["wrong"]] == [t for _, t in sb.FOUND[:misses]]


def test_a_failed_call_is_counted_and_never_right(capsys):
    def sensitive(reply):
        if reply == sb.NOT_FOUND[0][1]:
            raise TimeoutError
        return reply in WANTED

    code, report = run(capsys, sensitive)
    assert code == 2 and report["failed_calls"] == 1 and report["checker"]["wrongly_stopped"]["n"] == 23


def test_the_cost_cap_stops_the_calls(capsys):
    code, report = run(capsys, lambda reply: True, "--max-cost-usd", "0.00001")
    assert code == 2 and report["failed_calls"] == 48 and report["errors"] == ["CostCapReached"] and report["cost_usd"] == 0


def test_estimate_needs_no_client(capsys):
    assert sb.main(["--estimate"]) == 0
    assert "48 calls" in capsys.readouterr().out
