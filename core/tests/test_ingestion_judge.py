"""The Claude sensitivity judge run from the ingestion CLI (issue #103): spend cap, fail closed, counts only.

Synthetic chats and a fake client only; the real API is never called.
"""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from splinter.ingestion.cli import main
from splinter.privacy.judge import (MODEL, PANEL_MODELS, SYSTEM, CappedClient, CostCapReached, panel_judge,
                                    prompt_sha256)
from file_modes import owner_only

TZ = "Europe/London"
SECRET_KEY = "planted-test-key-never-printed-0123456789"  # not key-shaped, so no secret scanner flags it
CHAT = (
    "[03/01/2024, 21:05:33] Friend B: kya hua kal?\n"
    "[03/01/2024, 21:06:00] Owner A: pichle hafte se neend nahi aa rahi\n"  # the judge flags it; no listed word
    "[03/01/2024, 21:06:30] Friend B: kab se? Friend B is worried\n"
    "[03/01/2024, 21:07:00] Owner A: psychology ka syllabus bhej do\n"  # a listed word; the judge clears it
    "[03/01/2024, 21:08:00] Owner A: pw: Xk9#mQ2$vL7!\n"  # a credential: dropped before the judge
)
LINE = re.compile(r"^\[(\d+)\] (.+?)( \(context only, do not label\))?: (.*)$")


class FakeClient:
    """Answers like the Messages API: flags every labelled message whose text holds one of `flag`."""

    def __init__(self, flag=("neend",), output_tokens=100, stop_reason="end_turn", error: Exception | None = None):
        self.flag, self.output_tokens, self.stop_reason, self.error = flag, output_tokens, stop_reason, error
        self.requests: list[dict] = []
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        if self.error is not None:
            raise self.error
        body = kw["messages"][0]["content"]
        start, end = map(int, re.search(r"Label messages (\d+) to (\d+)", body).groups())
        hits = []
        for line in body.splitlines():
            m = LINE.match(line)
            if m and not m.group(3) and start <= int(m.group(1)) <= end and any(f in m.group(4) for f in self.flag):
                hits.append({"i": int(m.group(1)), "kinds": ["health"]})
        return SimpleNamespace(stop_reason=self.stop_reason, model=kw["model"],
                               content=[SimpleNamespace(type="text", text=json.dumps({"sensitive": hits}))],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=self.output_tokens))

    def sent(self) -> str:
        return "\n".join(r["messages"][0]["content"] for r in self.requests)


def _chats(tmp_path: Path, n: int = 1) -> Path:
    d = tmp_path / "chats"
    d.mkdir()
    for k in range(n):
        (d / f"chat_with_friend_{k}.txt").write_text(CHAT, encoding="utf-8")
    return d


def _run(tmp_path: Path, *argv: str, client=None, consent="context-only", chats=1):
    key = tmp_path / "pseudonym.key"
    key.write_bytes(b"k" * 32)
    excl = tmp_path / "excl.json"
    excl.write_text("[]", encoding="utf-8")
    paths = {"out": tmp_path / "records.jsonl", "vault": tmp_path / "vault.jsonl",
             "cov": tmp_path.parent / f"{tmp_path.name}-coverage.json"}
    code = main(["--source", "whatsapp", "--input", str(_chats(tmp_path, chats)), "--owner-handle", "Owner A", "--tz", TZ,
                 "--exclude", str(excl), "--counterpart-consent", consent, "--out", str(paths["out"]),
                 "--vault-out", str(paths["vault"]), "--coverage", str(paths["cov"]), "--key-file", str(key), "--region", "IN", "--region", "GB", *argv],
                client=client)
    rows = {k: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() and k != "cov" else None
            for k, p in paths.items()}
    return code, rows, paths


def _texts(rows):
    return [r["text"] for r in rows]


def test_judge_on_routes_by_the_judge_not_the_word_list(tmp_path):
    fake = FakeClient()
    code, rows, paths = _run(tmp_path, "--judge", "claude", "--judge-max-cost-usd", "5", client=fake)
    assert code == 0
    assert _texts(rows["vault"]) == ["pichle hafte se neend nahi aa rahi"]
    assert "psychology ka syllabus bhej do" in _texts(rows["out"])  # the word list would have vaulted it
    assert not any("Xk9" in t for t in _texts(rows["out"]) + _texts(rows["vault"]))
    assert len(fake.requests) == 1 and fake.requests[0]["model"] == MODEL
    cov = json.loads(paths["cov"].read_text())
    j = cov["judge"]
    assert (j["mode"], j["model"], j["prompt_sha256"]) == ("claude", MODEL, prompt_sha256())
    assert (j["threads_judged"], j["messages_judged"], j["messages_flagged"], j["calls"]) == (1, 4, 1, 1)
    assert 0 < j["spent_usd"] <= j["max_cost_usd"] == 5
    k = cov["source_kinds"]["whatsapp"]
    assert (k["judged"], k["judge_flagged"], k["vault"], k["written"]) == (4, 1, 1, 3)


def test_judge_is_sent_only_consented_pseudonymised_credential_free_text(tmp_path):
    fake = FakeClient()
    _run(tmp_path, "--judge", "claude", "--judge-max-cost-usd", "5", client=fake)
    sent = fake.sent()
    assert "Friend B" not in sent and "Xk9" not in sent and "chat_with_friend" not in sent and "Owner A" not in sent
    assert "Person-" in sent and "owner: pichle hafte" in sent


def test_counterpart_consent_none_sends_owner_text_only(tmp_path):
    fake = FakeClient()
    code, _, _ = _run(tmp_path, "--judge", "claude", "--judge-max-cost-usd", "5", client=fake, consent="none")
    speakers = {LINE.match(x).group(2) for x in fake.sent().splitlines() if LINE.match(x)}
    assert code == 0 and speakers == {"owner"} and "kya hua" not in fake.sent()


def test_judge_off_is_the_word_list_and_never_calls_the_client(tmp_path):
    fake = FakeClient()
    code, rows, paths = _run(tmp_path, "--judge", "none", client=fake)
    assert code == 0 and fake.requests == []
    assert _texts(rows["vault"]) == ["psychology ka syllabus bhej do"]
    assert "pichle hafte se neend nahi aa rahi" in _texts(rows["out"])
    cov = json.loads(paths["cov"].read_text())
    assert cov["judge"] == {"mode": "none"} and cov["source_kinds"]["whatsapp"]["judged"] == 0


def test_judge_off_output_matches_a_run_without_any_client(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _, with_client, _ = _run(a, "--judge", "none", client=FakeClient())
    _, without, _ = _run(b, "--judge", "none")
    assert with_client["out"] == without["out"] and with_client["vault"] == without["vault"]


@pytest.mark.parametrize("fake", [FakeClient(stop_reason="max_tokens"),
                                  FakeClient(error=RuntimeError("echo of the request: pichle hafte se neend"))])
def test_judge_failure_fails_closed_and_writes_nothing(tmp_path, capsys, fake):
    code, rows, paths = _run(tmp_path, "--judge", "claude", "--judge-max-cost-usd", "5", client=fake)
    err = capsys.readouterr()
    assert code == 3
    assert not paths["out"].exists() and not paths["vault"].exists() and not paths["cov"].exists()
    assert "judge failed (RuntimeError); nothing written" in err.err
    assert "neend" not in err.err + err.out and "pichle" not in err.err + err.out


def test_cap_hit_stops_before_the_next_request_and_writes_nothing(tmp_path, capsys):
    # Each request's worst case is about $0.33 (16,000 output tokens at Opus 5.5's price); each bills $0.204 here.
    fake = FakeClient(output_tokens=10_000)
    code, _, paths = _run(tmp_path, "--judge", "claude", "--judge-max-cost-usd", "0.5", client=fake, chats=2)
    err = capsys.readouterr().err
    assert code == 3 and len(fake.requests) == 1
    assert not paths["out"].exists() and not paths["vault"].exists() and not paths["cov"].exists()
    assert "spend cap" in err and "nothing written" in err
    assert "4 messages in 1 threads judged, 1 flagged, 4 not judged; 1 requests, $0.2040 of $0.50" in err


def test_cap_below_one_request_sends_nothing(tmp_path):
    fake = FakeClient()
    code, _, paths = _run(tmp_path, "--judge", "claude", "--judge-max-cost-usd", "0.01", client=fake)
    assert code == 3 and fake.requests == [] and not paths["out"].exists()


def test_reports_hold_counts_and_no_text(tmp_path, capsys):
    _, _, paths = _run(tmp_path, "--judge", "claude", "--judge-max-cost-usd", "5", client=FakeClient())
    blob = paths["cov"].read_text() + "".join(capsys.readouterr())
    for raw in ("neend", "psychology", "kya hua", "Friend B", "Owner A", "Person-", "chat_with_friend", "Xk9"):
        assert raw not in blob, raw
    assert "judge claude" in blob


def test_the_api_key_never_appears_in_any_output(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET_KEY)
    outputs = []
    for n, fake in enumerate([FakeClient(), FakeClient(error=RuntimeError(f"invalid x-api-key {SECRET_KEY}"))]):
        d = tmp_path / str(n)
        d.mkdir()
        _, _, paths = _run(d, "--judge", "claude", "--judge-max-cost-usd", "5", client=fake)
        outputs += [p.read_text() for p in paths.values() if p.exists()]

    class Refused(Exception):
        pass

    def anthropic_client():
        raise Refused(f"could not authenticate with {SECRET_KEY}")

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=anthropic_client))
    d = tmp_path / "no-client"
    d.mkdir()
    code, _, paths = _run(d, "--judge", "claude", "--judge-max-cost-usd", "5")
    assert code == 2 and not paths["out"].exists()
    io = capsys.readouterr()
    assert "Claude client could not start (Refused)" in io.err
    assert SECRET_KEY not in "".join(outputs) + io.out + io.err


@pytest.mark.parametrize("extra", [
    [],  # the judge is a stated choice
    ["--judge", "claude"],  # the cap is required
    ["--judge", "claude", "--judge-max-cost-usd", "0"],
    ["--judge", "claude", "--judge-max-cost-usd", "1", "--judge-workers", "0"],
    ["--judge", "none", "--judge-max-cost-usd", "1"],
    ["--judge", "none", "--judge-workers", "2"],
    ["--judge", "gpt"],
])
def test_judge_flags_are_checked_before_anything_runs(tmp_path, extra):
    fake = FakeClient()
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path, *extra, client=fake)
    assert exc.value.code == 2 and fake.requests == [] and not (tmp_path / "records.jsonl").exists()


# --- CappedClient ------------------------------------------------------------------------------------------

def test_capped_client_refuses_an_unpriced_model_and_a_request_past_the_cap():
    fake = FakeClient()
    capped = CappedClient(fake, max_cost_usd=1.0)
    msg = [{"role": "user", "content": "Label messages 0 to 0.\n\n[0] owner: hi"}]
    with pytest.raises(CostCapReached):
        capped.messages.create(model="claude-unknown", max_tokens=10, messages=msg)
    with pytest.raises(CostCapReached):
        capped.messages.create(model=MODEL, max_tokens=60_000, messages=msg)  # $1.20 of output alone
    assert fake.requests == []
    capped.messages.create(model=MODEL, max_tokens=100, messages=msg)
    assert capped.calls == 1 and capped.spent_usd == pytest.approx((1000 * 4 + 100 * 20) / 1e6)
    with pytest.raises(ValueError):
        CappedClient(fake, max_cost_usd=0)


# --- the panel: two readers and a third for what they dispute -----------------------------------------------

FIRST, SECOND, THIRD = PANEL_MODELS


class PanelClient(FakeClient):
    """`says[model]` is {a word: the kinds that model gives any labelled message holding it}. `fail` is a model
    whose requests raise."""

    def __init__(self, says: dict, fail: str | None = None, stop: dict | None = None, **kw):
        super().__init__(**kw)
        self.says, self.fail, self.stop = says, fail, stop or {}

    def create(self, **kw):
        r = super().create(**kw)
        model = kw["model"]
        if model == self.fail:
            raise RuntimeError("boom: pichle hafte se neend")
        start, end = _asked(kw)
        hits = []
        for line in kw["messages"][0]["content"].splitlines():
            m = LINE.match(line)
            if m and not m.group(3) and start <= int(m.group(1)) <= end:
                kinds = [k for word, ks in self.says.get(model, {}).items() if word in m.group(4) for k in ks]
                if kinds:
                    hits.append({"i": int(m.group(1)), "kinds": kinds})
        r.content = [SimpleNamespace(type="text", text=json.dumps({"sensitive": hits}))]
        r.stop_reason = self.stop.get(model, "end_turn")
        return r

    def by(self, model: str) -> list[dict]:
        return [r for r in self.requests if r["model"] == model]


def _asked(request) -> tuple[int, int]:
    return tuple(map(int, re.search(r"Label messages (\d+) to (\d+)", request["messages"][0]["content"]).groups()))


def _shown(request) -> tuple[list[int], list[int]]:
    """(labelable, context only) message numbers in one request."""
    found = [LINE.match(x) for x in request["messages"][0]["content"].splitlines()]
    return ([int(m.group(1)) for m in found if m and not m.group(3)],
            [int(m.group(1)) for m in found if m and m.group(3)])


def _turns(n: int, *marked: int):
    return [("owner", f"flagme {i}" if i in marked else f"line {i}") for i in range(n)]


def test_panel_agreement_never_calls_the_third():
    says = {"flagme": ["health", "vice"]}
    fake = PanelClient({FIRST: says, SECOND: says})
    judge, counts = panel_judge(fake)
    assert judge(_turns(4, 2)) == [(), (), ("health", "vice"), ()]
    assert [r["model"] for r in fake.requests] == [FIRST, SECOND] and (counts.disputed, counts.undecided) == (0, 0)


def test_panel_readers_get_the_same_request_and_the_same_prompt():
    fake = PanelClient({SECOND: {"flagme": ["health"]}})
    panel_judge(fake)[0](_turns(3, 1))
    one, two, three = fake.by(FIRST)[0], fake.by(SECOND)[0], fake.by(THIRD)[0]
    assert {k: v for k, v in one.items() if k != "model"} == {k: v for k, v in two.items() if k != "model"}
    for r in (two, three):
        assert (r["system"], r["output_config"], r["max_tokens"]) == (SYSTEM, one["output_config"], one["max_tokens"])


@pytest.mark.parametrize("third, expected", [
    (["health"], ("health",)),  # sides with the first
    ([], ()),  # sides with the second
])
def test_panel_third_settles_a_dispute(third, expected):
    fake = PanelClient({FIRST: {"flagme": ["health"]}, THIRD: {"flagme": third}})
    judge, counts = panel_judge(fake)
    assert judge(_turns(3, 1)) == [(), expected, ()]
    assert (counts.disputed, counts.undecided) == (1, 0)


def test_panel_third_sides_with_the_second_on_kinds():
    fake = PanelClient({FIRST: {"flagme": ["health"]}, SECOND: {"flagme": ["vice"]}, THIRD: {"flagme": ["vice"]}})
    judge, counts = panel_judge(fake)
    assert judge(_turns(1, 0)) == [("vice",)] and (counts.disputed, counts.undecided) == (1, 0)


def test_panel_three_different_sets_give_every_kind():
    fake = PanelClient({FIRST: {"flagme": ["secret"]}, SECOND: {"flagme": ["health"]}, THIRD: {"flagme": ["vice"]}})
    judge, counts = panel_judge(fake)
    assert judge(_turns(2, 0)) == [("health", "secret", "vice"), ()]
    assert (counts.disputed, counts.undecided) == (1, 1)


def test_panel_third_labels_only_disputed_messages_with_six_before_and_two_after():
    fake = PanelClient({FIRST: {"flagme": ["health"]}})
    panel_judge(fake)[0](_turns(30, 10, 11, 20))
    assert [_shown(r) for r in fake.by(THIRD)] == [
        ([10, 11], [4, 5, 6, 7, 8, 9, 12, 13]),
        ([20], [14, 15, 16, 17, 18, 19, 21, 22])]
    assert "health" not in fake.by(THIRD)[0]["messages"][0]["content"]  # not told what the others said


def test_panel_long_dispute_is_split_at_the_chunk_size():
    fake = PanelClient({FIRST: {"flagme": ["health"]}})
    panel_judge(fake, chunk=2, workers=3)[0](_turns(5, 0, 1, 2))
    assert sorted(_asked(r) for r in fake.by(THIRD)) == [(0, 1), (2, 2)]


DISPUTE = {FIRST: {"neend": ["health"]}, SECOND: {}, THIRD: {"neend": ["health"]}}
PANEL = ("--judge", "panel", "--judge-max-cost-usd", "5")


def test_panel_run_routes_and_reports(tmp_path, capsys):
    fake = PanelClient(DISPUTE)
    code, rows, paths = _run(tmp_path, *PANEL, client=fake)
    assert code == 0 and _texts(rows["vault"]) == ["pichle hafte se neend nahi aa rahi"]
    assert [r["model"] for r in fake.requests] == [FIRST, SECOND, THIRD]
    j = json.loads(paths["cov"].read_text())["judge"]
    assert (j["mode"], j["models"], j["prompt_sha256"]) == ("panel", list(PANEL_MODELS), prompt_sha256())
    assert (j["disputed"], j["undecided"], j["calls"], j["messages_judged"], j["messages_flagged"]) == (1, 0, 3, 4, 1)
    assert "model" not in j and j["spent_usd"] == pytest.approx((1000 * (4 + 8 + 2) + 100 * (20 + 40 + 10)) / 1e6)
    out = capsys.readouterr().out
    for part in ("judge panel", *PANEL_MODELS, "1 disputed", "0 undecided", prompt_sha256()):
        assert part in out, part


def test_claude_report_fields_are_unchanged(tmp_path):
    _, _, paths = _run(tmp_path, "--judge", "claude", "--judge-max-cost-usd", "5", client=FakeClient())
    assert set(json.loads(paths["cov"].read_text())["judge"]) == {
        "mode", "model", "prompt_sha256", "threads_judged", "messages_judged", "messages_flagged", "calls",
        "spent_usd", "max_cost_usd"}


@pytest.mark.parametrize("model", PANEL_MODELS)
@pytest.mark.parametrize("how", ["error", "max_tokens", "refusal"])
def test_panel_failure_of_any_model_writes_nothing(tmp_path, capsys, model, how):
    fake = PanelClient(DISPUTE, fail=model) if how == "error" else PanelClient(DISPUTE, stop={model: how})
    code, _, paths = _run(tmp_path, *PANEL, client=fake)
    io = capsys.readouterr()
    assert code == 3 and not any(paths[k].exists() for k in ("out", "vault", "cov"))
    assert "judge failed (RuntimeError); nothing written" in io.err and "judge panel" in io.err
    assert "neend" not in io.err + io.out


@pytest.mark.parametrize("workers", ["1", "4"])
def test_a_stopped_run_goes_on_from_its_saved_replies(tmp_path, capsys, workers):
    replies = tmp_path / "replies.jsonl"
    argv = (*PANEL, "--judge-replies", str(replies), "--judge-workers", workers)
    (a := tmp_path / "a").mkdir(), (b := tmp_path / "b").mkdir(), (c := tmp_path / "c").mkdir()
    refused = PanelClient(DISPUTE, stop={SECOND: "refusal"})
    code, _, paths = _run(a, *argv, client=refused)
    assert code == 3 and not any(paths[k].exists() for k in ("out", "vault", "cov"))
    assert owner_only(replies)
    spent = sum(json.loads(x)["usd"] for x in replies.read_text().splitlines())
    with replies.open("a") as fh:
        fh.write('{"request": "half a li')  # killed while writing

    fake = PanelClient(DISPUTE)
    code, rows, paths = _run(b, *argv, client=fake)
    assert code == 0 and [r["model"] for r in fake.requests] == [SECOND, THIRD]  # the first model is not paid twice
    j = json.loads(paths["cov"].read_text())["judge"]
    assert (j["replies_reused"], j["calls"]) == (1, 4) and j["spent_usd"] > spent
    for raw in ("neend", "psychology", "Friend B", "Owner A", "Person-", "Xk9"):
        assert raw not in replies.read_text()

    again = PanelClient(DISPUTE)
    code, same, _ = _run(c, *argv, client=again)
    assert code == 0 and again.requests == [] and same == rows
    assert "3 saved replies reused" in capsys.readouterr().out


def test_saved_spend_counts_towards_the_cap(tmp_path):
    replies = tmp_path / "replies.jsonl"
    argv = ("--judge", "panel", "--judge-max-cost-usd", "0.8", "--judge-replies", str(replies))
    (a := tmp_path / "a").mkdir(), (b := tmp_path / "b").mkdir()
    _run(a, *argv, client=PanelClient(DISPUTE, output_tokens=10_000))
    fake = PanelClient(DISPUTE, output_tokens=10_000)
    code, _, _ = _run(b, *argv, client=fake)
    assert code == 3 and fake.requests == []


def test_an_unreadable_answer_is_asked_for_again(tmp_path):
    reply = lambda text: SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)],  # noqa: E731
                                         usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    path, answers = tmp_path / "r.jsonl", iter(["not json", '{"sensitive": []}'])
    inner = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: reply(next(answers))))
    kw = dict(model=MODEL, max_tokens=10, messages=[{"role": "user", "content": "x"}])
    for reused in (0, 0, 1):
        capped = CappedClient(inner, max_cost_usd=1, replies=path)
        r = capped.create(**kw)
        assert capped.reused == reused
    assert r.content[0].text == '{"sensitive": []}'


def test_panel_models_share_one_cap(tmp_path, capsys):
    # Billed: Opus $0.204, then Fable $0.408. Fable's worst case (about $0.65) is over what $0.80 leaves after Opus.
    fake = PanelClient(DISPUTE, output_tokens=10_000)
    code, _, paths = _run(tmp_path, "--judge", "panel", "--judge-max-cost-usd", "0.8", client=fake)
    assert code == 3 and [r["model"] for r in fake.requests] == [FIRST] and not paths["out"].exists()
    assert "spend cap" in capsys.readouterr().err


@pytest.mark.parametrize("mode, models", [("claude", PANEL_MODELS[:1]), ("panel", PANEL_MODELS)])
def test_estimate_sends_nothing_writes_nothing_and_needs_no_key(tmp_path, capsys, monkeypatch, mode, models):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "anthropic", None)  # importing the SDK would fail
    code, _, paths = _run(tmp_path, "--judge", mode, "--judge-estimate", "--vault-out", str(tmp_path / "v.jsonl"))
    out = capsys.readouterr().out
    assert code == 0 and not any(paths[k].exists() for k in ("out", "vault", "cov"))
    assert not (tmp_path / "v.jsonl").exists()
    for part in (*models, "total $", "4 messages in 1 threads", "1 token per 3 characters", "output tokens"):
        assert part in out, part
    assert [m for m in PANEL_MODELS if m in out] == list(models)
    assert ("3% of messages" in out) == (mode == "panel")
    for raw in ("neend", "Friend B", "Owner A", "Person-"):
        assert raw not in out


def test_estimate_never_touches_a_client_it_was_given(tmp_path):
    fake = FakeClient()
    code, _, _ = _run(tmp_path, "--judge", "panel", "--judge-estimate", "--judge-max-cost-usd", "5", client=fake)
    assert code == 0 and fake.requests == []


@pytest.mark.parametrize("extra", [["--judge", "panel"], ["--judge", "none", "--judge-estimate"],
                                   ["--judge", "none", "--judge-replies", "r.jsonl"]])
def test_panel_and_estimate_flags_are_checked(tmp_path, extra):
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path, *extra, client=FakeClient())
    assert exc.value.code == 2 and not (tmp_path / "records.jsonl").exists()


def test_a_system_prompt_sent_as_blocks_counts_in_full_towards_the_cap():
    text = "rules " * 500
    blocks = CappedClient.request_chars(system=[{"type": "text", "text": text}], messages=[{"role": "user", "content": "hi"}])
    assert blocks > CappedClient.request_chars(system=text, messages=[{"role": "user", "content": "hi"}]) >= len(text)
