"""A newer export of chats already imported (`--judge-labels`): old labels stay, only new messages are judged.

Synthetic chats and a fake client only; the real API is never called.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from splinter.ingestion.cli import main
from splinter.ingestion.judge_labels import windows
from splinter.privacy.judge import MODEL, PANEL_MODELS

from file_modes import owner_only
from test_ingestion_judge import LINE, FakeClient

START = datetime(2024, 1, 3, 21, 0)
PANEL = ("--judge", "panel", "--judge-max-cost-usd", "50")


def line(n: int) -> str:
    """Friend B's 20th and the Owner's 11th are sensitive to the judge, and none of these words is on the word list."""
    who = "Owner A" if n % 2 else "Friend B"
    text = f"neend nahi aayi {n}" if n in (11, 20, 111, 120) else f"plan {n}"
    return f"[{(START + timedelta(minutes=n)).strftime('%d/%m/%Y, %H:%M:%S')}] {who}: {text}"


@pytest.fixture
def chat(tmp_path):
    (tmp_path / "pseudonym.key").write_bytes(b"k" * 32)
    (tmp_path / "excl.json").write_text("[]")
    (tmp_path / "chats").mkdir()
    out = SimpleNamespace(**{n: tmp_path / f"{n}.jsonl" for n in ("records", "vault", "labels")}, coverage=tmp_path / "coverage.json")

    def export(lines, name="chat_one"):
        (tmp_path / "chats" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(*extra, client=None, judge=PANEL, labels=True, consent="context-only"):
        client = client or FakeClient()
        code = main(["--source", "whatsapp", "--input", str(tmp_path / "chats"), "--owner-handle", "Owner A", "--tz", "Europe/London",
                     "--exclude", str(tmp_path / "excl.json"), "--counterpart-consent", consent, "--out", str(out.records),
                     "--vault-out", str(out.vault), "--coverage", str(out.coverage), "--key-file", str(tmp_path / "pseudonym.key"),
                     "--region", "GB", *judge, *(("--judge-labels", str(out.labels)) if labels else ()), *extra], client=client)
        return code, client

    def stored():
        return out.records.read_text(), out.vault.read_text()

    export(map(line, range(1, 101)))
    assert run()[0] == 0
    return SimpleNamespace(out=out, export=export, run=run, stored=stored, files=lambda: {p: p.read_bytes() for p in vars(out).values()})


def labelled(client) -> list[str]:
    """The text of every message a request asked a label for."""
    found = (LINE.match(x) for x in client.sent().splitlines())
    return [m.group(4) for m in found if m and not m.group(3)]


def test_the_same_export_again_sends_nothing_and_changes_nothing(chat):
    before = chat.stored()
    assert "neend nahi aayi 11" in before[1] and "neend" not in before[0]
    code, client = chat.run()
    assert code == 0 and client.requests == [] and chat.stored() == before
    judge = json.loads(chat.out.coverage.read_text())["judge"]
    assert (judge["labels_kept"], judge["messages_judged"], judge["threads_judged"]) == (100, 0, 0)
    assert judge["kept_models"] == sorted(PANEL_MODELS)


def test_a_newer_export_judges_only_new_messages_and_ends_where_a_full_run_ends(chat):
    chat.export(map(line, range(1, 131)))
    code, client = chat.run()
    assert code == 0 and "plan 101" in labelled(client) and "neend nahi aayi 111" in labelled(client)
    assert "plan 50" not in client.sent()  # far from any new message
    judge = json.loads(chat.out.coverage.read_text())["judge"]
    assert (judge["labels_kept"], judge["messages_judged"], judge["messages_flagged"]) == (100, 30, 2)
    kept, labels = chat.stored(), chat.out.labels.read_text()
    chat.out.labels.unlink()
    code, full = chat.run()
    assert code == 0 and chat.stored() == kept and chat.out.labels.read_text() == labels
    assert len(labelled(full)) > 2 * len(labelled(client))


def test_an_old_label_stands_whatever_the_judge_would_say_now(chat):
    """Also for a Counterpart's sensitive message, which was dropped and is in no stored file."""
    chat.export(map(line, range(1, 104)))
    code, _ = chat.run(client=FakeClient(flag=("plan",)))
    records, vault = chat.stored()
    assert code == 0 and "neend" not in records and "neend nahi aayi 11" in vault and "neend nahi aayi 20" not in vault
    assert '"plan 99"' in records and '"plan 101"' in vault and "plan 102" not in records + vault


def test_a_new_chat_beside_the_old_one_is_judged_whole(chat):
    chat.export(map(line, range(1, 31)), name="chat_two")
    code, client = chat.run()
    assert code == 0 and labelled(client)[:30] == [line(n).split(": ", 1)[1] for n in range(1, 31)]
    assert chat.stored()[1].count("neend nahi aayi 11") == 2


@pytest.mark.parametrize("newer", [range(5, 131), None], ids=["starts later", "renamed file"])
def test_an_export_without_the_old_messages_is_refused_before_anything_is_sent(chat, tmp_path, capsys, newer):
    if newer:
        chat.export(map(line, newer))
    else:
        (tmp_path / "chats" / "chat_one.txt").rename(tmp_path / "chats" / "chat_1.txt")
    before = chat.files()
    code, client = chat.run()
    lost = 4 if newer else 100
    assert code == 2 and client.requests == [] and chat.files() == before
    err = capsys.readouterr().err
    assert f"{lost} messages of the last import are not in this export" in err and "plan" not in err
    assert chat.run("--max-changed", str(lost - 1))[0] == 2
    assert chat.run("--max-changed", str(lost))[0] == 0


def test_an_edited_message_is_judged_again_and_its_old_label_goes(chat):
    lines = [line(n) for n in range(1, 101)]
    lines[49] = lines[49].replace("plan 50", "neend kharab thi")
    chat.export(lines)
    assert chat.run()[0] == 2
    code, client = chat.run("--max-changed", "1")
    assert code == 0 and "neend kharab thi" in labelled(client) and "neend kharab thi" not in "".join(chat.stored())
    assert len(chat.out.labels.read_text().splitlines()) == 100


def test_somebody_who_takes_consent_back_leaves_the_labels_too(chat):
    code, client = chat.run("--max-changed", "50", consent="none")
    assert code == 0 and client.requests == []
    assert len(chat.out.labels.read_text().splitlines()) == 50
    assert {json.loads(x)["author"] for x in chat.stored()[0].splitlines()} == {"owner"}


def test_a_failed_run_leaves_every_file_as_it_was(chat):
    chat.export(map(line, range(1, 131)))
    before = chat.files()
    assert chat.run(client=FakeClient(stop_reason="max_tokens"))[0] == 3
    assert chat.files() == before


def test_the_estimate_counts_only_new_messages_and_writes_nothing(chat, capsys):
    chat.export(map(line, range(1, 131)))
    before = chat.files()
    capsys.readouterr()
    code, client = chat.run("--judge-estimate", judge=("--judge", "panel"))
    assert code == 0 and client.requests == [] and chat.files() == before
    assert "for 30 messages in 1 threads" in capsys.readouterr().out


def test_the_labels_file_is_private_and_holds_no_text(chat):
    text = chat.out.labels.read_text()
    assert owner_only(chat.out.labels) and len(text.splitlines()) == 100
    assert not any(raw in text for raw in ("neend", "plan", "Person-", "Friend B", "Owner A", "2024", "owner"))


def test_labels_of_another_judge_are_refused(chat, capsys):
    before = chat.files()
    code, client = chat.run(judge=("--judge", "claude", "--judge-max-cost-usd", "50"))
    assert code == 2 and client.requests == [] and chat.files() == before
    assert "another judge" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["not json", "[]", '{"message": "ab", "kinds": [], "judge": "panel", "models": ["m"]}',
                                 json.dumps({"message": "ab" * 32, "kinds": ["invented"], "judge": "panel", "models": [MODEL]}),
                                 json.dumps({"message": "ab" * 32, "kinds": [], "judge": "panel", "models": []}),
                                 json.dumps({"message": None, "kinds": [], "judge": "panel", "models": [MODEL]})])
def test_a_damaged_labels_file_is_refused_by_line_number(chat, capsys, bad):
    chat.out.labels.write_text(chat.out.labels.read_text() + bad + "\n")
    before = chat.files()
    code, client = chat.run()
    assert code == 2 and client.requests == [] and chat.files() == before
    assert "line 101" in capsys.readouterr().err


@pytest.mark.parametrize("extra, judge", [((), ("--judge", "none")), (("--max-changed", "-1"), PANEL)])
def test_flags_are_checked(chat, extra, judge):
    with pytest.raises(SystemExit) as exc:
        chat.run(*extra, judge=judge)
    assert exc.value.code == 2


def test_max_changed_needs_the_labels(chat):
    with pytest.raises(SystemExit):
        chat.run("--max-changed", "3", labels=False)


def test_windows_join_when_they_touch_and_cover_a_whole_thread():
    assert windows(range(40), 40) == [(0, 40, list(range(40)))]
    assert windows([], 40) == []
    assert windows([0, 30, 100], 120) == [(0, 6, [0]), (20, 36, [30]), (90, 106, [100])]
    assert windows([10, 20], 120) == [(0, 26, [10, 20])]
