"""The Owner's own words taken out of a Gmail export on the computer that holds it (`ingestion.gmail_sent`). Invented mail only."""

from __future__ import annotations

import csv
import io
import json
import mailbox
import subprocess
import sys
import zipapp
import zipfile
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

import pytest

import splinter
from splinter.ingestion import gmail_sent as gs
from splinter.ingestion.parsers.gmail import recipient_contacts

from test_ingestion_gmail import FRIEND, OWNER, OWNER2, _mbox, _msg, _parse, _records

DAY = datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
SENT = {"X-Gmail-Labels": "Sent,Important", "X-GM-THRID": "17"}
THEIRS = "QUOKKA"  # stands in every text the Owner did not write
CLIENT = "Ana Client <ana@clients.example.org>"


def _attached(kind: str) -> EmailMessage:
    m = _msg(body="see what I attached", headers=SENT, when=DAY + timedelta(days=1))
    if kind == "mail":
        inner = _msg(frm=FRIEND, to=OWNER, body=f"{THEIRS} from an attached mail")
        m.add_attachment(inner)
    elif kind == "inline file":
        m.add_attachment(f"{THEIRS} from a file", filename="notes.txt", disposition="inline")
    else:
        m.add_attachment(f"{THEIRS} from a file", filename="notes.txt")
    return m


def _world(tmp_path: Path) -> Path:
    """One message of every kind the parser treats differently."""
    html = _msg(body="*Bold* start of a sentence that the mail program broke into two lines because it is\nlong, and a second one.\nA new line of mine.",
                headers=SENT, to=f"{FRIEND}, Zoë Example <zoe@example.net>", when=DAY + timedelta(days=2))
    html.add_alternative("<div><b>Bold</b> start of a sentence that the mail program broke into two lines because it is long, and a second one."
                         "</div><div>A new line of mine.</div>", subtype="html")
    invite = _msg(body="calendar", headers=SENT)
    invite.add_attachment("BEGIN:VCALENDAR", subtype="calendar")
    old_reply = _msg(body=f"yes, Friday\n\nOn Mon, 1 Jan 2024 at 10:00, Sam <sam@example.com> wrote:\n> {THEIRS} old words", headers=SENT,
                     when=DAY + timedelta(days=3))
    msgs = [_msg(headers=SENT, subject=f"{THEIRS} subject"), _attached("mail"), _attached("file"), _attached("inline file"), html, invite, old_reply,
            _msg(frm=OWNER2, body="from my other address\n- first point\n- second", headers=SENT, when=DAY + timedelta(days=4)),
            _msg(html="<p>only html<br>two lines</p>", headers=SENT, when=DAY + timedelta(days=5)),
            _msg(body=f"about the {THEIRS} contract", to=CLIENT, headers=SENT), _msg(body="to both", to=f"{FRIEND}, {CLIENT}", headers=SENT),
            _msg(frm=FRIEND, to=OWNER, body=f"{THEIRS} received"), _msg(frm=FRIEND, to=OWNER, body=f"{THEIRS} deleted", headers={"X-Gmail-Labels": "Trash"}),
            _msg(body="draft", headers={"X-Gmail-Labels": "Drafts"}), _msg(body="note to self", to=OWNER, headers=SENT),
            _msg(body="Café größe नमस्ते, From my side: ok", headers=SENT, when=DAY + timedelta(days=6)),
            _msg(body="From the first word on", headers=SENT, when=DAY + timedelta(days=7))]
    return _mbox(tmp_path, *msgs, name="All mail Including Spam and Trash.mbox")


def _unzip(out: Path) -> list[Path]:
    for z in sorted(out.glob("sent-*.mbox.zip")):
        zipfile.ZipFile(z).extractall(out / "parts")
    return sorted((out / "parts").glob("*.mbox"))


def _key(r):
    return r.content_hash, r.body, r.counterparts, r.thread_ref


def _never(tmp_path: Path) -> Path:
    p = tmp_path / "gmail.txt"
    p.write_text("clients.example.org  # left out\n", encoding="utf-8")
    return p


def test_the_parts_import_to_the_same_records_as_the_whole_mailbox(tmp_path, capsys, monkeypatch):
    box = _world(tmp_path)
    monkeypatch.setattr(gs, "PART_BYTES", 1500)
    assert gs.main([str(box), "--never", str(_never(tmp_path))]) == 0
    parts = _unzip(tmp_path / "splinter-gmail")
    got = [r for p in parts for r in _records(p)]
    want = _records(box, exclude=frozenset({"clients.example.org"}))
    assert len(parts) > 1 and all(p.stat().st_size <= 2500 for p in parts)
    assert [_key(r) for r in got] == [_key(r) for r in want] and len(want) == 10
    printed = capsys.readouterr().out
    assert "written 10" in printed and "left out by the list 2" in printed and "no words of their own 1" in printed
    counts = (tmp_path / "splinter-gmail" / "counts.json").read_text(encoding="utf-8")
    assert json.loads(counts) == {"written": 10, "left_out_by_the_list": 2, "no_words_of_their_own": 1}


def test_nothing_that_is_not_the_owners_own_words_is_written(tmp_path):
    box = _world(tmp_path)
    assert gs.main([str(box), "--never", str(_never(tmp_path))]) == 0
    text = "\n".join(p.read_bytes().decode() + "\n".join(r.body for r in _records(p)) for p in _unzip(tmp_path / "splinter-gmail"))
    assert THEIRS in box.read_text(encoding="utf-8") and THEIRS not in text
    assert "clients.example.org" not in text and "Subject:" not in text and "X-Gmail-Labels" not in text and "Lunch" not in text


def test_the_first_run_writes_the_list_of_people_and_no_message(tmp_path, capsys):
    box = _world(tmp_path)
    assert gs.main([str(box)]) == 0
    out = tmp_path / "splinter-gmail"
    assert [p.name for p in out.iterdir()] == ["recipients.csv"]
    rows = {r["address"]: r for r in csv.DictReader(io.StringIO((out / "recipients.csv").read_text(encoding="utf-8-sig")))}
    assert set(rows) == {"sam@example.com", "zoe@example.net", "ana@clients.example.org"}
    assert rows["ana@clients.example.org"] == {"address": "ana@clients.example.org", "names": "Ana Client | Ana", "messages": "2", "first": "2024-05-01",
                                           "last": "2024-05-01", "sent_from": OWNER}
    assert rows["sam@example.com"]["sent_from"] == f"{OWNER2} | {OWNER}" and rows["zoe@example.net"]["names"] == "Zoë Example | Zoë"
    text = (out / "recipients.csv").read_text(encoding="utf-8")
    assert THEIRS not in text and "attached" not in text
    shown = capsys.readouterr().out
    assert OWNER in shown and OWNER2 in shown and "No mail was copied" in shown
    assert gs.read_recipients(out / "recipients.csv") == recipient_contacts(box, frozenset({OWNER, OWNER2}))


def test_it_overwrites_nothing_and_says_what_is_wrong(tmp_path, capsys, monkeypatch):
    box = _world(tmp_path)
    assert gs.main([str(box)]) == 0
    before = (tmp_path / "splinter-gmail" / "recipients.csv").read_bytes()
    capsys.readouterr()
    assert gs.main([str(box)]) == 2 and "recipients.csv is there already" in capsys.readouterr().err
    assert (tmp_path / "splinter-gmail" / "recipients.csv").read_bytes() == before
    empty = tmp_path / "empty.txt"
    empty.write_text("# nobody yet\n")
    for argv, why in (([str(tmp_path / "gone.mbox")], "not there"), ([str(box), "--never", str(tmp_path / "gone.txt")], "cannot be read"),
                      ([str(box), "--never", str(empty)], "names nobody"), ([str(box), "--me", "nobody@example.com"], "no message from")):
        assert gs.main([*argv, "--out", str(tmp_path / "other")]) == 2 and why in capsys.readouterr().err
    unlabelled = _mbox(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, _msg())
    assert gs.main([str(unlabelled)]) == 2 and "--me" in capsys.readouterr().err
    assert gs.main([str(unlabelled), "--me", OWNER.upper()]) == 0
    monkeypatch.chdir(tmp_path / "x")
    assert gs.main(["--me", OWNER, "--out", str(tmp_path / "found")]) == 0  # the one mailbox of the folder
    monkeypatch.chdir(tmp_path / "other" if (tmp_path / "other").exists() else tmp_path.parent)
    assert gs.main([]) == 2 and ".mbox files in this folder" in capsys.readouterr().err


def test_one_file_runs_it_with_nothing_installed(tmp_path):
    box = _world(tmp_path)
    app = tmp_path / "gmail_sent.pyz"
    zipapp.create_archive(Path(splinter.__file__).parent.parent, app, main="splinter.ingestion.gmail_sent:main",
                          filter=lambda p: "__pycache__" not in p.parts and ".egg-info" not in str(p))
    # -I -S: no site-packages, no environment, no current folder on the path
    done = subprocess.run([sys.executable, "-I", "-S", str(app), str(box), "--never", str(_never(tmp_path))], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "written 10" in done.stdout and (tmp_path / "splinter-gmail" / "sent-01.mbox.zip").is_file()


def test_only_the_wanted_messages_are_read_whole(tmp_path, monkeypatch):
    """A mailbox is many GB of attachments and other people's mail."""
    read = []
    real = gs.Mailbox.message
    monkeypatch.setattr(gs.Mailbox, "message", lambda self, key: read.append(key) or real(self, key))
    box = _world(tmp_path)
    assert gs.main([str(box), "--never", str(_never(tmp_path))]) == 0
    assert len(read) == 11 and len(list(mailbox.mbox(box))) == 17  # ten written, and the invitation
    read.clear()
    _parse(box, exclude=frozenset({"clients.example.org"}))
    assert len(read) == 11


@pytest.mark.parametrize("argv", [["--help"]])
def test_help_names_every_option(argv, capsys):
    with pytest.raises(SystemExit):
        gs.main(argv)
    assert {"--never", "--me", "--out"} <= set(capsys.readouterr().out.replace(",", " ").split())
