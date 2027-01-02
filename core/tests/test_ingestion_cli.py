"""The ingestion CLI over every source, the per-chat consent gate and the coverage report. Synthetic data only."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from test_ingestion_documents import LETTER, _entry
from test_ingestion_documents import _folder as _doc_folder
from test_ingestion_gmail import FRIEND, OWNER as GMAIL_OWNER, _mbox, _msg
from test_ingestion_instagram import THREAD, _export as _ig_export
from test_ingestion_linkedin import _export as _li_export
from test_ingestion_whatsapp import IOS

from splinter.eval.freeze_input import load_ingested
from splinter.ingestion.cli import main
from file_modes import owner_only

TZ = "Europe/London"
CHAT = ("whatsapp", "instagram", "linkedin")


def _run(tmp_path: Path, *argv: str, client=None) -> tuple[int, list[dict]]:
    key = tmp_path / "pseudonym.key"
    key.write_bytes(b"k" * 32)
    out = tmp_path / "records.jsonl"
    argv = list(argv)
    source = argv[argv.index("--source") + 1] if "--source" in argv else None
    if source in CHAT and "--counterpart-consent" not in argv:  # the consent flag is required; most tests state context-only
        argv += ["--counterpart-consent", "context-only"]
    if "--judge" not in argv:  # the judge choice is required; most tests run the word list
        argv += ["--judge", "none"]
    if "--region" not in argv:  # so is the region
        argv += ["--region", "IN", "--region", "GB"]
    code = main([*argv, "--out", str(out), "--key-file", str(key)], client=client)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    return code, rows


def _excl(tmp_path: Path, entries: list | str, name="excl.json") -> str:
    p = tmp_path / name
    p.write_text(entries if isinstance(entries, str) else json.dumps(entries), encoding="utf-8")
    return str(p)


def _entry_x(source: str, thread: str, reason="not consented") -> dict:
    return {"source": source, "thread": thread, "reason": reason, "timestamp_ms": 1766200000000}


# --- each source through the CLI ---------------------------------------------------------------------------

def test_whatsapp_through_cli(tmp_path):
    chat = tmp_path / "chats"
    chat.mkdir()
    (chat / "chat_with_friend.txt").write_text(IOS, encoding="utf-8")
    code, rows = _run(tmp_path, "--source", "whatsapp", "--input", str(chat), "--owner-handle", "Owner A", "--tz", TZ,
                      "--exclude", _excl(tmp_path, ""))
    assert code == 0 and len(rows) == 3
    assert {r["author"] == "owner" for r in rows} == {True, False}
    cp = [r for r in rows if r["author"] != "owner"][0]
    assert cp["author"].startswith("Person-") and (cp["quotable"], cp["trainable"]) == (False, False)  # context-only
    blob = json.dumps(rows)
    assert "Friend B" not in blob and "chat_with_friend" not in blob


@pytest.mark.parametrize("source, text", [("whatsapp", IOS), ("instagram", None)])
def test_an_owner_name_that_wrote_nothing_is_refused(tmp_path, capsys, source, text):
    """A misspelt name would store every message as the other person's, and the import would look fine."""
    export = tmp_path / "chats"
    if text:
        export.mkdir()
        (export / "chat.txt").write_text(text, encoding="utf-8")
    else:
        export = _ig_export(tmp_path)
    code, rows = _run(tmp_path, "--source", source, "--input", str(export), "--owner-handle", "Ownr A", "--tz", TZ,
                      "--exclude", _excl(tmp_path, ""))
    assert code == 2 and rows == [] and "is by --owner-handle Ownr A" in capsys.readouterr().err


def test_instagram_through_cli_single_thread_and_inbox(tmp_path):
    thread = _ig_export(tmp_path)
    for target in (thread, thread.parent):
        code, rows = _run(tmp_path, "--source", "instagram", "--input", str(target), "--owner-handle", "Test Owner",
                          "--tz", TZ, "--exclude", _excl(tmp_path, []))
        assert code == 0 and rows
        blob = json.dumps(rows, ensure_ascii=False)
        for raw in ("testfriend", "Test Friend", THREAD):
            assert raw not in blob
        assert all(r["thread"].startswith("Person-") for r in rows)


def test_linkedin_through_cli_keeps_kinds(tmp_path):
    code, rows = _run(tmp_path, "--source", "linkedin", "--input", str(_li_export(tmp_path)), "--owner-handle", "Test Owner",
                      "--exclude", _excl(tmp_path, ""))
    assert code == 1  # the export's one unreadable date row is reported, as the parser tests expect
    assert {r["source_kind"] for r in rows} == {"linkedin_message", "linkedin_post", "linkedin_comment"}
    assert "example.com" not in json.dumps(rows) and "conv-1" not in json.dumps(rows)


def test_documents_through_cli(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    _doc_folder(folder, {"letter.txt": LETTER}, [_entry("letter.txt")])
    code, rows = _run(tmp_path, "--source", "documents", "--input", str(folder), "--owner-handle", "Owner A")
    assert code == 0 and [r["source_kind"] for r in rows] == ["document"] * 3
    assert all(r["author"] == "owner" and "letter" not in r["thread"] for r in rows)


def test_gmail_takeout_mbox_path_is_read_as_is(tmp_path):
    takeout = tmp_path / "Takeout" / "Mail"
    takeout.mkdir(parents=True)
    mbox = _mbox(takeout, _msg(), _msg(body="in spam", headers={"X-Gmail-Labels": "Spam"}),
                 name="All mail Including Spam and Trash.mbox")
    exclude = tmp_path / "ex.txt"
    exclude.write_text("")
    code, rows = _run(tmp_path, "--source", "gmail", "--input", str(mbox), "--owner-address", GMAIL_OWNER,
                      "--exclude", str(exclude))
    assert code == 0 and len(rows) == 1 and rows[0]["source_kind"] == "gmail_message"


# --- the consent gate --------------------------------------------------------------------------------------

@pytest.mark.parametrize("source", ["whatsapp", "instagram", "linkedin"])
def test_chat_source_without_exclude_is_refused(tmp_path, source):
    with pytest.raises(SystemExit) as exc:
        main(["--source", source, "--input", str(tmp_path), "--owner-handle", "X", "--tz", TZ, "--out", str(tmp_path / "o"),
              "--key-file", str(tmp_path / "k"), "--judge", "none", "--region", "IN", "--region", "GB"] if source != "linkedin" else
             ["--source", source, "--input", str(tmp_path), "--owner-handle", "X", "--out", str(tmp_path / "o"),
              "--key-file", str(tmp_path / "k"), "--judge", "none", "--region", "IN", "--region", "GB"])
    assert exc.value.code == 2 and not (tmp_path / "o").exists()


def test_mail_the_list_leaves_out_is_counted_and_other_skipped_mail_is_not(tmp_path):
    mbox = _mbox(tmp_path, _msg(body="kept"), _msg(body="left out", to=f"{FRIEND}, boss@employer.example.org"),
                 _msg(body="left out too", to="boss@employer.example.org"), _msg(frm="boss@employer.example.org", to=GMAIL_OWNER, body="received"),
                 _msg(body="draft", to="boss@employer.example.org", headers={"X-Gmail-Labels": "Drafts"}))
    cov = tmp_path / "coverage.json"
    code, rows = _run(tmp_path, "--source", "gmail", "--input", str(mbox), "--owner-address", GMAIL_OWNER,
                      "--exclude", _excl(tmp_path, "employer.example.org\n", "never.txt"), "--coverage", str(cov))
    assert code == 0 and [r["text"] for r in rows] == ["kept"]
    assert json.loads(cov.read_text())["records_excluded"] == 2


def test_excluded_instagram_thread_is_never_opened_only_counted(tmp_path):
    keep = _ig_export(tmp_path)
    other = tmp_path / "secretperson_9"
    other.mkdir()
    # a readable thread with a sentinel: if it were opened, the sentinel would reach the records
    (other / "message_1.json").write_text(json.dumps({"participants": [], "messages": [
        {"sender_name": "Test Owner", "timestamp_ms": 1_700_000_000_000, "content": "SENTINEL-EXCLUDED"}]}), encoding="utf-8")
    cov = tmp_path.parent / f"{tmp_path.name}-cov.json"
    args = ["--source", "instagram", "--input", str(tmp_path), "--owner-handle", "Test Owner", "--tz", TZ]
    code, rows = _run(tmp_path, *args, "--exclude", _excl(tmp_path, [_entry_x("instagram", "SecretPerson_9")]),
                      "--coverage", str(cov))
    assert code == 0 and rows and "SENTINEL" not in json.dumps(rows)
    d = json.loads(cov.read_text())
    assert (d["chats"], d["chats_excluded"]) == (2, 1) and keep.exists()
    # without the exclusion the same thread is imported
    _, rows2 = _run(tmp_path, *args, "--exclude", _excl(tmp_path, ""))
    assert "SENTINEL-EXCLUDED" in json.dumps(rows2)


def test_excluded_linkedin_conversation_is_dropped_and_counted(tmp_path):
    cov = tmp_path.parent / f"{tmp_path.name}-li.json"
    _run(tmp_path, "--source", "linkedin", "--input", str(_li_export(tmp_path)), "--owner-handle", "Test Owner",
         "--exclude", _excl(tmp_path, [_entry_x("linkedin", "conv-1")]), "--coverage", str(cov))
    d = json.loads(cov.read_text())
    assert d["records_excluded"] == 2
    assert d["source_kinds"]["linkedin_message"]["parsed"] == 1  # conv-2's "still here"


def test_entry_matching_no_chat_fails_closed_and_writes_nothing(tmp_path):
    code, rows = _run(tmp_path, "--source", "instagram", "--input", str(_ig_export(tmp_path)), "--owner-handle", "Test Owner",
                      "--tz", TZ, "--exclude", _excl(tmp_path, [_entry_x("instagram", "testfriend_12")]))  # typo
    assert code == 2 and rows == [] and not (tmp_path / "records.jsonl").exists()


def test_entries_for_other_sources_are_ignored_but_must_be_valid(tmp_path):
    ok = _excl(tmp_path, [_entry_x("whatsapp", "somechat")])
    code, rows = _run(tmp_path, "--source", "instagram", "--input", str(_ig_export(tmp_path)), "--owner-handle", "Test Owner",
                      "--tz", TZ, "--exclude", ok)
    assert code == 0 and rows
    for bad in ('{"a": 1}', '[{"source": "instagram", "thread": "x"}]', '[{"source": "tiktok", "thread": "x", "reason": "r"}]',
                "not json", '[{"source": "instagram", "thread": "x", "reason": "r", "timestamp_ms": "soon"}]'):
        code, _ = _run(tmp_path, "--source", "instagram", "--input", str(tmp_path / "testfriend_123"),
                       "--owner-handle", "Test Owner", "--tz", TZ, "--exclude", _excl(tmp_path, bad, "bad.json"))
        assert code == 2


@pytest.mark.parametrize("argv", [
    ["--source", "gmail", "--owner-address", "a@example.com", "--exclude", "x", "--owner-handle", "H"],
    ["--source", "gmail", "--owner-address", "a@example.com", "--exclude", "x", "--tz", TZ],
    ["--source", "whatsapp", "--owner-handle", "H", "--tz", TZ, "--exclude", "x", "--owner-address", "a@example.com"],
    ["--source", "whatsapp", "--owner-handle", "H", "--exclude", "x"],  # tz required
    ["--source", "whatsapp", "--tz", TZ, "--exclude", "x"],  # handle required
    ["--source", "linkedin", "--owner-handle", "H", "--exclude", "x", "--tz", TZ],
    ["--source", "documents", "--owner-handle", "H", "--exclude", "x"],
    ["--source", "documents", "--counterpart-consent", "none"],
    ["--source", "elicitation", "--owner-handle", "H"],
    ["--source", "elicitation", "--tz", TZ],
    ["--source", "instagram", "--owner-handle", "H", "--tz", "Not/AZone", "--exclude", "x"],
])
def test_flags_that_do_not_apply_are_refused(tmp_path, argv):
    with pytest.raises(SystemExit) as exc:
        main([*argv, "--input", str(tmp_path), "--out", str(tmp_path / "o"), "--key-file", str(tmp_path / "k"), "--judge", "none", "--region", "IN", "--region", "GB"])
    assert exc.value.code == 2 and not (tmp_path / "o").exists()


def test_counterpart_consent_none_keeps_only_the_owner(tmp_path):
    chat = tmp_path / "chat.txt"
    chat.write_text(IOS, encoding="utf-8")
    _, rows = _run(tmp_path, "--source", "whatsapp", "--input", str(chat), "--owner-handle", "Owner A", "--tz", TZ,
                   "--exclude", _excl(tmp_path, ""), "--counterpart-consent", "none")
    assert rows and all(r["author"] == "owner" for r in rows)


def test_line_separators_in_a_message_reach_the_freeze_builder_unchanged(tmp_path):
    said = "one\u2028two\u2029three\x85four"
    chat = tmp_path / "chats"
    chat.mkdir()
    (chat / "chat_with_friend.txt").write_text(IOS + f"[14/01/2024, 10:00:00] Owner A: {said}\n", encoding="utf-8")
    code, _ = _run_records(tmp_path, chat)
    assert code == 0
    assert said in [r["text"] for r in load_ingested(tmp_path / "records.jsonl")]


def _run_records(tmp_path: Path, chat: Path, *argv: str) -> tuple[int, Path]:
    """A WhatsApp import that reads no output file back itself."""
    key = tmp_path / "pseudonym.key"
    key.write_bytes(b"k" * 32)
    out = tmp_path / "records.jsonl"
    code = main(["--source", "whatsapp", "--input", str(chat), "--owner-handle", "Owner A", "--tz", TZ, "--counterpart-consent",
                 "context-only", "--judge", "none", "--region", "IN", "--region", "GB", "--exclude", _excl(tmp_path, ""), "--out", str(out), "--key-file", str(key), *argv])
    return code, out


@pytest.mark.parametrize("existing", [False, True])
def test_the_records_vault_and_coverage_files_are_mode_600(tmp_path, existing):
    chat = tmp_path / "chats"
    chat.mkdir()
    (chat / "chat_with_friend.txt").write_text(IOS, encoding="utf-8")
    paths = [tmp_path / n for n in ("records.jsonl", "vault.jsonl", "coverage.json")]
    old = os.umask(0o022)
    try:
        if existing:
            for p in paths:
                p.write_text("")
                p.chmod(0o644)
        code, _ = _run_records(tmp_path, chat, "--vault-out", str(paths[1]), "--coverage", str(paths[2]))
    finally:
        os.umask(old)
    assert code == 0
    assert all(owner_only(p) for p in paths) and len(paths) == 3


def test_a_vault_that_cannot_be_written_leaves_the_old_records_file(tmp_path):
    chat = tmp_path / "chats"
    chat.mkdir()
    (chat / "chat_with_friend.txt").write_text(IOS, encoding="utf-8")
    (tmp_path / "records.jsonl").write_text("the run before\n", encoding="utf-8")
    (tmp_path / "vault").mkdir()  # nothing can replace a directory with a file
    with pytest.raises(OSError):
        _run_records(tmp_path, chat, "--vault-out", str(tmp_path / "vault"))
    assert (tmp_path / "records.jsonl").read_text(encoding="utf-8") == "the run before\n"


# --- the coverage report -----------------------------------------------------------------------------------

def test_coverage_report_shape_mode_and_no_text(tmp_path, capsys):
    cov = tmp_path.parent / f"{tmp_path.name}-shape.json"
    code, rows = _run(tmp_path, "--source", "instagram", "--input", str(_ig_export(tmp_path)), "--owner-handle", "Test Owner",
                      "--tz", TZ, "--exclude", _excl(tmp_path, []),
                      "--coverage", str(cov))
    assert code == 0
    assert owner_only(cov)
    d = json.loads(cov.read_text())
    assert set(d) == {"source", "chats", "chats_excluded", "records_excluded", "judge", "source_kinds"}
    assert d["judge"] == {"mode": "none"}
    k = d["source_kinds"]["instagram"]
    assert set(k) == {"parsed", "first_month", "last_month", "months", "written", "vault", "dropped_by_consent", "dropped_by_rule",
                      "judged", "judge_flagged"}
    assert (k["judged"], k["judge_flagged"]) == (0, 0)
    assert k["parsed"] == sum(k["months"].values()) and k["first_month"] <= k["last_month"]
    assert k["written"] == len(rows)
    blob = cov.read_text() + capsys.readouterr().out
    for raw in ("Test Friend", "Test Owner", "testfriend", "coffee", "café", "same here"):
        assert raw not in blob
    assert "coverage instagram" in blob


def test_the_paper_counts_read_a_real_coverage_report(tmp_path):
    from splinter.eval.data_counts import CountsError, source_counts

    cov = tmp_path.parent / f"{tmp_path.name}-counts.json"
    _, rows = _run(tmp_path, "--source", "instagram", "--input", str(_ig_export(tmp_path)), "--owner-handle", "Test Owner",
                   "--tz", TZ, "--exclude", _excl(tmp_path, []), "--coverage", str(cov))
    want = json.loads(cov.read_text())["source_kinds"]["instagram"]
    got = source_counts([cov], tmp_path / "records.jsonl", "9999-01")["instagram"]
    assert got["written"] == len(rows) > 0
    assert {k: got[k] for k in got if k in want} == {k: want[k] for k in got if k in want}
    assert (got["months_before_t"], got["months_from_t"]) == (len(want["months"]), 0)
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[1:]), encoding="utf-8")
    with pytest.raises(CountsError):  # a Record is missing from the file
        source_counts([cov], tmp_path / "records.jsonl", "9999-01")


def test_coverage_reason_text_never_reaches_the_report(tmp_path):
    cov = tmp_path.parent / f"{tmp_path.name}-reason.json"
    _run(tmp_path, "--source", "instagram", "--input", str(_ig_export(tmp_path)), "--owner-handle", "Test Owner", "--tz", TZ,
         "--exclude", _excl(tmp_path, [_entry_x("instagram", "testfriend_123", "reason mentions a name")]), "--coverage", str(cov))
    d = json.loads(cov.read_text())
    assert d["chats_excluded"] == 1 and d["source_kinds"] == {} and "reason" not in cov.read_text()


def test_coverage_inside_public_repo_is_refused_before_anything_is_written(tmp_path):
    inside = Path(__file__).resolve().parents[1] / "coverage-test-should-not-exist.json"
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path, "--source", "documents", "--input", str(tmp_path), "--coverage", str(inside))
    assert exc.value.code == 2 and not inside.exists() and not (tmp_path / "records.jsonl").exists()


@pytest.mark.parametrize("source", ["whatsapp", "instagram", "linkedin"])
def test_chat_source_without_counterpart_consent_is_refused(tmp_path, source):
    zone = ["--tz", TZ] if source != "linkedin" else []
    with pytest.raises(SystemExit) as exc:
        main(["--source", source, "--input", str(tmp_path), "--owner-handle", "X", *zone, "--exclude", _excl(tmp_path, ""),
              "--out", str(tmp_path / "o"), "--key-file", str(tmp_path / "k"), "--judge", "none", "--region", "IN", "--region", "GB"])
    assert exc.value.code == 2 and not (tmp_path / "o").exists()


@pytest.mark.parametrize("flag", ["--out", "--vault-out"])
def test_record_outputs_inside_public_repo_are_refused(tmp_path, flag):
    inside = Path(__file__).resolve().parents[1] / "records-test-should-not-exist.jsonl"
    key = tmp_path / "k"
    key.write_bytes(b"k" * 32)
    out = inside if flag == "--out" else tmp_path / "o"
    extra = ["--vault-out", str(inside)] if flag == "--vault-out" else []
    with pytest.raises(SystemExit) as exc:
        main(["--source", "documents", "--input", str(tmp_path), "--out", str(out), *extra, "--key-file", str(key), "--judge", "none", "--region", "IN", "--region", "GB"])
    assert exc.value.code == 2 and not inside.exists() and not (tmp_path / "o").exists()
