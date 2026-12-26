"""scripts/leak_guard.py: what it flags and what it lets through. Values are invented."""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "leak_guard.py"
_spec = importlib.util.spec_from_file_location("leak_guard", SCRIPT)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


def kinds(text, deny=None):
    return [k for _, k in guard.scan(text, deny)]


def test_flags_real_looking_email_and_phones():
    assert kinds("write to rohan.v@gmail.com") == ["email address"]  # leak-guard: allow
    assert kinds("call +91 91234 56789") == ["phone number"]  # leak-guard: allow
    assert kinds("call 9123456789") == ["phone number"]  # leak-guard: allow
    assert kinds("ring 07911 123456") == ["phone number"]  # leak-guard: allow


def test_lets_through_reserved_examples():
    assert kinds("rv@example.in, legal@adaptionlabs.ai, noreply@anthropic.com") == []
    assert kinds("call +91 98765 43210 or 07700 900123") == []


def test_ignores_hashes_and_long_numbers():
    assert kinds("sha256 49fce0ea31cdcfa0328bf9a2abc673c3f71bc728cc8057af13a681afed5e66a5") == []
    assert kinds("arXiv 2411.19832, id 1796511683") == []


def test_denylist_matches_whole_words_case_insensitively():
    deny = re.compile(r"(?<!\w)(?:Ravi)(?!\w)", re.IGNORECASE)
    assert kinds("met RAVI today", deny) == ["denylisted term"]
    assert kinds("Ravindra", deny) == []


def test_allow_marker_skips_the_line():
    assert kinds("call 9123456789  # leak-guard: allow") == []


def test_denylist_reads_env(monkeypatch):
    monkeypatch.setenv("LEAK_DENYLIST", "Ravi\n\nTownsville\n")
    assert kinds("moved to townsville", guard.denylist()) == ["denylisted term"]
    monkeypatch.delenv("LEAK_DENYLIST")
    assert guard.denylist() is None


def repo(tmp_path, files: dict[str, bytes]):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)


def run(tmp_path, *args, deny=None):
    env = {k: v for k, v in os.environ.items() if k != "LEAK_DENYLIST"} | ({"LEAK_DENYLIST": deny} if deny else {})
    r = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=tmp_path, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_without_the_name_list_it_fails_unless_told_so(tmp_path):
    repo(tmp_path, {"a.txt": b"fine\n"})
    code, out = run(tmp_path)
    assert code == 2 and "LEAK_DENYLIST is unset" in out
    code, out = run(tmp_path, "--no-names")
    assert code == 0 and "off (--no-names)" in out
    assert run(tmp_path, deny="Zorvath")[0] == 0


def test_a_file_it_cannot_read_is_a_finding_and_utf16_is_still_scanned(tmp_path):
    repo(tmp_path, {"wide.txt": "met Zorvath today".encode("utf-16"), "latin.txt": b"caf\xe9\n",
                    "bare.txt": "Zorvath".encode("utf-16-le"), "picture.png": b"\x89PNG\x00\xff"})
    code, out = run(tmp_path, deny="Zorvath")
    assert code == 1 and "Zorvath" not in out
    for name in ("wide.txt", "latin.txt", "bare.txt"):
        assert f"{name}: not UTF-8 text" in out
    assert "wide.txt:1: denylisted term" in out and "picture.png" not in out


def test_file_names_are_scanned_and_a_name_that_is_found_is_not_printed(tmp_path):
    repo(tmp_path, {"chat_with_Zorvath.txt": b"nothing\n", "call 9123456789.txt": b"nothing\n"})  # leak-guard: allow
    code, out = run(tmp_path, deny="Zorvath")
    assert code == 1 and "Zorvath" not in out and "9123456789" not in out  # leak-guard: allow
    assert "denylisted term in its name" in out and "phone number in its name" in out
