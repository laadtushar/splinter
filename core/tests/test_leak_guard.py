"""scripts/leak_guard.py: what it flags and what it lets through. Values are invented."""

import importlib.util
import re
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "leak_guard", Path(__file__).resolve().parents[2] / "scripts" / "leak_guard.py"
)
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
