"""Fail when a tracked file holds personal data that belongs in splinter-data.

Checks every file `git ls-files` lists for:
- email addresses outside ALLOWED_EMAIL_DOMAINS;
- Indian or UK mobile numbers, except the reserved fake ranges in FAKE_PHONES;
- any term in the LEAK_DENYLIST environment variable (one per line, matched case-insensitively
  as a whole word). The list itself lives in a GitHub Actions secret, so real names never
  appear in this repository.

A line containing `leak-guard: allow` is skipped; use it only for invented values in tests.
Findings print as file:line and kind only, never the matched text: CI logs are public.
Run: python3 scripts/leak_guard.py   (standard library only; exit 1 on any finding)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

ALLOWED_EMAIL_DOMAINS = re.compile(
    r"(?:^|\.)(?:example\.(?:com|org|net|in|co\.uk)|adaptionlabs\.ai|anthropic\.com|users\.noreply\.github\.com)$"
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
PHONE = re.compile(
    r"(?<![\w.])(?:\+?91[\s-]?[6-9]\d{4}[\s-]?\d{5}|[6-9]\d{9}|\+44\s?7\d{3}\s?\d{6}|07\d{3}\s?\d{6})(?![\w.])"
)
# Ofcom's drama range (07700 900000-900999) and the stock Indian example number.
FAKE_PHONES = re.compile(r"(?:\+44\s?|0)7700\s?900\d{3}$|(?:\+?91[\s-]?)?98765[\s-]?43210$")


ALLOW = "leak-guard: allow"


def denylist() -> re.Pattern[str] | None:
    terms = [t.strip() for t in os.environ.get("LEAK_DENYLIST", "").splitlines() if t.strip()]
    if not terms:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, terms)) + r")(?!\w)", re.IGNORECASE)


def scan(text: str, deny: re.Pattern[str] | None = None) -> list[tuple[int, str]]:
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        if ALLOW in line:
            continue
        if any(not ALLOWED_EMAIL_DOMAINS.search(m.lower()) for m in EMAIL.findall(line)):
            found.append((n, "email address"))
        if any(not FAKE_PHONES.search(m) for m in PHONE.findall(line)):
            found.append((n, "phone number"))
        if deny and deny.search(line):
            found.append((n, "denylisted term"))
    return found


def main() -> int:
    deny = denylist()
    files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    hits = 0
    for path in filter(None, files.split("\0")):
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        for n, kind in scan(text, deny):
            print(f"{path}:{n}: {kind}")
            hits += 1
    print(f"leak guard: {hits} finding(s); denylist {'on' if deny else 'off (LEAK_DENYLIST unset)'}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
