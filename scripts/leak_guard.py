"""Fail when a tracked file holds personal data that belongs in splinter-data.

Checks the name and the text of every file `git ls-files` lists for:
- email addresses outside ALLOWED_EMAIL_DOMAINS;
- Indian or UK mobile numbers, except the reserved fake ranges in FAKE_PHONES;
- any term in the LEAK_DENYLIST environment variable (one per line, matched case-insensitively
  as a whole word). The list itself lives in a GitHub Actions secret, so real names never
  appear in this repository.

A file that is not UTF-8 text is a finding of its own, because it cannot be checked: a UTF-16 file with a byte order
mark is still scanned, no other encoding is guessed. Only the binary types in BINARY are not opened.
A line containing `leak-guard: allow` is skipped; use it only for invented values in tests.
Findings print as file:line and kind only, never the matched text: CI logs are public. A file whose own name is a finding
is printed by its position in `git ls-files`.
Run: LEAK_DENYLIST="$(cat <the private name list>)" python3 scripts/leak_guard.py
(standard library only; exit 1 on any finding; exit 2 when LEAK_DENYLIST is unset, unless --no-names says that names are
not to be checked, as for a pull request from a fork, which has no secret)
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
BINARY = (".png",)  # the binary types tracked today; add one here only when its files cannot hold text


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


def check_file(path: str, deny: re.Pattern[str] | None) -> list[tuple[int, str]]:
    """(line, kind) of the file's text; line 0 is about the whole file."""
    if path.lower().endswith(BINARY):
        return []
    try:
        with open(path, "rb") as f:
            data = f.read()
    except (FileNotFoundError, IsADirectoryError):  # deleted but not staged, or a submodule
        return []
    found = []
    try:
        text = data.decode("utf-8")
        if "\0" in text:  # UTF-16 without a byte order mark decodes like this, and no name would match
            raise ValueError
    except ValueError:
        found.append((0, "not UTF-8 text, so not checked as written"))
        try:
            text = data.decode("utf-16") if data.startswith((b"\xff\xfe", b"\xfe\xff")) else ""
        except UnicodeDecodeError:
            text = ""
    return found + scan(text, deny)


def scan_name(path: str, deny: re.Pattern[str] | None) -> list[str]:
    spaced = re.sub(r"[._/-]+", " ", path)  # `_` is a word character and a dot ends no phone number
    return sorted({kind for _, kind in scan(path, deny) + scan(spaced, deny)})


def main(argv: list[str]) -> int:
    if argv not in ([], ["--no-names"]):
        print("usage: leak_guard.py [--no-names]", file=sys.stderr)
        return 2
    deny = denylist()
    if deny is None and not argv:
        print("leak guard: LEAK_DENYLIST is unset, so no name would be checked. Set it from the private name list "
              '(LEAK_DENYLIST="$(cat names.txt)"), or pass --no-names to check only e-mail addresses and phone numbers.',
              file=sys.stderr)
        return 2
    files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    hits = 0
    for number, path in enumerate(filter(None, files.split("\0")), 1):
        named = scan_name(path, deny)
        shown = f"tracked file {number}" if named else path
        for kind in named:
            print(f"{shown}: {kind} in its name")
        found = check_file(path, deny)
        for n, kind in found:
            print(f"{shown}:{n}: {kind}" if n else f"{shown}: {kind}")
        hits += len(named) + len(found)
    print(f"leak guard: {hits} finding(s); denylist {'on' if deny else 'off (--no-names)'}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
