"""Postal addresses in chat text, found by their postcode or PIN code (FR-2.1).

No open tool finds addresses inside free text: Presidio has no address recogniser
(maintainer, microsoft/presidio#752: "NER models tend to perform poorly on addresses"),
and libpostal lists "Extracting addresses from free text" as a non-goal. So an address is
found by its anchor, a UK postcode or an Indian PIN code, and the span runs back from the
anchor to the start of its line or clause.

Bare anchors are noisy in chat: invite codes, OTPs, laptop model numbers, booking and job
ids in URLs all have the shape. An anchor counts only outside a URL and with address
context: a comma-separated run before it, or an address word nearby. An address with
neither (a lone postcode, or "B-14 sector 62" with no PIN) is missed; measured on the
Owner's sources in docs/RESEARCH_LOG.md (2026-12-06)."""

from __future__ import annotations

import re

# gov.uk Bulk Data Transfer validation, section 3.1, with the inward-code space optional.
_UK = re.compile(r"(?<![A-Za-z0-9])(GIR ?0AA|[A-Z]{1,2}[0-9][A-Z0-9]? ?[0-9][ABD-HJLNP-UW-Z]{2})(?![A-Za-z0-9])")
# India Post PIN: six digits, first 1-9, sometimes written 3+3. Not part of a longer number.
_PIN = re.compile(r"(?<![\w+/=.-])(?<!\d )([1-9][0-9]{2} ?[0-9]{3})(?![\w/=]| ?\d)")
_URL = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
_CONTEXT = re.compile(
    r"\b(address|addr|ghar|flat|house|floor|tower|block|sector|road|rd|marg|nagar|colony|society|"
    r"apts?|apartments?|lane|ln|street|st|avenue|close|court|villas?|place|pl|park|estate|hostel|"
    r"near|opp|opposite|pin ?code|pin|postcode|post code)\b",
    re.IGNORECASE,
)
_NOT_PIN_BEFORE = re.compile(r"\b(otp|code|id|no|number|amount|rs|inr|policy|order|booking|ref)\W{0,3}$", re.IGNORECASE)
# a full stop ends a clause unless it closes a short abbreviation ("Rd.", "St.", "Dr.")
_CLAUSE_START = re.compile(r"[\n!?:;]|(?<=[A-Za-z]{4})\.\s")
_REACH = 120  # how far back from the anchor an address may start


def _earlier_lines(text: str, start: int, anchor: int) -> int:
    """A written-out address spans lines ("Flat 2, 12 Acton Lane,\nLondon W3 7HH"): take in each
    earlier line that holds a comma, while the whole stays within reach of the anchor."""
    while start > 0 and text[start - 1] == "\n":
        prev = text.rfind("\n", 0, start - 1) + 1
        line = text[prev:start - 1]
        if "," not in line or anchor - prev > _REACH or _CLAUSE_START.search(line.rstrip()):
            break
        start = prev
    return start


def find_addresses(text: str) -> list[tuple[int, int]]:
    """Start and end of each postal address in `text`, merged where they overlap."""
    urls = [(m.start(), m.end()) for m in _URL.finditer(text)]
    spans: list[tuple[int, int]] = []
    for rx, is_pin in ((_UK, False), (_PIN, True)):
        for m in rx.finditer(text):
            a, b = m.start(1), m.end(1)
            if any(s <= a < e for s, e in urls):
                continue
            before = text[max(0, a - _REACH):a]
            if is_pin and _NOT_PIN_BEFORE.search(before):
                continue
            line = before.rsplit("\n", 1)[-1]
            has_context = line.count(",") >= 2 or bool(_CONTEXT.search(text[max(0, a - 60):min(len(text), b + 20)]))
            # an unspaced postcode ("NE99DQ") reads like a code; take it only in a comma run
            if not is_pin and " " not in m.group(1) and "," not in line:
                continue
            if not has_context:
                continue
            cut = [c.end() for c in _CLAUSE_START.finditer(before)]
            start = a - len(before) + (cut[-1] if cut else 0)
            start = _earlier_lines(text, start, a)
            while start < a and text[start].isspace():
                start += 1
            spans.append((start, b))
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged
