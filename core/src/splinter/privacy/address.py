"""Postal addresses in chat text, found by their postcode, PIN code or ZIP code (FR-2.1).

No open tool finds addresses inside free text: Presidio has no address recogniser
(maintainer, microsoft/presidio#752: "NER models tend to perform poorly on addresses"),
and libpostal lists "Extracting addresses from free text" as a non-goal. So an address is
found by its anchor and the span runs back from the anchor to the start of its line or clause.
Each country writes its own anchor, so they are a table by region (`_REGIONS`): a UK postcode,
an Indian PIN code, a US state code and ZIP code, a Spanish postal code with its place name. A
region outside the table has no pattern, and its addresses stay readable (the import says so).

Bare anchors are noisy in chat: invite codes, OTPs, laptop model numbers, booking and job
ids in URLs all have the shape. An anchor counts only outside a URL and with address
context: a comma-separated run before it, or an address word nearby. An address with
neither (a lone postcode, or "B-14 sector 62" with no PIN) is missed; measured on the
Owner's sources in docs/RESEARCH_LOG.md (2026-12-06).

In the US and Spain a street written with its number ("742 Maple Street", "calle Mayor 12") is found
without a code too. In India and the UK it is not: adding that would change Records already stored. The US and Spanish
patterns have been tried on invented text only."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# gov.uk Bulk Data Transfer validation, section 3.1, with the inward-code space optional.
_UK = re.compile(r"(?<![A-Za-z0-9])(GIR ?0AA|[A-Z]{1,2}[0-9][A-Z0-9]? ?[0-9][ABD-HJLNP-UW-Z]{2})(?![A-Za-z0-9])")
# India Post PIN: six digits, first 1-9, sometimes written 3+3. Not part of a longer number.
_PIN = re.compile(r"(?<![\w+/=.-])(?<!\d )([1-9][0-9]{2} ?[0-9]{3})(?![\w/=]| ?\d)")
# The two-letter codes USPS delivers to (states, DC and territories) or a state's whole name, as written before a ZIP or ZIP+4.
# It is part of the anchor: five digits alone are any number.
_STATES = ("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH "
           "OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY AS GU MP PR VI").split()
_STATE_NAMES = ("Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|"
                "Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|"
                "New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|"
                "South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming")
_US = re.compile(rf"(?<![A-Za-z0-9])((?:{'|'.join(_STATES)}|{_STATE_NAMES}),? [0-9]{{5}}(?:-[0-9]{{4}})?)(?![\w/=]|-[0-9])")
# "1200 Oak Ave Apt 4B", "350 W 42nd St": the number, one to three capitalised words, the kind of street.
_US_STREET = re.compile(r"(?<![\w$.,/-])\d{1,5}[ \t]+(?:[NSEW]\.?[ \t]+)?(?:[A-Z][a-z'’]+|\d{1,3}(?:st|nd|rd|th))(?:[ \t]+[A-Z][a-z'’]+){0,2}[ \t]+"
                        r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Place|Pl|Way|Terrace|Circle|Parkway|Highway)\b"
                        r"(?:,?[ \t]+(?:(?:[Aa]pt|[Aa]partment|[Ss]uite|[Uu]nit)\b\.?[ \t]*|#)\w+)?")
# Spanish postal code, 01000 to 52999, and the place name it is written before ("28013 Madrid", "28801 Alcalá de
# Henares"). The name is part of the anchor, because it comes after the code and would otherwise stay readable.
_CAPITAL = r"[A-ZÀ-ÖØ-Þ][\w'’·-]*"
_MORE = rf"(?:[ \t]+(?:(?:de|del|la|las|los|y|i)[ \t]+){{0,2}}{_CAPITAL}){{0,4}}"
_ES = re.compile(rf"(?<![\w+/=.-])((?:0[1-9]|[1-4][0-9]|5[0-2])[0-9]{{3}},?[ \t]+(?!(?:Euros?|Pesetas)\b)"
                 rf"(?:{_CAPITAL}{_MORE}|\({_CAPITAL}{_MORE}\)))")
# "calle Mayor 12, 2º izq", "Avda. de la Paz, 7": the kind of street, its capitalised name, the number, the floor. A time is no number.
_ES_STREET = re.compile(rf"(?<!\w)(?:[Cc]alle|[Cc]/|[Aa]venida|[Aa]vda\.?|[Pp]laza|[Pp]aseo|[Cc]arrer)[ \t]*(?:(?:de|del|la|las|los)[ \t]+){{0,3}}"
                        rf"{_CAPITAL}{_MORE},?[ \t]+(?:n[º°][ \t]*)?\d{{1,4}}(?![\w:])(?:,?[ \t]+\d{{1,2}}[ºª°](?:[ \t]*(?:[A-Z]|izq|dcha)\b)?)?")
_URL = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
# A link to a place on a map, or its coordinates to about ten metres, says where somebody lives or is as exactly as an
# address does, in every country. The short links open to the same place.
_PLACE = re.compile(r"(?:https?://)?(?:www\.)?(?:maps\.google\.[a-z.]{2,6}|google\.[a-z.]{2,6}/maps|maps\.app\.goo\.gl|goo\.gl/maps|maps\.apple(?:\.com)?)"
                    r"[/?]\S*|(?<![\w.])[-+]?\d{1,2}\.\d{4,}°?\s?,\s?[-+]?\d{1,3}\.\d{4,}°?(?![\w.])", re.IGNORECASE)
_CONTEXT = re.compile(
    r"\b(address|addr|ghar|flat|house|floor|tower|block|sector|road|rd|marg|nagar|colony|society|"
    r"apts?|apartments?|lane|ln|street|st|avenue|close|court|villas?|place|pl|park|estate|hostel|"
    r"near|opp|opposite|pin ?code|pin|postcode|post code)\b",
    re.IGNORECASE,
)
_NOT_PIN_BEFORE = re.compile(r"\b(otp|code|id|no|number|amount|rs|inr|policy|order|booking|ref)\W{0,3}$", re.IGNORECASE)
_NOT_ES_BEFORE = re.compile(r"\b(pedido|c[óo]digo|n[úu]mero|n[ºo°])\W{0,3}$", re.IGNORECASE)
# a full stop ends a clause unless it closes a short abbreviation ("Rd.", "St.", "Dr.", "Avda.")
_CLAUSE_START = re.compile(r"[\n!?:;]|(?<=[A-Za-z]{4})(?<![Aa]vda)\.\s")
_REACH = 120  # how far back from the anchor an address may start


@dataclass(frozen=True)
class _Region:
    """How one country's addresses are recognised, and what else looks the same there."""

    anchor: re.Pattern[str]
    words: re.Pattern[str] | None = None  # street words of its language, address context while the region is on
    not_before: tuple[re.Pattern[str], ...] = ()  # what comes before a number that is not a postal code
    unspaced_needs_comma: bool = False
    street: re.Pattern[str] | None = None  # a street with its number, hidden with no postal code near


_REGIONS = {
    # an unspaced postcode ("NE99DQ") reads like a code; take it only in a comma run
    "GB": _Region(_UK, unspaced_needs_comma=True),
    "IN": _Region(_PIN, not_before=(_NOT_PIN_BEFORE,)),
    "US": _Region(_US, words=re.compile(r"\b(ave|blvd|boulevard|dr|drive|hwy|suite)\b", re.IGNORECASE),
                  not_before=(_NOT_PIN_BEFORE,), street=_US_STREET),
    "ES": _Region(_ES, words=re.compile(r"\b(?:(?:calle|avenida|avda|plaza|paseo|carrer)\b|c/)", re.IGNORECASE),
                  not_before=(_NOT_PIN_BEFORE, _NOT_ES_BEFORE), street=_ES_STREET),
}
ADDRESS_REGIONS = tuple(_REGIONS)
"""The regions (ISO 3166-1) that have an address pattern."""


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


def find_addresses(text: str, regions: Iterable[str] = ("IN", "GB")) -> list[tuple[int, int]]:
    """Start and end of each postal address of `regions` in `text`, and of each place on a map, merged where they
    overlap. A region without a pattern (`ADDRESS_REGIONS`) has no postal addresses."""
    urls = [(m.start(), m.end()) for m in _URL.finditer(text)]
    spans: list[tuple[int, int]] = [m.span() for m in _PLACE.finditer(text)]
    wanted = set(regions)
    on = [r for code, r in _REGIONS.items() if code in wanted]
    words = [_CONTEXT, *(r.words for r in on if r.words)]
    for region in on:
        if region.street:
            spans += [m.span() for m in region.street.finditer(text) if not any(s <= m.start() < e for s, e in urls)]
        for m in region.anchor.finditer(text):
            a, b = m.start(1), m.end(1)
            if any(s <= a < e for s, e in urls):
                continue
            before = text[max(0, a - _REACH):a]
            if any(rx.search(before) for rx in region.not_before):
                continue
            line = before.rsplit("\n", 1)[-1]
            near = text[max(0, a - 60):min(len(text), b + 20)]
            has_context = line.count(",") >= 2 or any(rx.search(near) for rx in words)
            if region.unspaced_needs_comma and " " not in m.group(1) and "," not in line:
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
