"""Descriptive breakdowns by relationship class and style pool (preregistration Amendment 2f item 4: the work calls are speech, so "results are
reported by class"; §6: "per-pool style results" are exploratory). The scorers' extra report keys: never a test, a p-value or a family input.

**Strata** come from the frozen manifest, verified against its published sha256, joined by item id (the manifest's own `item_id`, else
`manifest:{n}`, the ids `replay.build_items` gives). A cell the sampler pooled upward names no pool of its own: the manifest's `pooled` list says
which pools its Records came from, and a cell that holds more than one is `mixed`.

**Small cells** (`data_counts.MIN_GROUP`, 3): a cell is shown only when it concerns at least 3 people: the raters in the estimate, or for item-level
results the distinct Counterparts of the items' conversations (every author but the Owner in the Records' threads). Own writing has no Counterpart
and is exempt. When the withheld cells together concern fewer than 3 people, the next smallest cell is withheld too, so that none of them is the
difference between a total and the cells shown.

Imports no database driver.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..private_files import read_rows
from .data_counts import MIN_GROUP
from .frozen import load_verified
from .strata import OWNER

MIXED = "mixed"
UNKNOWN = "unknown"


class ByClassError(ValueError):
    """An input the breakdown refuses; names an item id, a line number or a flag, never content."""


@dataclass(frozen=True)
class Item:
    relationship: str
    pool: str
    record_ids: tuple[str, ...]


def items_of(path: str | Path, sha256: str) -> tuple[dict[str, Item], str]:
    """{item_id: its strata and Records} of a frozen manifest that hashes to `sha256` (`frozen.load_verified` refuses any other), and that hash."""
    v = load_verified(path, sha256)
    sources: dict[tuple, set[str]] = defaultdict(set)  # pooled destination cell -> the pools its Records came from
    for p in v.manifest.get("pooled") or []:
        sources[tuple(p["to"])].add(p["from"][2])
    out = {}
    for n, it in enumerate(v.manifest["items"]):
        s = it.get("strata") or {}
        cell = (s.get("relationship_class"), s.get("channel"), s.get("style_pool"))
        pools = sources.get(cell, set()) | ({cell[2]} if cell[2] not in (None, "", "*") else set())
        out[str(it.get("item_id", f"manifest:{n}"))] = Item(cell[0] or UNKNOWN, pools.pop() if len(pools) == 1 else MIXED if pools else UNKNOWN,
                                                            tuple(it["record_ids"]))
    return out, v.sha256


def flagged_ids(path: str | Path, sha256: str, items: Mapping[str, Item]) -> frozenset[str]:
    """The test items the training export flagged (`overlap_flagged_items.txt`, Amendment 2i item 5), refused when the file does not
    hash to the report's `flagged_ids_sha256` or names an item the frozen manifest (`items_of`) does not hold."""
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise ByClassError(f"--flagged-items: cannot be read ({type(e).__name__})") from None
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise ByClassError(f"--flagged-items hashes to {got[:12]}..., not the expected {str(sha256)[:12]}...: refusing to run")
    ids = frozenset(data.decode("utf-8").split("\n")) - {""}
    if unknown := len(ids - set(items)):
        raise ByClassError(f"--flagged-items: {unknown} id(s) are not items of this frozen manifest")
    return ids


def counterparts(path: str | Path) -> dict[str, frozenset[str]]:
    """{Record id: every author but the Owner in its thread} from the freeze builder's Records file. Counted, never printed."""
    rows, authors = [], defaultdict(set)
    for no, r in read_rows(Path(path), "records", ByClassError):
        try:
            rid, thread, author = r["content_hash"], str(r.get("thread") or ""), str(r.get("author") or "")
        except (KeyError, TypeError):
            raise ByClassError(f"records line {no}: need content_hash, thread and author") from None
        rows.append((rid, thread))
        if thread and author and author != OWNER:
            authors[thread].add(author)
    return {rid: frozenset(authors.get(thread, ())) for rid, thread in rows}


def people_of(items: Sequence[Item], who: Mapping[str, frozenset[str]]) -> set[str]:
    ids = [x for i in items for x in i.record_ids]
    if any(x not in who for x in ids):
        raise ByClassError("an item's Record is not in the Records file: give the freeze builder's own input")
    return set().union(*(who[x] for x in ids))


def withheld(people: Mapping[str, Collection[str]], exempt: Collection[str] = ()) -> dict[str, str]:
    """{cell: why it is not shown}: "below" the minimum itself, or "complement", withheld so that a small cell cannot be got by subtraction."""
    out = {n: "below" for n, p in people.items() if n not in exempt and len(p) < MIN_GROUP}
    rest = sorted((n for n in people if n not in out), key=lambda n: (n in exempt, len(people[n]), n))
    while out and rest and len(set().union(*(people[n] for n in out))) < MIN_GROUP:
        out[rest.pop(0)] = "complement"
    return out


def breakdown(rows: Sequence, name: Callable, people: Callable[[list], Collection[str]], figures: Callable[[list], dict],
              *, unit: str, exempt: Collection[str] = ()) -> dict:
    """The report block: `rows` grouped by `name(row)`, `figures(cell rows)` for each cell the small-cell rule lets through."""
    cells: dict[str, list] = defaultdict(list)
    for r in rows:
        cells[name(r)].append(r)
    hidden = withheld({n: set(people(v)) for n, v in cells.items()}, exempt)
    return {"descriptive": True, "min_group": MIN_GROUP, "unit": unit, "names": sorted(cells),
            "cells": {n: {"withheld": hidden[n]} if n in hidden else figures(v) for n, v in sorted(cells.items())}}
