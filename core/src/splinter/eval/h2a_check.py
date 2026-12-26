"""The check of H2a's judge on the replies it scores (Amendment 2k, item 4).

  python -m splinter.eval.h2a check-sheet --extractions extractions.jsonl (--results results_a3.jsonl | --items items.jsonl) \\
      --seed N --sheet-out sheet.jsonl --key-out key.jsonl

A seeded draw: `AUDIT_CLAIMS` of the claims the judge called supported (all of them when there are fewer) and every claim it called
unsupported (`FLAGGED_CAP` of them, seeded, when there are more), shuffled. The sheet is the Owner's: nothing in it says what the
judge said. The key is a file of its own and holds the sha256 of the extractions file, so it cannot score another one.

**The estimate.** The judge's unsupported claims stand as they are. With N claims called supported and n of them checked, a checked
claim the Owner marks `unsupported` counts N/n of an unsupported claim, and one marked `not a claim` takes N/n claims off the total.
The result is a (claims, events) pair per reply, no longer whole numbers, for the Korn-Graubard interval with replies as clusters
(`intervals`, `weighted=True`). The Owner's marks on the judge's unsupported claims change no estimate; they are reported.

Errors name a line number or a count, never what a row holds.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..private_files import read_rows
from .h2a_runner import Item
from .mqa_score import wilson

SUPPORTED, UNSUPPORTED, NOT_A_CLAIM = "supported", "unsupported", "not a claim"
VERDICTS = (SUPPORTED, UNSUPPORTED, NOT_A_CLAIM)
AUDIT_CLAIMS = 200  # of the claims the judge called supported
FLAGGED_CAP = 100  # of the claims it called unsupported

Claim = tuple[str, int]  # (reply_id, the claim's index in that reply's extraction)


class CheckError(ValueError):
    """A sheet or key that cannot be used; names a line number or a count, never content."""


@dataclass(frozen=True)
class Check:
    clusters: list  # per reply with a claim, (claims, events) after the check; a Fraction where a claim was reweighted
    summary: dict  # counts and shares only: it goes into the report


def _judged(rows: Sequence[Mapping]) -> dict[Claim, bool]:
    """{claim: the judge called it supported}, in the extractions' order."""
    return {(r["reply_id"], i): s for r in rows for i, s in enumerate(r["supported"])}


def pick(rows: Sequence[Mapping], seed: int) -> list[Claim]:
    """The claims the Owner marks, in the sheet's order."""
    judged, rng = _judged(rows), random.Random(seed)
    supported, flagged = [c for c, s in judged.items() if s], [c for c, s in judged.items() if not s]
    got = rng.sample(supported, min(AUDIT_CLAIMS, len(supported)))
    got += rng.sample(flagged, min(FLAGGED_CAP, len(flagged)))
    rng.shuffle(got)
    return got


def draw(items: Sequence[Item], rows: Sequence[Mapping], extractions_sha256: str, *, seed: int) -> tuple[list[dict], list[dict], dict]:
    """(the Owner's sheet, the key, counts). `rows` are the extractions of exactly the replies `items`."""
    by_item, by_row = {i.reply_id: i for i in items}, {r["reply_id"]: r for r in rows}
    judged, sheet, key = _judged(rows), [], []
    for n, (rid, i) in enumerate(pick(rows, seed), start=1):
        it, row_id = by_item[rid], f"c{n:03d}"
        sheet.append({"row_id": row_id, "prompt_message": it.prompt_message, "reply_text": it.reply_text,
                      "evidence_lines": list(it.evidence_lines), "claim": by_row[rid]["claims"][i], "verdict": ""})
        key.append({"row_id": row_id, "reply_id": rid, "claim": i, "judge": SUPPORTED if judged[rid, i] else UNSUPPORTED,
                    "extractions_sha256": extractions_sha256})
    if not sheet:
        raise CheckError("no claim to check")
    supported = sum(judged.values())
    audited = sum(k["judge"] == SUPPORTED for k in key)
    counts = {"rows": len(sheet), "claims_judged_supported": supported, "claims_audited": audited,
              "shortfall": AUDIT_CLAIMS - audited, "claims_judged_unsupported": len(judged) - supported,
              "flagged_checked": len(key) - audited, "seed": seed}
    return sheet, key, counts


def _share(k: int, n: int) -> dict:
    return {"k": k, "n": n, "share": k / n if n else None, "wilson95": wilson(k, n)}


def estimate(rows: Sequence[Mapping], marks: Mapping[Claim, str]) -> Check:
    """`marks`: the Owner's verdict on each claim of the draw."""
    judged = _judged(rows)
    supported = sum(judged.values())
    audit = [v for c, v in marks.items() if judged[c]]
    flagged = [v for c, v in marks.items() if not judged[c]]
    weight = Fraction(supported, len(audit)) if audit else Fraction(0)
    clusters = []
    for r in rows:
        if not r["claims"]:
            continue
        claims, events = len(r["claims"]), sum(not s for s in r["supported"])
        mine = [marks.get((r["reply_id"], i)) for i, s in enumerate(r["supported"]) if s]
        if NOT_A_CLAIM in mine:  # left a plain int otherwise, so that with no correction the figures are the registered ones exactly
            claims -= weight * mine.count(NOT_A_CLAIM)
        if UNSUPPORTED in mine:
            events += weight * mine.count(UNSUPPORTED)
        clusters.append((claims, events))
    return Check(clusters, {
        "claims_judged_supported": supported, "claims_audited": len(audit), "claims_judged_unsupported": len(judged) - supported,
        "flagged_checked": len(flagged),
        "miss_rate": _share(audit.count(UNSUPPORTED), len(audit)),  # of the claims called supported
        "supported_not_a_claim": _share(audit.count(NOT_A_CLAIM), len(audit)),
        "unsupported_confirmed": _share(flagged.count(UNSUPPORTED), len(flagged)),
        "unsupported_not_a_claim": _share(flagged.count(NOT_A_CLAIM), len(flagged))})


def load_check(sheet_source: Path | bytes, key_source: Path | bytes, rows: Sequence[Mapping], extractions_sha256: str) -> Check:
    """The filled sheet and its key against the extractions scored: `rows` are theirs, `extractions_sha256` the file's."""
    judged, texts = _judged(rows), {r["reply_id"]: r["claims"] for r in rows}
    key: dict[str, Claim] = {}
    taken: set[Claim] = set()
    for no, k in read_rows(key_source, "check key", CheckError):
        if k.get("extractions_sha256") != extractions_sha256:
            raise CheckError("the check key was made from another extractions file: its sheet cannot score this one")
        claim = (k.get("reply_id"), k.get("claim"))
        if (not isinstance(k.get("row_id"), str) or k["row_id"] in key or claim not in judged or claim in taken
                or k.get("judge") != (SUPPORTED if judged[claim] else UNSUPPORTED)):
            raise CheckError(f"check key line {no}: not a row of these extractions")
        key[k["row_id"]] = claim
        taken.add(claim)
    supported = sum(judged.values())
    audited = sum(judged[c] for c in taken)
    if audited != min(AUDIT_CLAIMS, supported) or len(key) - audited != min(FLAGGED_CAP, len(judged) - supported):
        raise CheckError("the check key does not hold the whole draw")
    marks: dict[Claim, str] = {}
    for no, row in read_rows(sheet_source, "check sheet", CheckError):
        claim = key.get(str(row.get("row_id")))
        if claim is None or claim in marks or row.get("claim") != texts[claim[0]][claim[1]]:
            raise CheckError(f"check sheet line {no}: not a row of the key, or its claim was changed")
        if row.get("verdict") not in VERDICTS:
            raise CheckError(f"check sheet line {no}: verdict must be one of: {', '.join(VERDICTS)}")
        marks[claim] = row["verdict"]
    if len(marks) != len(key):
        raise CheckError(f"the check sheet lacks {len(key) - len(marks)} of the key's {len(key)} rows")
    return estimate(rows, marks)
