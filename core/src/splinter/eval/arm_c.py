"""Control arm C: how many pairs of real Owner replies exist. A count only; no trial is built.

  python -m splinter.eval.arm_c count --manifest m.json --expect-sha256 <sha> --records records.jsonl [--roster roster.jsonl]

The registration (preregistration §3 arm table) says only: "Control, if data allow: two real Owner replies from different times", a ceiling for the
discrimination test. It names no pairing rule, question, correct answer, trial count or size that is enough (RESEARCH_LOG 2026-12-21), so this counts
the pairs under the readings it allows and leaves the 220-trial plan and every trial as they are.

**What is counted.** An anchor is a frozen `style_pairwise` item. A partner is another Owner reply to someone else's message in the anchor's thread,
eligible as a test item is (`testset.style_frame` with the manifest's `min_tokens`), answering another message, with other words.
* `same_prompt`: the two messages answered read the same (case and spacing apart).
* `same_thread`: any message of the thread.
Each is counted at every minimum time between the two replies (`GAPS`, days). Per reading and gap: `anchors` (frozen items with a partner), `pairs`,
and `anchors_with_partner_at_or_after_t` (a partner from the post-T period, which no model was trained on). With `--roster` the same per Grantee code.
The output holds counts and rater codes only; an error names a count, never text.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import timedelta
from pathlib import Path

from .frozen import FreezeError, load_verified
from .rating_trials import RatingTrialError, load_roster
from .testset import KIND, Candidate, load_candidates, month_of, nearest_prompt, style_frame

GAPS = (0, 1, 7, 30)  # days; 0 is any two different times. None is registered
READINGS = ("same_prompt", "same_thread")


class ArmCError(ValueError):
    """An input the count refuses; names a count, never content."""


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def pairs(candidates: Sequence[Candidate], manifest: Mapping) -> list[dict]:
    """One row per frozen style item: its thread and, per reading and gap, how many partners it has (and how many of them are at or after T)."""
    threads: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        if c.thread:
            threads[c.thread].append(c)
    frame = style_frame(candidates, min_tokens=manifest["min_tokens"])
    replies: dict[str, list[tuple[Candidate, Candidate]]] = defaultdict(list)  # thread -> (reply, the message it answers)
    for c in frame.items:
        if frame.kinds[c.content_hash] == KIND:
            replies[c.thread].append((c, nearest_prompt(c.order, threads[c.thread])))
    by_id = {c.content_hash: (c, p) for v in replies.values() for c, p in v}
    anchors = [i["record_ids"][0] for i in manifest["items"] if i["kind"] == KIND]
    missing = sum(a not in by_id for a in anchors)
    if missing:
        raise ArmCError(f"{missing} of {len(anchors)} frozen style items are not replies of these Records: not the freeze's Records file")
    out = []
    for a in anchors:
        reply, prompt = by_id[a]
        found = [(abs(r.event_date - reply.event_date), _norm(p.text) == _norm(prompt.text), month_of(r) >= manifest["t"])
                 for r, p in replies[reply.thread]
                 if p.content_hash != prompt.content_hash and r.event_date != reply.event_date and _norm(r.text) != _norm(reply.text)]
        cells = {(reading, gap): [post for d, same, post in found if d >= timedelta(days=gap) and (same or reading == "same_thread")]
                 for reading in READINGS for gap in GAPS}
        out.append({"thread": reply.thread, "cells": {k: (len(v), sum(v)) for k, v in cells.items()}})
    return out


def counts(rows: Iterable[Mapping]) -> dict:
    rows = list(rows)
    return {"frozen_style_items": len(rows)} | {
        reading: {f"gap_{gap}d": {"anchors": sum(r["cells"][reading, gap][0] > 0 for r in rows),
                                  "pairs": sum(r["cells"][reading, gap][0] for r in rows),
                                  "anchors_with_partner_at_or_after_t": sum(r["cells"][reading, gap][1] > 0 for r in rows)} for gap in GAPS}
        for reading in READINGS}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.arm_c", description="Count the pairs control arm C could use")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count", help="aggregate counts from the frozen manifest and its Records file")
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--expect-sha256", required=True)
    c.add_argument("--records", type=Path, required=True)
    c.add_argument("--roster", type=Path)
    args = ap.parse_args(argv)
    try:
        verified = load_verified(args.manifest, args.expect_sha256)
        rows = pairs(load_candidates(args.records), verified.manifest)
        report = {"manifest_sha256": verified.sha256, "all": counts(rows)}
        if args.roster:
            report["by_grantee"] = {r["rater_id"]: counts(x for x in rows if x["thread"] in set(r["threads"]))
                                    for r in load_roster(args.roster.read_bytes()) if r["group"] == "grantee"}
    except (ArmCError, FreezeError, RatingTrialError, OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__ if isinstance(e, KeyError) else e}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
