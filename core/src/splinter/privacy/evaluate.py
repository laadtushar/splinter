"""Detection recall and precision against labelled spans (FR-2.6)."""

from __future__ import annotations

from collections import Counter

from .detect import Detector

_KIND = {"name": "name", "stranger": "name", "phone": "phone", "email": "email", "address": "address"}


def score(detector: Detector, messages: list[dict]) -> dict:
    """messages: [{text, spans: [{kind, start, end}]}]. A truth span counts as found when a
    detected span of the same kind overlaps it; a detected span overlapping no truth span is
    a false positive."""
    found, total, false_pos, detected = Counter(), Counter(), Counter(), Counter()
    for m in messages:
        hits = detector.find(m["text"])
        for s in hits:
            detected[s.kind] += 1
        for t in m["spans"]:
            total[t["kind"]] += 1
            if any(h.kind == _KIND[t["kind"]] and h.start < t["end"] and t["start"] < h.end for h in hits):
                found[t["kind"]] += 1
        for h in hits:
            if not any(_KIND[t["kind"]] == h.kind and h.start < t["end"] and t["start"] < h.end for t in m["spans"]):
                false_pos[h.kind] += 1
    recall = {k: round(found[k] / total[k], 3) for k in total}
    precision = {k: round(1 - false_pos[k] / detected[k], 3) for k in detected if detected[k]}
    return {"recall": recall, "precision": precision, "false_positives": dict(false_pos), "truth": dict(total)}
