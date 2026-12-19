"""Validation of the H2a instrument against people (Amendment 1c, item 3).

Input, one JSON object per reply of the validation sample (100 pre-T replies, 50 A3 and 50 A3o):

  {"reply_id": "v001",
   "human_claims": [{"supported": true, "owner": true, "second": false}, ...],
   "instrument_claims": [{"matches": 0, "supported": true}, {"matches": null, "supported": false}, ...]}

* `human_claims` are the claims of the ADJUDICATED annotation; `supported` is the adjudicated verdict.
  `owner` and `second` are optional: the two annotators' independent verdicts before adjudication,
  present on double-coded claims (items with third-party text are Owner-only, so `second` is absent).
* `instrument_claims` are the extractor's claims, in order, each with the judge's verdict. `matches`
  is the index (in this reply's `human_claims`) of the adjudicated claim it states, or null if it
  states none. THE ANNOTATOR FILLS `matches` DURING ADJUDICATION. Matching is deliberately not
  computed: any string-similarity rule would be an unregistered researcher degree of freedom.

Definitions (all counts over the whole sample):
  recall    = adjudicated claims matched by at least one extractor claim / adjudicated claims
  precision = extractor claims with a non-null match / extractor claims
              (two extractor claims matching one human claim both count as matched)
  judge alpha = Krippendorff's alpha (nominal) over pairs (judge verdict, adjudicated verdict of the
              matched human claim), one unit per matched extractor claim
  human alpha = alpha over pairs (`owner`, `second`) on human claims that carry both

Gate: recall >= .80 and judge alpha >= .667. Passing means H2a is scored by the instrument; failing
means the two human graders score it (the fallback registered in Amendment 1c). A judge alpha that is
undefined (every verdict identical) cannot show agreement, so it fails the gate [Likely]; recall with
no adjudicated claims is undefined and fails too. Output is counts and statistics only, never text.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence

from .krippendorff import krippendorff_alpha_nominal

RECALL_MIN = 0.80
ALPHA_MIN = 0.667


class AnnotationError(ValueError):
    """A malformed line; names the line number only, never its content."""


def _bool_or_none(v, line, key):
    if v is not None and not isinstance(v, bool):
        raise AnnotationError(f"line {line}: {key} must be true, false or absent")
    return v


def load_annotations(lines: Iterable[str]) -> list[dict]:
    rows = []
    for no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            raise AnnotationError(f"line {no}: not JSON") from None
        if not isinstance(row, dict) or not isinstance(row.get("reply_id"), str):
            raise AnnotationError(f"line {no}: reply_id must be a string")
        human, inst = row.get("human_claims"), row.get("instrument_claims")
        if not isinstance(human, list) or not isinstance(inst, list):
            raise AnnotationError(f"line {no}: human_claims and instrument_claims must be lists")
        for h in human:
            if not isinstance(h, dict) or not isinstance(h.get("supported"), bool):
                raise AnnotationError(f"line {no}: each human claim needs a boolean supported")
            _bool_or_none(h.get("owner"), no, "owner")
            _bool_or_none(h.get("second"), no, "second")
        for c in inst:
            if not isinstance(c, dict) or not isinstance(c.get("supported"), bool) or "matches" not in c:
                raise AnnotationError(f"line {no}: each instrument claim needs matches and a boolean supported")
            m = c["matches"]
            if m is not None and (isinstance(m, bool) or not isinstance(m, int) or not 0 <= m < len(human)):
                raise AnnotationError(f"line {no}: matches must be null or the index of a human claim")
        rows.append(row)
    ids = [r["reply_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise AnnotationError("duplicate reply_id")
    return rows


def validation_report(rows: Sequence[Mapping]) -> dict:
    human_n = matched_human = inst_n = inst_matched = 0
    judge_units: list[list[bool]] = []
    human_units: list[list[bool]] = []
    for r in rows:
        human, inst = r["human_claims"], r["instrument_claims"]
        human_n += len(human)
        inst_n += len(inst)
        hit = set()
        for c in inst:
            if c["matches"] is not None:
                inst_matched += 1
                hit.add(c["matches"])
                judge_units.append([c["supported"], human[c["matches"]]["supported"]])
        matched_human += len(hit)
        human_units += [[h["owner"], h["second"]] for h in human if h.get("owner") is not None and h.get("second") is not None]
    recall = matched_human / human_n if human_n else None
    precision = inst_matched / inst_n if inst_n else None
    judge_alpha = krippendorff_alpha_nominal(judge_units)
    human_alpha = krippendorff_alpha_nominal(human_units)
    recall_ok = recall is not None and recall >= RECALL_MIN
    alpha_ok = judge_alpha is not None and judge_alpha >= ALPHA_MIN
    passed = recall_ok and alpha_ok
    return {
        "replies": len(rows),
        "adjudicated_claims": human_n,
        "extracted_claims": inst_n,
        "adjudicated_claims_matched": matched_human,
        "extracted_claims_matched": inst_matched,
        "recall": recall,
        "precision": precision,
        "judge_pairs": len(judge_units),
        "judge_alpha": judge_alpha,
        "judge_alpha_defined": judge_alpha is not None,
        "double_coded_claims": len(human_units),
        "human_alpha": human_alpha,
        "gate": {"recall_min": RECALL_MIN, "alpha_min": ALPHA_MIN, "recall_ok": recall_ok, "judge_alpha_ok": alpha_ok, "passed": passed},
        "h2a_scoring_route": "instrument" if passed else "human_graders",
    }
