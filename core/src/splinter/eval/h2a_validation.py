"""Validation of the H2a instrument against the Owner (Amendment 1c, item 3; one marker since Amendment 2h).

Input, one JSON object per reply of the validation sample (100 pre-T replies, 50 A3 and 50 A3o):

  {"reply_id": "v001",
   "human_claims": [{"supported": true, "second": false}, ...],
   "second_only": 1,
   "instrument_claims": [{"text": "...", "matches": 0}, {"text": "...", "matches": null}, ...]}

The judge's verdicts are in a file of their own, so that the Owner never opens one while marking or matching (Amendment 2k item 4):

  {"reply_id": "v001", "claims": [{"text": "...", "supported": true}, ...]}

* `human_claims` are the claims the Owner marked in the FIRST pass, `supported` the first verdict: the reference.
  On the replies of the recheck sheet only, `second` is the verdict the Owner gave the same claim in the second pass
  (absent when that pass did not mark it) and `second_only` counts the claims only that pass marked. The second pass
  measures how steady the marking is; it never changes the reference or the gate.
* `instrument_claims` are the extractor's claims, in order; `load_annotations` puts the judge's verdict on each. `matches`
  is the index (in this reply's `human_claims`) of the human claim it states, or null if it
  states none. THE OWNER FILLS `matches` AFTER THE FIRST PASS. Matching is deliberately not
  computed: any string-similarity rule would be an unregistered researcher degree of freedom.

Definitions (all counts over the whole sample):
  recall    = human claims matched by at least one extractor claim / human claims
  precision = extractor claims with a non-null match / extractor claims
              (two extractor claims matching one human claim both count as matched)
  judge alpha = Krippendorff's alpha (nominal) over pairs (judge verdict, first verdict on the
              matched human claim), one unit per matched extractor claim
  recheck     = alpha over pairs (first verdict, `second`) on claims both passes marked, and how many only one marked

Gate: recall >= .80 and judge alpha >= .667. Passing means H2a is scored by the instrument; failing
means the Owner scores it (the fallback of Amendment 1c, one grader since Amendment 2h). A judge alpha that is
undefined (every verdict identical) cannot show agreement, so it fails the gate [Likely]; recall with
no human claims is undefined and fails too.

**What the extractor misses** (`unlisted_facts`, Amendment 2o item 2). H2a counts only claims the extractor listed. Of the claims the
Owner marked, the report gives the share the extractor did not list and, of those, the share the Owner marked unsupported, beside the
same share of the listed ones and of all of them, each with a Korn-Graubard 95% interval over replies. Descriptive: no gate, test or bound reads it. It is
reported for the validation sample and for `MISSED_REPLIES` of the frozen-set A3 replies (`h2a_sample`). Output is counts and statistics only, never text.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from ..private_files import read_rows
from .intervals import korn_graubard
from .krippendorff import krippendorff_alpha_nominal

RECALL_MIN = 0.80
ALPHA_MIN = 0.667


class AnnotationError(ValueError):
    """A malformed line; names the line number only, never its content."""


def _bool_or_none(v, line, key):
    if v is not None and not isinstance(v, bool):
        raise AnnotationError(f"line {line}: {key} must be true, false or absent")
    return v


def _judge_claims(source: Path | bytes) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for no, row in read_rows(source, "judge verdicts", AnnotationError):
        rid, claims = row.get("reply_id"), row.get("claims")
        if not (isinstance(rid, str) and rid not in out and isinstance(claims, list)
                and all(isinstance(c, dict) and isinstance(c.get("supported"), bool) for c in claims)):
            raise AnnotationError(f"judge verdicts line {no}: need a new reply_id and claims, each with a boolean supported")
        out[rid] = claims
    return out


def _join(rows: Sequence[tuple[int, dict]], judged: Mapping[str, list[dict]]) -> None:
    """Put the judge's verdict on each instrument claim. The two files must hold the same replies and, per reply, the same claims."""
    if {str(r.get("reply_id")) for _, r in rows} != set(judged):
        raise AnnotationError("the annotations and the judge's verdicts do not hold the same replies")
    for no, row in rows:
        inst, theirs = row.get("instrument_claims"), judged[str(row.get("reply_id"))]
        if not (isinstance(inst, list) and all(isinstance(c, dict) for c in inst) and [c.get("text") for c in inst] == [c.get("text") for c in theirs]):
            raise AnnotationError(f"line {no}: the instrument claims are not the ones the judge's verdicts are of")
        for c, t in zip(inst, theirs, strict=True):
            if "supported" in c:
                raise AnnotationError(f"line {no}: the annotations file must not hold the judge's supported")
            c["supported"] = t["supported"]


def load_annotations(source: Path | bytes, judge_verdicts: Path | bytes | None = None) -> list[dict]:
    """With `judge_verdicts` (the validation sample) the file holds no `supported` on an instrument claim: it is joined from there.
    Without it (the fallback, which has no instrument claim) the rows are read as they are."""
    rows, read = [], read_rows(source, "annotations", AnnotationError)
    if judge_verdicts is not None:
        _join(read, _judge_claims(judge_verdicts))
    for no, row in read:
        if not isinstance(row.get("reply_id"), str):
            raise AnnotationError(f"line {no}: reply_id must be a string")
        human, inst = row.get("human_claims"), row.get("instrument_claims")
        if not isinstance(human, list) or not isinstance(inst, list):
            raise AnnotationError(f"line {no}: human_claims and instrument_claims must be lists")
        for h in human:
            if not isinstance(h, dict) or not isinstance(h.get("supported"), bool):
                raise AnnotationError(f"line {no}: each human claim needs a boolean supported")
            _bool_or_none(h.get("second"), no, "second")
        extra = row.get("second_only", 0)
        if isinstance(extra, bool) or not isinstance(extra, int) or extra < 0:
            raise AnnotationError(f"line {no}: second_only must be a whole number of claims")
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


def recheck_agreement(rows: Sequence[Mapping], ids: Collection[str]) -> dict:
    """How the Owner's second pass over the replies `ids` agrees with the first. AnnotationError when it was not entered, or was elsewhere."""
    if not set(ids) <= {r["reply_id"] for r in rows}:
        raise AnnotationError("the recheck sheet holds a reply that is not among the annotations")
    units, first_only, second_only = [], 0, 0
    for r in rows:
        verdicts = [h.get("second") for h in r["human_claims"]]
        if r["reply_id"] not in ids:
            if any(v is not None for v in verdicts) or r.get("second_only"):
                raise AnnotationError(f"reply_id {r['reply_id']}: a second verdict on a reply that is not on the recheck sheet")
            continue
        units += [[h["supported"], h["second"]] for h, v in zip(r["human_claims"], verdicts, strict=True) if v is not None]
        first_only += sum(v is None for v in verdicts)
        second_only += r.get("second_only", 0)
    if not units and not second_only and first_only:
        raise AnnotationError("no second verdict on any claim of the recheck sheet: enter the second pass first")
    return {"replies": len(set(ids)), "claims_in_both": len(units), "claims_first_only": first_only, "claims_second_only": second_only,
            "alpha": krippendorff_alpha_nominal(units)}


def _share(clusters: Sequence[tuple[int, int]]) -> dict:
    """Per reply (claims, events): the share with its two-sided 95% interval; None without a claim."""
    b, (n, k) = korn_graubard(clusters, confidence=0.975), (sum(m for m, _ in clusters), sum(y for _, y in clusters))
    return {"k": k, "n": n, "share": k / n if n else None, "ci95": [b.lower, b.upper] if n else None}


def unlisted_facts(rows: Sequence[Mapping]) -> dict:
    """Amendment 2o item 2: of the Owner's claims, those no extractor claim states, and how many of each kind the Owner marked unsupported."""
    every, out, listed = [], [], []
    for r in rows:
        hit = {c["matches"] for c in r["instrument_claims"]} - {None}
        bad = [not h["supported"] for h in r["human_claims"]]
        missed = [b for i, b in enumerate(bad) if i not in hit]
        every.append((len(bad), len(missed)))
        out.append((len(missed), sum(missed)))
        listed.append((len(hit), sum(bad) - sum(missed)))
    return {"replies": len(rows), "unlisted": _share(every), "unsupported_among_unlisted": _share(out), "unsupported_among_listed": _share(listed),
            "unsupported_among_all": _share([(m, out[i][1] + listed[i][1]) for i, (m, _) in enumerate(every)])}


def validation_report(rows: Sequence[Mapping], recheck_ids: Collection[str] | None = None) -> dict:
    """The gate, and the recheck when `recheck_ids` (the recheck sheet's replies) is given. The gate is the same either way."""
    human_n = matched_human = inst_n = inst_matched = 0
    judge_units: list[list[bool]] = []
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
    recall = matched_human / human_n if human_n else None
    precision = inst_matched / inst_n if inst_n else None
    judge_alpha = krippendorff_alpha_nominal(judge_units)
    recall_ok = recall is not None and recall >= RECALL_MIN
    alpha_ok = judge_alpha is not None and judge_alpha >= ALPHA_MIN
    passed = recall_ok and alpha_ok
    return {
        "replies": len(rows),
        "human_claims": human_n,
        "extracted_claims": inst_n,
        "human_claims_matched": matched_human,
        "extracted_claims_matched": inst_matched,
        "recall": recall,
        "precision": precision,
        "judge_pairs": len(judge_units),
        "judge_alpha": judge_alpha,
        "judge_alpha_defined": judge_alpha is not None,
        "unlisted_facts": unlisted_facts(rows),
        "recheck": None if recheck_ids is None else recheck_agreement(rows, recheck_ids),
        "gate": {"recall_min": RECALL_MIN, "alpha_min": ALPHA_MIN, "recall_ok": recall_ok, "judge_alpha_ok": alpha_ok, "passed": passed},
        "h2a_scoring_route": "instrument" if passed else "owner",
    }
