"""The held-out leak audit (pre-registration Amendment 1g, item 11): which held-out vignettes echo something a decision arm may read.

  python -m splinter.eval.leak_audit --items heldout_items.jsonl --expect-items-sha256 SHA --exemplar-bank exemplar_bank.json \\
      --elicited-records elicited.jsonl --expect-elicited-sha256 SHA --elicitation-closed E \\
      --flagged-out flagged_items.txt --report-out leak_audit.json

Every held-out **scenario** is compared with every exemplar vignette's **scenario**, every interview answer and every questionnaire
answer (rating or choice) of the elicited Records with the question tool's overlap flag (`questions.overlap`, `questions.flagged`,
at `OVERLAP_THRESHOLD` and `MAX_SHARED_RUN`): the held-out scenario is the question side, so the share is of its content words. An
elicited answer is its whole Record, the question's wording with it (what the arms read). The options of either bank are not compared.
An answer ingestion sent to the Vault is not among the elicited Records, and no arm reads it.

`--flagged-out` gets the flagged held-out ids, one per line, sorted (empty when none): the file `decisions score --drop-flagged`
reads. `--report-out` holds counts, the thresholds and the sha256 of every input and of the ids file: no id and no text. A source
kind with nothing in it, a wrong sha256 and a malformed line are refused (exit 2, nothing written), never counted as "nothing flagged".
Both files are new, mode 600 and outside the public repo (`questions.write_private`).

It is its own module because `eval.decisions` scores replies and never reads a scenario or an answer's text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..feedback.export import PublicRepoError, refuse_public_repo
from ..twin.vignettes import VignetteBank
from ..voice.elicitation_export import question_and_answer
from . import questions as q
from .elicitation_arms import load_elicited, parse_closed

SOURCES = ("exemplar", "interview", "questionnaire")


class LeakAuditError(ValueError):
    """An input the audit refuses. Names a file, a line number or a count, never an id or text."""


def load_heldout(path: Path, expect_sha256: str) -> tuple[dict[str, str], str]:
    """(id -> scenario, the file's sha256) of the held-out items file, checked against its published sha256."""
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != expect_sha256:
        raise LeakAuditError(f"the held-out items file hashes to {sha[:12]}..., not the published {str(expect_sha256)[:12]}...: refusing to run")
    out: dict[str, str] = {}
    for no, raw in enumerate(data.decode("utf-8").split("\n"), start=1):
        if not raw.strip():
            continue
        try:
            r = json.loads(raw)
        except ValueError:
            raise LeakAuditError(f"held-out items line {no}: not JSON") from None
        i, scenario = (r.get("id"), r.get("scenario")) if isinstance(r, dict) else (None, None)
        # an id is one line of the ids file, which `decisions score` strips and splits
        if not (isinstance(i, str) and i and i == i.strip() and i.splitlines() == [i] and isinstance(scenario, str) and scenario.strip()):
            raise LeakAuditError(f"held-out items line {no}: need a one-line 'id' and a non-empty 'scenario'")
        if i in out:
            raise LeakAuditError(f"held-out items line {no}: a second item with an earlier id")
        out[i] = scenario
    if not out:
        raise LeakAuditError("the held-out items file holds no item")
    return out, sha


def _screen(text: str) -> tuple[set[str], set[tuple[str, ...]]]:
    """A text's words and its runs of `MAX_SHARED_RUN` words, as `questions.overlap` tokenises it."""
    w = q._words(text)
    return set(w), set(zip(*(w[k:] for k in range(q.MAX_SHARED_RUN))))


def audit(heldout: Mapping[str, str], sources: Mapping[str, Sequence[str]]) -> dict[str, set[str]]:
    """Source kind -> the ids of the held-out items `questions.flagged` flags against at least one of its texts.

    `overlap` scans word by word, too slow for every pair, so it is only called on a pair that can be flagged: one with a shared run
    of `MAX_SHARED_RUN` words or a content-word share at the threshold. Both are necessary, and `flagged` alone decides."""
    screened = {s: [(t, *_screen(t)) for t in texts] for s, texts in sources.items()}
    out: dict[str, set[str]] = {s: set() for s in sources}
    for i, scenario in heldout.items():
        content = [w for w in q._words(scenario) if w not in q._STOP and len(w) > 1]
        runs = _screen(scenario)[1]
        for source, texts in screened.items():
            for text, words, grams in texts:
                share = round(sum(w in words for w in content) / len(content), 4) if content else 0.0
                if (share >= q.OVERLAP_THRESHOLD or not runs.isdisjoint(grams)) and q.flagged(
                        q.overlap(scenario, text), threshold=q.OVERLAP_THRESHOLD, max_run=q.MAX_SHARED_RUN):
                    out[source].add(i)
                    break
    return out


def elicited_texts(rows: Sequence[Mapping]) -> dict[str, list[str]]:
    """The elicited Records' texts by source kind: interview answers, and questionnaire answers (ratings and choices)."""
    out: dict[str, list[str]] = {"interview": [], "questionnaire": []}
    for n, r in enumerate(rows, start=1):
        parsed = question_and_answer(r["text"]) if isinstance(r["text"], str) else None
        if parsed is None:
            raise LeakAuditError(f"elicited Records line {n}: not an answer of the elicitation package")
        out["interview" if parsed[0] == "interview" else "questionnaire"].append(r["text"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m splinter.eval.leak_audit", description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True, type=Path, help="the held-out bank's items (JSON Lines)")
    ap.add_argument("--expect-items-sha256", required=True, help="its sha256, from the elicitation addendum")
    ap.add_argument("--exemplar-bank", required=True, type=Path)
    ap.add_argument("--elicited-records", required=True, type=Path)
    ap.add_argument("--expect-elicited-sha256", required=True)
    ap.add_argument("--elicitation-closed", required=True, help="E, ISO 8601 with a zone")
    ap.add_argument("--flagged-out", required=True, type=Path, help="flagged held-out ids, one per line (private; refused inside the public repo)")
    ap.add_argument("--report-out", required=True, type=Path, help="counts and sha256 values (private; refused inside the public repo)")
    a = ap.parse_args(argv)
    try:
        if a.flagged_out.resolve() == a.report_out.resolve():
            raise LeakAuditError("--flagged-out and --report-out are the same file")
        for out in (a.flagged_out, a.report_out):  # both, before either is written
            refuse_public_repo(out.parent)
            if out.exists():
                raise LeakAuditError(f"{out.name} exists: the audit never overwrites")
        heldout, items_sha = load_heldout(a.items, a.expect_items_sha256)
        bank_sha = q.file_sha256(a.exemplar_bank)
        bank = VignetteBank.load(a.exemplar_bank)
        elicited = load_elicited(a.elicited_records, a.expect_elicited_sha256, parse_closed(a.elicitation_closed))
        sources = {"exemplar": [bank.get(i).scenario for i in bank.ids]} | elicited_texts(elicited.rows)
        for s in SOURCES:
            if not sources[s]:
                raise LeakAuditError(f"no {s} text to compare with: the audit needs exemplar, interview and questionnaire answers")
        by_source = audit(heldout, sources)
        flagged = sorted(set().union(*by_source.values()))
        ids = "".join(i + "\n" for i in flagged).encode("utf-8")
        report = {
            "heldout_items": len(heldout), "flagged_items": len(flagged),
            "flagged_by_source": {s: len(by_source[s]) for s in SOURCES},  # an item may be flagged by more than one
            "source_texts": {s: len(sources[s]) for s in SOURCES},
            "comparisons": {s: len(heldout) * len(sources[s]) for s in SOURCES},
            "thresholds": {"content_word_share": q.OVERLAP_THRESHOLD, "shared_run_words": q.MAX_SHARED_RUN},
            "sha256": {"items": items_sha, "exemplar_bank": bank_sha, "elicited_records": elicited.sha256,
                       "flagged_ids": hashlib.sha256(ids).hexdigest()},
        }
        q.write_private(a.flagged_out, ids)
        q.write_private(a.report_out, (json.dumps(report, indent=1) + "\n").encode("utf-8"))
        print(json.dumps(report))
        return 0
    except (LeakAuditError, PublicRepoError, OSError, ValueError) as exc:  # ArmError and VignetteError are ValueErrors
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
