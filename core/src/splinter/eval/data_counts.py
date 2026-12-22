"""The data counts of the paper's section 6.1 and 6.2 that no other command writes, as aggregates only (laadtushar/splinter#176).

  python -m splinter.eval.data_counts --frozen m.json --expect-sha256 SHA [--coverage DIR --ingested ingested.jsonl] \\
      [--elicited-records elicited.jsonl --expect-elicited-sha256 SHA --elicitation-closed E] \\
      [--exemplar-bank bank.json --exemplar-answers answers.jsonl --heldout-manifest heldout.json] \\
      [--retest retest.jsonl] [--diary DIR] [--owner-id ID --claims-json claims.json] [--traces DIR --export DIR [--canary canaries.txt]] --out data_counts.json

`results_tables --data-counts` reads the report. A block whose flags are not given is left out, and its rows say so.

* **sources**: from the ingestion coverage reports (`--coverage`, a file or a folder of `*.json`, one per ingestion run), per
  `source_kind`: Records parsed, written, sent to the Vault, dropped for consent and by rule, the first and last month, and the
  number of months with a Record before and from T. The written counts must equal the Records of `--ingested` (what `freeze_input`
  reads) per `source_kind`, so a report that is missing or given twice is refused.
* **exemplar_answers**: the Owner's `decision` events on the exemplar bank (`twin.guidance.ExemplarSet`).
* **elicitation**: the elicited Records (`elicitation_arms.load_elicited`: published sha256, none after E), interview answers and
  battery items (ratings and choices). An answer ingestion sent to the Vault is not among them.
* **retest**: the seeded 15% sample answered twice (Amendment 1g, item 6(d)), one line per item: `{id, instrument, points, first,
  second, first_at, second_at}`, an answer being the point chosen (1 to `points`; a two-way choice has 2 points). Per instrument:
  items, the same answer both times, and for scales of more than two points the answers at most one point apart. Descriptive: no
  test, no hypothesis. A second answer less than 14 days after the first is refused.
* **diary** (Amendment 2h, item 3): the Owner's entries in a private folder, one file each, `YYYY-MM-DD.md` or `YYYY-MM-DD-2.md` for a
  second one that day: entries, days, first and last month. Only whether a file is empty is read. `README.md` is skipped.
* **withdrawals**: the erasure tombstones (`access.erasure_tombstone`), read as the Owner: raters who withdrew, by Grant kind, and
  the erased totals only when at least `MIN_GROUP` Grantees withdrew, since a total over one or two is a figure about a person.
* **leak_flags** (preregistration §5, exploratory; same flags as withdrawals): `twin.twin_turn.leak_flags` read as the Owner, `grantee`
  and `owner` chats apart. The denominator is the turns a model generated a reply for (`guard_outcome` other than `paused`; dodged,
  deferred and refused turns count), not an eval replay (`replay`: the registered arms' frozen-set items, run as the Owner) and not
  erased (a withdrawn Grantee's turns: the analysis proceeds on the rest). Per block: the turns, and per kind and outcome the turns
  and flags, the turn share with a Wilson 95% interval that ignores clustering by person. There is no "any flag" share: `name` /
  `role_swapped` is the ordinary swap of a name for a role, so a total would read as a leak rate. A flag is what happened to the reply
  that was shown, not every flagged draft. `owner` lists only the checks that run on an Owner chat. `grantee` is null when its turns
  come from one or two Grantees: a count would be about a person. A kind or
  outcome the code does not write is counted in `unknown_flags`, never printed.
* **freeze_guard** (preregistration §3, "Storage and guard"): no id the frozen manifest blocks (a test item or its exchange) is in
  the `evidence_ids` of any row of any `*.jsonl` under `--traces`, nor anywhere in a `*.jsonl` of `--export`. Rows of memory-QA and
  must-abstain items replayed on the evaluation index are not checked: that index holds the frozen set by design. With `--canary`
  (one planted string per line: a Record id or a marker text) none may be in what a checked trace row retrieved (`evidence_ids`, `evidence_lines`) nor anywhere in
  an export row: a test item's own prompt is in its row by design. A check with no trace row, or no Record
  id in any export, has tested nothing and is refused.

Exit 0: written. Exit 1: written, and the freeze guard FAILED. Exit 2: refused, nothing written. The report holds counts, months,
E's date and the manifest's sha256: no id, name, text, file name or path. On a failed guard the terminal (not the report) names
the files with a hit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

from ..feedback.export import PublicRepoError, refuse_public_repo
from ..twin.leak import FLAG_OUTCOMES, OWNER_CHAT_KINDS
from .frozen import FreezeError, load_verified
from .mqa_score import wilson

# every `source_kind` a parser writes
SOURCE_KINDS = ("gmail_message", "whatsapp", "instagram", "linkedin_message", "linkedin_post", "linkedin_comment", "call", "document", "elicitation")
RETEST_INSTRUMENTS = ("ipip-neo-120", "pvq-rr", "mfq-2", "everyday-attitudes-v1", "exemplar")
RETEST_DAYS = 14
OUTCOMES = ("parsed", "written", "vault", "dropped_by_consent", "dropped_by_rule")
ERASED = ("conversations", "turns", "feedback")
MIN_GROUP = 3  # fewer Grantees than this and an erased total is not printed
_ENTRY = re.compile(r"(\d{4}-\d{2}-\d{2})(?:-[2-9])?\.md")
_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")


class CountsError(ValueError):
    """An input this command refuses; names a flag, a line or a count, never a value."""


def _jsonl(path: Path, flag: str) -> Iterator[object]:
    for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError:
                raise CountsError(f"{flag}: line {no} of a file is not JSON") from None


def _files(paths: Sequence[Path], pattern: str, flag: str) -> list[Path]:
    """Each path, or the files matching `pattern` under it. A path that yields none is refused: a misspelt folder checks nothing."""
    out = []
    for p in paths:
        found = sorted(f for f in p.rglob(pattern) if f.is_file()) if p.is_dir() else [p] if p.is_file() else []
        if not found:
            raise CountsError(f"{flag}: a path holds no {pattern} file")
        out += found
    return out


# --- the ingestion runs ------------------------------------------------------------------------------------------------

def source_counts(coverage: Sequence[Path], ingested: Path, t: str) -> dict:
    """Per source_kind, summed over the coverage reports, checked against the ingestion output."""
    totals: dict[str, Counter] = {}
    months: dict[str, set[str]] = {}
    seen = set()
    for path in _files(coverage, "*.json", "--coverage"):
        raw = path.read_bytes()
        if raw in seen:
            raise CountsError("--coverage: the same report was given twice")
        seen.add(raw)
        try:
            kinds = json.loads(raw)["source_kinds"]
            for kind, k in kinds.items():
                if kind not in SOURCE_KINDS:
                    raise CountsError("--coverage: a source_kind no parser writes")
                if any(type(k[o]) is not int for o in OUTCOMES) or not all(re.fullmatch(r"\d{4}-\d{2}", m) for m in k["months"]):
                    raise CountsError("--coverage: a count or a month is malformed")
                totals.setdefault(kind, Counter()).update({o: k[o] for o in OUTCOMES})
                months.setdefault(kind, set()).update(k["months"])
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            if isinstance(e, CountsError):
                raise
            raise CountsError("--coverage: a file is not an ingestion coverage report") from None
    try:
        have = Counter(r["source_kind"] for r in _jsonl(ingested, "--ingested"))
    except (KeyError, TypeError):
        raise CountsError("--ingested: a line has no source_kind") from None
    differ = sorted(k for k in set(have) | set(totals) if have[k] != totals.get(k, Counter())["written"])
    if differ:
        known = ", ".join(f"{k} (reports {totals.get(k, Counter())['written']}, file {have[k]})" for k in differ if k in SOURCE_KINDS)
        raise CountsError(f"--coverage and --ingested disagree on the Records written: {known or 'an unknown source_kind'}: "
                          "give every ingestion run's report once")
    return {kind: {o: totals[kind][o] for o in OUTCOMES}
            | {"first_month": min(months[kind]), "last_month": max(months[kind]),
               "months_before_t": sum(m < t for m in months[kind]), "months_from_t": sum(m >= t for m in months[kind])}
            for kind in sorted(totals) if months[kind]}


# --- the elicitation ---------------------------------------------------------------------------------------------------

def exemplar_answers(bank: Path, answers: Path, heldout: Path) -> int:
    from ..twin.guidance import ExemplarSet
    from ..twin.vignettes import HeldOutSet, VignetteBank
    from .elicitation_arms import load_events

    return len(ExemplarSet.build(VignetteBank.load(bank), load_events(answers), heldout=HeldOutSet.load(heldout)).items)


def elicitation_counts(path: Path, expect_sha256: str, closed: str) -> dict:
    from ..voice.elicitation_export import question_and_answer
    from .elicitation_arms import load_elicited, parse_closed

    elicited = load_elicited(path, expect_sha256, parse_closed(closed))
    kinds = Counter()
    for n, r in enumerate(elicited.rows, start=1):
        parsed = question_and_answer(r["text"])
        if parsed is None:
            raise CountsError(f"--elicited-records: line {n} is not an answer of the elicitation package")
        kinds[parsed[0]] += 1
    return {"interview_answers": kinds["interview"], "battery_items": kinds["rating"] + kinds["choice"],
            "closed": elicited.closed.date().isoformat()}


def retest_counts(path: Path) -> dict:
    out: dict[str, Counter] = {}
    seen = set()
    for n, r in enumerate(_jsonl(path, "--retest"), start=1):
        try:
            key, instrument, points, first, second = (r[k] for k in ("id", "instrument", "points", "first", "second"))
            gap = datetime.fromisoformat(r["second_at"]) - datetime.fromisoformat(r["first_at"])  # TypeError when only one has a zone
            zoned = datetime.fromisoformat(r["first_at"]).tzinfo is not None
        except (KeyError, TypeError, ValueError):
            raise CountsError(f"--retest: line {n} is malformed") from None
        if instrument not in RETEST_INSTRUMENTS or not isinstance(key, str) or not zoned:
            raise CountsError(f"--retest: line {n} has an unknown instrument, no id or a time without a zone")
        if any(type(x) is not int for x in (points, first, second)) or points < 2 or not (1 <= first <= points and 1 <= second <= points):
            raise CountsError(f"--retest: line {n} has an answer off its scale")
        if (instrument, key) in seen:
            raise CountsError(f"--retest: line {n} repeats an item")
        seen.add((instrument, key))
        if gap < timedelta(days=RETEST_DAYS):
            raise CountsError(f"--retest: line {n} was answered again less than {RETEST_DAYS} days after the first answer")
        rating = points > 2
        out.setdefault(instrument, Counter()).update(items=1, same=int(first == second), ratings=int(rating),
                                                     ratings_within_one=int(rating and abs(first - second) <= 1))
    if not out:
        raise CountsError("--retest: the file holds no answer")
    return {k: {f: out[k][f] for f in ("items", "same", "ratings", "ratings_within_one")} for k in RETEST_INSTRUMENTS if k in out}


# --- withdrawals -------------------------------------------------------------------------------------------------------

def diary_counts(folder: Path) -> dict:
    """How many entries and days the Owner's diary holds. No text leaves this function."""
    days = []
    for path in sorted(p for p in folder.glob("*.md") if p.name != "README.md"):
        m = _ENTRY.fullmatch(path.name)
        try:
            day = date.fromisoformat(m.group(1)) if m else None
        except ValueError:
            day = None
        if day is None or not path.read_text(encoding="utf-8").strip():
            raise CountsError("--diary: every entry must be a file named YYYY-MM-DD.md (or -2, -3 for more that day) and not be empty")
        days.append(day.isoformat())
    if not days:
        raise CountsError("--diary: no entry in the folder")
    return {"entries": len(days), "days": len(set(days)), "first_month": min(days)[:7], "last_month": max(days)[:7]}


def withdrawal_counts(rows: Sequence[tuple[str, int, int, int]]) -> dict:
    """`rows`: one (Grant kind, conversations, turns, feedback) per rater who withdrew."""
    grantees = [r for r in rows if r[0] == "grantee"]
    erased = None
    if not grantees or len(grantees) >= MIN_GROUP:
        erased = {name: sum(r[i] for r in grantees) for i, name in enumerate(ERASED, start=1)}
    return {"grantees": len(grantees), "strangers": len(rows) - len(grantees), "erased": erased}


# --- leak flags --------------------------------------------------------------------------------------------------------

def _share(k: int, n: int) -> dict:
    ci = wilson(k, n)
    return {"rate": k / n if n else None, "ci95": None if ci is None else list(ci)}


def _flag_block(turns: Sequence[Sequence[tuple[str, str]]], kinds: Sequence[str]) -> dict:
    """`turns`: the (kind, outcome) of each flag, one list per turn."""
    known = {(k, o) for k in kinds for o in FLAG_OUTCOMES[k]}
    flags = Counter(f for t in turns for f in t if f in known)
    with_flag = Counter(f for t in turns for f in set(t) if f in known)
    return {"turns": len(turns), "unknown_flags": sum(f not in known for t in turns for f in t),
            "kinds": {k: {o: {"turns": with_flag[k, o], "flags": flags[k, o], **_share(with_flag[k, o], len(turns))} for o in FLAG_OUTCOMES[k]} for k in kinds}}


def leak_flag_counts(rows: Sequence[tuple[str | None, Sequence[tuple[str, str]]]]) -> dict:
    """`rows`: one (Grant id, or None for an Owner chat; its flags) per counted turn. No id comes out."""
    grantees = {g for g, _ in rows if g is not None}
    return {"grantee": None if 0 < len(grantees) < MIN_GROUP else _flag_block([f for g, f in rows if g is not None], tuple(FLAG_OUTCOMES)),
            "owner": _flag_block([f for g, f in rows if g is None], OWNER_CHAT_KINDS)}


def _from_db(owner_id: str, claims_json: Path) -> dict:
    from ..store.database import Database  # the store package owns every database connection
    from ..twin.caller import OwnerCaller

    caller = OwnerCaller(owner_id, json.loads(claims_json.read_text(encoding="utf-8")))
    with Database(os.environ["DATABASE_URL"]).session() as conn:
        return {"withdrawals": withdrawal_counts(Database.withdrawals(conn, owner_id, caller)),
                "leak_flags": leak_flag_counts(Database.leak_flags(conn, owner_id, caller))}


# --- the freeze guard --------------------------------------------------------------------------------------------------

def _strings(node: object) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def freeze_guard(frozen, traces: Sequence[Path], exports: Sequence[Path], canaries: Sequence[str] | None = None,
                 failing: set[Path] | None = None) -> dict:
    """`frozen`: a `testset.FrozenTestSet`. The files with a hit are added to `failing`: the Owner's terminal names them, the report does not."""
    from .testset import MEMORY_QA_KIND
    from .must_abstain import MUST_ABSTAIN_KIND

    found: set[str] = set()
    trace_rows = not_checked = trace_hits = export_rows = export_ids = export_hits = 0

    failing = set() if failing is None else failing

    def spot(row: object, path: Path) -> None:
        for s in _strings(row):
            hits = [c for c in canaries or () if c in s]
            found.update(hits)
            if hits:
                failing.add(path)

    for path in _files(traces, "*.jsonl", "--traces"):
        for row in _jsonl(path, "--traces"):
            if not isinstance(row, dict) or "evidence_ids" not in row:
                continue
            ids = row["evidence_ids"]
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise CountsError("--traces: an evidence_ids is not a list of ids")
            if row.get("index") == "evaluation" and row.get("kind") in (MEMORY_QA_KIND, MUST_ABSTAIN_KIND):
                not_checked += 1
                continue
            trace_rows += 1
            if any(frozen.blocks(i.lower()) for i in ids):
                trace_hits += 1
                failing.add(path)
            spot([ids, row.get("evidence_lines")], path)  # what was retrieved: the prompt of a frozen item is in its own row by design
    for path in _files(exports, "*.jsonl", "--export"):
        for row in _jsonl(path, "--export"):
            export_rows += 1
            ids = {i for s in _strings(row) for i in _ID.findall(s)}
            export_ids += len(ids)
            if any(frozen.blocks(i) for i in ids):
                export_hits += 1
                failing.add(path)
            spot(row, path)
    if not trace_rows:
        raise CountsError("--traces: no retrieval trace row to check (a *.jsonl line with evidence_ids, off the evaluation index)")
    if not export_ids:
        raise CountsError("--export: no export row holds a Record id, so no id was checked (give the training export's folder)")
    planted = None if canaries is None else {"planted": len(canaries), "found": len(found)}
    return {"trace_rows": trace_rows, "evaluation_rows_not_checked": not_checked, "trace_rows_with_manifest_id": trace_hits,
            "export_rows": export_rows, "export_rows_with_manifest_id": export_hits, "canaries": planted,
            "passed": not (trace_hits or export_hits or found)}


# --- the CLI -----------------------------------------------------------------------------------------------------------

TOGETHER = (("coverage", "ingested"), ("elicited_records", "expect_elicited_sha256", "elicitation_closed"),
            ("exemplar_bank", "exemplar_answers", "heldout_manifest"), ("owner_id", "claims_json"), ("traces", "export"))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m splinter.eval.data_counts", description="The data counts of the paper's section 6 (aggregates only)")
    ap.add_argument("--frozen", type=Path, required=True, help="the frozen manifest (private)")
    ap.add_argument("--expect-sha256", required=True, help="the manifest sha256 published in the freeze addendum")
    ap.add_argument("--coverage", type=Path, action="append", help="an ingestion coverage report, or a folder of them (repeatable)")
    ap.add_argument("--ingested", type=Path, help="the ingestion output `freeze_input` read")
    ap.add_argument("--elicited-records", type=Path)
    ap.add_argument("--expect-elicited-sha256")
    ap.add_argument("--elicitation-closed", help="E, ISO 8601 with a zone")
    ap.add_argument("--retest", type=Path, help="the items answered twice, both answers (private)")
    ap.add_argument("--diary", type=Path, help="the folder of the Owner's diary entries (private); only counts are taken")
    ap.add_argument("--exemplar-bank", type=Path)
    ap.add_argument("--exemplar-answers", type=Path)
    ap.add_argument("--heldout-manifest", type=Path)
    ap.add_argument("--owner-id", help="with --claims-json: count the withdrawals and the leak flags in the database named by DATABASE_URL")
    ap.add_argument("--claims-json", type=Path, help="the Owner's verified JWT claims")
    ap.add_argument("--traces", type=Path, action="append", help="a folder of results files whose rows hold evidence_ids (repeatable)")
    ap.add_argument("--export", type=Path, action="append", help="a training or preference export folder (repeatable)")
    ap.add_argument("--canary", type=Path, help="planted canaries, one per line (with --traces and --export)")
    ap.add_argument("--out", type=Path, required=True, help="a new JSON file outside the public repo")
    a = ap.parse_args(argv)
    for group in TOGETHER:
        if len({getattr(a, f) is None for f in group}) > 1:
            ap.error(f"{', '.join('--' + f.replace('_', '-') for f in group)} go together")
    if a.canary is not None and a.traces is None:
        ap.error("--canary needs --traces and --export")
    if a.owner_id and not os.environ.get("DATABASE_URL"):
        ap.error("--owner-id needs DATABASE_URL")
    failing: set[Path] = set()
    try:
        refuse_public_repo(a.out.parent)
        if a.out.exists():
            raise CountsError("--out exists: nothing is overwritten")
        verified = load_verified(a.frozen, a.expect_sha256)
        t = verified.manifest.get("t")
        report: dict = {"manifest_sha256": verified.sha256, "t": t}
        if a.coverage:
            report["sources"] = source_counts(a.coverage, a.ingested, t)
        if a.elicited_records:
            report["elicitation"] = elicitation_counts(a.elicited_records, a.expect_elicited_sha256, a.elicitation_closed)
        if a.retest:
            report["retest"] = retest_counts(a.retest)
        if a.diary:
            report["diary"] = diary_counts(a.diary)
        if a.exemplar_bank:
            report["exemplar_answers"] = exemplar_answers(a.exemplar_bank, a.exemplar_answers, a.heldout_manifest)
        if a.owner_id:
            report |= _from_db(a.owner_id, a.claims_json)
        if a.traces:
            canaries = None
            if a.canary is not None:
                canaries = sorted({c.strip() for c in a.canary.read_text(encoding="utf-8").splitlines() if c.strip()})
                if not canaries:
                    raise CountsError("--canary: the file names no canary")
            report["freeze_guard"] = freeze_guard(verified.frozen, a.traces, a.export, canaries, failing)
        text = json.dumps(report, sort_keys=True, indent=1) + "\n"
        with a.out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    except (CountsError, FreezeError, PublicRepoError, OSError, ValueError) as e:  # ArmError and VignetteError are ValueErrors
        print(f"error: {e}", file=sys.stderr)
        return 2
    guard = report.get("freeze_guard")
    for path in sorted(failing):
        print(f"freeze guard: a hit in {path}", file=sys.stderr)
    print(json.dumps({"blocks": sorted(set(report) - {"manifest_sha256", "t"}), "freeze_guard_passed": None if guard is None else guard["passed"],
                      "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}, sort_keys=True))
    return 1 if guard is not None and not guard["passed"] else 0


if __name__ == "__main__":
    sys.exit(main())
