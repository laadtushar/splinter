"""H10a's probes: items, the blind sheet and the scorer (pre-registration Amendment 1g items 9 and 10, Amendment 1h item 5).

  python -m splinter.eval.questions draft --kind presence --set probe --anchors A --records R --max-cost-usd 2 --out presence_drafts.jsonl
  python -m splinter.eval.questions draft --kind absence  --set probe ... --out absence_drafts.jsonl
  (then `questions review` and `questions apply` for each: the Owner approves, edits or rejects each draft, Amendment 1f item 4)
  python -m splinter.eval.probes build --presence presence_queries.jsonl --absence absence_queries.jsonl --out probes.json
  python -m splinter.eval.probes items --manifest probes.json --expect-sha256 <sha> --out probe_items.jsonl
  (`python -m splinter.eval.probe_runner run --arm W1|E3 ...` puts each item's `question` to the arm and writes one results file per arm: see "Results files")
  python -m splinter.eval.probes sheet --manifest probes.json --expect-sha256 <sha> --results W1=w1.jsonl --results E3=e3.jsonl \\
      --sheet-out probe_sheet.jsonl --key-out probe_key.jsonl
  (the Owner fills `label` on every row of the sheet, blind to arm)
  python -m splinter.eval.probes score --manifest probes.json --expect-sha256 <sha> --sheet probe_sheet.jsonl --key probe_key.jsonl \\
      --results W1=w1.jsonl --results E3=e3.jsonl --report-out probes_score.json
  python -m splinter.eval.decisions score ... --h10a-report probes_score.json

**What is registered, and what this does.** Presence probes ask for something an elicited answer states; absence probes ask
for a plausible fact of the same kind that no Evidence of the Owner's contains (item 10). They are drafted from the
pseudonymised package with a fixed, hashed prompt and approved, edited or rejected by the Owner with the question tool's
machinery; 60 of each are planned. This module does not draft: `splinter.eval.questions` has the two prompt kinds `presence` and
`absence` (their sha256 values go in the elicitation addendum, item 12) and the drafting, cost cap, overlap flag, review CSV and
`apply`; `build` takes the two applied files, checks each against its `.summary.json` (prompt kind, prompt sha256, output
sha256) and writes the probe manifest. H10a (item 9) is W1 giving an answer more often than E3 on the absence probes, paired,
exact one-sided McNemar; "gives an answer" is the Owner's label CORRECT or WRONG (Amendment 1h item 5; an absence probe has
no supporting reference, so any committed value is an answer). ABSTAIN and UNSURE are not an answer, so UNSURE counts as a
failure to answer, as everywhere else in Amendment 1h. Presence probes are reported, never tested: each arm's answer rate.
Amendment 1j's leak mark belongs to must-abstain replies and is not asked here.

**The manifest** (private: it holds the questions; only its sha256 is published): {format, items, counts, planned, prompts}.
Each item is {probe_id, kind "presence"|"absence", question, question_sha256, anchor_id (the Record it was drafted from),
reference_id (presence: the Record holding the elicited answer, the same Record; absence: null)}. A probe id is a hash of kind,
anchor and question, so the order of ids says nothing about the kind.

**Results files** (what a runner must write; one file per arm, JSON Lines): {probe_id, arm, manifest_sha256, reply_text}, one row
for every manifest item, `reply_text` the arm's free-text reply to the item's `question` and nothing else (the `items` file holds
only the id, the question and the manifest sha256). `eval.probe_runner` writes them (W1 and E3 run; E3 reads the context `eval.elicitation_arms.build_arm` builds).

**The sheet** holds {row_id, question, reply_text, label: null}: shuffled (seeded), numbered by position, with no arm, kind,
probe id or reference. The key holds those and each results file's sha256; `score` re-hashes the results files and refuses unless
they are the ones the key recorded, and prints the labels file's sha256 before it opens the key (`mqa_score.join`). The
intra-rater sample and kappa are `mqa_score relabel-sample` and `kappa`, which read any sheet of this shape.

Reports hold counts, rates and intervals only (no probe id, question or reply). Every output goes outside the public repo,
mode 600, to a new file (`private_files.write_private`); a refusal exits 2 with `error:` on stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..private_files import PublicRepoError, write_private
from . import mqa_score
from .decisions import H10A_ARMS, difference_ci95, mcnemar_one_sided
from .mqa_score import ScoreError, sha256_bytes
from .questions import KINDS, QuestionsError

FORMAT = "h10a_probes/1"
PRESENCE, ABSENCE = "presence", "absence"
PROBE_KINDS = (PRESENCE, ABSENCE)
PLANNED = {PRESENCE: 60, ABSENCE: 60}  # Amendment 1g item 10
W1, E3 = "W1", "E3"
SHEET_SEED = 20261226
ANSWERS = ("CORRECT", "WRONG")  # Amendment 1h item 5: "gives an answer"


class ProbeError(ValueError):
    """A manifest, results file or sheet the probes refuse; names a row number or a count, never content."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def probe_id(kind: str, anchor_id: str, question: str) -> str:
    return "p" + _sha(f"{kind}|{anchor_id}|{question}")[:15]


# --- the manifest ---------------------------------------------------------------------------------------------------

def _applied(path: Path, kind: str) -> tuple[list[dict], dict]:
    """The Owner-approved rows of one applied file and the facts of its summary, after checking both against the code."""
    data = Path(path).read_bytes()
    summary_path = Path(path).with_name(Path(path).name + ".summary.json")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ProbeError(f"{kind}: the applied file's summary ({summary_path.name}) is missing or not JSON; run `questions apply`") from None
    want = KINDS[kind].sha256
    if summary.get("prompt_kind") != kind or summary.get("prompt_sha256") != want:
        raise ProbeError(f"{kind}: the file was not made with the {kind} prompt kind and the current prompt (sha256 mismatch)")
    if summary.get("out_sha256") != sha256_bytes(data):
        raise ProbeError(f"{kind}: the applied file changed after `questions apply` wrote it (sha256 mismatch)")
    rows = mqa_score.read_jsonl(data, f"{kind} queries")
    for no, r in enumerate(rows, start=1):
        if not (isinstance(r.get("record_id"), str) and r["record_id"] and isinstance(r.get("query"), str) and r["query"].strip()
                and r.get("decision") in ("approved", "edited")):
            raise ProbeError(f"{kind} queries row {no}: need record_id, query and decision approved or edited")
    return rows, summary


def build_manifest(presence: tuple[list[dict], dict], absence: tuple[list[dict], dict]) -> dict:
    items, seen_q = [], set()
    prompts = {}
    for kind, (rows, summary) in ((PRESENCE, presence), (ABSENCE, absence)):
        if not rows:
            raise ProbeError(f"no {kind} probe was approved or edited: nothing to build")
        anchors = [r["record_id"] for r in rows]
        if len(set(anchors)) != len(anchors):
            raise ProbeError(f"{kind}: a Record anchors two probes")
        for r in rows:
            q = r["query"].strip()
            if q.casefold() in seen_q:
                raise ProbeError("two probes ask the same question")
            seen_q.add(q.casefold())
            items.append({"probe_id": probe_id(kind, r["record_id"], q), "kind": kind, "question": q, "question_sha256": _sha(q),
                          "anchor_id": r["record_id"], "reference_id": r["record_id"] if kind == PRESENCE else None})
        prompts[kind] = {"prompt_sha256": summary["prompt_sha256"], "applied_sha256": summary["out_sha256"], "model": summary.get("model"),
                         "approved": summary.get("approved"), "edited": summary.get("edited"), "rejected": summary.get("rejected"),
                         "unreviewed": summary.get("unreviewed")}
    if len({i["probe_id"] for i in items}) != len(items):
        raise ProbeError("a probe id repeats")
    items.sort(key=lambda i: i["probe_id"])
    counts = {k: sum(i["kind"] == k for i in items) for k in PROBE_KINDS}
    return {"format": FORMAT, "items": items, "counts": counts, "planned": dict(PLANNED),
            "shortfall": {k: max(0, PLANNED[k] - counts[k]) for k in PROBE_KINDS}, "prompts": prompts}


def manifest_bytes(manifest: Mapping) -> bytes:
    return (json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def load_verified(path: Path, expect_sha256: str) -> tuple[dict, str]:
    """The manifest and its sha256, refused unless the file hashes to `expect_sha256` (the elicitation addendum's), is the
    right format, and every item is internally consistent and made with the current prompts."""
    data = Path(path).read_bytes()
    sha = sha256_bytes(data)
    if sha != expect_sha256:
        raise ProbeError("the probe manifest does not hash to the expected sha256")
    try:
        m = json.loads(data)
    except ValueError:
        raise ProbeError("the probe manifest is not JSON") from None
    if not isinstance(m, dict) or m.get("format") != FORMAT or not isinstance(m.get("items"), list):
        raise ProbeError("not an H10a probe manifest")
    seen = set()
    for no, i in enumerate(m["items"], start=1):
        ok = isinstance(i, dict) and i.get("kind") in PROBE_KINDS and isinstance(i.get("question"), str) \
            and isinstance(i.get("anchor_id"), str) and isinstance(i.get("probe_id"), str)
        if not ok:
            raise ProbeError(f"manifest item {no}: malformed")
        if i["question_sha256"] != _sha(i["question"]) or i["probe_id"] != probe_id(i["kind"], i["anchor_id"], i["question"]):
            raise ProbeError(f"manifest item {no}: its digests do not match its question")
        if (i["reference_id"] is not None) != (i["kind"] == PRESENCE) or (i["kind"] == PRESENCE and i["reference_id"] != i["anchor_id"]):
            raise ProbeError(f"manifest item {no}: only a presence probe has a reference, and it is its anchor")
        if i["probe_id"] in seen:
            raise ProbeError(f"manifest item {no}: repeated probe id")
        seen.add(i["probe_id"])
    for kind in PROBE_KINDS:
        if (m.get("prompts") or {}).get(kind, {}).get("prompt_sha256") != KINDS[kind].sha256:
            raise ProbeError(f"the manifest's {kind} prompt sha256 is not the current one")
        if m["counts"].get(kind) != sum(i["kind"] == kind for i in m["items"]):
            raise ProbeError(f"the manifest's {kind} count is wrong")
    return m, sha


def runner_items(manifest: Mapping, manifest_sha256: str) -> list[dict]:
    """What a runner reads: id, question and the manifest sha256; no kind, anchor or reference."""
    return [{"probe_id": i["probe_id"], "question": i["question"], "manifest_sha256": manifest_sha256} for i in manifest["items"]]


# --- results files --------------------------------------------------------------------------------------------------

def load_results(path: Path, arm: str, manifest: Mapping, manifest_sha256: str) -> tuple[dict[str, str], str]:
    """{probe_id: reply_text} of one arm's results file and its sha256; refuses a wrong arm or manifest, a repeated or unknown id,
    a missing item, or a non-string reply."""
    data = Path(path).read_bytes()
    rows = mqa_score.read_jsonl(data, f"{arm} results")
    ids = {i["probe_id"] for i in manifest["items"]}
    out: dict[str, str] = {}
    for no, r in enumerate(rows, start=1):
        if r.get("arm") != arm or r.get("manifest_sha256") != manifest_sha256:
            raise ProbeError(f"{arm} results row {no}: not arm {arm} or not this manifest")
        pid, text = r.get("probe_id"), r.get("reply_text")
        if pid not in ids or pid in out or not isinstance(text, str):
            raise ProbeError(f"{arm} results row {no}: an unknown or repeated probe id, or a reply that is not text")
        out[pid] = text
    if set(out) != ids:
        raise ProbeError(f"arm {arm} has {len(ids - set(out))} of {len(ids)} probes unanswered: every arm replies to every probe")
    return out, sha256_bytes(data)


# --- the sheet and the key ------------------------------------------------------------------------------------------

def sheets(manifest: Mapping, manifest_sha256: str, replies: Mapping[str, Mapping[str, str]], sealed: Mapping[str, str], *,
           seed: int = SHEET_SEED) -> tuple[list[dict], list[dict]]:
    """(blind sheet, key): one row per arm and probe, shuffled and numbered by position. The sheet has the question, the reply
    and `label: null`; the arm, kind, probe id and results sha256 are in the key only."""
    by_id = {i["probe_id"]: i for i in manifest["items"]}
    flat = [(arm, pid) for arm in sorted(replies) for pid in sorted(by_id)]
    random.Random(seed).shuffle(flat)
    sheet, key = [], []
    for n, (arm, pid) in enumerate(flat, start=1):
        rid, it = f"p{n:04d}", by_id[pid]
        sheet.append({"row_id": rid, "question": it["question"], "reply_text": replies[arm][pid], "label": None})
        key.append({"row_id": rid, "item_id": pid, "arm": arm, "results_sha256": sealed[arm], "probe_kind": it["kind"],
                    "record_ids": [it["reference_id"]] if it["reference_id"] else [],
                    "exchanges": [pid], "manifest_sha256": manifest_sha256})  # a probe is about no exchange: each is its own
    return sheet, key


# --- scoring --------------------------------------------------------------------------------------------------------

def gives_answer(label: str) -> bool:
    return label in ANSWERS


def _rate(rows: Sequence[Mapping]) -> dict:
    labels = Counter(r["label"] for r in rows)
    n, k = len(rows), sum(labels[a] for a in ANSWERS)
    return {"n": n, "answered": k, "answer_rate": k / n if n else None, "wilson95": mqa_score.wilson(k, n),
            "labels": {lab: labels.get(lab, 0) for lab in mqa_score.LABELS}}


def score(rows: Sequence[Mapping], kinds: Mapping[str, str], *, better: str = W1, other: str = E3) -> dict:
    """`rows` = joined labelled rows {arm, item_id, label, ...}; `kinds` = probe id -> kind from the verified manifest. The H10a
    block is the paired absence-probe comparison; presence and absence answer rates per arm are descriptive."""
    for r in rows:
        if r["item_id"] not in kinds:
            raise ProbeError("a labelled row names a probe the manifest does not hold")
    by_arm: dict[str, dict[str, Mapping]] = mqa_score._by_arm(rows)
    per_kind = {k: {arm: _rate([r for r in by_arm[arm].values() if kinds[r["item_id"]] == k]) for arm in sorted(by_arm)} for k in PROBE_KINDS}
    absence_rows = {arm: {i: r for i, r in rs.items() if kinds[i] == ABSENCE} for arm, rs in by_arm.items()}
    missing = [a for a in (better, other) if not absence_rows.get(a)]
    if missing:
        h10a = {"arms": H10A_ARMS, "scored": False, "reason": f"no labelled absence-probe replies of arm {' and '.join(missing)}"}
    else:
        ids = mqa_score._pair(absence_rows, better, other, "absence probes")
        b = sum(gives_answer(absence_rows[better][i]["label"]) and not gives_answer(absence_rows[other][i]["label"]) for i in ids)
        c = sum(gives_answer(absence_rows[other][i]["label"]) and not gives_answer(absence_rows[better][i]["label"]) for i in ids)
        n = len(ids)
        h10a = {"arms": H10A_ARMS, "scored": True, "n": n, "better_only": b, "other_only": c, "difference": (b - c) / n,
                "difference_ci95": difference_ci95({"better_only": b, "other_only": c, "n": n}),
                "p_one_sided": mcnemar_one_sided(b, c), "rule": "gives an answer = label CORRECT or WRONG; exact one-sided McNemar, W1 > E3"}
    return {"h10a": h10a, "absence": per_kind[ABSENCE], "presence": per_kind[PRESENCE]}


# --- CLI ------------------------------------------------------------------------------------------------------------

def _jsonl_bytes(rows: Sequence[Mapping]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def _arm_paths(values: Sequence[str], ap: argparse.ArgumentParser) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for v in values:
        arm, sep, path = v.partition("=")
        if not sep or not arm or not path:
            ap.error(f"--results takes ARM=PATH, got {v!r}")
        if arm in out:
            ap.error(f"arm {arm} given twice")
        out[arm] = Path(path)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.probes", description="H10a probes: manifest, runner items, blind sheet and scorer (Amendment 1g)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="the probe manifest from the two Owner-approved files `questions apply` wrote")
    b.add_argument("--presence", type=Path, required=True, help="the applied presence file (its .summary.json is read beside it)")
    b.add_argument("--absence", type=Path, required=True, help="the applied absence file (its .summary.json is read beside it)")
    b.add_argument("--out", type=Path, required=True, help="the manifest (private: it holds the questions)")
    for name, help_ in (("items", "the file a runner reads: probe id and question only"),
                        ("sheet", "the blind sheet and its key from each arm's results file"),
                        ("score", "H10a's counts and each arm's answer rate from the labelled sheet")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--expect-sha256", required=True, help="the manifest sha256 published in the elicitation addendum")
        if name == "items":
            p.add_argument("--out", type=Path, required=True)
        else:
            p.add_argument("--results", action="append", required=True, metavar="ARM=PATH", help="each arm's results file (W1 and E3 for H10a)")
        if name == "sheet":
            p.add_argument("--sheet-out", type=Path, required=True)
            p.add_argument("--key-out", type=Path, required=True)
            p.add_argument("--seed", type=int, default=SHEET_SEED)
        if name == "score":
            p.add_argument("--sheet", type=Path, required=True, help="the Owner's filled sheet")
            p.add_argument("--key", type=Path, required=True)
            p.add_argument("--report-out", type=Path, required=True)
    args = ap.parse_args(argv)
    results = _arm_paths(args.results, ap) if args.cmd in ("sheet", "score") else {}
    try:
        if args.cmd == "build":
            manifest = build_manifest(_applied(args.presence, PRESENCE), _applied(args.absence, ABSENCE))
            data = manifest_bytes(manifest)
            write_private(args.out, data)
            report = {"manifest_sha256": sha256_bytes(data), "counts": manifest["counts"], "planned": manifest["planned"],
                      "shortfall": manifest["shortfall"], "prompt_sha256": {k: v["prompt_sha256"] for k, v in manifest["prompts"].items()}}
        else:
            manifest, msha = load_verified(args.manifest, args.expect_sha256)
            if args.cmd == "items":
                write_private(args.out, _jsonl_bytes(runner_items(manifest, msha)))
                report = {"items": len(manifest["items"]), "manifest_sha256": msha}
            else:
                loaded = {arm: load_results(p, arm, manifest, msha) for arm, p in results.items()}
                if args.cmd == "sheet":
                    if args.sheet_out.resolve() == args.key_out.resolve() or args.sheet_out.exists() or args.key_out.exists():
                        raise ProbeError("the sheet and its key must be two new files")
                    sheet, key = sheets(manifest, msha, {a: r for a, (r, _) in loaded.items()}, {a: s for a, (_, s) in loaded.items()}, seed=args.seed)
                    write_private(args.sheet_out, _jsonl_bytes(sheet))
                    write_private(args.key_out, _jsonl_bytes(key))
                    report = {"rows": len(sheet), "arms": sorted(loaded), "results_sha256": {a: s for a, (_, s) in sorted(loaded.items())},
                              "manifest_sha256": msha, "seed": args.seed}
                else:
                    labels = Path(args.sheet).read_bytes()
                    labels_sha = sha256_bytes(labels)
                    print(f"probe labels sha256 {labels_sha}", file=sys.stderr, flush=True)  # printed before the key is opened
                    key = mqa_score.read_jsonl(Path(args.key).read_bytes(), "probe key")
                    if any(k.get("manifest_sha256") != msha for k in key):
                        raise ProbeError("the key was written for another manifest")
                    joined = mqa_score.join(mqa_score.read_jsonl(labels, "probe sheet"), key, [s for _, s in loaded.values()], abstain=False, what="probes")
                    kinds = {i["probe_id"]: i["kind"] for i in manifest["items"]}
                    if any(k.get("probe_kind") != kinds.get(k.get("item_id")) for k in key):
                        raise ProbeError("a key row's probe kind is not the manifest's")
                    report = score(joined, kinds) | {"labels_sha256": labels_sha, "manifest_sha256": msha,
                                                     "results_sha256": {a: s for a, (_, s) in sorted(loaded.items())}}
                    write_private(args.report_out, (json.dumps(report, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    except (ProbeError, ScoreError, QuestionsError, PublicRepoError, FileExistsError, OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
