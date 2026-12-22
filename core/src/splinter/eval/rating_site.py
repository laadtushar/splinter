"""The Owner's commands for the rating page (laadtushar/splinter#146): load blind trial files, see progress, export ratings.

  python -m splinter.eval.rating_site load     --owner-id U --claims-json owner.json --assign g1=<grant id> trials_g1.jsonl [...]
  python -m splinter.eval.rating_site progress --owner-id U --claims-json owner.json
  python -m splinter.eval.rating_site release  --owner-id U --claims-json owner.json --analysis-commit <40 hex>
  python -m splinter.eval.rating_site export   --owner-id U --claims-json owner.json --out ratings.jsonl [--covariates-out c.jsonl]

`DATABASE_URL` names the Owner's Postgres; the claims file holds the Owner's verified JWT claims, so row-level security
applies. `load` takes only blind trial files of `rating_trials build`: every row must hold exactly the blind fields, so the
key file (arms, real sides, seed) is refused and never reaches the database. It checks every file before it writes
anything, and never overwrites. `--assign` binds a file's rater code to the Grant of the person who signs in: a
stranger's file takes a rating-only Grant (`splinter.twin.grants create --rating-only`), a Grantee's file a Grantee's,
and the database refuses a mismatch. `export` writes what `rating_score` reads, and is refused until
`release` has recorded the commit of the analysis script (Amendment 1r: nothing is looked at before it is committed).
No command prints a text, a choice or a ranking.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from .rating_trials import RatingTrialError, _ID, _jsonl

HEADER = {"type", "rater_id", "group", "key_sha256", "trials", "pools"}
TRIAL = {"type", "trial_id", "session", "position", "question", "prompt", "left", "right"}
POOL = {"type", "pool_id", "session", "prompt", "options"}
SESSIONS = 4  # the most sittings a rater's file may name (`rating_trials.SITTINGS`)
QUESTIONS = ("real", "style", "writing")
_SHA = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class RatingSiteError(ValueError):
    """A file or argument the command refuses; names a file, a line number or a rater code, never content."""


def read_trial_file(data: bytes, name: str) -> tuple[dict, list[dict]]:
    """(rater, items in the order they are shown) of one blind trial file."""
    refusal = f"{name}: not a blind trial file (the key file must never be loaded)"
    try:
        rows = _jsonl(data, name)
    except (RatingTrialError, UnicodeDecodeError):
        raise RatingSiteError(refusal) from None
    head = rows[0] if rows else {}
    if (set(head) != HEADER or head["type"] != "header" or head["group"] not in ("grantee", "stranger")
            or not isinstance(head["rater_id"], str) or not _ID.match(head["rater_id"]) or not _SHA.match(str(head["key_sha256"]))):
        raise RatingSiteError(refusal)
    pools, trials, seen = [], [], set()
    for no, r in enumerate(rows[1:], start=2):
        kind = r.get("type")
        if kind == "trial" and set(r) == TRIAL:
            iid, text = r["trial_id"], (r["prompt"], r["left"], r["right"])
            ok = r["question"] in QUESTIONS and type(r["position"]) is int
            trials.append(r)
        elif kind == "pool" and set(r) == POOL and isinstance(r["options"], list) and len(r["options"]) > 1:
            iid, opts = r["pool_id"], r["options"]
            ok = all(isinstance(o, dict) and set(o) == {"option_id", "text"} and all(isinstance(v, str) for v in o.values()) for o in opts)
            ok = ok and len({o["option_id"] for o in opts}) == len(opts)
            text = (r["prompt"],)
            pools.append(r)
        else:
            raise RatingSiteError(f"{name} line {no}: not a blind trial or pool row (the key file must never be loaded)")
        ok = ok and type(r["session"]) is int and 1 <= r["session"] <= SESSIONS
        if not ok or not isinstance(iid, str) or not _ID.match(iid) or iid in seen or not all(isinstance(t, str) for t in text):
            raise RatingSiteError(f"{name} line {no}: a field is missing, repeated or of the wrong kind")
        seen.add(iid)
    if (len(trials), len(pools)) != (head["trials"], head["pools"]):
        raise RatingSiteError(f"{name}: the header counts {head['trials']} trials and {head['pools']} pools, the file holds others")
    rid = head["rater_id"]
    items = [{"item_id": p["pool_id"], "kind": "pool", "session": p["session"], "prompt": p["prompt"], "options": p["options"]} for p in pools]
    items += [{"item_id": t["trial_id"], "kind": "trial", "session": t["session"], "prompt": t["prompt"], "question": t["question"],
               "left": t["left"], "right": t["right"]} for t in sorted(trials, key=lambda t: t["position"])]
    before = 0
    for seq, i in enumerate(items, start=1):
        if i["session"] - before not in ((1,) if seq == 1 else (0, 1)):
            raise RatingSiteError(f"{name}: the sessions do not run 1, 2, 3 in the order the rows are shown")
        before = i["session"]
        i |= {"rater_id": rid, "seq": seq}
    return {"rater_id": rid, "group": head["group"], "key_sha256": head["key_sha256"]}, items


def prepare(files: Sequence[tuple[str, bytes]], assign: Sequence[str]) -> tuple[list[dict], list[dict]]:
    """(raters, items) to load from (name, bytes) trial files and RATER=GRANT_ID assignments; nothing is written here."""
    grants: dict[str, str] = {}
    for spec in assign:
        rid, sep, grant = spec.partition("=")
        if not sep or rid in grants or grant in grants.values() or not re.match(r"^[0-9a-fA-F-]{36}$", grant):
            raise RatingSiteError("--assign takes RATER=GRANT_ID, once per rater and per Grant")
        grants[rid] = grant
    raters, items = [], []
    for name, data in files:
        rater, found = read_trial_file(data, name)
        rid = rater["rater_id"]
        if rid not in grants:
            raise RatingSiteError(f"rater {rid}: no --assign gives their Grant")
        if any(r["rater_id"] == rid for r in raters):
            raise RatingSiteError(f"rater {rid}: two trial files")
        raters.append(rater | {"grant_id": grants[rid]})
        items += [i | {"grant_id": grants[rid]} for i in found]
    unused = sorted(set(grants) - {r["rater_id"] for r in raters})
    if unused:
        raise RatingSiteError(f"--assign names raters with no trial file: {', '.join(unused)}")
    return raters, items


def _dump(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.rating_site", description="Load blind trial files into the rating page and export its ratings")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {name: sub.add_parser(name, help=text) for name, text in (
        ("load", "load blind trial files (never the key)"), ("progress", "counts per rater"),
        ("release", "record the analysis commit, which opens the ratings"), ("export", "write the ratings file rating_score reads"))}
    for c in cmds.values():
        c.add_argument("--owner-id", required=True)
        c.add_argument("--claims-json", type=Path, required=True, help="the Owner's verified JWT claims, so row-level security applies")
    cmds["load"].add_argument("--assign", action="append", required=True, metavar="RATER=GRANT_ID")
    cmds["load"].add_argument("trials", type=Path, nargs="+")
    cmds["release"].add_argument("--analysis-commit", required=True)
    cmds["export"].add_argument("--out", type=Path, required=True)
    cmds["export"].add_argument("--covariates-out", type=Path)
    a = ap.parse_args(argv)
    try:
        from ..feedback.export import PublicRepoError, refuse_public_repo
        from ..store.database import Database  # the store package owns every database connection
        from ..twin.caller import OwnerCaller
        from .questions import write_private

        if a.cmd == "load":
            raters, items = prepare([(p.name, p.read_bytes()) for p in a.trials], a.assign)
        if a.cmd == "release" and not _COMMIT.match(a.analysis_commit):
            raise RatingSiteError("--analysis-commit is the full 40-character commit id")
        if a.cmd == "export":
            outs = [a.out] + ([a.covariates_out] if a.covariates_out else [])
            for out in outs:  # before anything is read
                refuse_public_repo(out.resolve().parent)
                if out.exists():
                    raise RatingSiteError(f"{out.name} already exists; outputs are never overwritten")
        if not os.environ.get("DATABASE_URL"):
            raise RatingSiteError("set DATABASE_URL")
        owner = OwnerCaller(a.owner_id, json.loads(a.claims_json.read_text(encoding="utf-8")))
        with Database(os.environ["DATABASE_URL"]).session() as conn:
            store = Database.rating_store(conn, a.owner_id)
            if a.cmd == "load":
                store.load(owner, raters, items)
                report = {"raters": len(raters), "items": len(items)}
            elif a.cmd == "progress":
                report = {"raters": store.progress(owner)}
            elif a.cmd == "release":
                on_record = store.release(owner, a.analysis_commit)
                if on_record != a.analysis_commit:
                    raise RatingSiteError(f"already released at {on_record[:12]}; the record is not changed")
                report = {"released_at_commit": on_record}
            else:
                found = store.export(owner)
                if found is None:
                    raise RatingSiteError("not released: commit the analysis script, then run `release` with its commit id")
                commit, ratings, covariates = found
                write_private(a.out, _dump(ratings))
                if a.covariates_out:
                    write_private(a.covariates_out, _dump(covariates))
                report = {"analysis_commit": commit, "ratings": len(ratings), "raters_with_covariates": len(covariates)}
    except (RatingSiteError, PublicRepoError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
