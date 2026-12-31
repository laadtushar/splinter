"""Preference export CLI and writer (spec #65, S8).

  python -m splinter.feedback.export --out <dir> --frozen <manifest.json> --owner-id <uuid> \
      --claims-json <owner-claims.json> --validation-start 2026-05-01 [--validation-end 2026-06-01]

Runs in the PRIVATE data repo only. The public repo holds this code and a synthetic example; the CLI refuses an
`--out` inside a checkout of the public repo, and `DATABASE_URL` names the Owner's Postgres. The Owner's verified JWT
claims (`--claims-json`) make row-level security see the Owner, as in `splinter.eval.groundedness`.

`--exemplar-bank`, `--exemplar-answers` and `--heldout-manifest` add the exemplar bank's decision pairs to the DPO train file
(`exemplars.py`), which arm B3 needs; without them the file holds rewrites and picks only.

An export is never overwritten: an `--out` that holds one is refused.

Writes, per format (dpo, kto) and split (train, validation): `<fmt>.<split>.jsonl` (TRL rows only) and
`<fmt>.<split>.meta.jsonl` (same line order: source, date, sampling probability, ids), plus `manifest.json`:
row counts, exclusion counts by reason (counts only), sha256 of each file, the frozen manifest's sha256,
export time and code version. A text file never contains anything the manifest repeats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from ..eval.testset import FrozenTestSet
from ..private_files import PublicRepoError, public_repo_roots, refuse_public_repo, write_private
from ..twin.guidance import ExemplarSet
from ..twin.prompts import BundledPromptTemplates, LanguagePack
from ..twin.seams import PromptTemplates
from ..twin.vignettes import HeldOutSet, VignetteBank, VignetteError
from .build import REASONS, TRAIN, VALIDATION, Built, FrozenSetNotLoaded, build_export, counts, frozen_needles, require_frozen
from .model import ExportSource

FORMAT_VERSION = 1
FORMATS = ("dpo", "kto")
SPLITS = (TRAIN, VALIDATION)


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_export(built: Built, out_dir: Path, *, frozen: FrozenTestSet, validation_start: datetime, validation_end: datetime,
                 date_basis: str, max_prior_turns: int, exported_at: datetime, code_version: str, exemplars: dict | None = None) -> dict:
    """Write the files and the manifest; returns the manifest. Row order is (date, event id), so the same
    input gives byte-identical files."""
    frozen = require_frozen(frozen)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for fmt in FORMATS:
        for split in SPLITS:
            rows = [r for r in built.rows if r.fmt == fmt and r.split == split]
            for suffix, pick in ((f"{fmt}.{split}.jsonl", lambda r: r.body), (f"{fmt}.{split}.meta.jsonl", lambda r: r.meta)):
                path = out_dir / suffix
                write_private(path, "".join(_dump(pick(r)) + "\n" for r in rows).encode("utf-8"))
                files[suffix] = sha256_file(path)
    by_source: dict[str, int] = {}
    for r in built.rows:
        by_source[r.meta["source"]] = by_source.get(r.meta["source"], 0) + 1
    manifest = {
        "format_version": FORMAT_VERSION,
        "exported_at": exported_at.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "code_version": code_version,
        "frozen_manifest_sha256": frozen.sha256,
        "parameters": {"validation_start": validation_start.isoformat(), "validation_end": validation_end.isoformat(),
                       "date_basis": date_basis, "max_prior_turns": max_prior_turns},
        "events_seen": built.events_seen,
        "rows": counts(built.rows),
        "rows_by_source": dict(sorted(by_source.items())),
        "excluded_by_reason": {r: built.excluded.get(r, 0) for r in REASONS},
        "files": dict(sorted(files.items())),
    } | ({"exemplars": exemplars} if exemplars else {})
    write_private(out_dir / "manifest.json", (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return manifest


def export_to_dir(source: ExportSource, frozen: FrozenTestSet | None, out_dir: Path, *, validation_start: datetime,
                  validation_end: datetime, date_basis: str = "as_of", max_prior_turns: int = 10,
                  exported_at: datetime | None = None, code_version: str | None = None, exemplars: ExemplarSet | None = None,
                  templates: PromptTemplates | None = None) -> dict:
    """Build and write. Raises `FrozenSetNotLoaded` before anything is written when the frozen set is missing."""
    frozen = require_frozen(frozen)
    built = build_export(source, frozen, validation_start=validation_start, validation_end=validation_end,
                         date_basis=date_basis, max_prior_turns=max_prior_turns)
    facts, templates = None, templates or BundledPromptTemplates()
    if exemplars is not None:
        from .exemplars import exemplar_rows

        rows, dropped = exemplar_rows(exemplars, frozen_needles(source.frozen_texts), source.owner_id, templates)
        if not rows:
            raise ValueError("the exemplar bank gives no decision pair to export")
        built.rows = sorted([*built.rows, *rows], key=lambda r: (r.meta["date"], r.meta["event_id"]))
        facts = {"exemplar_set_sha256": exemplars.sha256, "pairs": len(rows) // 2, "pairs_with_frozen_text": dropped}
        if templates.pack_sha256:
            facts["language_pack_sha256"] = templates.pack_sha256
    return write_export(built, out_dir, frozen=frozen, validation_start=validation_start, validation_end=validation_end,
                        date_basis=date_basis, max_prior_turns=max_prior_turns,
                        exported_at=exported_at or datetime.now(timezone.utc), code_version=code_version or code_version_now(), exemplars=facts)


# --- the code version -----------------------------------------------------------------------

def code_version_now() -> str:
    root = next(iter(public_repo_roots()), None)
    if root is None:
        return "unknown"
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                               check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


# --- CLI -------------------------------------------------------------------------------------------------------

def _when(s: str) -> datetime:
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _first_of_month(t: str) -> datetime:
    y, m = t.split("-")[:2]
    return datetime(int(y), int(m), 1, tzinfo=timezone.utc)


def _source_from_db(owner_id: str, claims_json: str, frozen: FrozenTestSet) -> ExportSource:
    from ..store.database import Database  # the store package owns every database connection
    from ..store.sealed import FreezeError, refuse_missing_from_store
    from ..twin.caller import OwnerCaller

    claims = json.loads(Path(claims_json).read_text(encoding="utf-8"))
    with Database(os.environ["DATABASE_URL"]).session() as conn:
        caller = OwnerCaller(owner_id, claims)
        try:
            refuse_missing_from_store(conn, owner_id, frozen, caller=caller)
        except FreezeError as e:
            raise FrozenSetNotLoaded(str(e)) from None
        return Database.feedback_export_reader(conn, owner_id).read(caller, frozen)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export TRL DPO and KTO preference files from Twin feedback (private data repo only)")
    ap.add_argument("--out", type=Path, required=True, help="output directory, outside the public repo")
    ap.add_argument("--frozen", type=Path, required=True, help="the frozen test set manifest (private)")
    ap.add_argument("--expect-sha256", required=True, help="the manifest sha256 published in the freeze addendum: the export refuses a manifest that hashes to anything else")
    ap.add_argument("--owner-id", required=True)
    ap.add_argument("--claims-json", required=True, help="file holding the Owner's verified JWT claims, so row-level security applies")
    ap.add_argument("--validation-start", required=True, type=_when, help="first instant of the validation window (ISO 8601; UTC if no zone)")
    ap.add_argument("--validation-end", type=_when, help="end of the validation window, exclusive; default, and latest: the first instant of the manifest's month T")
    ap.add_argument("--date-basis", choices=("as_of", "created_at"), default="as_of")
    ap.add_argument("--max-prior-turns", type=int, default=10)
    ap.add_argument("--exemplar-bank", type=Path, help="B3: the exemplar vignette bank, whose answered pairs join the DPO train file")
    ap.add_argument("--exemplar-answers", type=Path, help="B3: the Owner's `decision` feedback events as JSON Lines (the file arms B1 and B2 read)")
    ap.add_argument("--heldout-manifest", type=Path, help="B3: the held-out manifest; a bank that holds a held-out item is refused")
    ap.add_argument("--language-pack", type=Path, metavar="DIR", help="B3: the language pack the Owner's config names, whose decision prompt the arms use")
    a = ap.parse_args(argv)
    given = [f for f in (a.exemplar_bank, a.exemplar_answers, a.heldout_manifest) if f is not None]
    if given and len(given) < 3:
        ap.error("--exemplar-bank, --exemplar-answers and --heldout-manifest go together")
    if a.language_pack and not given:
        ap.error("--language-pack applies only with --exemplar-bank: nothing else here is written from a prompt")
    try:
        refuse_public_repo(a.out)
        if (a.out / "manifest.json").exists():  # a complete earlier export: refused before the database is read
            print(f"error: {a.out.name}/manifest.json already exists; outputs are never overwritten", file=sys.stderr)
            return 2
        if not os.environ.get("DATABASE_URL"):
            ap.error("set DATABASE_URL")
        try:
            frozen = FrozenTestSet.load(a.frozen)
            t = json.loads(a.frozen.read_text(encoding="utf-8")).get("t")
        except (OSError, ValueError, KeyError) as e:
            raise FrozenSetNotLoaded(f"cannot load the frozen manifest {a.frozen}: {type(e).__name__}") from None
        if frozen.sha256 != a.expect_sha256:
            raise FrozenSetNotLoaded(f"the manifest hashes to {frozen.sha256[:12]}..., not the published {a.expect_sha256[:12]}...: refusing to export")
        end = a.validation_end or (_first_of_month(t) if t else None)
        if end is None:
            ap.error("--validation-end is required when the manifest has no T")
        if t and end > _first_of_month(t):  # every turn before the window's end may be trained on
            raise ValueError(f"--validation-end is after T ({t}): text of the test period would be trained on")
        exemplars = None
        if given:
            from ..eval.elicitation_arms import load_events

            exemplars = ExemplarSet.build(VignetteBank.load(a.exemplar_bank), load_events(a.exemplar_answers), heldout=HeldOutSet.load(a.heldout_manifest))
        source = _source_from_db(a.owner_id, a.claims_json, frozen)
        m = export_to_dir(source, frozen, a.out, validation_start=a.validation_start, validation_end=end,
                          date_basis=a.date_basis, max_prior_turns=a.max_prior_turns, exemplars=exemplars,
                          templates=LanguagePack(a.language_pack) if a.language_pack else None)
    except FileExistsError as e:  # a file of an export that stopped half way
        print(f"error: {Path(e.filename).name} already exists; outputs are never overwritten", file=sys.stderr)
        return 2
    except (PublicRepoError, FrozenSetNotLoaded, VignetteError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {a.out}: dpo {m['rows']['dpo']} kto {m['rows']['kto']}; excluded {sum(m['excluded_by_reason'].values())} of {m['events_seen']} events")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
