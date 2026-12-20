"""The private "what would you do" vignette bank the review queue serves (spec #65 S7, §5; ticket #43).

The bank is PRIVATE and never in the repository. It is the **exemplar** bank of pre-registration Amendment 1g: every
answer becomes a decision pair that learners may read, so it must never hold a **held-out** test item (the vignettes
H5, H5b, H6, H9 and H10 are scored on, answered through a separate private form). It is a JSON file whose path comes
from `SPLINTER_VIGNETTE_BANK` (serve.py); the repository holds a tiny synthetic bank for tests only
(core/tests/fixtures/vignettes.json). Shape:

  {"version": "<label>", "vignettes": [{"id": "<unique string>", "scenario": "<text>",
                                          "options": {"a": "<text>", "b": "<text>"}}, ...]}

An Owner answers a vignette by choosing "a" or "b" (and optionally giving a reason); that is one decision pair
(chosen vs rejected, `learners.feedback.decision_pair`). A vignette is asked once.

Two guards run at start-up, so a bank that overlaps stops the service rather than serving a leaked item:

- `check_disjoint`: no vignette id is in the frozen test set or is the id of a Record that blocks retrieval. The
  frozen set is duck-typed (anything with `blocks(id)`).
- `check_heldout`: no vignette is a held-out item, by id or by scenario text (`scenario_digest`: NFKC, case- and
  whitespace-folded, so a copy with an id or spacing changed is still caught). The held-out manifest
  (`HeldOutSet`, path in `SPLINTER_VIGNETTE_HELDOUT`) holds ids and digests only, never item text, so the service
  never needs the test set's wording. Build it with `python -m splinter.twin.vignettes heldout IN.jsonl OUT.json`.

This module needs only the standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

ENV = "SPLINTER_VIGNETTE_BANK"
HELDOUT_ENV = "SPLINTER_VIGNETTE_HELDOUT"
NONE = "none"  # HELDOUT_ENV's deliberate opt-out, as SPLINTER_VAULT_INDEX's
CHOICES = ("a", "b")
MAX_FIELD_CHARS = 4000


class VignetteError(ValueError):
    """The bank is missing, malformed, or overlaps the frozen test set or the held-out vignettes."""


def scenario_digest(text: str) -> str:
    """sha256 of the scenario folded the way a near copy would differ: NFKC, casefold, whitespace collapsed."""
    folded = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(folded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HeldOutSet:
    """The held-out vignettes, as ids and scenario digests only (no text)."""

    version: str
    ids: frozenset[str]
    digests: frozenset[str]

    @classmethod
    def from_rows(cls, version: str, rows: Iterable[Mapping]) -> HeldOutSet:
        ids, digests = [], []
        for n, r in enumerate(rows):
            if not isinstance(r.get("id"), str) or not isinstance(r.get("scenario"), str) or not r["scenario"].strip():
                raise VignetteError(f"held-out row {n}: 'id' and 'scenario' must be non-empty strings")
            ids.append(r["id"])
            digests.append(scenario_digest(r["scenario"]))
        if not version or not ids or len(set(ids)) != len(ids):
            raise VignetteError("a held-out set needs a version and at least one item, with unique ids")
        return cls(version, frozenset(ids), frozenset(digests))

    def to_dict(self) -> dict:
        return {"version": self.version, "ids": sorted(self.ids), "scenario_sha256": sorted(self.digests)}

    @classmethod
    def from_dict(cls, raw: object) -> HeldOutSet:
        ok = (isinstance(raw, dict) and isinstance(raw.get("version"), str) and raw["version"]
              and isinstance(raw.get("ids"), list) and raw["ids"] and all(isinstance(i, str) for i in raw["ids"])
              and isinstance(raw.get("scenario_sha256"), list) and len(raw["scenario_sha256"]) == len(raw["ids"])
              and all(isinstance(d, str) and len(d) == 64 for d in raw["scenario_sha256"]))
        if not ok:
            raise VignetteError("the held-out manifest must be {version, ids, scenario_sha256} with one digest per id")
        return cls(raw["version"], frozenset(raw["ids"]), frozenset(raw["scenario_sha256"]))

    @classmethod
    def load(cls, path: str | os.PathLike) -> HeldOutSet:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise VignetteError(f"no held-out manifest at {Path(path).name}") from None
        except (OSError, json.JSONDecodeError):
            raise VignetteError("the held-out manifest could not be read as JSON") from None
        return cls.from_dict(raw)


@dataclass(frozen=True)
class Vignette:
    id: str
    scenario: str
    options: Mapping[str, str]  # {"a": ..., "b": ...}


class VignetteBank:
    def __init__(self, version: str, vignettes: list[Vignette]):
        if not version:
            raise VignetteError("the vignette bank needs a version")
        ids = [v.id for v in vignettes]
        if len(set(ids)) != len(ids):
            raise VignetteError("vignette ids must be unique")
        self.version, self._items = version, tuple(vignettes)
        self._by_id = {v.id: v for v in vignettes}

    def __len__(self) -> int:
        return len(self._items)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(v.id for v in self._items)

    def get(self, vignette_id: str) -> Vignette | None:
        return self._by_id.get(vignette_id)

    def next_unanswered(self, answered: Collection[str]) -> Vignette | None:
        """The first vignette in bank order the Owner has not answered, or None when all are answered."""
        return next((v for v in self._items if v.id not in answered), None)

    def remaining(self, answered: Collection[str]) -> int:
        return sum(1 for v in self._items if v.id not in answered)

    def check_disjoint(self, frozen) -> None:
        """VignetteError when any vignette id is a frozen test-set id (or sits in a test item's exchange)."""
        if frozen is None:
            return
        clash = sorted(v.id for v in self._items if frozen.blocks(v.id))
        if clash:
            raise VignetteError(f"{len(clash)} vignette id(s) are in the frozen test set; the bank must be disjoint from it")

    def check_heldout(self, heldout: HeldOutSet | None) -> None:
        """VignetteError when any vignette is a held-out item: the same id, or the same scenario text."""
        if heldout is None:
            return
        clash = [v.id for v in self._items if v.id in heldout.ids or scenario_digest(v.scenario) in heldout.digests]
        if clash:
            raise VignetteError(f"{len(clash)} vignette(s) are held-out test items (by id or scenario text); the "
                                "service may only be given the exemplar bank")

    @classmethod
    def from_dict(cls, raw: object) -> VignetteBank:
        if not isinstance(raw, dict) or not isinstance(raw.get("vignettes"), list):
            raise VignetteError("the vignette bank must be an object with a 'vignettes' list")
        items = []
        for n, v in enumerate(raw["vignettes"]):
            if not isinstance(v, dict) or not all(isinstance(v.get(k), str) and v[k].strip() for k in ("id", "scenario")):
                raise VignetteError(f"vignette {n}: 'id' and 'scenario' must be non-empty strings")
            opts = v.get("options")
            if not isinstance(opts, dict) or set(opts) != set(CHOICES) or not all(isinstance(x, str) and x.strip() for x in opts.values()):
                raise VignetteError(f"vignette {n}: 'options' must have exactly the non-empty strings 'a' and 'b'")
            if max(len(v["id"]), len(v["scenario"]), *(len(x) for x in opts.values())) > MAX_FIELD_CHARS:
                raise VignetteError(f"vignette {n}: a field is longer than {MAX_FIELD_CHARS} characters")
            items.append(Vignette(v["id"], v["scenario"], {k: opts[k] for k in CHOICES}))
        return cls(str(raw.get("version", "")), items)

    @classmethod
    def load(cls, path: str | os.PathLike) -> VignetteBank:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise VignetteError(f"no vignette bank at {Path(path).name}") from None
        except (OSError, json.JSONDecodeError):
            raise VignetteError("the vignette bank could not be read as JSON") from None
        return cls.from_dict(raw)


def heldout_from_env(environ: Mapping[str, str]) -> HeldOutSet | None:
    """The held-out manifest named by `SPLINTER_VIGNETTE_HELDOUT`, failing closed: unset is an error (a bank without
    it could serve a test item), and only the literal `none` runs without the check, on purpose."""
    value = environ.get(HELDOUT_ENV)
    if not value:
        raise VignetteError(f"{ENV} is set: set {HELDOUT_ENV} to the held-out manifest's path, or to '{NONE}' to run "
                            "without the held-out check on purpose")
    return None if value == NONE else HeldOutSet.load(value)


def bank_from_env(environ: Mapping[str, str], *, frozen=None) -> VignetteBank | None:
    """The bank named by `SPLINTER_VIGNETTE_BANK`, checked disjoint from the frozen set and from the held-out
    vignettes (`heldout_from_env`); None when unset (the decision routes then answer 404 `vignettes_unavailable`).
    A set but unreadable or overlapping bank, or a missing held-out setting, is an error: it stops the service
    rather than quietly turning decisions off or serving a test item."""
    path = environ.get(ENV)
    if not path:
        return None
    heldout = heldout_from_env(environ)
    bank = VignetteBank.load(path)
    bank.check_disjoint(frozen)
    bank.check_heldout(heldout)
    return bank


def main(argv: list[str] | None = None) -> int:
    """`heldout IN.jsonl OUT.json --version V`: write the held-out manifest (ids and digests, mode 600) from a JSONL
    file with an `id` and a `scenario` per line. Prints only the count and the output's sha256."""
    p = argparse.ArgumentParser(prog="python -m splinter.twin.vignettes")
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("heldout", help="write the held-out manifest the service checks its bank against")
    h.add_argument("rows", type=Path)
    h.add_argument("out", type=Path)
    h.add_argument("--version", required=True)
    a = p.parse_args(argv)
    try:
        lines = a.rows.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
    except (OSError, json.JSONDecodeError):
        print("could not read the held-out rows as JSONL", file=sys.stderr)
        return 2
    try:
        data = (json.dumps(HeldOutSet.from_rows(a.version, rows).to_dict(), indent=1) + "\n").encode()
    except VignetteError as e:
        print(e, file=sys.stderr)
        return 2
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.chmod(a.out, 0o600)
    print(json.dumps({"items": len(rows), "sha256": hashlib.sha256(data).hexdigest()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
