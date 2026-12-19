"""The private "what would you do" vignette bank (spec #65 S7, §5; ticket #43).

The bank is PRIVATE: it is the Owner's decision test set (H5), so it is never in the repository and never
published. It is a JSON file whose path comes from `SPLINTER_VIGNETTE_BANK` (serve.py); the repository holds a
tiny synthetic bank for tests only (core/tests/fixtures/vignettes.json). Shape:

  {"version": "<label>", "vignettes": [{"id": "<unique string>", "scenario": "<text>",
                                          "options": {"a": "<text>", "b": "<text>"}}, ...]}

An Owner answers a vignette by choosing "a" or "b" (and optionally giving a reason); that is one decision pair
(chosen vs rejected, `learners.feedback.decision_pair`). A vignette is asked once.

`check_disjoint` is the guard the Owner's preregistration needs: no vignette id may be in the frozen test set, and
none may equal the id of a Record that blocks retrieval. The service calls it at start-up, so a bank that
overlaps stops the service rather than serving a leaked item. This module needs only the standard library; the
frozen set is duck-typed (anything with `blocks(id)`).
"""

from __future__ import annotations

import json
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

ENV = "SPLINTER_VIGNETTE_BANK"
CHOICES = ("a", "b")
MAX_FIELD_CHARS = 4000


class VignetteError(ValueError):
    """The bank is missing, malformed or overlaps the frozen test set."""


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


def bank_from_env(environ: Mapping[str, str], *, frozen=None) -> VignetteBank | None:
    """The bank named by `SPLINTER_VIGNETTE_BANK`, checked disjoint from the frozen set; None when unset (the
    decision routes then answer 404 `vignettes_unavailable`). A set but unreadable or overlapping bank is an
    error: it stops the service rather than quietly turning decisions off."""
    path = environ.get(ENV)
    if not path:
        return None
    bank = VignetteBank.load(path)
    bank.check_disjoint(frozen)
    return bank
