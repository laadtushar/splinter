"""Load the frozen test-set manifest for an evaluation run, and refuse anything else (spec #65 S9).

S9's bench and its replay runner run only on the frozen manifest. The manifest is private; the freeze addendum
publishes its sha256 (`testset.manifest_hash`, preregistration §3 "Storage and guard"). An evaluation is therefore
given both the manifest file and the published sha256, and runs only when the file hashes to it:

* no manifest, an unreadable one, or one with no items       -> `FreezeError`
* no expected sha256, or one that is not 64 hex characters   -> `FreezeError`
* the file's canonical hash differs from the expected one    -> `FreezeError` (names neither the file's content
                                                                nor its hash beyond the first 12 hex characters)

Standard library only. Nothing here reads Record text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .testset import FrozenTestSet, manifest_hash

_HEX = set("0123456789abcdef")


class FreezeError(RuntimeError):
    """The run has no verified frozen manifest, so it does not run (fail closed)."""


@dataclass(frozen=True)
class VerifiedFreeze:
    manifest: dict
    frozen: FrozenTestSet
    sha256: str


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and not set(value) - _HEX


def load_verified(path: str | Path | None, expected_sha256: str | None) -> VerifiedFreeze:
    """The manifest at `path`, checked against the published `expected_sha256`."""
    if path is None:
        raise FreezeError("no frozen manifest given: S9 runs only on the frozen test set")
    if not is_sha256(expected_sha256):
        raise FreezeError("the published manifest sha256 (64 lower-case hex characters, from the freeze addendum) is required")
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FreezeError(f"the frozen manifest cannot be read ({type(e).__name__})") from None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("items"), list) or not manifest["items"]:
        raise FreezeError("the frozen manifest has no items")
    got = manifest_hash(manifest)
    if got != expected_sha256:
        raise FreezeError(f"the manifest hashes to {got[:12]}..., not the published {expected_sha256[:12]}...: refusing to run")
    try:
        frozen = FrozenTestSet.load(path)
    except (KeyError, TypeError, AttributeError):
        raise FreezeError("a frozen manifest item has no record_ids list") from None
    if not frozen.ids:
        raise FreezeError("the frozen manifest names no test items")
    return VerifiedFreeze(manifest, frozen, got)
