"""Spec S0 acceptance 4: code names no Owner. A denylist built from the synthetic Owners' own
config values must not appear in any file under core/src or web/."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from twin_fixtures import CONFIG_DIR, OWNER_A, OWNER_B

REPO = Path(__file__).resolve().parents[2]
SCAN_ROOTS = [REPO / "core" / "src", REPO / "web"]
SKIP_PARTS = {"node_modules", ".next"}  # installed packages and build output, not source


def owner_literals(owner_id: str) -> set[str]:
    """Owner-specific strings from a config: identity, relationship labels, notice/prompt labels,
    and every word of the names (4+ letters)."""
    raw = tomllib.loads((CONFIG_DIR / f"{owner_id}.toml").read_text())
    ident = raw["identity"]
    out = {ident["display_name"], ident["contact_email"], ident["contact_email"].split("@")[0], *ident["names"]}
    out |= set(raw["relationship_classes"].values())
    out |= {raw["notice"]["version"], raw["notice"]["consent_scope_version"], raw["prompts"]["version"]}
    for phrase in (ident["display_name"], *ident["names"]):
        out |= {w for w in re.split(r"[\s-]+", phrase) if len(w) >= 4}
    return {s.lower() for s in out}


def find_literals(roots, literals: set[str]) -> list[tuple[str, str]]:
    hits = []
    for root in roots:
        for f in sorted(p for p in Path(root).rglob("*") if p.is_file() and not SKIP_PARTS & set(p.parts)):
            try:
                text = f.read_text(encoding="utf-8").lower()
            except UnicodeDecodeError:
                continue
            hits += [(str(f), lit) for lit in sorted(literals) if lit in text]
    return hits


def test_denylist_is_real_and_covers_both_owners():
    b = owner_literals(OWNER_B)
    assert {"wrenfield orlowe", "orlowe.desk@example.org", "ysolde", "quillmate", "orlowe-notice-v3"} <= b
    assert owner_literals(OWNER_A).isdisjoint(b)


def test_no_owner_literal_in_core_src_or_web():
    literals = owner_literals(OWNER_A) | owner_literals(OWNER_B)
    assert find_literals(SCAN_ROOTS, literals) == []


def test_the_scan_catches_a_planted_literal(tmp_path):
    (tmp_path / "service.py").write_text('GREETING = "hello from Wrenfield"\n')
    assert [lit for _, lit in find_literals([tmp_path], owner_literals(OWNER_B))] == ["wrenfield"]
