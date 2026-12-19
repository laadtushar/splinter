"""Spec S0 acceptance 4 and S10 acceptance 2: code names no Owner. A denylist built from the synthetic
Owners' own config values (and their ids) must not appear in any file that ships or deploys: core/src, web/,
the migrations, the image and its ignore file, the deploy and runbook docs, the scripts and the workflows.
The same strings may appear only under core/config/owners (the configs themselves) and core/tests."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from twin_fixtures import CONFIG_DIR, SYNTHETIC_A as OWNER_A, SYNTHETIC_B as OWNER_B  # fixed ids: not the swappable OWNER_A/OWNER_B

REPO = Path(__file__).resolve().parents[2]
SCAN_ROOTS = [
    REPO / "core" / "src", REPO / "core" / "Dockerfile", REPO / "core" / ".dockerignore", REPO / "web",
    REPO / "supabase" / "migrations", REPO / "scripts", REPO / "deploy", REPO / ".github" / "workflows",
    REPO / "docs" / "ops", REPO / "docs" / "runbooks",
]
SKIP_PARTS = {"node_modules", ".next"}  # installed packages and build output, not source


def owner_literals(owner_id: str) -> set[str]:
    """Owner-specific strings from a config: identity, relationship labels, notice/prompt labels,
    and every word of the names (4+ letters)."""
    raw = tomllib.loads((CONFIG_DIR / f"{owner_id}.toml").read_text())
    ident = raw["identity"]
    out = {raw["owner_id"], ident["display_name"], ident["contact_email"], ident["contact_email"].split("@")[0], *ident["names"]}
    out |= set(raw["relationship_classes"].values())
    out |= {raw["notice"]["version"], raw["notice"]["consent_scope_version"], raw["prompts"]["version"]}
    for phrase in (ident["display_name"], *ident["names"]):
        out |= {w for w in re.split(r"[\s-]+", phrase) if len(w) >= 4}
    return {s.lower() for s in out}


def find_literals(roots, literals: set[str]) -> list[tuple[str, str]]:
    hits = []
    for root in roots:
        root = Path(root)
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() and not SKIP_PARTS & set(p.parts))
        for f in files:
            try:
                text = f.read_text(encoding="utf-8").lower()
            except UnicodeDecodeError:
                continue
            # Whole-token match: a short name part ("pike") must not fire inside an ordinary word ("apikey").
            hits += [(str(f), lit) for lit in sorted(literals) if re.search(rf"(?<![a-z0-9]){re.escape(lit)}(?![a-z0-9])", text)]
    return hits


def test_denylist_is_real_and_covers_both_owners():
    b = owner_literals(OWNER_B)
    assert {"wrenfield orlowe", "orlowe.desk@example.org", "ysolde", "quillmate", "orlowe-notice-v3"} <= b
    assert owner_literals(OWNER_A).isdisjoint(b)


def test_every_scanned_root_exists_so_a_rename_cannot_empty_the_scan():
    assert [str(r) for r in SCAN_ROOTS if not r.exists()] == []


def test_no_owner_literal_in_core_src_web_migrations_image_scripts_workflows_or_deploy_docs():  # S10 acceptance 2
    literals = owner_literals(OWNER_A) | owner_literals(OWNER_B)
    assert find_literals(SCAN_ROOTS, literals) == []


def test_the_scan_catches_a_planted_literal(tmp_path):
    (tmp_path / "service.py").write_text('GREETING = "hello from Wrenfield"\n')
    assert [lit for _, lit in find_literals([tmp_path], owner_literals(OWNER_B))] == ["wrenfield"]


def test_the_scan_catches_a_planted_literal_in_a_migration_and_in_a_single_file(tmp_path):
    (tmp_path / "20990101000000_x.sql").write_text("-- comment: quillmate\n")
    assert [lit for _, lit in find_literals([tmp_path], owner_literals(OWNER_B))] == ["quillmate"]
    one = tmp_path / "Dockerfile"
    one.write_text("ENV OWNER_ID=00000000-0000-4000-8000-00000000000b\n")
    assert [lit for _, lit in find_literals([one], owner_literals(OWNER_B))] == [OWNER_B]
