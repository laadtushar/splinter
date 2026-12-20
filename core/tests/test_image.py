"""S10 acceptance 3 (build half, offline): the image's recipe is what the spec says, checked from the files.

`docker build` itself is the CI job `image` (.github/workflows/ci.yml); this runs without Docker and without the `serve`
extra, so the plain `core` job guards the same rules: one image for every Owner, nothing Owner-specific or secret in it,
a non-root user, a pinned base, and a deploy README that names every variable the service reads.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOCKERFILE = (REPO / "core" / "Dockerfile").read_text()
IGNORE = (REPO / "core" / ".dockerignore").read_text().splitlines()
README = (REPO / "deploy" / "README.md").read_text()
SRC = REPO / "core" / "src" / "splinter"


def instructions() -> list[tuple[str, str]]:
    """(INSTRUCTION, rest) for each Dockerfile instruction, comments dropped, continuation lines joined."""
    text = re.sub(r"\\\n", " ", DOCKERFILE)
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            head, _, rest = line.partition(" ")
            out.append((head.upper(), rest))
    return out


def test_the_base_image_is_pinned_by_digest_and_both_stages_use_it():
    args = dict(rest.split("=", 1) for head, rest in instructions() if head == "ARG" and "=" in rest)
    assert re.fullmatch(r"python:3\.12\.?\d*-slim-bookworm@sha256:[0-9a-f]{64}", args["PYTHON_IMAGE"])
    froms = [rest for head, rest in instructions() if head == "FROM"]
    assert len(froms) == 2 and all(f.startswith("${PYTHON_IMAGE}") for f in froms)
    assert not any(":latest" in f for f in froms)


def test_the_service_runs_as_a_numeric_non_root_user():
    users = [rest for head, rest in instructions() if head == "USER"]
    assert users == ["twin"]
    assert re.search(r"useradd .*--uid (\d+)", DOCKERFILE) and int(re.search(r"--uid (\d+)", DOCKERFILE).group(1)) > 0


def test_no_secret_no_owner_config_and_no_data_is_copied_or_set_in_the_image():
    for head, rest in instructions():
        if head in ("ENV", "ARG"):
            names = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=", rest)
            assert not [n for n in names if re.search(r"KEY|SECRET|TOKEN|PASSWORD|DATABASE_URL|RESEND|ANTHROPIC", n)], rest
        if head in ("COPY", "ADD"):
            sources = [t for t in rest.split() if not t.startswith("--")][:-1]
            assert all(s in ("pyproject.toml", "src", "/install") for s in sources), rest  # the code and its dependencies, nothing else
            assert not re.search(r"config|owners|\.toml\.local|data|\.env", " ".join(s for s in sources if s != "pyproject.toml")), rest
    assert "http" not in " ".join(rest for head, rest in instructions() if head in ("COPY", "ADD"))  # no remote ADD


def test_the_entrypoint_is_the_serve_factory_on_the_platforms_port():
    (cmd,) = [rest for head, rest in instructions() if head == "CMD"]
    assert "splinter.twin.serve:build_app" in cmd and "--factory" in cmd and "${PORT:-8080}" in cmd and "0.0.0.0" in cmd


def test_the_ignore_file_keeps_the_web_app_tests_docs_git_data_secrets_and_owner_configs_out():
    for needed in (".git", "web", "docs", "tests", "data", "config/owners", ".env", "*.dump", "*.pem", "vignette-bank*.json"):
        assert needed in IGNORE, needed
    assert "**/__pycache__" in IGNORE


def test_the_installed_extras_are_the_ones_the_service_imports():
    install = " ".join(rest for head, rest in instructions() if head == "RUN" and "'.[" in rest)
    extras = set(re.search(r"\.\[([a-z,]+)\]", install).group(1).split(","))
    assert {"db", "serve", "bench"} <= extras  # psycopg and numpy, starlette/uvicorn/PyJWT/anthropic, sentence-transformers


# --- deploy/README.md names what the service reads ---------------------------------------------------------------------------

def env_vars_read_by_the_service() -> set[str]:
    names = set()
    for f in [SRC / "twin" / n for n in ("serve.py", "cors.py", "vignettes.py", "leak.py", "mail.py", "config.py", "auth.py")]:
        names |= set(re.findall(r"""["']((?:SPLINTER|SUPABASE)_[A-Z_]+|DATABASE_URL|RESEND_API_KEY|ANTHROPIC_API_KEY)["']""", f.read_text()))
    names |= {m for m in re.findall(r"^\s+((?:SPLINTER|SUPABASE)_[A-Z_]+|DATABASE_URL|ANTHROPIC_API_KEY|RESEND_API_KEY)\b", (SRC / "twin" / "serve.py").read_text(), re.M)}
    names |= {"PORT"}  # set by Cloud Run, read by the CMD
    return names


def test_the_deploy_readme_lists_every_variable_the_service_reads_and_says_which_are_secrets():
    names = env_vars_read_by_the_service()
    assert {"SPLINTER_OWNER_ID", "SPLINTER_OWNER_CONFIG_DIR", "DATABASE_URL", "SUPABASE_URL", "ANTHROPIC_API_KEY", "RESEND_API_KEY",
            "SPLINTER_WEB_ORIGINS", "SPLINTER_FROZEN_MANIFEST", "SPLINTER_VAULT_INDEX", "SPLINTER_VAULT_INDEX_KEY", "SPLINTER_ALERT_FROM",
            "SPLINTER_VIGNETTE_BANK", "SPLINTER_VIGNETTE_HELDOUT", "SUPABASE_JWT_SECRET", "PORT"} <= names  # the scan itself finds what it should
    table = [line for line in README.splitlines() if line.startswith("|")]
    missing = [n for n in sorted(names) if not any(f"`{n}`" in line for line in table)]
    assert missing == [], f"deploy/README.md's variable table does not name: {missing}"
    secrets = {"DATABASE_URL", "ANTHROPIC_API_KEY", "RESEND_API_KEY", "SUPABASE_JWT_SECRET", "SPLINTER_VAULT_INDEX_KEY"}
    for name in secrets:
        row = next(line for line in table if f"`{name}`" in line)
        assert "secret" in row.lower(), f"{name} must be marked as a secret"
    for name in names - secrets - {"SPLINTER_VAULT_INDEX", "SPLINTER_FROZEN_MANIFEST", "SPLINTER_VIGNETTE_BANK", "SPLINTER_VIGNETTE_HELDOUT"}:  # file paths: the file is the secret
        row = next(line for line in table if f"`{name}`" in line)
        assert "not a secret" in row.lower() or "public" in row.lower(), f"{name} must be marked as not a secret"


def test_the_deploy_readme_steps_are_numbered_and_each_ends_with_a_check():
    steps = re.split(r"^## Step \d+\. ", README, flags=re.M)[1:]
    assert len(steps) >= 9
    for step in steps:
        assert re.search(r"\*\*Done when:\*\*", step), step.splitlines()[0]
