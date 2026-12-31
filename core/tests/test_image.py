"""S10 acceptance 3 (build half, offline): the image's recipe is what the spec says, checked from the files.

`docker build` itself is the CI job `image` (.github/workflows/ci.yml); this runs without Docker and without the `serve`
extra, so the plain `core` job guards the same rules: one image for every Owner, nothing Owner-specific or secret in it,
a non-root user, a pinned base, and a deploy README that names every variable the service reads.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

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


def _model_step(tmp_path, **args) -> tuple[subprocess.CompletedProcess, str]:
    """Run the Dockerfile's model-download step with `sh`, as `docker build` does, with a stub `python` that records its call."""
    if os.name != "posix":
        pytest.skip("a step of the Linux image")
    (run,) = [rest for head, rest in instructions() if head == "RUN" and "EMBED_REVISION" in rest]
    log = tmp_path / "python.log"
    stub = tmp_path / "python"
    stub.write_text(f'#!/bin/sh\necho "$DISABLE_SAFETENSORS_CONVERSION $EMBED_MODEL $EMBED_REVISION" >> {log}\nexit ${{PY_EXIT:-0}}\n')
    stub.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "HF_HOME": str(tmp_path / "hf")} | args
    p = subprocess.run(["sh", "-c", run], env=env, capture_output=True, text=True)
    return p, log.read_text() if log.exists() else ""


def test_without_a_model_the_build_downloads_nothing_and_stays_online(tmp_path):
    p, called = _model_step(tmp_path)
    assert p.returncode == 0 and called == ""
    assert ("ENV", "HF_HUB_OFFLINE=${EMBED_MODEL:+1}") in instructions()


def test_with_a_model_and_a_commit_the_build_downloads_that_commit(tmp_path):
    p, called = _model_step(tmp_path, EMBED_MODEL="example/model", EMBED_REVISION="a" * 40)
    assert p.returncode == 0, p.stderr
    assert called == f"true example/model {'a' * 40}\n"


@pytest.mark.parametrize("args, says", [
    ({"EMBED_MODEL": "example/model"}, "both"),
    ({"EMBED_REVISION": "a" * 40}, "both"),
    ({"EMBED_MODEL": "example/model", "EMBED_REVISION": "main"}, "40-character"),
    ({"EMBED_MODEL": "example/model", "EMBED_REVISION": "a" * 7}, "40-character"),
])
def test_one_build_arg_without_the_other_or_a_revision_that_is_no_commit_fails_the_build(tmp_path, args, says):
    p, called = _model_step(tmp_path, **args)
    assert p.returncode != 0 and says in p.stderr and called == ""


def test_a_download_that_fails_fails_the_build(tmp_path):
    p, _ = _model_step(tmp_path, EMBED_MODEL="example/model", EMBED_REVISION="a" * 40, PY_EXIT="1")
    assert p.returncode != 0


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
    for name in names - secrets - {"SPLINTER_VAULT_INDEX", "SPLINTER_FROZEN_MANIFEST", "SPLINTER_FROZEN_WITHDRAWN", "SPLINTER_VIGNETTE_BANK", "SPLINTER_VIGNETTE_HELDOUT"}:  # file paths: the file is the secret
        row = next(line for line in table if f"`{name}`" in line)
        assert "not a secret" in row.lower() or "public" in row.lower(), f"{name} must be marked as not a secret"


def test_the_deploy_readme_steps_are_numbered_and_each_ends_with_a_check():
    steps = re.split(r"^## Step \d+\. ", README, flags=re.M)[1:]
    assert len(steps) >= 9
    for step in steps:
        assert re.search(r"\*\*Done when:\*\*", step), step.splitlines()[0]
