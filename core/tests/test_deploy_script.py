"""S1: scripts/deploy_owner.sh refuses to run without its variables, and never takes a secret value.
`gcloud` is replaced by a stub on PATH that records its arguments; the real one is never run."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "deploy_owner.sh"
ENV = {
    "GCP_PROJECT": "example-project", "GCP_REGION": "europe-west1", "OWNER_ID": "00000000-0000-4000-8000-00000000000a",
    "SERVICE_NAME": "twin-core-test", "IMAGE": "europe-west1-docker.pkg.dev/example-project/twin/core:test",
    "SERVICE_ACCOUNT": "twin-core@example.com", "DATABASE_URL_SECRET": "twin-db-url",
    "SUPABASE_URL": "https://example-ref.supabase.co", "ANTHROPIC_API_KEY_SECRET": "twin-anthropic-key", "OWNER_CONFIG_SECRET": "twin-owner-config",
}


@pytest.fixture()
def run(tmp_path):
    stub = tmp_path / "bin"
    stub.mkdir()
    log = tmp_path / "gcloud.args"
    (stub / "gcloud").write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {log}\n')
    (stub / "gcloud").chmod(0o755)

    def go(env: dict):
        full = {"PATH": f"{stub}:{os.environ['PATH']}", "HOME": str(tmp_path)} | env
        p = subprocess.run(["bash", str(SCRIPT)], env=full, capture_output=True, text=True)
        return p, (log.read_text().splitlines() if log.exists() else None)

    return go


def test_runs_gcloud_run_deploy_with_secrets_by_reference(run):
    p, args = run(ENV)
    assert p.returncode == 0, p.stderr
    assert args[:3] == ["run", "deploy", "twin-core-test"]
    joined = " ".join(args)
    assert "--image " + ENV["IMAGE"] in joined and "--min-instances 0" in joined
    assert "DATABASE_URL=twin-db-url:latest" in joined and "ANTHROPIC_API_KEY=twin-anthropic-key:latest" in joined
    assert "/etc/splinter/owners/00000000-0000-4000-8000-00000000000a.toml=twin-owner-config:latest" in joined
    assert "SUPABASE_URL=https://example-ref.supabase.co" in joined
    assert "SUPABASE_JWT_SECRET" not in joined  # signing keys by default: no shared secret is mounted


def test_the_legacy_jwt_secret_is_mounted_only_when_named(run):
    p, args = run(ENV | {"SUPABASE_JWT_SECRET_SECRET": "twin-jwt-secret"})
    assert p.returncode == 0, p.stderr
    assert "SUPABASE_JWT_SECRET=twin-jwt-secret:latest" in " ".join(args)


def test_refuses_a_supabase_url_that_is_not_a_project_url(run):
    p, args = run(ENV | {"SUPABASE_URL": "http://evil.example.com"})
    assert p.returncode != 0 and "SUPABASE_URL" in p.stderr and args is None


@pytest.mark.parametrize("missing", sorted(ENV))
def test_refuses_when_a_required_variable_is_missing(run, missing):
    p, args = run({k: v for k, v in ENV.items() if k != missing})
    assert p.returncode != 0 and missing in p.stderr
    assert args is None  # gcloud was never reached


def test_refuses_an_empty_value_and_a_non_uuid_owner(run):
    p, args = run(ENV | {"IMAGE": ""})
    assert p.returncode != 0 and "IMAGE" in p.stderr and args is None
    p, args = run(ENV | {"OWNER_ID": "not-a-uuid"})
    assert p.returncode != 0 and args is None


def test_dry_run_prints_without_calling_gcloud(run):
    p, args = run(ENV | {"DRY_RUN": "1"})
    assert p.returncode == 0 and "twin-core-test" in p.stdout and args is None
