"""S1: scripts/deploy_owner.sh refuses to run without its variables, and never takes a secret value.
`gcloud` is replaced by a stub on PATH that records its arguments; the real one is never run."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="a bash script, run in Cloud Shell or on Linux")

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
    assert "--memory 8Gi" in joined and "--timeout 180" in joined  # the search model's memory; start-up counts in the timeout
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


# --- S10: the friend-chat and web settings a fresh Owner's stack needs ---------------------------------------------

FRIEND = ENV | {"WEB_ORIGINS": "https://chat.example.org,https://chat-preview.example.org", "ALERT_FROM": "Twin <alerts@example.org>",
                "RESEND_API_KEY_SECRET": "twin-resend-key", "FROZEN_MANIFEST_SECRET": "twin-frozen", "FROZEN_WITHDRAWN_SECRET": "twin-withdrawn", "VAULT_INDEX_SECRET": "twin-vault-index",
                "VAULT_INDEX_KEY_SECRET": "twin-vault-key", "VIGNETTE_BANK_SECRET": "twin-vignettes",
                "VIGNETTE_HELDOUT_SECRET": "twin-vignettes-heldout", "LANGUAGE_PACK_SECRET": "twin-language-pack"}


def _flag(args, name):
    return args[args.index(name) + 1]


def test_without_the_optional_settings_the_service_gets_only_the_required_ones(run):
    p, args = run(ENV)
    assert p.returncode == 0, p.stderr
    env = _flag(args, "--set-env-vars")
    assert env.startswith("^|^") and "SPLINTER_WEB_ORIGINS" not in env and "SPLINTER_FROZEN_MANIFEST" not in env and "SPLINTER_LANGUAGE_PACK" not in env
    assert "RESEND_API_KEY" not in _flag(args, "--set-secrets")


def test_the_friend_chat_settings_are_passed_by_reference_and_origins_survive_their_commas(run):
    p, args = run(FRIEND)
    assert p.returncode == 0, p.stderr
    env = dict(kv.split("=", 1) for kv in _flag(args, "--set-env-vars")[3:].split("|"))  # "^|^" tells gcloud to split on "|"
    assert env["SPLINTER_WEB_ORIGINS"] == "https://chat.example.org,https://chat-preview.example.org"
    assert env["SPLINTER_ALERT_FROM"] == "Twin <alerts@example.org>"
    assert env["SPLINTER_FROZEN_MANIFEST"] == "/etc/splinter/frozen/manifest.json"
    assert env["SPLINTER_VAULT_INDEX"] == "/etc/splinter/vault/index.json" and env["SPLINTER_VIGNETTE_BANK"] == "/etc/splinter/vignettes/bank.json"
    secrets = dict(kv.split("=", 1) for kv in _flag(args, "--set-secrets").split(","))
    assert secrets["RESEND_API_KEY"] == "twin-resend-key:latest" and secrets["SPLINTER_VAULT_INDEX_KEY"] == "twin-vault-key:latest"
    assert secrets["/etc/splinter/frozen/manifest.json"] == "twin-frozen:latest"
    assert secrets[env["SPLINTER_FROZEN_WITHDRAWN"]] == "twin-withdrawn:latest"
    assert secrets["/etc/splinter/vault/index.json"] == "twin-vault-index:latest" and secrets["/etc/splinter/vignettes/bank.json"] == "twin-vignettes:latest"
    assert env["SPLINTER_VIGNETTE_HELDOUT"] == "/etc/splinter/vignettes-heldout/heldout.json"
    assert secrets["/etc/splinter/vignettes-heldout/heldout.json"] == "twin-vignettes-heldout:latest"
    assert secrets[env["SPLINTER_LANGUAGE_PACK"]] == "twin-language-pack:latest"
    folders = [k.rpartition("/")[0] for k in secrets if k.startswith("/")]
    assert len(folders) == len(set(folders))  # Cloud Run refuses two secrets in one folder
    assert not any(v in " ".join(args) for v in ("sk-", "re_", "eyJ"))  # names of secrets only, never a value


def test_files_too_large_for_a_secret_come_from_a_bucket_mounted_read_only(run):
    """A secret holds 64 KiB; a manifest of 800 items and the index of a few hundred Vault messages are larger."""
    friend = {k: v for k, v in FRIEND.items() if k not in ("FROZEN_MANIFEST_SECRET", "FROZEN_WITHDRAWN_SECRET", "VAULT_INDEX_SECRET")}
    files = {"PRIVATE_BUCKET": "twin-private", "FROZEN_MANIFEST_FILE": "frozen.json", "FROZEN_WITHDRAWN_FILE": "withdrawn.txt", "VAULT_INDEX_FILE": "vault-index.json"}
    p, args = run(friend | files)
    assert p.returncode == 0, p.stderr
    env = dict(kv.split("=", 1) for kv in _flag(args, "--set-env-vars")[3:].split("|"))
    assert [env[f"SPLINTER_{n}"] for n in ("FROZEN_MANIFEST", "FROZEN_WITHDRAWN", "VAULT_INDEX")] == [
        "/etc/splinter/private/frozen.json", "/etc/splinter/private/withdrawn.txt", "/etc/splinter/private/vault-index.json"]
    secrets = _flag(args, "--set-secrets")
    assert "SPLINTER_VAULT_INDEX_KEY=twin-vault-key:latest" in secrets and "manifest.json" not in secrets and "/vault/" not in secrets
    volume = _flag(args, "--add-volume")
    assert "bucket=twin-private" in volume and "readonly=true" in volume and "type=cloud-storage" in volume
    assert _flag(args, "--add-volume-mount") == "volume=private-files,mount-path=/etc/splinter/private"
    assert "--add-volume" not in run(FRIEND)[1]


@pytest.mark.parametrize(("extra", "said"), [
    ({"FROZEN_MANIFEST_FILE": "frozen.json"}, "PRIVATE_BUCKET"),  # no bucket
    ({"PRIVATE_BUCKET": "b"}, "_FILE"),  # a bucket for nothing
    ({"PRIVATE_BUCKET": "b", "FROZEN_MANIFEST_FILE": "frozen.json", "FROZEN_MANIFEST_SECRET": "s"}, "not both"),
    ({"PRIVATE_BUCKET": "b", "FROZEN_MANIFEST_FILE": "../frozen.json"}, "file name"),
    ({"PRIVATE_BUCKET": "b", "FROZEN_MANIFEST_FILE": "a|X=1"}, "file name"),
    ({"PRIVATE_BUCKET": "b", "VAULT_INDEX_FILE": "index.json"}, "VAULT_INDEX_KEY_SECRET"),
])
def test_a_half_given_bucket_file_is_refused(run, extra, said):
    p, args = run(ENV | extra)
    assert p.returncode == 2 and said in p.stderr and args is None


def test_a_vault_index_without_its_key_and_alerts_off_with_a_key_are_refused(run):
    p, args = run(ENV | {"VAULT_INDEX_SECRET": "twin-vault-index"})
    assert p.returncode != 0 and "VAULT_INDEX_KEY_SECRET" in p.stderr and args is None
    p, args = run(ENV | {"ALERT_FROM": "none", "RESEND_API_KEY_SECRET": "twin-resend-key"})
    assert p.returncode != 0 and "ALERT_FROM=none" in p.stderr and args is None


def test_a_vignette_bank_without_the_held_out_manifest_is_refused_unless_opted_out(run):
    p, args = run(ENV | {"VIGNETTE_BANK_SECRET": "twin-vignettes"})
    assert p.returncode != 0 and "VIGNETTE_HELDOUT_SECRET" in p.stderr and args is None
    p, args = run(ENV | {"VIGNETTE_BANK_SECRET": "twin-vignettes", "VIGNETTE_HELDOUT": "none"})
    assert p.returncode == 0, p.stderr
    assert "SPLINTER_VIGNETTE_HELDOUT=none" in _flag(args, "--set-env-vars")


def test_vault_index_none_is_the_deliberate_opt_out(run):
    p, args = run(ENV | {"VAULT_INDEX": "none", "ALERT_FROM": "none", "FROZEN_MANIFEST_SECRET": "twin-frozen"})
    assert p.returncode == 0, p.stderr
    assert "SPLINTER_VAULT_INDEX=none" in _flag(args, "--set-env-vars") and "SPLINTER_ALERT_FROM=none" in _flag(args, "--set-env-vars")


def test_a_turn_ends_before_cloud_run_drops_its_request(run):
    serve = pytest.importorskip("splinter.twin.serve", reason="needs the `serve` and `db` extras")
    _, args = run(ENV)
    assert serve.TURN_SECONDS + serve.STATEMENT_SECONDS < int(args[args.index("--timeout") + 1])
