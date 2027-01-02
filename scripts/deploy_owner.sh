#!/usr/bin/env bash
# Deploy ONE Owner's Twin core to Cloud Run (spec S1, ADR 0004: one service per Owner).
#
# Everything comes from environment variables, so the same script serves any Owner and names none.
# Secrets are never passed as values: the *_SECRET variables are Secret Manager secret NAMES, and
# Cloud Run reads them at start. Refuses to run if a required variable is missing.
#
#   GCP_PROJECT                 Google Cloud project id
#   GCP_REGION                  Cloud Run region (same region as the Supabase project, spec §10)
#   OWNER_ID                    the Owner's UUID
#   SERVICE_NAME                Cloud Run service name, e.g. twin-core-<short id>
#   IMAGE                       container image, built from core/Dockerfile (with the search model in it) and pushed beforehand
#   SERVICE_ACCOUNT             runtime service account email (needs Secret Manager accessor)
#   SUPABASE_URL                the Supabase project URL (https://<ref>.supabase.co); public, not a secret.
#                               Callers' tokens are checked against its signing keys (JWKS) and issuer
#   DATABASE_URL_SECRET         secret holding the Supabase Postgres connection string
#   ANTHROPIC_API_KEY_SECRET    secret holding the Anthropic API key
#   OWNER_CONFIG_SECRET         secret holding the private <OWNER_ID>.toml
# Optional: SUPABASE_JWT_SECRET_SECRET (secret holding the legacy HS256 JWT secret; set it only while the
#           project still issues legacy-signed tokens), MIN_INSTANCES (default 0: scales to zero),
#           MAX_INSTANCES (default 2), DRY_RUN=1 (print only).
# Optional, the friend-chat and web settings (each is the same name the service reads; see deploy/README.md):
#   WEB_ORIGINS                 comma-separated https origins of the Owner's web app -> SPLINTER_WEB_ORIGINS (the
#                               browser is refused without it)
#   ALERT_FROM                  the budget-alert sender, or the literal `none` -> SPLINTER_ALERT_FROM
#   RESEND_API_KEY_SECRET       secret holding the Resend key -> RESEND_API_KEY (give it with ALERT_FROM, not with `none`)
#   FROZEN_MANIFEST_SECRET      secret holding the frozen test-set manifest; mounted as a file -> SPLINTER_FROZEN_MANIFEST.
#                               Setting it turns friend chat on; the service then also needs the Vault index and the alert settings
#   FROZEN_WITHDRAWN_SECRET     secret holding the ids of sealed messages that left with a person's consent -> SPLINTER_FROZEN_WITHDRAWN
#   VAULT_INDEX_SECRET          secret holding the Vault wording index file -> SPLINTER_VAULT_INDEX (mounted as a file)
#   VAULT_INDEX_KEY_SECRET      secret holding that index's hex key -> SPLINTER_VAULT_INDEX_KEY
#   VAULT_INDEX=none            run without the Vault flag on purpose (instead of the two secrets above)
#   VIGNETTE_BANK_SECRET        secret holding the Owner's private vignette bank file -> SPLINTER_VIGNETTE_BANK
#   VIGNETTE_HELDOUT_SECRET     secret holding the held-out vignette manifest -> SPLINTER_VIGNETTE_HELDOUT (needed with the bank)
#   VIGNETTE_HELDOUT=none       run the bank without the held-out check on purpose (instead of the secret above)
#   LANGUAGE_PACK_SECRET        secret holding the Owner's language pack as one zip file -> SPLINTER_LANGUAGE_PACK. Needed when the
#                               config's [prompts] pack names one, or the service refuses to start (docs/REPLICATE.md)
set -euo pipefail

required=(GCP_PROJECT GCP_REGION OWNER_ID SERVICE_NAME IMAGE SERVICE_ACCOUNT
          SUPABASE_URL DATABASE_URL_SECRET ANTHROPIC_API_KEY_SECRET OWNER_CONFIG_SECRET)
missing=()
for v in "${required[@]}"; do
  [[ -n "${!v:-}" ]] || missing+=("$v")
done
if ((${#missing[@]})); then
  echo "deploy_owner.sh: refusing to run, missing: ${missing[*]}" >&2
  exit 2
fi
if [[ ! "$OWNER_ID" =~ ^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$ ]]; then
  echo "deploy_owner.sh: OWNER_ID must be a UUID" >&2
  exit 2
fi

if [[ ! "$SUPABASE_URL" =~ ^https://[a-z0-9-]+\.supabase\.co/?$ ]]; then
  echo "deploy_owner.sh: SUPABASE_URL must look like https://<ref>.supabase.co" >&2
  exit 2
fi

config_dir=/etc/splinter/owners
# Env values may hold commas (a list of origins), so gcloud is told to split on "|" instead (`gcloud topic escaping`).
env_pairs=("SPLINTER_OWNER_ID=$OWNER_ID" "SPLINTER_OWNER_CONFIG_DIR=$config_dir" "SUPABASE_URL=$SUPABASE_URL"
          "SPLINTER_REQUIRE_EMBEDDING_PIN=1")  # the service refuses to start on an unpinned embedding model (store.embedding)
secret_pairs=("DATABASE_URL=${DATABASE_URL_SECRET}:latest" "ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY_SECRET}:latest"
              "${config_dir}/${OWNER_ID}.toml=${OWNER_CONFIG_SECRET}:latest")
[[ -z "${SUPABASE_JWT_SECRET_SECRET:-}" ]] || secret_pairs+=("SUPABASE_JWT_SECRET=${SUPABASE_JWT_SECRET_SECRET}:latest")
[[ -z "${WEB_ORIGINS:-}" ]] || env_pairs+=("SPLINTER_WEB_ORIGINS=$WEB_ORIGINS")
if [[ -n "${ALERT_FROM:-}" ]]; then
  env_pairs+=("SPLINTER_ALERT_FROM=$ALERT_FROM")
  if [[ "$ALERT_FROM" == "none" && -n "${RESEND_API_KEY_SECRET:-}" ]]; then
    echo "deploy_owner.sh: ALERT_FROM=none runs without alerts; do not also pass RESEND_API_KEY_SECRET" >&2
    exit 2
  fi
fi
[[ -z "${RESEND_API_KEY_SECRET:-}" ]] || secret_pairs+=("RESEND_API_KEY=${RESEND_API_KEY_SECRET}:latest")
if [[ -n "${FROZEN_MANIFEST_SECRET:-}" ]]; then
  env_pairs+=("SPLINTER_FROZEN_MANIFEST=/etc/splinter/frozen/manifest.json")
  secret_pairs+=("/etc/splinter/frozen/manifest.json=${FROZEN_MANIFEST_SECRET}:latest")
fi
if [[ -n "${FROZEN_WITHDRAWN_SECRET:-}" ]]; then
  env_pairs+=("SPLINTER_FROZEN_WITHDRAWN=/etc/splinter/frozen-withdrawn/ids.txt")
  secret_pairs+=("/etc/splinter/frozen-withdrawn/ids.txt=${FROZEN_WITHDRAWN_SECRET}:latest")
fi
if [[ -n "${VAULT_INDEX_SECRET:-}" ]]; then
  [[ -n "${VAULT_INDEX_KEY_SECRET:-}" ]] || { echo "deploy_owner.sh: VAULT_INDEX_SECRET needs VAULT_INDEX_KEY_SECRET" >&2; exit 2; }
  env_pairs+=("SPLINTER_VAULT_INDEX=/etc/splinter/vault/index.json")
  secret_pairs+=("/etc/splinter/vault/index.json=${VAULT_INDEX_SECRET}:latest" "SPLINTER_VAULT_INDEX_KEY=${VAULT_INDEX_KEY_SECRET}:latest")
elif [[ "${VAULT_INDEX:-}" == "none" ]]; then
  env_pairs+=("SPLINTER_VAULT_INDEX=none")
fi
if [[ -n "${VIGNETTE_BANK_SECRET:-}" ]]; then
  env_pairs+=("SPLINTER_VIGNETTE_BANK=/etc/splinter/vignettes/bank.json")
  secret_pairs+=("/etc/splinter/vignettes/bank.json=${VIGNETTE_BANK_SECRET}:latest")
  if [[ -n "${VIGNETTE_HELDOUT_SECRET:-}" ]]; then
    env_pairs+=("SPLINTER_VIGNETTE_HELDOUT=/etc/splinter/vignettes-heldout/heldout.json")
    secret_pairs+=("/etc/splinter/vignettes-heldout/heldout.json=${VIGNETTE_HELDOUT_SECRET}:latest")
  elif [[ "${VIGNETTE_HELDOUT:-}" == "none" ]]; then
    env_pairs+=("SPLINTER_VIGNETTE_HELDOUT=none")
  else
    echo "deploy_owner.sh: VIGNETTE_BANK_SECRET needs VIGNETTE_HELDOUT_SECRET (or VIGNETTE_HELDOUT=none)" >&2; exit 2
  fi
fi
if [[ -n "${LANGUAGE_PACK_SECRET:-}" ]]; then
  env_pairs+=("SPLINTER_LANGUAGE_PACK=/etc/splinter/language-pack/pack.zip")
  secret_pairs+=("/etc/splinter/language-pack/pack.zip=${LANGUAGE_PACK_SECRET}:latest")
fi
join() { local IFS="$1"; shift; echo "$*"; }

cmd=(gcloud run deploy "$SERVICE_NAME"
  --project "$GCP_PROJECT" --region "$GCP_REGION" --image "$IMAGE"
  --service-account "$SERVICE_ACCOUNT"
  # 8Gi: two of three candidate search models peak above 4 GiB (docs/design/2026-12-23/live-service.md, gap 1); 8 is the most 2 vCPU allows.
  # 180 s: the request timeout includes start-up, on top of a turn's own 100 s deadline.
  --cpu 2 --memory 8Gi --cpu-boost --concurrency 4 --timeout 180
  --min-instances "${MIN_INSTANCES:-0}" --max-instances "${MAX_INSTANCES:-2}"
  # The service verifies each caller's Supabase JWT itself; Cloud Run IAM is not the gate.
  --allow-unauthenticated
  --set-env-vars "^|^$(join '|' "${env_pairs[@]}")"
  --set-secrets "$(join ',' "${secret_pairs[@]}")")

if [[ "${DRY_RUN:-}" == "1" ]]; then
  printf '%q ' "${cmd[@]}"; echo
else
  "${cmd[@]}"
fi
