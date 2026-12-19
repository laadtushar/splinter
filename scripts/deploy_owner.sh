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
#   IMAGE                       container image, built from core/Dockerfile and pushed beforehand
#   SERVICE_ACCOUNT             runtime service account email (needs Secret Manager accessor)
#   SUPABASE_URL                the Supabase project URL (https://<ref>.supabase.co); public, not a secret.
#                               Callers' tokens are checked against its signing keys (JWKS) and issuer
#   DATABASE_URL_SECRET         secret holding the Supabase Postgres connection string
#   ANTHROPIC_API_KEY_SECRET    secret holding the Anthropic API key
#   OWNER_CONFIG_SECRET         secret holding the private <OWNER_ID>.toml
# Optional: SUPABASE_JWT_SECRET_SECRET (secret holding the legacy HS256 JWT secret; set it only while the
#           project still issues legacy-signed tokens), MIN_INSTANCES (default 0: scales to zero),
#           MAX_INSTANCES (default 2), DRY_RUN=1 (print only).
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
legacy_jwt=""
if [[ -n "${SUPABASE_JWT_SECRET_SECRET:-}" ]]; then
  legacy_jwt="SUPABASE_JWT_SECRET=${SUPABASE_JWT_SECRET_SECRET}:latest,"
fi

config_dir=/etc/splinter/owners
cmd=(gcloud run deploy "$SERVICE_NAME"
  --project "$GCP_PROJECT" --region "$GCP_REGION" --image "$IMAGE"
  --service-account "$SERVICE_ACCOUNT"
  --cpu 2 --memory 4Gi --cpu-boost --concurrency 4 --timeout 120
  --min-instances "${MIN_INSTANCES:-0}" --max-instances "${MAX_INSTANCES:-2}"
  # The service verifies each caller's Supabase JWT itself; Cloud Run IAM is not the gate.
  --allow-unauthenticated
  --set-env-vars "SPLINTER_OWNER_ID=$OWNER_ID,SPLINTER_OWNER_CONFIG_DIR=$config_dir,SUPABASE_URL=$SUPABASE_URL"
  --set-secrets "DATABASE_URL=${DATABASE_URL_SECRET}:latest,${legacy_jwt}ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY_SECRET}:latest,${config_dir}/${OWNER_ID}.toml=${OWNER_CONFIG_SECRET}:latest")

if [[ "${DRY_RUN:-}" == "1" ]]; then
  printf '%q ' "${cmd[@]}"; echo
else
  "${cmd[@]}"
fi
