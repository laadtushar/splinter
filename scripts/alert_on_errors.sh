#!/usr/bin/env bash
# E-mail the Owner when their Twin core answers with a server error (docs/design/2026-12-23/live-service.md, gap 6).
# Creates, or updates when run again, one e-mail notification channel and one Cloud Monitoring alert policy for one
# Cloud Run service. Both are found by display name, so a second run adds neither.
#
# The policy fires on any 5xx answer in 5 minutes (metric run.googleapis.com/request_count), mails once when the incident
# opens and not again while it is open, and closes the incident after a day without data.
#   Policy JSON:  https://docs.cloud.google.com/monitoring/alerts/policies-in-json
#   Its fields:   https://docs.cloud.google.com/monitoring/api/ref_v3/rest/v3/projects.alertPolicies
#   Filtering by display name: https://docs.cloud.google.com/monitoring/api/v3/sorting-and-filtering
#
# Everything comes from environment variables, so the same script serves any Owner and names none. Refuses to run if one
# is missing. Needs the Monitoring API enabled and `gcloud beta` (for notification channels).
#
#   GCP_PROJECT     Google Cloud project id
#   SERVICE_NAME    the Cloud Run service to watch (as given to deploy_owner.sh)
#   ALERT_EMAIL     where the mail goes
# Optional: DRY_RUN=1 (print only; gcloud is not called).
set -euo pipefail

required=(GCP_PROJECT SERVICE_NAME ALERT_EMAIL)
missing=()
for v in "${required[@]}"; do
  [[ -n "${!v:-}" ]] || missing+=("$v")
done
if ((${#missing[@]})); then
  echo "alert_on_errors.sh: refusing to run, missing: ${missing[*]}" >&2
  exit 2
fi
# Both go into JSON and into filters below, so neither may hold a quote or a comma.
if [[ ! "$SERVICE_NAME" =~ ^[a-z][a-z0-9-]{0,62}$ ]]; then
  echo "alert_on_errors.sh: SERVICE_NAME must be a Cloud Run service name (lowercase letters, digits, hyphens)" >&2
  exit 2
fi
if [[ ! "$ALERT_EMAIL" =~ ^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$ ]]; then
  echo "alert_on_errors.sh: ALERT_EMAIL must be one e-mail address" >&2
  exit 2
fi

channel_name="Twin alerts: $SERVICE_NAME"
policy_name="Twin server errors: $SERVICE_NAME"
filter="resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"$SERVICE_NAME\""
filter+=" AND metric.type=\"run.googleapis.com/request_count\" AND metric.labels.response_code_class=\"5xx\""

policy_json() {  # $1: the notification channel's resource name
  cat <<JSON
{
  "displayName": "$policy_name",
  "combiner": "OR",
  "conditions": [
    {
      "displayName": "Any 5xx answer in 5 minutes",
      "conditionThreshold": {
        "filter": "${filter//\"/\\\"}",
        "aggregations": [{"alignmentPeriod": "300s", "perSeriesAligner": "ALIGN_DELTA", "crossSeriesReducer": "REDUCE_SUM"}],
        "comparison": "COMPARISON_GT",
        "thresholdValue": 0,
        "duration": "0s",
        "trigger": {"count": 1}
      }
    }
  ],
  "alertStrategy": {"autoClose": "86400s", "notificationPrompts": ["OPENED"]},
  "notificationChannels": ["$1"]
}
JSON
}

run() {  # print instead of running under DRY_RUN=1
  if [[ "${DRY_RUN:-}" == "1" ]]; then printf '%q ' "$@"; echo; else "$@"; fi
}
find_one() {  # the resource name of the first item with this display name, or nothing
  [[ "${DRY_RUN:-}" == "1" ]] || "$@" --project "$GCP_PROJECT" --filter "display_name=\"$find_name\"" --format "value(name)" --limit 1
}

find_name=$channel_name
channel=$(find_one gcloud beta monitoring channels list)
if [[ -n "$channel" ]]; then
  run gcloud beta monitoring channels update "$channel" --project "$GCP_PROJECT" --update-channel-labels "email_address=$ALERT_EMAIL"
else
  create=(gcloud beta monitoring channels create --project "$GCP_PROJECT" --display-name "$channel_name" --type email
          --channel-labels "email_address=$ALERT_EMAIL")
  if [[ "${DRY_RUN:-}" == "1" ]]; then
    run "${create[@]}"
    channel="<the channel's resource name>"
  else
    channel=$("${create[@]}" --format "value(name)")
    [[ -n "$channel" ]] || { echo "alert_on_errors.sh: gcloud returned no channel name" >&2; exit 1; }
  fi
fi

file=$(mktemp)
trap 'rm -f "$file"' EXIT
policy_json "$channel" > "$file"
find_name=$policy_name
policy=$(find_one gcloud monitoring policies list)
if [[ -n "$policy" ]]; then
  run gcloud monitoring policies update "$policy" --project "$GCP_PROJECT" --policy-from-file "$file"
else
  run gcloud monitoring policies create --project "$GCP_PROJECT" --policy-from-file "$file"
fi
[[ "${DRY_RUN:-}" != "1" ]] || cat "$file"
