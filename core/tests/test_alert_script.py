"""scripts/alert_on_errors.sh: one mail channel and one 5xx policy per service, updated rather than added when run again.
`gcloud` is a stub on PATH that keeps what was created and records its calls; the real one is never run."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="a bash script, run in Cloud Shell or on Linux")

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "alert_on_errors.sh"
ENV = {"GCP_PROJECT": "example-project", "SERVICE_NAME": "twin-core-test", "ALERT_EMAIL": "alerts@example.com"}
STUB = r'''#!/usr/bin/env python3
import json, os, sys
state = os.environ["STUB_STATE"]
data = json.load(open(state)) if os.path.exists(state) else {"calls": [], "channels": {}, "policies": {}}
args = sys.argv[1:]
data["calls"].append(args)
words = args[1:] if args[0] == "beta" else args
kind, verb = words[1], words[2]  # monitoring <channels|policies> <list|create|update>
flag = lambda name: args[args.index(name) + 1]
items = data[kind]
if verb == "list":
    wanted = flag("--filter").removeprefix('display_name="').removesuffix('"')
    print("\n".join(name for name, item in items.items() if item["displayName"] == wanted), end="")
else:
    name = words[3] if verb == "update" else f"projects/example-project/{kind}/{len(items) + 1}"
    if kind == "policies":
        items[name] = json.load(open(flag("--policy-from-file")))
    elif verb == "create":
        items[name] = {"displayName": flag("--display-name"), "labels": flag("--channel-labels")}
    else:
        items[name]["labels"] = flag("--update-channel-labels")
    if verb == "create":
        print(name)
json.dump(data, open(state, "w"))
'''


@pytest.fixture()
def run(tmp_path):
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "gcloud").write_text(STUB)
    (stub / "gcloud").chmod(0o755)
    state = tmp_path / "gcloud.json"

    def go(env: dict):
        full = {"PATH": f"{stub}:{os.environ['PATH']}", "HOME": str(tmp_path), "STUB_STATE": str(state)} | env
        p = subprocess.run(["bash", str(SCRIPT)], env=full, capture_output=True, text=True)
        return p, (json.loads(state.read_text()) if state.exists() else None)

    return go


def test_creates_one_mail_channel_and_one_policy_on_this_services_server_errors(run):
    p, gcloud = run(ENV)
    assert p.returncode == 0, p.stderr
    ((channel, mail),) = gcloud["channels"].items()
    assert mail == {"displayName": "Twin alerts: twin-core-test", "labels": "email_address=alerts@example.com"}
    (policy,) = gcloud["policies"].values()
    assert policy["displayName"] == "Twin server errors: twin-core-test" and policy["notificationChannels"] == [channel]
    assert policy["alertStrategy"] == {"autoClose": "86400s", "notificationPrompts": ["OPENED"]}  # one mail per incident
    (condition,) = policy["conditions"]
    threshold = condition["conditionThreshold"]
    for part in ('resource.type="cloud_run_revision"', 'resource.labels.service_name="twin-core-test"',
                 'metric.type="run.googleapis.com/request_count"', 'metric.labels.response_code_class="5xx"'):
        assert part in threshold["filter"]
    assert (threshold["comparison"], threshold["thresholdValue"], threshold["duration"]) == ("COMPARISON_GT", 0, "0s")
    assert threshold["aggregations"][0]["alignmentPeriod"] == "300s"
    assert all(call[call.index("--project") + 1] == "example-project" for call in gcloud["calls"])


def test_a_second_run_updates_both_and_creates_nothing(run):
    run(ENV)
    p, gcloud = run(ENV | {"ALERT_EMAIL": "elsewhere@example.org"})
    assert p.returncode == 0, p.stderr
    assert len(gcloud["channels"]) == 1 and len(gcloud["policies"]) == 1
    assert list(gcloud["channels"].values())[0]["labels"] == "email_address=elsewhere@example.org"
    verbs = [call[call.index("monitoring") + 2] for call in gcloud["calls"][-4:]]
    assert verbs == ["list", "update", "list", "update"]


def test_another_service_gets_its_own(run):
    run(ENV)
    p, gcloud = run(ENV | {"SERVICE_NAME": "twin-core-other"})
    assert p.returncode == 0, p.stderr
    assert len(gcloud["channels"]) == 2 and len(gcloud["policies"]) == 2


@pytest.mark.parametrize("missing", sorted(ENV))
def test_refuses_when_a_variable_is_missing(run, missing):
    p, gcloud = run({k: v for k, v in ENV.items() if k != missing})
    assert p.returncode != 0 and missing in p.stderr and gcloud is None


@pytest.mark.parametrize("name, value", [("SERVICE_NAME", 'x" OR metric.type="y'), ("ALERT_EMAIL", "a@example.com,b@example.com")])
def test_refuses_a_value_that_would_change_the_filter_or_the_labels(run, name, value):
    p, gcloud = run(ENV | {name: value})
    assert p.returncode != 0 and name in p.stderr and gcloud is None


def test_dry_run_prints_the_commands_and_the_policy_without_calling_gcloud(run):
    p, gcloud = run(ENV | {"DRY_RUN": "1"})
    assert p.returncode == 0 and gcloud is None
    assert "monitoring channels create" in p.stdout and "monitoring policies create" in p.stdout
    assert json.loads(p.stdout[p.stdout.index("{\n"):])["displayName"] == "Twin server errors: twin-core-test"
