"""The service writes its events (`twin.telemetry`): the real factory under uvicorn in a subprocess, started with the
Dockerfile's own CMD. Fake `torch` and `sentence_transformers` modules stand in for the model; no database is needed."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

for module in ("starlette", "uvicorn", "jwt", "anthropic", "psycopg", "numpy"):
    pytest.importorskip(module, reason="the service needs the `db` and `serve` extras: pip install -e '.[db,serve]'")

from twin_ask_fixtures import JWT_SECRET  # noqa: E402
from twin_fixtures import CONFIG_DIR, OWNER_A, OWNER_RAW  # noqa: E402

CORE = Path(__file__).resolve().parents[1]
CMD = json.loads(re.search(r"^CMD (\[.*\])$", (CORE / "Dockerfile").read_text(), re.M).group(1))
SECRETS = ("not-a-real-anthropic-key", "postgresql://twin_core:not-a-password@db/postgres", JWT_SECRET)


@pytest.fixture()
def env(tmp_path):
    (tmp_path / "torch.py").write_text("def set_num_threads(n):\n    pass\n")
    (tmp_path / "sentence_transformers.py").write_text("class SentenceTransformer:\n    def __init__(self, name, **kw):\n        pass\n")
    return {"PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp_path),
            "PYTHONPATH": f"{tmp_path}{os.pathsep}{CORE / 'src'}", "PYTHONUNBUFFERED": "1", "SPLINTER_OWNER_ID": OWNER_A,
            "SPLINTER_OWNER_CONFIG_DIR": str(CONFIG_DIR), "ANTHROPIC_API_KEY": SECRETS[0], "DATABASE_URL": SECRETS[1],
            "SUPABASE_JWT_SECRET": SECRETS[2]}


def events(output: str) -> list[dict]:
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


def test_the_served_app_writes_each_event_once_as_a_json_line(env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen(CMD, env=env | {"PORT": str(port)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                assert urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5).status == 200
                break
            except OSError:
                assert p.poll() is None and time.monotonic() < deadline, "the service did not come up"
                time.sleep(0.1)
    finally:
        p.terminate()
        out, err = p.communicate(timeout=30)
    lines = events(out)
    (started,) = [e for e in lines if e["event"] == "service_started"]
    assert started["embed_model"] == OWNER_RAW["embedding"]["model"] and started["embed_revision"] == "unpinned"
    assert started["friend_chat"] is False and started["startup_s"] >= 0
    (request,) = [e for e in lines if e["event"] == "http_request"]
    assert request["path"] == "/healthz" and request["status"] == 200
    assert all(e["severity"] == "INFO" for e in lines)
    assert not any(secret in out + err for secret in SECRETS) and OWNER_A not in out


def test_building_twice_under_a_configured_root_logger_writes_no_duplicate(env):
    code = ("import logging; logging.basicConfig(level=logging.INFO)\n"
            "from splinter.twin import serve\nserve.build_app(); serve.build_app()\n")
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert [e["event"] for e in events(p.stdout)] == ["service_started"] * 2  # one per build, one handler
    assert "service_started" not in p.stderr
