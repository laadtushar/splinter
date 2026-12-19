"""S4b: the per-IP token bucket in the HTTP app (spec #65 §12 item 10). No database."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
from starlette.testclient import TestClient  # noqa: E402

from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402
from splinter.twin.ratelimit import IpRateLimiter  # noqa: E402

from twin_ask_fixtures import JWT_SECRET, config  # noqa: E402

A, B = "198.51.100.7", "198.51.100.8"  # documentation addresses


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def client(limiter, cfg=None):
    service = SimpleNamespace(config=cfg or config())  # the limiter runs before any route touches the service
    return TestClient(create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET), rate_limiter=limiter))


def hit(c, ip, path="/v1/ask", **headers):
    return c.post(path, json={}, headers={"X-Forwarded-For": ip} | headers)


def test_past_the_burst_the_answer_is_429_with_retry_after_and_a_refill_lets_requests_through():
    clock = Clock()
    c = client(IpRateLimiter(per_minute=60, burst=3, clock=clock))
    assert [hit(c, A).status_code for _ in range(3)] == [401] * 3  # reached authentication: not limited
    r = hit(c, A)
    assert r.status_code == 429 and r.json() == {"error": "rate_limited"} and r.headers["retry-after"] == "1"
    clock.t += 1.0  # one token back at 60 a minute
    assert hit(c, A).status_code == 401 and hit(c, A).status_code == 429


def test_each_ip_has_its_own_bucket():
    c = client(IpRateLimiter(per_minute=6, burst=2, clock=Clock()))
    assert [hit(c, A).status_code for _ in range(3)] == [401, 401, 429]
    assert hit(c, A).headers["retry-after"] == "10"  # 6 a minute is one token per 10 s
    assert [hit(c, B).status_code for _ in range(2)] == [401, 401]  # untouched by A's use
    assert hit(c, B).status_code == 429


def test_the_health_probe_is_never_limited():
    c = client(IpRateLimiter(per_minute=1, burst=1, clock=Clock()))
    assert all(c.get("/healthz", headers={"X-Forwarded-For": A}).status_code == 200 for _ in range(5))
    assert hit(c, A).status_code == 401 and hit(c, A).status_code == 429


def test_the_trusted_hop_is_counted_from_the_right_so_a_spoofed_left_entry_does_not_change_the_bucket():
    c = client(IpRateLimiter(per_minute=6, burst=1, trusted_hops=1, clock=Clock()))
    assert hit(c, f"203.0.113.1, {A}").status_code == 401
    assert hit(c, f"203.0.113.2, {A}").status_code == 429  # a new spoofed prefix, same real client
    assert hit(c, f"{A}, {B}").status_code == 401  # a different real client (the rightmost entry)


def test_behind_a_load_balancer_two_hops_skip_the_balancers_own_entry():
    c = client(IpRateLimiter(per_minute=6, burst=1, trusted_hops=2, clock=Clock()))
    assert hit(c, f"{A}, 35.0.0.1").status_code == 401
    assert hit(c, f"spoof, {A}, 35.0.0.2").status_code == 429


def test_without_the_header_or_with_too_few_entries_the_socket_peer_is_used():
    c = client(IpRateLimiter(per_minute=6, burst=1, trusted_hops=2, clock=Clock()))
    assert c.post("/v1/ask", json={}).status_code == 401 and c.post("/v1/ask", json={}).status_code == 429  # one bucket for the peer
    assert hit(c, A).status_code == 429  # one entry, two hops: the peer's bucket again, already empty


def test_the_app_takes_its_limits_from_the_owner_config_by_default():
    import dataclasses

    cfg = dataclasses.replace(config(), ip_requests_per_minute=6, ip_burst=2, ip_trusted_hops=1)
    c = TestClient(create_app(SimpleNamespace(config=cfg), verifier=TokenVerifier(legacy_secret=JWT_SECRET)))
    assert [hit(c, A).status_code for _ in range(3)] == [401, 401, 429]


def test_the_default_limits_and_their_validation():
    cfg = config()
    assert (cfg.ip_requests_per_minute, cfg.ip_burst, cfg.ip_trusted_hops) == (60, 30, 1)
    import dataclasses

    from splinter.twin.config import OwnerConfigError

    with pytest.raises(OwnerConfigError):
        dataclasses.replace(cfg, ip_burst=0).validate()
    with pytest.raises(ValueError):
        IpRateLimiter(per_minute=0, burst=1)


def test_a_flood_of_distinct_addresses_does_not_grow_the_table_without_bound(monkeypatch):
    import splinter.twin.ratelimit as rl

    monkeypatch.setattr(rl, "MAX_BUCKETS", 50)
    limiter = IpRateLimiter(per_minute=60, burst=5, clock=Clock())
    for i in range(500):
        limiter.take(f"10.0.{i // 250}.{i % 250}")
    assert len(limiter._buckets) <= 50
