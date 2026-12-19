"""Per-IP request limit for the HTTP app (spec #65 §12 item 10: "a per-IP rate limit at the edge").

A token bucket per client IP: `burst` tokens, refilled at `per_minute / 60` a second; a request takes one;
with none left the answer is 429 with `Retry-After` (whole seconds until a token is back). `/healthz` is
never limited (the platform's probes must not be turned away).

Known limits, accepted for v0:
* The buckets live in this process. The service is one instance per Owner that scales to zero, so a
  cold start forgets them and, if Cloud Run runs several instances at once, each keeps its own count:
  the effective limit is `per_minute` times the instance count. This is abuse damping for a few invited
  friends, not an exact quota; the exact caps are the per-Grantee and per-Owner daily turns (`ask.py`).
* The client IP is only as honest as the proxy chain. Cloud Run appends the address it saw to
  `X-Forwarded-For`, so the header reads `[client-supplied, ...,] CLIENT_IP[, PROXY_IP ...]`: everything left of
  the proxies' own entries is attacker-controlled. `trusted_hops` is how many entries at the right end
  were added by infrastructure we trust; the client is the entry that many places from the right
  (`X-Forwarded-For: spoofed, 203.0.113.9` with 1 hop gives 203.0.113.9, and a spoofed value to the left of it
  is ignored). Default 1: the service is reached through the Cloud Run URL, where Google's front end adds the
  one trusted entry. Behind a Google external load balancer the header ends `CLIENT_IP, LOAD_BALANCER_IP`
  (https://cloud.google.com/load-balancing/docs/https#x-forwarded-for_header), so set `ip_trusted_hops = 2`.
  With fewer entries than hops (or no header, as in local runs) the socket peer is used.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

from starlette.requests import Request
from starlette.responses import JSONResponse

EXEMPT_PATHS = frozenset({"/healthz"})
MAX_BUCKETS = 10_000  # a flood of distinct addresses cannot grow memory without bound


class IpRateLimiter:
    def __init__(self, *, per_minute: int, burst: int, trusted_hops: int = 1, clock: Callable[[], float] = time.monotonic):
        if per_minute < 1 or burst < 1 or trusted_hops < 1:
            raise ValueError("per_minute, burst and trusted_hops must be at least 1")
        self.rate, self.burst, self.hops, self._clock = per_minute / 60.0, float(burst), trusted_hops, clock
        self._buckets: dict[str, tuple[float, float]] = {}  # ip -> (tokens, last refill time)

    def client_ip(self, request: Request) -> str:
        hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
        if len(hops) >= self.hops:
            return hops[-self.hops]
        return request.client.host if request.client else "unknown"

    def take(self, ip: str) -> float:
        """0.0 when the request may go ahead, else the seconds until a token is back."""
        now = self._clock()
        tokens, last = self._buckets.get(ip, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        if len(self._buckets) >= MAX_BUCKETS and ip not in self._buckets:
            self._evict(now)
        if tokens >= 1.0:
            self._buckets[ip] = (tokens - 1.0, now)
            return 0.0
        self._buckets[ip] = (tokens, now)
        return (1.0 - tokens) / self.rate

    def _evict(self, now: float) -> None:
        """Drop buckets that have refilled completely: forgetting them changes nothing."""
        full_after = self.burst / self.rate
        for ip in [k for k, (_, last) in self._buckets.items() if now - last >= full_after]:
            del self._buckets[ip]
        if len(self._buckets) >= MAX_BUCKETS:  # all active: drop the oldest half rather than refuse to count
            for ip in sorted(self._buckets, key=lambda k: self._buckets[k][1])[: MAX_BUCKETS // 2]:
                del self._buckets[ip]

    async def middleware(self, request: Request, call_next):
        if request.url.path in EXEMPT_PATHS:
            return await call_next(request)
        wait = self.take(self.client_ip(request))
        if wait:
            return JSONResponse({"error": "rate_limited"}, status_code=429, headers={"Retry-After": str(max(1, math.ceil(wait)))})
        return await call_next(request)
