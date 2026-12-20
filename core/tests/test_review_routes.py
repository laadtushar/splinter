"""Spec §12 item 13: the review queue cannot export text. The app mounts a fixed, known set of `/v1/review/*` routes, each a
POST that answers with the queue's own fields; there is no bulk, export, download or listing route."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")

from splinter.twin.app import create_app  # noqa: E402
from splinter.twin.auth import TokenVerifier  # noqa: E402

from twin_ask_fixtures import JWT_SECRET, config  # noqa: E402

KNOWN_REVIEW_ROUTES = {"/v1/review/queue", "/v1/review/pair", "/v1/review/pick", "/v1/review/rewrite",
                       "/v1/review/vignette", "/v1/review/decision"}


def mounted(review):
    service = MagicMock()
    service.config = config()
    app = create_app(service, verifier=TokenVerifier(legacy_secret=JWT_SECRET), review=review)
    return {r.path: sorted(r.methods - {"HEAD", "OPTIONS"}) for r in app.routes}


def test_the_review_routes_are_exactly_the_known_set_and_all_post_only():
    routes = mounted(MagicMock())
    review = {p: m for p, m in routes.items() if p.startswith("/v1/review")}
    assert set(review) == KNOWN_REVIEW_ROUTES
    assert all(m == ["POST"] for m in review.values())  # nothing a browser link or <a download> can fetch
    assert not [p for p in routes if any(w in p for w in ("export", "download", "dump", "bulk", "all"))]


def test_without_a_review_service_no_review_route_is_mounted():
    assert not [p for p in mounted(None) if p.startswith("/v1/review")]
