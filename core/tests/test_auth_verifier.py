"""TokenVerifier: Supabase signing keys (ES256/RS256 via JWKS) and the legacy HS256 secret.

Keys are generated per test run; nothing here is a real project key. The JWKS is served by patching
`PyJWKClient.fetch_data`, so PyJWT's own caching and refresh-on-unknown-kid logic runs unchanged.
"""

from __future__ import annotations

import json
import time
import uuid

import pytest

jwt = pytest.importorskip("jwt", reason="needs the `serve` extra")
pytest.importorskip("cryptography", reason="ES256 needs PyJWT[crypto]")

from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, rsa  # noqa: E402
from jwt.algorithms import ECAlgorithm, RSAAlgorithm  # noqa: E402

from splinter.twin.auth import AuthUnavailable, TokenVerifier, Unauthenticated  # noqa: E402

URL = "https://example-ref.supabase.co"  # synthetic project
ISSUER = f"{URL}/auth/v1"
SECRET = "unit-test-legacy-secret-not-real-0123456789"


def claims(**over):
    base = {"aud": "authenticated", "role": "authenticated", "sub": str(uuid.uuid4()), "iss": ISSUER,
            "exp": int(time.time()) + 600, "app_metadata": {"owner_id": "o"}}
    base.update(over)
    return {k: v for k, v in base.items() if v is not None}


def ec_key(kid):
    priv = ec.generate_private_key(ec.SECP256R1())
    jwk = json.loads(ECAlgorithm.to_jwk(priv.public_key()))
    jwk.update(kid=kid, alg="ES256", use="sig")
    return priv, jwk


class JwksServer:
    """Stands in for the JWKS endpoint: the published keys, a fetch counter and an outage switch."""

    def __init__(self, *jwks):
        self.keys, self.fetches, self.down = list(jwks), 0, False

    def fetch(self, client):
        self.fetches += 1
        if self.down:
            raise jwt.PyJWKClientConnectionError("down")
        data = {"keys": list(self.keys)}
        if client.jwk_set_cache is not None:
            client.jwk_set_cache.put(data)
        return data


@pytest.fixture
def jwks(monkeypatch):
    def make(*jwk):
        server = JwksServer(*jwk)
        monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda self: server.fetch(self))
        return server
    return make


def es256(priv, kid, **over):
    return jwt.encode(claims(**over), priv, algorithm="ES256", headers={"kid": kid})


def test_an_es256_token_signed_by_a_published_key_is_accepted_and_the_key_set_is_cached(jwks):
    priv, jwk = ec_key("k1")
    server = jwks(jwk)
    v = TokenVerifier(supabase_url=URL)
    assert v.verify(es256(priv, "k1"))["iss"] == ISSUER
    v.verify(es256(priv, "k1"))
    assert server.fetches == 1


def test_an_rs256_signing_key_is_accepted(jwks):
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(RSAAlgorithm.to_jwk(priv.public_key()))
    jwk.update(kid="r1", alg="RS256", use="sig")
    jwks(jwk)
    token = jwt.encode(claims(), priv, algorithm="RS256", headers={"kid": "r1"})
    assert TokenVerifier(supabase_url=URL).verify(token)["role"] == "authenticated"


def test_a_rotated_key_is_picked_up_by_one_refetch(jwks):
    old, old_jwk = ec_key("old")
    new, new_jwk = ec_key("new")
    server = jwks(old_jwk)
    v = TokenVerifier(supabase_url=URL)
    v.verify(es256(old, "old"))
    server.keys.append(new_jwk)  # Supabase publishes the standby key, then signs with it
    v.verify(es256(new, "new"))
    assert server.fetches == 2


@pytest.mark.parametrize("over", [{"iss": "https://other-ref.supabase.co/auth/v1"}, {"iss": None}, {"aud": "anon"},
                                  {"exp": int(time.time()) - 5}, {"exp": None}])
def test_wrong_or_missing_issuer_audience_or_expiry_is_rejected(jwks, over):
    priv, jwk = ec_key("k1")
    jwks(jwk)
    with pytest.raises(Unauthenticated):
        TokenVerifier(supabase_url=URL).verify(es256(priv, "k1", **over))


def test_a_token_signed_by_an_unpublished_key_is_rejected(jwks):
    _, jwk = ec_key("k1")
    stranger, _ = ec_key("k1")  # same kid, different private key
    jwks(jwk)
    with pytest.raises(Unauthenticated):
        TokenVerifier(supabase_url=URL).verify(es256(stranger, "k1"))


def test_an_unknown_kid_is_rejected(jwks):
    priv, jwk = ec_key("k1")
    jwks(jwk)
    with pytest.raises(Unauthenticated):
        TokenVerifier(supabase_url=URL).verify(es256(priv, "nope"))


def test_hs256_is_refused_when_no_legacy_secret_is_configured_even_if_signed_with_the_public_key(jwks):
    """Algorithm confusion: an attacker HMAC-signs with the published public key as the secret."""
    priv, jwk = ec_key("k1")
    jwks(jwk)
    pem = priv.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    forged = _hmac_token(pem)  # hand-built: PyJWT itself refuses to HMAC-sign with a PEM key
    with pytest.raises(Unauthenticated):
        TokenVerifier(supabase_url=URL).verify(forged)


def _hmac_token(secret_bytes: bytes) -> str:
    import base64
    import hashlib
    import hmac

    def b64(b):
        return base64.urlsafe_b64encode(b).rstrip(b"=").decode()
    head = b64(json.dumps({"alg": "HS256", "typ": "JWT", "kid": "k1"}).encode())
    body = b64(json.dumps(claims()).encode())
    sig = b64(hmac.new(secret_bytes, f"{head}.{body}".encode(), hashlib.sha256).digest())
    return f"{head}.{body}.{sig}"


@pytest.mark.parametrize("alg", ["none", "HS512", "ES384"])
def test_algorithms_outside_the_accepted_set_are_refused(jwks, alg):
    jwks()
    head = {"alg": alg, "typ": "JWT"}
    import base64

    def b64(b):
        return base64.urlsafe_b64encode(b).rstrip(b"=").decode()
    token = f"{b64(json.dumps(head).encode())}.{b64(json.dumps(claims()).encode())}.c2ln"
    with pytest.raises(Unauthenticated):
        TokenVerifier(supabase_url=URL, legacy_secret=SECRET).verify(token)


def test_legacy_hs256_tokens_pass_alongside_signing_keys_during_a_migration(jwks):
    priv, jwk = ec_key("k1")
    server = jwks(jwk)
    v = TokenVerifier(supabase_url=URL, legacy_secret=SECRET)
    assert v.verify(jwt.encode(claims(iss=None), SECRET, algorithm="HS256"))["role"] == "authenticated"
    assert server.fetches == 0  # an HS256 token never touches the JWKS
    v.verify(es256(priv, "k1"))


def test_legacy_only_rejects_a_wrong_secret_and_every_asymmetric_token():
    v = TokenVerifier(legacy_secret=SECRET)
    with pytest.raises(Unauthenticated):
        v.verify(jwt.encode(claims(), "another-secret-also-not-real-0123456789", algorithm="HS256"))
    priv, _ = ec_key("k1")
    with pytest.raises(Unauthenticated):
        v.verify(es256(priv, "k1"))


def test_an_unreachable_jwks_is_reported_as_unavailable_not_as_a_bad_token(jwks):
    priv, jwk = ec_key("k1")
    server = jwks(jwk)
    server.down = True
    with pytest.raises(AuthUnavailable):
        TokenVerifier(supabase_url=URL).verify(es256(priv, "k1"))


def test_garbage_is_rejected():
    with pytest.raises(Unauthenticated):
        TokenVerifier(legacy_secret=SECRET).verify("not.a.jwt")


def test_at_least_one_key_source_is_required():
    with pytest.raises(ValueError):
        TokenVerifier()
