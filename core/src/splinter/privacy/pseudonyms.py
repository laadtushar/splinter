from __future__ import annotations

import base64
import hashlib
import hmac
import unicodedata


def normalise_name(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class Pseudonymiser:
    """Stable Pseudonym per identity, keyed so the mapping cannot be recomputed without the key.

    The same key must be used for the whole life of an Owner's data, or Pseudonyms change."""

    def __init__(self, key: bytes):
        if len(key) < 16:
            raise ValueError("pseudonym key must be at least 16 bytes")
        self._key = key

    def for_identity(self, identity: str) -> str:
        digest = hmac.new(self._key, identity.encode("utf-8"), hashlib.sha256).digest()
        return "Person-" + base64.b32encode(digest[:5]).decode("ascii").lower()
