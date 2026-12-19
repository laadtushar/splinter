"""Builders for the S1 tests: a fake Anthropic client, a stub expander, Supabase-style JWTs and an app."""

from __future__ import annotations

import time
import uuid
from types import SimpleNamespace

from splinter.twin.config import OwnerConfig
from twin_fixtures import CONFIG_DIR, OWNER_A

JWT_SECRET = "unit-test-signing-secret-not-real-0123456789"  # synthetic; signs only test tokens


def config(owner_id: str = OWNER_A) -> OwnerConfig:
    return OwnerConfig.load(owner_id, config_dir=CONFIG_DIR)


def token(secret: str = JWT_SECRET, *, owner_id: str | None = OWNER_A, grant_id: str | None = None, role: str = "authenticated",
          aud: str = "authenticated", exp_in: int = 3600) -> str:
    import jwt

    meta = {k: v for k, v in (("owner_id", owner_id), ("grant_id", grant_id)) if v}
    return jwt.encode({"aud": aud, "role": role, "sub": str(uuid.uuid4()), "exp": int(time.time()) + exp_in,
                       "app_metadata": meta}, secret, algorithm="HS256")


def bearer(**kw) -> dict:
    return {"Authorization": f"Bearer {token(**kw)}"}


class StubExpander:
    """Maps a query to fixed English search words; records what it was asked."""

    def __init__(self, mapping: dict[str, str] | None = None):
        from splinter.twin.expand import Expansion

        self.mapping, self.calls, self._cls = mapping or {}, [], Expansion

    def expand(self, query: str):
        self.calls.append(query)
        return self._cls(self.mapping.get(query, ""))


def _response(text: str, *, usage: dict):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                           usage=SimpleNamespace(**usage))


class FakeAnthropic:
    """`client.messages.create(**kw)`: answers by model id, records every call, never touches the network."""

    def __init__(self, *, expansion: str = "dentist appointment thursday", reply: str = "synthetic reply",
                 gen_usage: dict | None = None, exp_usage: dict | None = None):
        self.calls: list[dict] = []
        self.expansion, self.reply = expansion, reply
        self.gen_usage = gen_usage or dict(input_tokens=1000, cache_read_input_tokens=4000, cache_creation_input_tokens=500, output_tokens=200)
        self.exp_usage = exp_usage or dict(input_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0, output_tokens=20)
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        if kw["model"] == "claude-haiku-5-5":
            return _response(self.expansion, usage=self.exp_usage)
        return _response(self.reply, usage=self.gen_usage)
