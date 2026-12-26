"""Owner alert mail (S5): an injected `Mailer`, and Resend's HTTP API behind it.

Resend: `POST https://api.resend.com/emails`, `Authorization: Bearer <key>`, JSON body
`{from, to: [..], subject, text}`, and an optional `Idempotency-Key` header (unique per request, kept 24
hours, at most 256 characters) so a retried send is not delivered twice
(https://resend.com/docs/api-reference/emails/send-email, read 2026-12-19) [Certain].

The key is handed in by `serve.py` from the environment; it is never logged, put in an exception or
repr'd here. Alert mail says the level, the month and the spend; a withdrawal notice says the Grant id and the date.
Neither holds conversation text.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Protocol

RESEND_URL = "https://api.resend.com/emails"
Opener = Callable[[urllib.request.Request, float], "object"]


class MailError(RuntimeError):
    """A send failed. The message never holds the key, the address or the body."""


class Mailer(Protocol):
    def send(self, *, to: str, subject: str, text: str, idempotency_key: str) -> None: ...


class ResendMailer:
    def __init__(self, api_key: str, sender: str, *, opener: Opener | None = None, timeout: float = 10.0, url: str = RESEND_URL):
        if not api_key or not sender:
            raise ValueError("a Resend API key and a sender address are both needed")
        self._key, self.sender, self.timeout, self.url = api_key, sender, timeout, url
        self._open = opener or (lambda req, t: urllib.request.urlopen(req, timeout=t))

    def __repr__(self) -> str:
        return f"ResendMailer(sender={self.sender!r})"  # never the key

    def send(self, *, to: str, subject: str, text: str, idempotency_key: str) -> None:
        body = json.dumps({"from": self.sender, "to": [to], "subject": subject, "text": text}).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, method="POST", headers={
            "Authorization": f"Bearer {self._key}", "Content-Type": "application/json", "Idempotency-Key": idempotency_key[:256]})
        try:
            with self._open(req, self.timeout) as resp:
                status = getattr(resp, "status", 200)
        except urllib.error.HTTPError as e:
            raise MailError(f"Resend answered HTTP {e.code}") from None
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise MailError(f"Resend unreachable: {type(e).__name__}") from None
        if not 200 <= status < 300:
            raise MailError(f"Resend answered HTTP {status}")


def mailer_from_env(env: Mapping[str, str], *, friend_chat: bool) -> ResendMailer | None:
    """The alert mailer, failing closed like the Vault index: `none` is the deliberate opt-out."""
    key, sender = env.get("RESEND_API_KEY"), env.get("SPLINTER_ALERT_FROM")
    if sender == "none":
        if key:
            raise RuntimeError("SPLINTER_ALERT_FROM is 'none': unset RESEND_API_KEY")
        return None
    if bool(key) != bool(sender):
        raise RuntimeError("set both RESEND_API_KEY and SPLINTER_ALERT_FROM")
    if not key:
        if friend_chat:
            raise RuntimeError("friend chat is on (SPLINTER_FROZEN_MANIFEST is set): set RESEND_API_KEY and "
                               "SPLINTER_ALERT_FROM, or SPLINTER_ALERT_FROM=none to run without budget alerts and withdrawal mails on purpose")
        return None
    return ResendMailer(key, sender)
