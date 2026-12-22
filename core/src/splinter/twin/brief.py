"""The Self-model brief at run time: load a sealed brief, decide whether it applies, and name its hash for the turn.

The brief is the registered input of arms A1 and A1o ("Persona prompt (Self-model brief), no retrieval") and of the full Twin
(`preregistration-draft.md` §2 arm table: A3 and A3o carry it). It is built once, before the freeze replays, by
`python -m splinter.eval.self_model_brief build` from the Owner's own pre-T text and answers only, and sealed by the
sha256 of its text. This module is the one place the Twin and the A1 backend read it, so both put the same text in
the same place:

    brief = load_brief(path, expect_sha256)                 # refuses a file that does not hash to the published sha256
    brief = brief_for(brief, as_of)                         # None when the turn is As-of before the brief's cutoff
    blocks = system_blocks(template, cfg, style_text, brief_text=render_brief(brief, templates.get(owner, "brief"), cfg) if brief else None)
    params = with_brief_params(gen.params, configured, brief)   # what the turn records beside `template_sha`

**As-of.** The brief holds nothing dated at or after its cutoff T (the first day of the frozen manifest's month T). A turn
As-of before T would be answered with text written after it, so `brief_for` returns None there and the turn records a
null hash. Every frozen replay item is dated at or after T, so none loses the brief.

**Not a fact source.** The text describes dispositions and manner. The wrapper template (`templates/brief.txt`) tells the
model so, and the claim check still needs a Record for every fact, so the brief cannot make a reply assert what no Record
supports.

Standard library only; nothing here is logged.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ENV_PATH = "SPLINTER_SELF_MODEL_BRIEF"
ENV_SHA = "SPLINTER_SELF_MODEL_BRIEF_SHA256"
PARAM_KEY = "self_model_brief_sha256"  # the key a turn's `params` carries; the value is None when no brief applied
META_SUFFIX = ".meta.json"
FORMAT = 1
_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_HEX = set("0123456789abcdef")


class BriefError(ValueError):
    """A brief that cannot be used: unsealed, altered, unreadable or malformed. Never carries the brief's text."""


@dataclass(frozen=True)
class SelfModelBrief:
    text: str
    sha256: str  # sha256 of `text` as UTF-8: the published, sealed value
    t: str  # the cutoff month "YYYY-MM": nothing in the text is dated at or after its first instant

    @property
    def cutoff(self) -> datetime:
        return t_instant(self.t)

    def applies_to(self, as_of: datetime) -> bool:
        if as_of.tzinfo is None:  # the store's timestamps are UTC
            as_of = as_of.replace(tzinfo=timezone.utc)
        return as_of >= self.cutoff


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and not set(value) - _HEX


def t_instant(t: str) -> datetime:
    """The first instant (UTC) of month `t` ("YYYY-MM"): T as the Records' dates are compared to it."""
    if not isinstance(t, str) or not _MONTH.match(t):
        raise BriefError("the brief's cutoff must be a month YYYY-MM")
    return datetime(int(t[:4]), int(t[5:]), 1, tzinfo=timezone.utc)


def meta_path(path: Path) -> Path:
    return path.with_name(path.name + META_SUFFIX)


def load_brief(path: str | os.PathLike, expect_sha256: str) -> SelfModelBrief:
    """The sealed brief at `path`, which must hash to `expect_sha256` (the value in the freeze addendum). Refused when the
    file or its meta file is missing or readable by anyone but its owner, the hash differs, or the meta file disagrees."""
    path = Path(path)
    if not is_sha256(expect_sha256):
        raise BriefError("the published brief sha256 (64 lower-case hex characters, from the freeze addendum) is required")
    try:
        if os.name == "posix" and stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise BriefError("the brief file is readable by others: it must be mode 600")
        text = path.read_text(encoding="utf-8")
        meta = json.loads(meta_path(path).read_text(encoding="utf-8"))
    except BriefError:
        raise
    except (OSError, ValueError) as e:
        raise BriefError(f"the brief or its meta file cannot be read ({type(e).__name__})") from None
    got = text_sha256(text)
    if got != expect_sha256:
        raise BriefError("the brief does not hash to the published sha256: it was changed, or is another brief")
    if not isinstance(meta, Mapping) or meta.get("format") != FORMAT or meta.get("brief_sha256") != got:
        raise BriefError("the brief's meta file does not describe this text")
    t_instant(meta.get("t"))  # a malformed cutoff is refused here, not at the first turn
    if not text.strip():
        raise BriefError("the brief is empty")
    return SelfModelBrief(text, got, meta["t"])


def brief_from_env(environ: Mapping[str, str]) -> SelfModelBrief | None:
    """The brief a service is configured with, or None when `SPLINTER_SELF_MODEL_BRIEF` is unset. Set without its sha256,
    or set to a file that does not match it, the service does not start (a wrong brief is never served quietly)."""
    path = environ.get(ENV_PATH)
    if not path:
        return None
    return load_brief(path, environ.get(ENV_SHA, ""))


def brief_for(brief: SelfModelBrief | None, as_of: datetime) -> SelfModelBrief | None:
    """The brief this turn may carry: None when there is none, or when the turn is As-of before the brief's cutoff."""
    return brief if brief is not None and brief.applies_to(as_of) else None


def with_brief_params(params: Mapping, configured: SelfModelBrief | None, used: SelfModelBrief | None) -> dict:
    """A turn's `params` with the brief's hash beside it (`template_sha`'s neighbour). Unchanged when no brief is configured,
    so a service without one writes what it always wrote; with one configured the key is always present, null when the
    turn's As-of fell before the cutoff."""
    out = dict(params)
    if configured is not None:
        out[PARAM_KEY] = used.sha256 if used is not None else None
    return out
