"""The friends' rating sessions (laadtushar/splinter#146), behind `/v1/rating/*`.

A rater holds a Grant: a Grantee's, or a stranger's rating-only one (`access.grant.kind`, preregistration H8). The sign-in
is the chat's. The chat's notice does not name rating answers, so before anything else every rater gets the rating notice
(`templates/rating_notice.txt`; its version is the hash of the text as shown, so a changed text or date is agreed to again), and nothing is saved until
the agreement is recorded as a consent record. The Owner's token is `GranteeOnly` (HTTP 403 `forbidden`)
before anything is read. A response holds the next unrated item and counts, never an arm, a real side or a score; a
saved rating cannot be changed, and once the ratings are released no answer is taken (`rating_closed`) and a rater who has
not finished is told so (`closed`) instead of being shown anything to answer. Which item is next, and what may be saved, is decided in the database
(`supabase/migrations/20261221000100_rating_sessions.sql`), as the rater's own JWT.
"""

from __future__ import annotations

import hashlib

from ..store.database import Database
from .caller import Caller, GrantCaller
from .config import OwnerConfig, long_date
from .errors import GranteeOnly, GrantInactive, RatingRefused
from .notice import Notice
from .prompts import fill, templates_for
from .seams import PromptTemplates
from .telemetry import log_event

PURPOSE = "rating: blind rating of replies, and study use of the saved answers"

_REFUSED = {"not_assigned": 404, "not_found": 404, "already_rated": 409, "already_answered": 409, "covariates_first": 409,
            "out_of_order": 409, "seen_first": 409, "notice_first": 409, "rating_closed": 409, "invalid": 422}


class RatingService:
    def __init__(self, database: Database, config: OwnerConfig, templates: PromptTemplates | None = None):
        self.database, self.config, self.owner_id = database, config, config.owner_id
        template = (templates or templates_for(config)).get(self.owner_id, "rating_notice")
        text = fill(template, config, contact=config.contact_email, study_ends=long_date(config.study_ends))
        self.notice = Notice(f"rating-{hashlib.sha256(text.encode()).hexdigest()[:12]}", template.language, text)

    def _run(self, caller: Caller, write=None, agree: str | None = None) -> dict:
        if not isinstance(caller, GrantCaller):
            raise GranteeOnly("rating is a rater's")
        with self.database.session() as conn:
            store = self.database.rating_store(conn, self.owner_id)
            agreed = store.notice_agreed(caller, self.notice.version)
            released = store.released(caller)
            # an active rater who has not agreed; after the release there is nothing left to agree to, so no record is written
            if agreed is False and (write is not None or not released):
                if write is not None:
                    raise RatingRefused("notice_first", _REFUSED["notice_first"])
                if agree != self.notice.version:  # the first visit, or agreement to an older text
                    return {"state": "notice", "notice": {"version": self.notice.version, "language": self.notice.language,
                                                          "text": self.notice.text}}
                store.agree_notice(caller, scope_version=self.config.consent_scope_version, notice_version=self.notice.version,
                                   language=self.notice.language, purpose=PURPOSE)
                log_event("consent_agreed", grant_id=caller.grant_id, notice_version=self.notice.version)
            if write is not None:
                code = write(store)
                if code == "grant_inactive":
                    raise GrantInactive(caller.grant_id)
                if code != "recorded":
                    raise RatingRefused(code, _REFUSED.get(code, 422))
            state = store.state(caller)
        if state == "grant_inactive":
            raise GrantInactive(caller.grant_id)
        if released and (state == "not_assigned" or not state.closed):  # not finished: say so now, not after one more answer
            return {"state": "closed"}
        if state == "not_assigned":
            return {"state": "not_assigned"}
        if not state.covariates:
            return {"state": "covariates"}
        if state.seen_item is not None:
            return {"state": "seen", "done": state.done, "total": state.total, "item": state.seen_item}
        if state.item is None and state.total and not state.closed:
            return {"state": "closing", "done": state.done, "total": state.total}
        if state.item is None:
            return {"state": "done", "done": state.done, "total": state.total}
        return {"state": "item", "done": state.done, "total": state.total, "session_started": state.session_started,
                "sessions": state.sessions, "item": state.item}

    def next(self, caller: Caller) -> dict:
        return self._run(caller)

    def agree(self, caller: Caller, version: str) -> dict:
        return self._run(caller, agree=version)

    def covariates(self, caller: Caller, texting: int, familiarity: int) -> dict:
        return self._run(caller, lambda store: store.covariates(caller, texting, familiarity))

    def answer(self, caller: Caller, item_id: str, choice: str | None, confidence: int | None, ranking: list[str] | None) -> dict:
        out = self._run(caller, lambda store: store.rate(caller, item_id, choice, confidence, ranking))
        log_event("rating_saved", grant_id=caller.grant_id)  # never the choice
        return out

    def seen(self, caller: Caller, item_id: str, seen: str) -> dict:
        return self._run(caller, lambda store: store.seen(caller, item_id, seen))

    def closing(self, caller: Caller, looked_up: bool, remembered: str | None) -> dict:
        return self._run(caller, lambda store: store.closing(caller, looked_up, remembered))


def _scale(value: object, top: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= top:
        raise ValueError("scale")
    return value


def parse_agreement(body: object) -> str:
    if not isinstance(body, dict) or not isinstance(body.get("version"), str):
        raise ValueError("version")
    return body["version"]


def parse_covariates(body: object) -> tuple[int, int]:
    if not isinstance(body, dict):
        raise ValueError("body")
    return _scale(body.get("texting_frequency"), 7), _scale(body.get("ai_familiarity"), 7)


def _item_id(body: object) -> str:
    if not isinstance(body, dict) or not isinstance(body.get("id"), str) or not 0 < len(body["id"]) <= 60:
        raise ValueError("id")
    return body["id"]


def parse_seen(body: object) -> tuple[str, str]:
    item_id = _item_id(body)
    if body.get("seen") not in ("yes", "no", "unsure"):
        raise ValueError("seen")
    return item_id, body["seen"]


def parse_closing(body: object) -> tuple[bool, str | None]:
    """(looked_up, remembered). Only a Grantee is asked the second; who must send it and who may not is the database's to say."""
    if not isinstance(body, dict) or not isinstance(body.get("looked_up"), bool):
        raise ValueError("looked_up")
    if body.get("remembered") not in (None, "never", "few", "half", "most"):
        raise ValueError("remembered")
    return body["looked_up"], body.get("remembered")


def parse_answer(body: object) -> tuple[str, str | None, int | None, list[str] | None]:
    """(item id, choice, confidence, ranking): a trial has the first two and a confidence, a pool a ranking."""
    item_id = _item_id(body)
    ranking = body.get("ranking")
    if ranking is not None:
        if "choice" in body or "confidence" in body or not isinstance(ranking, list) or not all(isinstance(o, str) for o in ranking):
            raise ValueError("ranking")
        return item_id, None, None, ranking
    choice = body.get("choice")
    if choice not in ("left", "right"):
        raise ValueError("choice")
    return item_id, choice, _scale(body.get("confidence"), 5), None
