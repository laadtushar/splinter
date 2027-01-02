"""The rating sessions in Postgres (laadtushar/splinter#146), every statement as the caller's own JWT.

A rater's reads and writes go through `as_caller`, so the policies of `20261221000100_rating_sessions.sql` decide what it
sees, and the writes are that migration's two functions. The Owner loads trials and, once the release is recorded, reads
the ratings back. No column holds which reply is real or which arm wrote it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from psycopg import errors
from psycopg.types.json import Jsonb

from ..twin.caller import Caller
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection


class RatingLoadError(ValueError):
    """A load the database refused: something is already loaded, or a Grant is not this Owner's. Nothing was written."""


@dataclass(frozen=True)
class RaterState:
    covariates: bool
    done: int
    total: int
    session_started: bool  # a rating of the next item's session is already saved
    sessions: int  # the rater's number of sittings
    item: dict | None  # the next unrated item: blind fields only
    seen_item: dict | None = None  # a saved topic trial whose recognition question is unanswered: it comes before `item`
    closed: bool = False  # the closing question is answered


class PostgresRatingStore:
    def __init__(self, conn: Connection, owner_id: str):
        self.conn, self.owner_id = conn, owner_id

    def _own(self, caller: Caller) -> None:
        if caller.owner_id != self.owner_id:
            raise PermissionError("caller belongs to a different Owner than this store")

    # --- the rater -----------------------------------------------------------------------------------------------

    def state(self, caller: Caller) -> RaterState | str:
        """'grant_inactive', 'not_assigned', or where this rater is."""
        self._own(caller)
        with as_caller(self.conn, caller):
            (active,) = self.conn.execute("select access.active_grant_kind() is not null").fetchone()
            if not active:
                return "grant_inactive"
            rater = self.conn.execute("select covariates_at is not null from twin.rating_rater where grant_id = %s", [caller.grant_id]).fetchone()
            if rater is None:
                return "not_assigned"
            (done, total, sessions) = self.conn.execute(
                "select count(p.item_id), count(*), coalesce(max(i.session), 0) from twin.rating_item i left join twin.rating_response p using (owner_id, item_id)"
                " where i.grant_id = %s", [caller.grant_id]).fetchone()
            row = self.conn.execute(
                "select i.item_id, i.kind, i.session, i.question, i.prompt, i.left_text, i.right_text, i.options from twin.rating_item i"
                " where i.grant_id = %s and not exists (select 1 from twin.rating_response p where p.owner_id = i.owner_id and p.item_id = i.item_id)"
                " order by i.seq limit 1", [caller.grant_id]).fetchone()
            pending = self.conn.execute(
                "select i.item_id, i.session, i.prompt, i.left_text, i.right_text from twin.rating_item i"
                " where i.grant_id = %s and i.item_id = twin.seen_pending(i.owner_id, i.rater_id)", [caller.grant_id]).fetchone()
            seen_item = dict(zip(("id", "session", "prompt", "left", "right"), pending)) if pending else None
            (closed,) = self.conn.execute("select exists (select 1 from twin.rating_closing c join twin.rating_rater r using (owner_id, rater_id)"
                                          " where r.grant_id = %s)", [caller.grant_id]).fetchone()
            item, started = None, False
            if row:
                item_id, kind, session, question, prompt, left, right, options = row
                item = {"id": item_id, "kind": kind, "session": session, "prompt": prompt}
                item |= {"question": question, "left": left, "right": right} if kind == "trial" else {"options": options}
                (started,) = self.conn.execute(
                    "select exists (select 1 from twin.rating_item i join twin.rating_response p using (owner_id, item_id)"
                    " where i.grant_id = %s and i.session = %s)", [caller.grant_id, session]).fetchone()
        return RaterState(rater[0], done, total, started, sessions, item, seen_item, closed)

    def notice_agreed(self, caller: Caller, version: str) -> bool | None:
        """None when the caller holds no active Grant; else whether this version of the rating notice was agreed to."""
        self._own(caller)
        with as_caller(self.conn, caller):
            (active, agreed) = self.conn.execute(
                "select access.active_grant_kind() is not null, exists (select 1 from access.consent_record where grant_id = %s"
                " and kind = 'rating' and event = 'agreed' and notice_version = %s)", [caller.grant_id, version]).fetchone()
        return agreed if active else None

    def agree_notice(self, caller: Caller, *, scope_version: str, notice_version: str, language: str, purpose: str) -> None:
        """The rater's `agreed` consent record of the rating notice."""
        self._own(caller)
        with as_caller(self.conn, caller):
            self.conn.execute(
                "insert into access.consent_record (owner_id, grant_id, kind, scope_version, notice_version, language, purpose, event)"
                " values (%s, %s, 'rating', %s, %s, %s, %s, 'agreed')",
                [self.owner_id, caller.grant_id, scope_version, notice_version, language, purpose])

    def released(self, caller: Caller) -> bool:
        """True once this Owner's ratings are released: nothing more is saved."""
        self._own(caller)
        with as_caller(self.conn, caller):
            (released,) = self.conn.execute("select twin.rating_closed()").fetchone()
        return released

    def covariates(self, caller: Caller, texting: int, familiarity: int) -> str:
        self._own(caller)
        with as_caller(self.conn, caller):
            (code,) = self.conn.execute("select twin.record_covariates(%s, %s)", [texting, familiarity]).fetchone()
        return code

    def rate(self, caller: Caller, item_id: str, choice: str | None, confidence: int | None, ranking: list[str] | None) -> str:
        self._own(caller)
        with as_caller(self.conn, caller):
            (code,) = self.conn.execute("select twin.record_rating(%s, %s, %s, %s)",
                                        [item_id, choice, confidence, None if ranking is None else Jsonb(ranking)]).fetchone()
        return code

    def seen(self, caller: Caller, item_id: str, seen: str) -> str:
        self._own(caller)
        with as_caller(self.conn, caller):
            (code,) = self.conn.execute("select twin.record_seen(%s, %s)", [item_id, seen]).fetchone()
        return code

    def closing(self, caller: Caller, looked_up: bool, remembered: str | None) -> str:
        self._own(caller)
        with as_caller(self.conn, caller):
            (code,) = self.conn.execute("select twin.record_closing(%s, %s)", [looked_up, remembered]).fetchone()
        return code

    # --- the Owner -----------------------------------------------------------------------------------------------

    def load(self, caller: Caller, raters: Sequence[dict], items: Sequence[dict]) -> None:
        """All or nothing. A rater or item already loaded is a unique violation: nothing is overwritten."""
        self._own(caller)
        try:
            with as_caller(self.conn, caller):
                for r in raters:
                    self.conn.execute("insert into twin.rating_rater (owner_id, rater_id, grant_id, rater_group, key_sha256) values (%s, %s, %s, %s, %s)",
                                      [self.owner_id, r["rater_id"], r["grant_id"], r["group"], r["key_sha256"]])
                with self.conn.cursor() as cur:
                    cur.executemany(
                        "insert into twin.rating_item (owner_id, item_id, rater_id, grant_id, seq, kind, session, question, prompt, left_text,"
                        " right_text, options) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                        [[self.owner_id, i["item_id"], i["rater_id"], i["grant_id"], i["seq"], i["kind"], i["session"], i.get("question"),
                          i["prompt"], i.get("left"), i.get("right"), Jsonb(i["options"]) if "options" in i else None] for i in items])
        except errors.UniqueViolation:
            raise RatingLoadError("a rater, a Grant or an item is already loaded; nothing was written (a load never overwrites)") from None
        except errors.InsufficientPrivilege:
            raise RatingLoadError("an assigned Grant was withdrawn; nothing was written") from None
        except errors.ForeignKeyViolation:
            raise RatingLoadError("an assigned Grant is not a Grant of this Owner, or its kind is not the file's rater group (a stranger's file needs a "
                                  "rating-only Grant, a Grantee's file a Grantee's Grant); nothing was written") from None

    def progress(self, caller: Caller) -> list[dict]:
        self._own(caller)
        with as_caller(self.conn, caller):
            found = self.conn.execute("select rater_id, rater_group, done, total, covariates from twin.rating_progress()").fetchall()
        return [{"rater_id": r[0], "group": r[1], "done": r[2], "total": r[3], "covariates": r[4]} for r in found]

    def release(self, caller: Caller, analysis_commit: str) -> str:
        """Record the analysis commit (once); returns the commit that is on record."""
        self._own(caller)
        with as_caller(self.conn, caller):
            self.conn.execute("insert into twin.rating_release (owner_id, analysis_commit) values (%s, %s) on conflict (owner_id) do nothing",
                              [self.owner_id, analysis_commit])
            (on_record,) = self.conn.execute("select analysis_commit from twin.rating_release where owner_id = %s", [self.owner_id]).fetchone()
        return on_record

    def export(self, caller: Caller) -> tuple[str, list[dict], list[dict]] | None:
        """(analysis commit, rating rows in rating_score's format, covariate rows), or None before the release."""
        self._own(caller)
        with as_caller(self.conn, caller):
            released = self.conn.execute("select analysis_commit from twin.rating_release where owner_id = %s", [self.owner_id]).fetchone()
            if released is None:
                return None
            found = self.conn.execute(
                "select i.rater_id, i.kind, i.item_id, p.choice, p.confidence, p.ranking, i.question, p.seen from twin.rating_response p"
                " join twin.rating_item i using (owner_id, item_id) where p.owner_id = %s order by i.rater_id, i.seq", [self.owner_id]).fetchall()
            answered = self.conn.execute(
                "select r.rater_id, r.texting_frequency, r.ai_familiarity, c.looked_up, c.remembered from twin.rating_rater r"
                " left join twin.rating_closing c using (owner_id, rater_id) where r.owner_id = %s and r.covariates_at is not null order by r.rater_id", [self.owner_id]).fetchall()
        ratings = [{"rater_id": rid, "trial_id": iid, "choice": choice, "confidence": conf} | ({"seen": seen} if question == "writing" else {})
                   if kind == "trial" else {"rater_id": rid, "pool_id": iid, "ranking": ranking}
                   for rid, kind, iid, choice, conf, ranking, question, seen in found]
        return released[0], ratings, [{"rater_id": r[0], "texting_frequency": r[1], "ai_familiarity": r[2], "looked_up": r[3], "remembered": r[4]} for r in answered]
