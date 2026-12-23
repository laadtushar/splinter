"""The one place the core opens a database connection (S1 acceptance 5).

`Database.session()` yields a connection for one request; `owner_stores` builds the two stores on
it. Per-request connections suit a service that scales to zero (spec §10); a pool is a later
change behind this class. The URL is a secret and is never logged. Connecting gives up after `CONNECT_SECONDS`; with
`statement_seconds` (the live service) Postgres also stops a statement that runs longer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import psycopg

from .access import PostgresAccessStore
from .budget import PostgresBudgetStore
from .feedback_export import PostgresFeedbackExportReader
from .leak_counts import read_leak_flags
from .postgres import PostgresRecordStore
from .owner_grants import PostgresOwnerGrants
from .rating import PostgresRatingStore
from .review import PostgresReviewStore
from .training_export import PostgresTrainingExportReader
from .twin_log import PostgresTwinStore
from .withdrawals import read_withdrawals

if TYPE_CHECKING:
    from psycopg import Connection


CONNECT_SECONDS = 10


class Database:
    def __init__(self, dsn: str | None = None, *, connect: Callable[[], Connection] | None = None, statement_seconds: float | None = None):
        if (dsn is None) == (connect is None):
            raise ValueError("pass exactly one of dsn or connect")
        self._connect = connect or (lambda: psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_SECONDS))
        self.statement_seconds = statement_seconds

    @contextmanager
    def session(self) -> Iterator[Connection]:
        conn = self._connect()
        try:
            if self.statement_seconds is not None:  # set here, not as a start-up option, which a pooler may refuse
                conn.execute("select set_config('statement_timeout', %s, false)", [f"{int(self.statement_seconds * 1000)}ms"])
            yield conn
        finally:
            conn.close()

    @staticmethod
    def owner_stores(conn: Connection, owner_id: str, embedder, frozen=None) -> tuple[PostgresRecordStore, PostgresTwinStore]:
        return PostgresRecordStore(conn, owner_id, embedder=embedder, frozen=frozen), PostgresTwinStore(conn, owner_id)

    @staticmethod
    def access_store(conn: Connection, owner_id: str) -> PostgresAccessStore:
        return PostgresAccessStore(conn, owner_id)

    @staticmethod
    def twin_store(conn: Connection, owner_id: str) -> PostgresTwinStore:
        """The turn log alone (no Record store, no embedder): for requests that read or write no Records."""
        return PostgresTwinStore(conn, owner_id)

    @staticmethod
    def budget_store(conn: Connection, owner_id: str) -> PostgresBudgetStore:
        return PostgresBudgetStore(conn, owner_id)

    @staticmethod
    def review_store(conn: Connection, owner_id: str) -> PostgresReviewStore:
        """The Owner's review queue (S7): candidates, pick, rewrite and decision events."""
        return PostgresReviewStore(conn, owner_id)

    @staticmethod
    def owner_grants(conn: Connection, owner_id: str) -> PostgresOwnerGrants:
        """The Owner's Grant page (S4): list, revoke, narrow, as the Owner's own JWT."""
        return PostgresOwnerGrants(conn, owner_id)

    @staticmethod
    def rating_store(conn: Connection, owner_id: str) -> PostgresRatingStore:
        """The rating sessions (#146): a rater's own trials and ratings; the Owner's load and export."""
        return PostgresRatingStore(conn, owner_id)

    @staticmethod
    def withdrawals(conn: Connection, owner_id: str, caller: Caller) -> list[tuple[str, int, int, int]]:
        """One (Grant kind, erased conversations, turns, feedback) per rater who withdrew (`splinter.eval.data_counts`)."""
        return read_withdrawals(conn, owner_id, caller)

    @staticmethod
    def leak_flags(conn: Connection, owner_id: str, caller: Caller) -> list[tuple[str | None, list[tuple[str, str]]]]:
        """One (Grant id or None, flags) per counted chat turn (`splinter.eval.data_counts`)."""
        return read_leak_flags(conn, owner_id, caller)

    @staticmethod
    def feedback_export_reader(conn: Connection, owner_id: str) -> PostgresFeedbackExportReader:
        """The preference export's read-only source (`splinter.feedback.export`)."""
        return PostgresFeedbackExportReader(conn, owner_id)

    @staticmethod
    def training_export_reader(conn: Connection, owner_id: str) -> PostgresTrainingExportReader:
        """The style training export's read-only source (`splinter.voice.export`)."""
        return PostgresTrainingExportReader(conn, owner_id)
