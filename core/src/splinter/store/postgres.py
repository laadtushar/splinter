"""Records in Postgres (spec §4.1): the write side of the `RecordStore` seam.

Every statement carries `owner_id`. The connection is the Twin core's own (service role) for
loading; reads for a caller go through that caller's JWT, which is S1's `retrieve`.
Needs the `db` extra (psycopg).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..eval.retrieval_bench import Record as _ThreadRecord
from ..eval.retrieval_bench import build_units
from ..privacy.process import RecordOut

if TYPE_CHECKING:
    from psycopg import Connection

DEFAULT_FACET = "general"


def unit_id(record_ids: Sequence[bytes]) -> bytes:
    """Exchange units are derived data: their id follows from their members, so rebuilding them
    reproduces the same ids and an embedding is kept as long as the unit is unchanged."""
    return hashlib.sha256(b"".join(record_ids)).digest()


class PostgresRecordStore:
    def __init__(self, conn: Connection, owner_id: str):
        self.conn, self.owner_id = conn, owner_id

    def write_records(self, records: Sequence[RecordOut], *, facet_id: str = DEFAULT_FACET) -> int:
        """Load Records; the id is `content_hash`, so loading twice changes nothing. Returns how
        many were new. Exchange units of every touched thread are rebuilt in the same transaction."""
        new = 0
        threads = sorted({r.thread for r in records})
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                for r in records:
                    cur.execute(
                        """insert into records.record
                             (id, owner_id, event_date, author, thread, text, source_kind, facet_id, quotable, trainable)
                           values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                           on conflict (owner_id, id) do nothing""",
                        [r.content_hash, self.owner_id, r.event_date, r.author, r.thread, r.text, r.source_kind,
                         facet_id, r.quotable, r.trainable],
                    )
                    new += cur.rowcount
            self._rebuild_units(threads)
        return new

    def _rebuild_units(self, threads: Sequence[str]) -> None:
        """Re-cut the exchange units of these threads with the same `build_units` the benchmark
        uses; insert new ones and drop ones the new Records have re-cut."""
        for thread in threads:
            rows = self.conn.execute(
                "select id, event_date, text from records.record where owner_id = %s and thread = %s "
                "order by event_date, id", [self.owner_id, thread]).fetchall()
            by_hex = {bytes(i).hex(): (bytes(i), d) for i, d, _ in rows}
            recs = [_ThreadRecord(bytes(i).hex(), thread, "", t, n, d.timestamp()) for n, (i, d, t) in enumerate(rows)]
            wanted = {}
            for u in build_units(recs, "exchange"):
                ids = [by_hex[h][0] for h in u.record_ids]
                wanted[unit_id(ids)] = (ids, by_hex[u.record_ids[0]][1], u.text)
            have = {bytes(i) for (i,) in self.conn.execute(
                "select id from records.unit where owner_id = %s and thread = %s", [self.owner_id, thread])}
            for uid, (ids, start, text) in wanted.items():
                if uid not in have:
                    self.conn.execute(
                        "insert into records.unit (id, owner_id, record_ids, start_date, thread, text) "
                        "values (%s, %s, %s, %s, %s, %s)", [uid, self.owner_id, ids, start, thread, text])
            stale = sorted(have - wanted.keys())
            if stale:
                self.conn.execute("delete from records.unit where owner_id = %s and id = any(%s)", [self.owner_id, stale])
                self.conn.execute("delete from records.embedding_stage where owner_id = %s and target = 'unit' and id = any(%s)",
                                  [self.owner_id, stale])

    def build_index(self, embedder, *, frozen=None, mode: str = "owner", targets=("unit",), batch_size: int = 64):
        from .embedding import embed_pending

        return embed_pending(self.conn, self.owner_id, embedder, frozen=frozen, mode=mode, targets=targets,
                             batch_size=batch_size)
