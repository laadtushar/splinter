"""Read-only source for the style training export (`splinter.voice.export`): the Owner's Records and every Grant's status and
Facets, read as the Owner so row-level security applies, and filtered by `owner_id` as well.

It returns every Record row, text included, and filters nothing: `voice.export.build_training_set` applies the Vault, Facet, cutoff
and frozen-set rules. It reads no Grantee email, Pseudonym key or Pseudonym of a Grantee (the Grant query takes id, status and Facets).
It is in `store/` because only this package opens database connections.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..twin.caller import Caller
from ..voice.export import GrantScope, TrainingSource, TrainRecord
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection


class PostgresTrainingExportReader:
    def __init__(self, conn: Connection, owner_id: str):
        self.conn, self.owner_id = conn, owner_id

    def read(self, caller: Caller) -> TrainingSource:
        if caller.owner_id != self.owner_id or caller.grant_id is not None:
            raise PermissionError("the training export is read as the Owner")
        o = self.owner_id
        with as_caller(self.conn, caller):
            ex = self.conn.execute
            records = [TrainRecord(bytes(r[0]).hex(), r[1], r[2], r[3], r[4], r[5], r[6], bool(r[7]))
                       for r in ex("select id, event_date, author, thread, text, source_kind, facet_id, trainable "
                                   "from records.record where owner_id = %s order by event_date, id", [o]).fetchall()]
            grants = [GrantScope(str(r[0]), r[1], tuple(r[2]))
                      for r in ex("select id, status, facet_ids from access.grant where owner_id = %s and kind = 'grantee' order by created_at, id", [o]).fetchall()]
        return TrainingSource(records, grants)
