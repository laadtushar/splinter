"""The evaluation index: the read-only retrieval view the memory-QA replay runs on (preregistration §3, "Storage and
guard", point (4): "The evaluation index is a separate read-only build that includes post-T Records, since memory QA
needs them, with As-of filtering per item").

The live store hides the frozen test set from retrieval two ways: the index build clears the vector of every exchange
holding a test item or a neighbour (`embedding.embed_pending`), and `PostgresRecordStore.retrieve` and `load_records`
drop those exchanges from every leg (`_hidden`). A frozen memory-QA item asks about one of those Records, so on the
live store its answer can never be found. This module is the one place that sees them, and only for the replay:

* `EvaluationVectors.build` embeds the exchanges the frozen set blocks, with the query embedder (the live model at its
  pinned revision), **in memory**, once per replay run. Nothing is written: the live column, the stage and every
  table are unchanged, so no live or Grantee path can ever read these vectors, and no migration or role is needed.
* `EvaluationRecordStore` is `PostgresRecordStore` with the frozen set visible to retrieval and to the claim check's
  `load_records`: its dense leg merges the live HNSW leg with exact cosine over the in-memory vectors, and FTS and
  trigram already search every exchange's text. Everything else is the live store's: row-level security (it reads as
  the caller), the As-of filter (`_BEFORE_AS_OF`, the same SQL, per item), the empty-media filter, the fusion. Style
  pools keep blocking the frozen set (`style_candidates` asks it directly): a test item never becomes a style example.
* It serves the Owner only: a Grantee caller is refused (`EvaluationIndexRefused`) before any SQL.
* `EvaluationDatabase` is a `store.Database` whose `owner_stores` returns this store. The live service builds a plain
  `Database` (`twin.serve`), and `AskService.ask` takes no flag that could switch stores, so the only way to reach the
  evaluation index is to construct an `EvaluationDatabase`, which only `eval.replay`'s memory-QA run does (a test
  checks no other module imports this one).

Needs the `db` extra (psycopg, numpy).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from ..eval.testset import FrozenTestSet
from ..twin.caller import Caller
from .database import Database
from .postgres import _BEFORE_AS_OF, PostgresRecordStore
from .retrieval import Line
from .session import as_caller
from .twin_log import PostgresTwinStore

if TYPE_CHECKING:
    from psycopg import Connection

INDEX = "evaluation"  # what a replay result row names as the index it retrieved from


class EvaluationIndexRefused(PermissionError):
    """The evaluation index serves the Owner's replay only."""


def _owner_only(caller: Caller) -> None:
    if getattr(caller, "grant_id", None) is not None:
        raise EvaluationIndexRefused("the evaluation index serves the Owner's replay only, never a Grantee")


@dataclass(frozen=True)
class EvaluationVectors:
    """Vectors of the exchange units the frozen set blocks, embedded by `model` for one replay run. Held in memory only.
    Rows of `matrix` are unit-normalised float32 copies of the half-precision value the live column would store, so a
    distance here is the one pgvector's `<=>` on `halfvec` would give, up to rounding."""

    model: str
    unit_ids: tuple[bytes, ...]
    matrix: object  # numpy array (len(unit_ids), dim)

    @classmethod
    def build(cls, conn: Connection, owner_id: str, caller: Caller, embedder, frozen: FrozenTestSet, *,
              batch_size: int = 64) -> EvaluationVectors:
        """Embed every exchange of `owner_id` that `frozen` blocks, read as `caller` (row-level security applies)."""
        import numpy as np

        _owner_only(caller)
        if caller.owner_id != owner_id:
            raise PermissionError("caller belongs to a different Owner than this index")
        with as_caller(conn, caller):
            rows = conn.execute("select id, record_ids, text from records.unit where owner_id = %s order by id", [owner_id]).fetchall()
        todo = [(bytes(i), t) for i, ids, t in rows if any(frozen.blocks(bytes(r)) for r in ids)]
        parts = []
        for start in range(0, len(todo), batch_size):
            parts.append(np.asarray(embedder.embed([t for _, t in todo[start:start + batch_size]], query=False), dtype=np.float32))
        matrix = _normalise(np.concatenate(parts)) if parts else np.zeros((0, 0), dtype=np.float32)
        return cls(embedder.name, tuple(i for i, _ in todo), matrix)

    def distances(self, qvec) -> dict[bytes, float]:
        """{unit id: cosine distance to the query vector}, pgvector's `<=>`."""
        import numpy as np

        if not self.unit_ids:
            return {}
        q = _normalise(np.asarray(qvec, dtype=np.float32)[None, :])[0]
        return {uid: float(1.0 - d) for uid, d in zip(self.unit_ids, self.matrix @ q)}


def _normalise(m):
    import numpy as np

    m = m.astype(np.float16).astype(np.float32)  # the live column is halfvec
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class EvaluationRecordStore(PostgresRecordStore):
    """The live record store with the frozen set visible to retrieval and `load_records`, As-of still applied per call.
    Owner callers only."""

    def __init__(self, conn: Connection, owner_id: str, *, embedder, frozen: FrozenTestSet, vectors: EvaluationVectors):
        if frozen is None:
            raise ValueError("the evaluation index needs the frozen test set: it is what the index adds")
        if embedder is None or vectors.model != embedder.name:
            raise ValueError("the evaluation vectors were embedded by another model than the query embedder")
        super().__init__(conn, owner_id, embedder=embedder, frozen=frozen)
        self.vectors = vectors

    def limited_to(self, facets):
        raise EvaluationIndexRefused("the evaluation index writes no reply that somebody else reads: it shows the frozen set")

    def _hidden(self, record_id: bytes) -> bool:
        return False  # the frozen set is what this index exists to show; As-of and row-level security still apply

    def _dense_leg(self, params: dict, qvec) -> list[bytes]:
        """The live HNSW leg (with distances) merged with exact cosine over the frozen exchanges eligible As-of."""
        from .embedding import _literal

        live = [(bytes(i), float(d)) for i, d in self.conn.execute(
            f"""select u.id, u.embedding <=> %(vec)s::extensions.halfvec from records.unit u
                where {_BEFORE_AS_OF} and u.embedding is not null and u.embed_model = %(model)s
                order by u.embedding <=> %(vec)s::extensions.halfvec limit %(n)s""",
            params | {"model": self.embedder.name, "vec": _literal(qvec)})]
        extra: list[tuple[bytes, float]] = []
        if self.vectors.unit_ids:
            eligible = {bytes(i) for (i,) in self.conn.execute(
                f"select u.id from records.unit u where {_BEFORE_AS_OF} and u.id = any(%(ids)s)",
                params | {"ids": list(self.vectors.unit_ids)})}
            seen = {i for i, _ in live}
            extra = [(u, d) for u, d in self.vectors.distances(qvec).items() if u in eligible and u not in seen]
        merged = sorted(live + extra, key=lambda t: (t[1], t[0]))
        return [i for i, _ in merged[: params["n"]]]

    def retrieve(self, caller: Caller, query: str, as_of: datetime, k: int):
        _owner_only(caller)
        return super().retrieve(caller, query, as_of, k)

    def load_records(self, caller: Caller, record_ids: Sequence[bytes], as_of: datetime) -> list[Line]:
        _owner_only(caller)
        return super().load_records(caller, record_ids, as_of)

    def reachable(self, caller: Caller, record_ids: Sequence[bytes], as_of: datetime) -> set[bytes]:
        """The Records among `record_ids` that sit in an exchange retrieval may return As-of `as_of` (every member
        strictly before it), as `caller`: whether a memory-QA item's answer could be found at all, whatever the
        ranking did."""
        self._check_caller(caller, as_of)
        _owner_only(caller)
        wanted = {bytes(i) for i in record_ids}
        if not wanted:
            return set()
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                f"select u.record_ids from records.unit u where {_BEFORE_AS_OF} and u.record_ids && %(ids)s::bytea[]",
                {"owner": self.owner_id, "as_of": as_of, "ids": sorted(wanted)}).fetchall()
        return {bytes(r) for (ids,) in rows for r in ids} & wanted


class EvaluationDatabase(Database):
    """A `Database` whose record store is the evaluation index. Built by the memory-QA replay only, for the Owner. The
    in-memory vectors are built on first use (in the run's preflight) and kept for the run."""

    def __init__(self, dsn: str | None = None, *, caller: Caller, connect=None):
        _owner_only(caller)
        super().__init__(dsn, connect=connect)
        self.caller = caller
        self._vectors: EvaluationVectors | None = None

    def owner_stores(self, conn: Connection, owner_id: str, embedder, frozen=None) -> tuple[EvaluationRecordStore, PostgresTwinStore]:
        if frozen is None:
            raise ValueError("the evaluation index needs the frozen test set")
        if self._vectors is None or self._vectors.model != embedder.name:
            self._vectors = EvaluationVectors.build(conn, owner_id, self.caller, embedder, frozen)
        return (EvaluationRecordStore(conn, owner_id, embedder=embedder, frozen=frozen, vectors=self._vectors),
                PostgresTwinStore(conn, owner_id))
