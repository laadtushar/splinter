"""Records in Postgres (spec §4.1): the write side of the `RecordStore` seam.

Every statement carries `owner_id`. The connection is the Twin core's own (service role) for
loading; reads for a caller go through that caller's JWT, which is S1's `retrieve`.
Needs the `db` extra (psycopg).
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING

from ..eval.retrieval_bench import Record as _ThreadRecord
from ..eval.retrieval_bench import build_units
from ..eval.testset import FrozenTestSet
from ..privacy.process import RecordOut
from ..twin.caller import Caller
from .embedding import _literal
from .facets import DEFAULT_FACET
from .retrieval import Line, RetrievedUnit, StyleCandidate, is_empty_media, query_tokens, rank_candidates
from .session import as_caller

if TYPE_CHECKING:
    from psycopg import Connection

LEG_DEPTH = 50  # candidates each search leg (FTS, trigram, dense) contributes to the fusion
TRGM_WORD_SIMILARITY = 0.3
STYLE_PAGE = 200  # style candidates fetched per page; pages continue until enough survive the filters
STYLE_MAX_CHARS = 280  # a longer message is not a chat-style example and would bloat the cached prompt
SLACK = 3  # fetch k * SLACK fused candidates so dropping empty-media exchanges still leaves k

# An exchange is eligible as of a date only when none of its members is dated on or after it, so
# the text that was embedded and searched never carries something said later than As-of.
_BEFORE_AS_OF = """u.owner_id = %(owner)s and u.start_date < %(as_of)s and not exists (
    select 1 from records.record r where r.owner_id = u.owner_id and r.id = any (u.record_ids)
      and r.event_date >= %(as_of)s)"""
# A limited view (`limited_to`): an exchange is read only when every member lies in the view's Facets, as
# `records.unit_visible_to_grantee` rules for a Grantee. records.unit has no facet_id of its own.
_IN_FACETS = """ and not exists (
    select 1 from records.record r where r.owner_id = u.owner_id and r.id = any (u.record_ids)
      and not (r.facet_id = any (%(facets)s)))"""


def unit_id(record_ids: Sequence[bytes]) -> bytes:
    """Exchange units are derived data: their id follows from their members, so rebuilding them
    reproduces the same ids and an embedding is kept as long as the unit is unchanged."""
    return hashlib.sha256(b"".join(record_ids)).digest()


class PostgresRecordStore:
    def __init__(self, conn: Connection, owner_id: str, *, embedder=None, frozen: FrozenTestSet | None = None):
        """`embedder` (a `retrieval_bench.Embedder`) embeds the live query in `retrieve`; its
        `name` selects which stored vectors are searched (rows embedded under another id are not).
        `frozen`, when given, is the frozen test set: `retrieve` never returns an exchange holding a
        Record it blocks, whichever search leg found it (the index build only clears its vector)."""
        self.conn, self.owner_id, self.embedder, self.frozen = conn, owner_id, embedder, frozen
        self.facets: list[str] | None = None  # None: every Facet the caller's row-level security allows

    def limited_to(self, facets: Iterable[str]) -> PostgresRecordStore:
        """A copy of this store that reads only Records of these Facets (every read of Record content; writes are unchanged).
        It narrows what the caller may see and never widens it: a Grantee stays bound by row-level security."""
        view = copy.copy(self)
        view.facets = sorted(facets)
        return view

    def _facet_clause(self) -> str:
        """The limit for a query with positional parameters on records.record; `_facet_args` is its parameter."""
        return "" if self.facets is None else " and facet_id = any(%s)"

    def _facet_args(self) -> list:
        return [] if self.facets is None else [self.facets]

    def _eligible(self) -> str:
        """Which exchange units `u` a search may return: before As-of, and inside the view's Facets."""
        return _BEFORE_AS_OF if self.facets is None else _BEFORE_AS_OF + _IN_FACETS

    def write_records(self, records: Sequence[RecordOut], *, facet_id: str = DEFAULT_FACET) -> int:
        """Load Records; the id is `content_hash`, so loading twice changes nothing. Returns how
        many were new. A stored Record takes the file's `quotable` and `trainable`: a person who now allows less has the same text
        and the same id. Exchange units of every touched thread are rebuilt in the same transaction."""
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
                    if not cur.rowcount:
                        cur.execute(
                            """update records.record set quotable = %s, trainable = %s
                               where owner_id = %s and id = %s and (quotable, trainable) is distinct from (%s, %s)""",
                            [r.quotable, r.trainable, self.owner_id, r.content_hash, r.quotable, r.trainable])
            self._rebuild_units(threads)
        return new

    def remove_records(self, ids: Sequence[bytes]) -> int:
        """Delete these Records with everything the store made from them (their vectors, and the exchange units that held their text, which
        are cut again from what stays). Returns how many were deleted."""
        ids = list(ids)
        with self.conn.transaction():
            gone = self.conn.execute("delete from records.record where owner_id = %s and id = any(%s) returning thread", [self.owner_id, ids]).fetchall()
            self.conn.execute("delete from records.embedding_stage where owner_id = %s and target = 'record' and id = any(%s)", [self.owner_id, ids])
            self._rebuild_units(sorted({t for (t,) in gone}))
        return len(gone)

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

    def load_records(self, caller: Caller, record_ids: Sequence[bytes], as_of: datetime) -> list[Line]:
        """The cited Records, as `caller` (RLS applies, so a Facet the caller may not see is absent),
        dated strictly before `as_of` and not blocked by the frozen set. Only Records that pass all
        three come back, in time order; a caller never learns why an id is missing."""
        if caller.owner_id != self.owner_id:
            raise PermissionError("caller belongs to a different Owner than this store")
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        ids = [i for i in sorted({bytes(i) for i in record_ids}) if not self._hidden(i)]
        if not ids:
            return []
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                "select id, event_date, author, text, quotable from records.record "
                f"where owner_id = %s and id = any(%s) and event_date < %s{self._facet_clause()} order by event_date, id",
                [self.owner_id, ids, as_of, *self._facet_args()]).fetchall()
        return [Line(bytes(i), d, a, t, q) for i, d, a, t, q in rows]

    def retrieve(self, caller: Caller, query: str, as_of: datetime, k: int) -> list[RetrievedUnit]:
        """Hybrid search over exchange units as `caller` (RLS applies), strictly before `as_of`.

        Three legs, each ranked in SQL: FTS (`simple` config, OR of the query's words), `pg_trgm`
        word similarity, and halfvec(1024) cosine on the HNSW index. They are fused with the
        benchmark's `rrf` (k=60) and weighted by recency (`retrieval.recency_weight`). The top `k`
        exchanges with any non-empty message come back in time order, each line naming its speaker.
        """
        if caller.owner_id != self.owner_id:
            raise PermissionError("caller belongs to a different Owner than this store")
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        if k < 1:
            return []
        params = {"owner": self.owner_id, "as_of": as_of, "n": LEG_DEPTH, "q": query, "facets": self.facets}
        tokens = query_tokens(query)
        qvec = self.embedder.embed([query], query=True)[0] if self.embedder is not None else None
        legs: list[list[bytes]] = []
        with as_caller(self.conn, caller):
            if tokens:
                legs.append([bytes(i) for (i,) in self.conn.execute(
                    f"""select u.id from records.unit u, to_tsquery('simple', %(tsq)s) tsq
                        where {self._eligible()} and u.fts @@ tsq
                        order by ts_rank_cd(u.fts, tsq) desc, u.id limit %(n)s""",
                    params | {"tsq": " | ".join(tokens)})])
                self.conn.execute("select set_config('pg_trgm.word_similarity_threshold', %s, true)", [str(TRGM_WORD_SIMILARITY)])
                legs.append([bytes(i) for (i,) in self.conn.execute(
                    f"""select u.id from records.unit u
                        where {self._eligible()} and %(q)s <%% u.text
                        order by word_similarity(%(q)s, u.text) desc, u.id limit %(n)s""", params)])
            if qvec is not None:
                legs.append(self._dense_leg(params, qvec))
            found = sorted({i for leg in legs for i in leg})
            if not found:
                return []
            rows = {bytes(i): (ids, start, thread) for i, ids, start, thread in self.conn.execute(
                "select id, record_ids, start_date, thread from records.unit where owner_id = %s and id = any(%s)",
                [self.owner_id, found])}
            # The test set stays out of every leg, not only the dense one: FTS and trigram search
            # read text, which the index build leaves in place for blocked exchanges.
            blocked = {u for u, (ids, _, _) in rows.items() if any(self._hidden(bytes(r)) for r in ids)}
            legs = [[i for i in leg if i not in blocked] for leg in legs]
            candidates = sorted({i for leg in legs for i in leg})
            if not candidates:
                return []
            index = {uid: n for n, uid in enumerate(candidates)}
            ranked = rank_candidates([[index[i] for i in leg] for leg in legs], [rows[u][1] for u in candidates], as_of,
                                     depth=LEG_DEPTH)
            wanted = [(candidates[n], score) for n, score in ranked[: k * SLACK]]
            members = {bytes(i): (d, a, t, q) for i, d, a, t, q in self.conn.execute(
                f"select id, event_date, author, text, quotable from records.record where owner_id = %s and id = any(%s){self._facet_clause()}",
                [self.owner_id, [bytes(r) for uid, _ in wanted for r in rows[uid][0]], *self._facet_args()])}
        out: list[RetrievedUnit] = []
        for uid, score in wanted:
            ids, start, thread = rows[uid]
            lines = tuple(Line(bytes(r), *members[bytes(r)])
                          for r in ids if bytes(r) in members and not is_empty_media(members[bytes(r)][2]))
            if lines:
                out.append(RetrievedUnit(uid, start, thread, score, lines))
            if len(out) == k:
                break
        return sorted(out, key=lambda u: (u.start_date, u.unit_id))

    def _hidden(self, record_id: bytes) -> bool:
        """Whether retrieval and `load_records` leave this Record out: the frozen set blocks it (a test item or its
        exchange neighbour). Only the replay's evaluation index (`store.evaluation`) answers otherwise; style pools
        (`style_candidates`) ask the frozen set directly and block in every store."""
        return self.frozen is not None and self.frozen.blocks(record_id)

    def _dense_leg(self, params: dict, qvec) -> list[bytes]:
        """The cosine leg on the HNSW index: live vectors of the query embedder's model, exchanges eligible As-of.
        Runs inside `retrieve`'s caller transaction."""
        return [bytes(i) for (i,) in self.conn.execute(
            f"""select u.id from records.unit u
                where {self._eligible()} and u.embedding is not null and u.embed_model = %(model)s
                order by u.embedding <=> %(vec)s::extensions.halfvec limit %(n)s""",
            params | {"model": self.embedder.name, "vec": _literal(qvec)})]

    def index_models(self, caller: Caller) -> dict[str, int]:
        """{embed_model: exchange units with a live vector}, as `caller` (RLS applies). S9: an evaluation refuses an
        index that holds any model other than the query embedder's (a re-embed staged but not swapped)."""
        if caller.owner_id != self.owner_id:
            raise PermissionError("caller belongs to a different Owner than this store")
        with as_caller(self.conn, caller):
            rows = self.conn.execute("select embed_model, count(*) from records.unit where owner_id = %s and embedding is not null "
                                     "group by 1 order by 1", [self.owner_id]).fetchall()
        return {m: n for m, n in rows}

    def style_threads(self, caller: Caller, as_of: datetime, pseudonyms: Sequence[str]) -> list[str]:
        """Threads that are the Owner's conversation with these people (spec S3): every author seen
        before `as_of` is the Owner or one of `pseudonyms`, and one of them is in it (or names it).
        Read as `caller`, so a Grantee only finds threads in the Facets the Grant can see."""
        self._check_caller(caller, as_of)
        if not pseudonyms:
            return []
        with as_caller(self.conn, caller):
            facet = "" if self.facets is None else " and facet_id = any(%(facets)s)"
            rows = self.conn.execute(
                f"""select thread from records.record where owner_id = %(o)s and event_date < %(as_of)s{facet}
                   group by thread
                   having bool_and(author = 'owner' or author = any(%(ps)s))
                      and (bool_or(author = any(%(ps)s)) or thread = any(%(ps)s))
                   order by thread""", {"o": self.owner_id, "as_of": as_of, "ps": list(pseudonyms), "facets": self.facets}).fetchall()
        return [t for (t,) in rows]

    def style_candidates(self, caller: Caller, as_of: datetime, *, kinds: Sequence[str], limit: int,
                         threads: Sequence[str] | None = None, exclude_threads: Sequence[str] = ()) -> list[StyleCandidate]:
        """The Owner's own messages nearest before `as_of` (newest first, ties by id, so the answer is
        the same every time), as `caller` (RLS applies). Quotable text only, of a source kind in
        `kinds`, short enough to be an example, not empty media, and never a Record the frozen test
        set blocks (a test item or its exchange neighbour). `threads` limits to those threads."""
        self._check_caller(caller, as_of)
        if limit < 1 or not kinds or (threads is not None and not threads):
            return []
        where = ("owner_id = %(o)s and author = 'owner' and event_date < %(as_of)s and quotable and source_kind = any(%(kinds)s) "
                 "and char_length(text) between 1 and %(maxc)s")
        params: dict = {"o": self.owner_id, "as_of": as_of, "kinds": list(kinds), "maxc": STYLE_MAX_CHARS, "n": STYLE_PAGE}
        if self.facets is not None:
            where += " and facet_id = any(%(facets)s)"
            params["facets"] = self.facets
        if threads is not None:
            where += " and thread = any(%(threads)s)"
            params["threads"] = list(threads)
        if exclude_threads:
            where += " and not (thread = any(%(excl)s))"
            params["excl"] = list(exclude_threads)
        out: list[StyleCandidate] = []
        after: tuple | None = None
        with as_caller(self.conn, caller):
            while len(out) < limit:
                page_where = where + (" and (event_date, id) < (%(ad)s, %(ai)s)" if after else "")
                page = self.conn.execute(
                    f"select id, event_date, author, text, source_kind, thread from records.record where {page_where} "
                    "order by event_date desc, id desc limit %(n)s",
                    params | ({"ad": after[0], "ai": after[1]} if after else {})).fetchall()
                for i, d, a, t, kind, thread in page:
                    if (self.frozen is not None and self.frozen.blocks(bytes(i))) or is_empty_media(t):
                        continue
                    out.append(StyleCandidate(Line(bytes(i), d, a, t, True), kind, thread))  # the query takes quotable rows only
                    if len(out) == limit:
                        break
                if len(page) < STYLE_PAGE:
                    break
                after = (page[-1][1], bytes(page[-1][0]))
        return out

    def conversations(self, caller: Caller, record_ids: Sequence[bytes]) -> dict[bytes, tuple[str, tuple[str, ...]]]:
        """{record id: (its thread, everyone but the Owner who wrote in that thread)}, as `caller`. No text, and the frozen set
        is not hidden: the replay asks whose conversation a test item is from."""
        if caller.owner_id != self.owner_id:
            raise PermissionError("caller belongs to a different Owner than this store")
        with as_caller(self.conn, caller):
            rows = self.conn.execute(
                "select r.id, r.thread, array(select distinct o.author from records.record o where o.owner_id = r.owner_id "
                f"and o.thread = r.thread and o.author <> 'owner') from records.record r where r.owner_id = %s and r.id = any(%s){self._facet_clause()}",
                [self.owner_id, [bytes(i) for i in record_ids], *self._facet_args()]).fetchall()
        return {bytes(i): (t, tuple(sorted(a))) for i, t, a in rows}

    def _check_caller(self, caller: Caller, as_of: datetime) -> None:
        if caller.owner_id != self.owner_id:
            raise PermissionError("caller belongs to a different Owner than this store")
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
