"""Offline batch embedding and the freeze guard on the retrieval index (spec S0, §12).

`embed_pending` fills `embedding` + `embed_model` on Records and exchange units. The model is
injected (a `retrieval_bench.Embedder`); its `name` is the id written to every row it embeds.
Changing the model is a config change: rows embedded under another id are re-embedded into
`records.embedding_stage`, the live column stays as it was, and `swap_embeddings` moves the
staged vectors in as one job.

The freeze guard (`eval.testset.FrozenTestSet`): a Record or unit the frozen test set blocks
(a test item, or anything in its exchange) never gets an embedding, and one embedded before
the freeze loses it. Friend mode refuses to build an index without a frozen set (spec §12
item 3: friends start only after the freeze).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..eval.testset import FrozenTestSet
from ..twin.config import EMBED_DIM

if TYPE_CHECKING:
    from psycopg import Connection

Target = Literal["record", "unit"]
_TABLE = {"record": "records.record", "unit": "records.unit"}


class FreezeNotLoaded(RuntimeError):
    """Friend mode needs the frozen test set; without it the index is not built."""


@dataclass
class EmbedReport:
    embedded: int = 0  # written to the live column (first embedding of a row)
    staged: int = 0  # written to records.embedding_stage (re-embedding under another model id)
    blocked: int = 0  # rows the frozen test set keeps out of the index
    cleared: int = 0  # rows that had an embedding from before the freeze and lost it


def default_embedder(model_id: str):
    """The real model (needs the `bench` extra); tests inject a fake."""
    from ..eval.retrieval_bench import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(model_id)


def _literal(vec) -> str:
    return "[" + ",".join(f"{float(x):.7g}" for x in vec) + "]"


def _record_ids(target: Target, row_id: bytes, record_ids) -> list[bytes]:
    return [bytes(row_id)] if target == "record" else [bytes(r) for r in record_ids]


def _blocked(frozen: FrozenTestSet | None, target: Target, row_id: bytes, record_ids) -> bool:
    if frozen is None:
        return False
    return any(frozen.blocks(i) for i in [bytes(row_id), *_record_ids(target, row_id, record_ids)])


def embed_pending(conn: Connection, owner_id: str, embedder, *, frozen: FrozenTestSet | None = None,
                  mode: Literal["owner", "friend"] = "owner", targets: Sequence[Target] = ("unit",),
                  batch_size: int = 64) -> EmbedReport:
    if mode == "friend" and frozen is None:
        raise FreezeNotLoaded("friend mode needs the frozen test set manifest; none is loaded")
    model = embedder.name
    report = EmbedReport()
    with conn.transaction():
        for target in targets:
            table = _TABLE[target]
            rid_col = "id" if target == "record" else "record_ids"
            rows = conn.execute(
                f"select id, {rid_col}, text, embed_model from {table} where owner_id = %s order by id",
                [owner_id]).fetchall()
            todo = []
            for row_id, rids, text, current in rows:
                if _blocked(frozen, target, row_id, rids if target == "unit" else None):
                    report.blocked += 1
                    if current is not None:
                        conn.execute(f"update {table} set embedding = null, embed_model = null "
                                     "where owner_id = %s and id = %s", [owner_id, row_id])
                        report.cleared += 1
                    conn.execute("delete from records.embedding_stage where owner_id = %s and target = %s and id = %s",
                                 [owner_id, target, row_id])
                elif current != model:
                    todo.append((bytes(row_id), text, current))
            staged_for_model = {bytes(i) for (i,) in conn.execute(
                "select id from records.embedding_stage where owner_id = %s and target = %s and embed_model = %s",
                [owner_id, target, model])}
            todo = [t for t in todo if t[2] is None or t[0] not in staged_for_model]
            for start in range(0, len(todo), batch_size):
                batch = todo[start:start + batch_size]
                vecs = embedder.embed([t[1] for t in batch], query=False)
                if vecs.shape != (len(batch), EMBED_DIM):
                    raise ValueError(f"{model} gave vectors of shape {vecs.shape}, expected (n, {EMBED_DIM})")
                for (row_id, _, current), vec in zip(batch, vecs):
                    if current is None:
                        conn.execute(f"update {table} set embedding = %s, embed_model = %s where owner_id = %s and id = %s",
                                     [_literal(vec), model, owner_id, row_id])
                        report.embedded += 1
                    else:
                        conn.execute(
                            "insert into records.embedding_stage (owner_id, target, id, embed_model, embedding) "
                            "values (%s, %s, %s, %s, %s)", [owner_id, target, row_id, model, _literal(vec)])
                        report.staged += 1
    return report


def swap_embeddings(conn: Connection, owner_id: str, model: str, *, targets: Sequence[Target] = ("unit",)) -> int:
    """Make `model`'s staged vectors the live ones, in one transaction. Returns rows swapped."""
    swapped = 0
    with conn.transaction():
        for target in targets:
            cur = conn.execute(
                f"""update {_TABLE[target]} t set embedding = s.embedding, embed_model = s.embed_model
                    from records.embedding_stage s
                    where s.owner_id = %s and s.target = %s and s.embed_model = %s
                      and t.owner_id = s.owner_id and t.id = s.id""", [owner_id, target, model])
            swapped += cur.rowcount
            conn.execute("delete from records.embedding_stage where owner_id = %s and target = %s and embed_model = %s",
                         [owner_id, target, model])
    return swapped


def run_embedding_job(conn: Connection, config, *, embedder_factory=default_embedder, frozen: FrozenTestSet | None = None,
                      mode: Literal["owner", "friend"] = "owner") -> EmbedReport:
    """The job as deployed: the model id and targets come from the Owner's config, so changing
    the model is a config edit followed by this job and `swap_embeddings` (spec S0 item 7)."""
    embedder = embedder_factory(config.embed_model)
    if embedder.name != config.embed_model:
        raise ValueError(f"embedder is {embedder.name!r} but the config says {config.embed_model!r}")
    return embed_pending(conn, config.owner_id, embedder, frozen=frozen, mode=mode, targets=config.embed_targets)
