"""Offline batch embedding and the freeze guard on the retrieval index (spec S0, §12).

`embed_pending` fills `embedding` + `embed_model` on Records and exchange units. The model is
injected (a `retrieval_bench.Embedder`); its `name` is the id written to every row it embeds.
Changing the model is a config change: rows embedded under another id are re-embedded into
`records.embedding_stage`, the live column stays as it was, and `swap_embeddings` moves the
staged vectors in as one job.

One model per Owner's live column (S9). While the live column of a target holds vectors from a
model other than the one embedding now, every row goes to the stage, including rows that have no
vector yet, so the live column never holds two models. `swap_embeddings` refuses (`IncompleteReembed`)
while any row still carries another model's live vector with no staged replacement, so after a swap
the live column is the new model alone. Retrieval compares only vectors whose `embed_model` is the
query embedder's (`PostgresRecordStore.retrieve`), and `require_single_model` lets a service refuse to
start on an index that is not wholly its configured model.

The job commits after every batch, so a long re-embed that stops part-way resumes where it stopped:
a row already staged (or live) under the target model is not embedded again.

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


class IncompleteReembed(RuntimeError):
    """A swap would leave two models in the live column: some rows still have no staged vector."""


class MixedEmbeddingModels(RuntimeError):
    """The live index holds vectors from a model other than the configured one."""


@dataclass
class EmbedReport:
    embedded: int = 0  # written to the live column (first embedding of a row)
    staged: int = 0  # written to records.embedding_stage (re-embedding under another model id)
    blocked: int = 0  # rows the frozen test set keeps out of the index
    cleared: int = 0  # rows that had an embedding from before the freeze and lost it
    revision: str = ""  # the Hub revision of the model that embedded them ('unpinned' when the config set none)


class ApiEmbeddingsRefused(RuntimeError):
    """S9 acceptance 4: no API-hosted embedding model is used in v0."""


ENV_REQUIRE_PIN = "SPLINTER_REQUIRE_EMBEDDING_PIN"
UNPINNED = "unpinned"


class UnpinnedEmbeddingModel(RuntimeError):
    """Strict mode (`SPLINTER_REQUIRE_EMBEDDING_PIN=1`, set by the Cloud Run deploy) and `[embedding] revision` is unset."""


class PinMismatch(RuntimeError):
    """The config's model or revision is not the one the selection report names as the winner."""


def default_embedder(model_id: str, revision: str | None = None):
    """The real model (needs the `bench` extra), at `revision` when one is given; tests inject a fake."""
    from ..eval.retrieval_bench import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(model_id, revision=revision)


def embedder_for(config, *, factory=default_embedder, strict: bool | None = None):
    """The Owner's embedder, from `config.embed_model` at `config.embed_revision`. Self-hosted only: `embed_hosting = "api"`
    passes config validation only when the self-hosted models lost S9 and the terms are settled, and even then there is no
    API client in v0 to build, so it is refused here (spec S9 acceptance 4, Open question 7).

    With a pin the factory is called `factory(model, revision=rev)` and the model loads at exactly that commit. Without one it
    is called `factory(model)` (dev and test configs). `strict` (default: the env var `SPLINTER_REQUIRE_EMBEDDING_PIN` is `1`)
    refuses an unpinned model, because an unpinned model breaks the research claim that selection and serving are one model."""
    if getattr(config, "embed_hosting", "self_hosted") != "self_hosted":
        raise ApiEmbeddingsRefused("API-hosted embeddings are not built in v0 (spec S9 acceptance 4); use a self-hosted model")
    revision = getattr(config, "embed_revision", "")
    if strict is None:
        import os

        strict = os.environ.get(ENV_REQUIRE_PIN) == "1"
    if strict and not revision:
        raise UnpinnedEmbeddingModel("[embedding] revision is not set: set it to the selection report's revision for "
                                     f"{config.embed_model!r} (python -m splinter.store.embedding --check-pin --selection-report <json>)")
    return factory(config.embed_model, revision=revision) if revision else factory(config.embed_model)


def served_pair(config, embedder=None) -> tuple[str, str]:
    """(model, revision) as served: the embedder's own attributes when it has them, else the config's pin, else 'unpinned'."""
    model = getattr(embedder, "name", None) or config.embed_model
    return model, str(getattr(embedder, "revision", None) or getattr(config, "embed_revision", "") or UNPINNED)


def check_pin(config, report: dict) -> tuple[str, str]:
    """Refuse (`PinMismatch`) unless `config` pins exactly the winner and revision of a selection report. Returns the pair."""
    try:
        winner = report["decision"]["embed_model"]
        revisions = {m["name"]: m["revision"] for m in report["models"]}
        want = revisions[winner]
    except (KeyError, TypeError):
        raise PinMismatch("the selection report names no winner with a revision") from None
    if want in (None, "", UNPINNED):
        raise PinMismatch(f"the selection report did not pin a revision for {winner!r}")
    if config.embed_model != winner:
        raise PinMismatch(f"[embedding] model is {config.embed_model!r} but the selection's winner is {winner!r}")
    if not config.embed_revision:
        raise PinMismatch(f"[embedding] revision is not set; the selection pinned {winner!r} at {want}")
    if config.embed_revision != want:
        raise PinMismatch(f"[embedding] revision {config.embed_revision} is not the selection's {want} for {winner!r}")
    return winner, want


def _literal(vec) -> str:
    return "[" + ",".join(f"{float(x):.7g}" for x in vec) + "]"


def _record_ids(target: Target, row_id: bytes, record_ids) -> list[bytes]:
    return [bytes(row_id)] if target == "record" else [bytes(r) for r in record_ids]


def _blocked(frozen: FrozenTestSet | None, target: Target, row_id: bytes, record_ids) -> bool:
    if frozen is None:
        return False
    return any(frozen.blocks(i) for i in [bytes(row_id), *_record_ids(target, row_id, record_ids)])


def live_models(conn: Connection, owner_id: str, targets: Sequence[Target] = ("unit",)) -> dict[str, int]:
    """{model id: rows} of the live vectors of these targets for one Owner."""
    out: dict[str, int] = {}
    for target in targets:
        for model, n in conn.execute(f"select embed_model, count(*) from {_TABLE[target]} where owner_id = %s "
                                     "and embedding is not null group by 1", [owner_id]):
            out[model] = out.get(model, 0) + n
    return out


def require_single_model(conn: Connection, owner_id: str, model: str, targets: Sequence[Target] = ("unit",)) -> None:
    """Raise `MixedEmbeddingModels` when the live index holds any vector not made by `model` (a re-embed staged
    but not swapped, or a config changed without its re-embed job). An empty index passes."""
    other = {m: n for m, n in live_models(conn, owner_id, targets).items() if m != model}
    if other:
        raise MixedEmbeddingModels(f"the live index holds {sum(other.values())} vectors from {sorted(other)}, not {model!r}: "
                                   "run the re-embed job and swap before serving with this model")


def embed_pending(conn: Connection, owner_id: str, embedder, *, frozen: FrozenTestSet | None = None,
                  mode: Literal["owner", "friend"] = "owner", targets: Sequence[Target] = ("unit",),
                  batch_size: int = 64) -> EmbedReport:
    if mode == "friend" and frozen is None:
        raise FreezeNotLoaded("friend mode needs the frozen test set manifest; none is loaded")
    model = embedder.name
    report = EmbedReport()
    for target in targets:
        table = _TABLE[target]
        rid_col = "id" if target == "record" else "record_ids"
        with conn.transaction():  # the freeze guard first, as one step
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
            # Another model in the live column: everything goes to the stage, so the live column stays one model.
            restaging = any(m != model for m in live_models(conn, owner_id, (target,)))
            staged_for_model = {bytes(i) for (i,) in conn.execute(
                "select id from records.embedding_stage where owner_id = %s and target = %s and embed_model = %s",
                [owner_id, target, model])}
        todo = [t for t in todo if t[0] not in staged_for_model]
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            vecs = embedder.embed([t[1] for t in batch], query=False)
            if vecs.shape != (len(batch), EMBED_DIM):
                raise ValueError(f"{model} gave vectors of shape {vecs.shape}, expected (n, {EMBED_DIM})")
            with conn.transaction():  # one commit per batch: an interrupted job resumes from here
                for (row_id, _, current), vec in zip(batch, vecs):
                    if current is None and not restaging:
                        conn.execute(f"update {table} set embedding = %s, embed_model = %s where owner_id = %s and id = %s",
                                     [_literal(vec), model, owner_id, row_id])
                        report.embedded += 1
                    else:
                        conn.execute(
                            "insert into records.embedding_stage (owner_id, target, id, embed_model, embedding) "
                            "values (%s, %s, %s, %s, %s) on conflict do nothing", [owner_id, target, row_id, model, _literal(vec)])
                        report.staged += 1
    return report


def swap_embeddings(conn: Connection, owner_id: str, model: str, *, targets: Sequence[Target] = ("unit",)) -> int:
    """Make `model`'s staged vectors the live ones, in one transaction. Returns rows swapped. Refuses
    (`IncompleteReembed`, nothing changed) while a row still holds another model's live vector with no staged
    `model` vector to replace it: a swap never leaves two models in the live column."""
    swapped = 0
    with conn.transaction():
        for target in targets:
            (missing,) = conn.execute(
                f"""select count(*) from {_TABLE[target]} t
                    where t.owner_id = %s and t.embedding is not null and t.embed_model is distinct from %s
                      and not exists (select 1 from records.embedding_stage s where s.owner_id = t.owner_id
                                      and s.target = %s and s.id = t.id and s.embed_model = %s)""",
                [owner_id, model, target, model]).fetchone()
            if missing:
                raise IncompleteReembed(f"{missing} {target} rows have no staged {model!r} vector yet: run the re-embed job to the end first")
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
    embedder = embedder_for(config, factory=embedder_factory)
    if embedder.name != config.embed_model:
        raise ValueError(f"embedder is {embedder.name!r} but the config says {config.embed_model!r}")
    _, revision = served_pair(config, embedder)
    if config.embed_revision and revision != config.embed_revision:
        raise PinMismatch(f"embedder is at revision {revision} but the config pins {config.embed_revision}")
    report = embed_pending(conn, config.owner_id, embedder, frozen=frozen, mode=mode, targets=config.embed_targets)
    report.revision = revision
    return report


def reembed(conn: Connection, config, *, embedder_factory=default_embedder, frozen: FrozenTestSet | None = None,
            mode: Literal["owner", "friend"] = "owner", swap: bool = False) -> dict:
    """The S9 re-embed job for one Owner: embed (or stage) every row of `config.embed_targets` with
    `config.embed_model`, then, with `swap`, make the staged vectors live. Idempotent: a second run embeds
    nothing and a second swap swaps nothing. Returns counts and the live models after the run."""
    report = run_embedding_job(conn, config, embedder_factory=embedder_factory, frozen=frozen, mode=mode)
    swapped = swap_embeddings(conn, config.owner_id, config.embed_model, targets=config.embed_targets) if swap else 0
    return {"model": config.embed_model, "revision": report.revision or UNPINNED, "embedded": report.embedded, "staged": report.staged, "blocked": report.blocked,
            "cleared": report.cleared, "swapped": swapped, "live_models": live_models(conn, config.owner_id, config.embed_targets)}


def main(argv: Sequence[str] | None = None, *, embedder_factory=default_embedder) -> int:
    """python -m splinter.store.embedding --owner-id <uuid> (--frozen manifest.json --expect-sha256 <sha> | --before-freeze) [--swap]

    One of the two is required: after the freeze a run without the manifest would put the held-out units back in the index.
    Reads the Owner's config (`SPLINTER_OWNER_CONFIG_DIR`) for the model and targets and `DATABASE_URL` (the
    service connection that loads Records) for the database. Prints counts only."""
    import argparse
    import json
    import os
    import sys

    from ..twin.config import OwnerConfig

    ap = argparse.ArgumentParser(prog="splinter.store.embedding", description="embed or re-embed one Owner's index with the configured model")
    ap.add_argument("--owner-id", required=True)
    ap.add_argument("--frozen", help="the frozen test-set manifest (required for friend mode)")
    ap.add_argument("--before-freeze", action="store_true", help="state that no test set is frozen yet: every unit is embedded")
    ap.add_argument("--expect-sha256", help="the manifest sha256 published in the freeze addendum: the manifest is refused unless it hashes to this")
    ap.add_argument("--mode", choices=("owner", "friend"), default="owner")
    ap.add_argument("--selection-report", help="the S9 selection report (retrieval_selection.json): refuse unless the config's model and revision are its winner's")
    ap.add_argument("--check-pin", action="store_true", help="only check the config's pin against --selection-report (no database, no model); exit 0 if it matches")
    ap.add_argument("--swap", action="store_true", help="after embedding, make the staged vectors live (refused if incomplete)")
    args = ap.parse_args(argv)
    from ..eval.frozen import FreezeError, load_verified

    config = OwnerConfig.load(args.owner_id)
    try:
        if args.check_pin and not args.selection_report:
            raise PinMismatch("--check-pin needs --selection-report")
        if args.selection_report:  # before any model is loaded or any row is written
            from ..eval.retrieval_select import load_selection

            model, revision = check_pin(config, load_selection(args.selection_report)[0])
            if args.check_pin:
                print(json.dumps({"pin": "matches", "model": model, "revision": revision}, sort_keys=True))
                return 0
        if args.expect_sha256 and not args.frozen:
            raise FreezeError("--expect-sha256 needs --frozen")
        if bool(args.frozen) == args.before_freeze:
            raise FreezeError("give --frozen MANIFEST --expect-sha256 SHA, or --before-freeze if no test set is frozen yet (one of them, not both)")
        try:
            frozen = (load_verified(args.frozen, args.expect_sha256).frozen if args.expect_sha256
                      else FrozenTestSet.load(args.frozen) if args.frozen else None)
        except (OSError, ValueError, KeyError) as e:
            raise FreezeError(f"the frozen manifest cannot be loaded ({type(e).__name__})") from None
        import psycopg  # only past --check-pin, which needs no database (the core CI job has no driver)

        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
            out = reembed(conn, config, embedder_factory=embedder_factory, frozen=frozen, mode=args.mode, swap=args.swap)
    except (IncompleteReembed, FreezeNotLoaded, ApiEmbeddingsRefused, FreezeError, PinMismatch, UnpinnedEmbeddingModel) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if frozen is not None:
        out["frozen_manifest_sha256"] = frozen.sha256
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
