"""Is every sealed test item still in the store? The one check that the loader, `prune`, the embedding job, the exports, the replays and the
live service share.

The frozen test set knows its items, and their exchange neighbours, by Record id, and a Record's id is a hash of its cleaned text
(`privacy.process`). Clean the text another way, or hide one more name, and the same message comes back under a new id: the guard
(`FrozenTestSet.blocks`) no longer knows it and the Twin can find the answer it is tested on. Nothing in the new Record says so. What does
show it is that the old id is gone, so each of them refuses to go on (`SealedItemsMissing`) when a sealed id is gone.

One reason is allowed: the person who wrote it took their consent back. `prune --withdrawn PERSON --delete` writes the sealed ids it takes
out for them to the file named by `SPLINTER_FROZEN_WITHDRAWN`, one id a line; every program here reads that file. The Owner's own words
never qualify, so the style items themselves always have to be there. Messages name counts, never an id."""

from __future__ import annotations

import argparse
import os
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from ..eval.frozen import FreezeError, is_sha256, load_verified
from ..twin.caller import Caller, OwnerCaller

if TYPE_CHECKING:
    from psycopg import Connection

ENV_WITHDRAWN = "SPLINTER_FROZEN_WITHDRAWN"


class TestSet(Protocol):
    """What this check needs of the frozen test set (`FrozenTestSet`): hex Record ids."""

    ids: frozenset[str]
    context_ids: frozenset[str]


class SealedItemsMissing(FreezeError):
    """A sealed test item, or a neighbour in its exchange, is not where it has to be."""


def add_frozen_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--frozen", help="the frozen test-set manifest")
    ap.add_argument("--expect-sha256", help="the manifest sha256 published in the freeze addendum: the manifest is refused unless it hashes to this")
    ap.add_argument("--before-freeze", action="store_true", help="state that no test set is frozen yet")


def frozen_from(args: argparse.Namespace) -> TestSet | None:
    """The test set the command line names, or None for `--before-freeze`. One of the two has to be given."""
    if args.expect_sha256 and not args.frozen:
        raise FreezeError("--expect-sha256 needs --frozen")
    if bool(args.frozen) == args.before_freeze:
        raise FreezeError("give --frozen MANIFEST --expect-sha256 SHA, or --before-freeze if no test set is frozen yet (one of them, not both)")
    return load_verified(args.frozen, args.expect_sha256).frozen if args.frozen else None


def withdrawn_items(environ: Mapping[str, str] = os.environ, *, first: bool = False) -> frozenset[str]:
    """The sealed ids that left with a person's consent: the file `SPLINTER_FROZEN_WITHDRAWN` names, or none when it is unset. `first`: the
    file may not exist yet (`prune --withdrawn` makes it); for everybody else a missing file is a mistake."""
    path = environ.get(ENV_WITHDRAWN)
    if not path or first and not Path(path).exists():
        return frozenset()
    try:
        ids = frozenset(Path(path).read_text(encoding="utf-8").split())
    except (OSError, UnicodeDecodeError) as e:
        raise FreezeError(f"the file {ENV_WITHDRAWN} names cannot be read ({type(e).__name__})") from None
    if not all(map(is_sha256, ids)):
        raise FreezeError(f"the file {ENV_WITHDRAWN} names holds a line that is not a Record id")
    return ids


def refuse_missing(sealed: Collection[str], present: Iterable[str], where: str, *, allowed: Collection[str] = ()) -> None:
    """Raise `SealedItemsMissing` unless every id of `sealed` is in `present` or `allowed`."""
    missing = frozenset(sealed) - frozenset(present) - frozenset(allowed)
    if missing:
        raise SealedItemsMissing(
            f"{len(missing)} of the {len(sealed)} sealed test messages and their neighbours are not in {where}. Their text was probably cleaned "
            "another way since the freeze, which gives a message a new id that the test-set guard does not know. Import again with the code of "
            f"freeze day. For a person who took their consent back, see docs/runbooks/withdrawal.md, section 9 ({ENV_WITHDRAWN})")


def sealed_ids(frozen: TestSet) -> frozenset[str]:
    return frozen.ids | frozen.context_ids


def refuse_missing_from_store(conn: Connection, owner_id: str, frozen: TestSet | None, *, caller: Caller | None = None,
                              environ: Mapping[str, str] = os.environ) -> None:
    """The check on one Owner's store; nothing to check without a frozen set. `caller`: read as the Owner under row-level security, for a
    connection with no rights of its own; without it the connection reads the table itself (the Owner's admin connection)."""
    if frozen is None:
        return
    sealed, query = sealed_ids(frozen), "select id from records.record where owner_id = %s and id = any(%s)"
    args = [owner_id, [bytes.fromhex(i) for i in sealed]]
    if caller is None:
        rows = conn.execute(query, args).fetchall()
    else:
        from .session import as_caller  # imports the database driver, which `--check-pin` runs without

        with as_caller(conn, caller):
            rows = conn.execute(query, args).fetchall()
    refuse_missing(sealed, (bytes(i).hex() for (i,) in rows), "the store", allowed=withdrawn_items(environ))


def owner_at_start(owner_id: str) -> OwnerCaller:
    """The Owner, for a program that checks its own store before anybody has signed in: the service at start, and the replays. Its
    connection may read nothing as itself (`docs/ops/supabase-setup.md`, step 7)."""
    return OwnerCaller(owner_id, {"role": "authenticated", "app_metadata": {"owner_id": owner_id}})
