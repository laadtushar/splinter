"""Private files on the Owner's disk: Records, Vault items, study items, replies and ratings, most of them JSON Lines.

Every module that reads or writes one goes through here, so these rules hold in one place:
  * a private file is never written inside a checkout of the public repo (`PublicRepoError`);
  * it is readable and writable by the Owner's account only (mode 600), whatever the shell's umask is;
  * a line ends at a newline and nowhere else. The rows are written with `ensure_ascii=False`, and a message may hold
    U+2028, U+2029 or U+0085, which `str.splitlines()` also cuts at: `read_rows` is the way to read a file of rows;
  * a message names a file, a line number or a count, never what a row holds.

What a row must contain, which sha256 a file must have and when a run may resume belong to the callers.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# How another clone or worktree of the public repo is recognised: keep a file at this path, or older checkouts of this
# code stop recognising newer ones.
PUBLIC_MARKER = Path("core") / "src" / "splinter" / "feedback" / "export.py"


class PublicRepoError(RuntimeError):
    """The path is inside a checkout of the public repo."""


def public_repo_roots(code_file: Path | None = None) -> list[Path]:
    """The public repo checkout this code sits in, if it is in one: the nearest directory above this file that holds
    a `.git` and `PUBLIC_MARKER`. (A copy installed into a private repo's virtualenv finds none.)"""
    here = (code_file or Path(__file__)).resolve()
    for parent in here.parents:
        if (parent / ".git").exists() and (parent / PUBLIC_MARKER).is_file():
            return [parent]
    return []


def refuse_public_repo(out: Path) -> None:
    """Raise `PublicRepoError` when `out` is inside a working tree of the public repo: this code's own checkout, or any
    directory above `out` (or `out` itself) that holds `PUBLIC_MARKER`, which is another clone or a worktree."""
    target = out.resolve()
    for root in public_repo_roots():
        if target == root or root in target.parents:
            raise PublicRepoError(f"--out {out} is inside the public repo at {root}: run the export in the private data repo")
    for parent in (target, *target.parents):
        if (parent / PUBLIC_MARKER).is_file():
            raise PublicRepoError(f"--out {out} is inside a checkout of the public repo ({parent}): run the export in the private data repo")


def owner_only(fd: int) -> None:
    """Mode 600 for an open file, whatever the shell's umask is. Python has `os.fchmod` on Windows from 3.13 only; there a
    file's access comes from the folder it is in, and a mode sets nothing but read-only."""
    if hasattr(os, "fchmod"):
        os.fchmod(fd, 0o600)


def _prepare(path: Path) -> None:
    refuse_public_repo(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)


def write_private(path: Path, data: bytes, *, replace: bool = False) -> None:
    """Write `data` as a new file; `FileExistsError` when there is one already. With `replace` an existing file is
    swapped for the new one in one step, so a run that dies half way leaves the old file whole."""
    _prepare(path)
    if not replace:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            owner_only(f.fileno())
            f.write(data)
        return
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)  # mkstemp creates it mode 600
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def read_rows(source: Path | bytes, what: str, error: type[Exception]) -> list[tuple[int, dict[str, Any]]]:
    """Every row of a JSON Lines file with its line number (from 1), blank lines skipped. `source` is the file, or its
    bytes when the caller has already read them to check their sha256. A file that cannot be read, or a line that is
    not a JSON object, raises the caller's own `error`, naming `what` and the line number."""
    if isinstance(source, Path):
        try:
            source = source.read_bytes()
        except OSError as e:
            raise error(f"{what}: cannot be read ({type(e).__name__})") from None
    try:
        text = source.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise error(f"{what}: not UTF-8") from None
    rows = []
    for no, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise error(f"{what} line {no}: not JSON") from None
        if not isinstance(row, dict):
            raise error(f"{what} line {no}: not a JSON object")
        rows.append((no, row))
    return rows


@contextmanager
def appending(path: Path) -> Iterator[Callable[[Mapping[str, Any]], None]]:
    """Add rows to `path` one at a time, creating it if needed. A row is on the disk when the call returns, so a run that
    is stopped keeps every row it finished. Keys are sorted."""
    _prepare(path)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8", newline="\n") as f:
        owner_only(f.fileno())

        def add(row: Mapping[str, Any]) -> None:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

        yield add
