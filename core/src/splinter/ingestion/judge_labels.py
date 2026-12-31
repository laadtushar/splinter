"""The judge's label of every message of an import, kept for the next export of the same chats (`--judge-labels`).

A newer export holds the old messages again. A message is found by its Record's content hash (conversation, author, time and
pseudonymised text), so its label is reused and only the messages with no label are judged. A file and not the stored Records,
because a Counterpart's sensitive message is dropped and leaves no Record that says it was one.

One JSON line per message: the hash, the kinds the judge named, which judge and which models. No text, name or date. The file
is written whole by each import, so a message that is no longer imported (its writer took consent back) leaves it too.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..private_files import read_rows, write_private
from ..privacy.sensitive import KINDS_ORDER, Kind

CONTEXT_BEFORE, CONTEXT_AFTER = 10, 5
"""Messages around a new one that its request also shows, as `claude_judge` shows around a chunk."""


class LabelsError(ValueError):
    """The labels file cannot be used. The message holds no more than a line number."""


@dataclass(frozen=True)
class Label:
    kinds: tuple[Kind, ...]
    judge: str  # "claude" or "panel"
    models: tuple[str, ...]


def read_labels(path: Path, judge: str) -> dict[str, Label]:
    """{content hash: label}. A label another judge made is refused: one rule must have sorted every message of an import."""
    labels = {}
    for no, row in read_rows(path, "the labels file", LabelsError):
        try:
            message, kinds, made_by, models = row["message"], row["kinds"], row["judge"], row["models"]
            whole = (len(bytes.fromhex(message)) == 32 and isinstance(kinds, list) and set(kinds) <= set(KINDS_ORDER)
                     and isinstance(models, list) and models and all(isinstance(m, str) for m in models))
        except (KeyError, TypeError, ValueError):
            whole = False
        if not whole:
            raise LabelsError(f"the labels file line {no}: not a label")
        if made_by != judge:
            raise LabelsError(f"the labels file line {no}: made by another judge than --judge {judge}")
        labels[message] = Label(tuple(k for k in KINDS_ORDER if k in kinds), made_by, tuple(models))
    return labels


def write_labels(path: Path, labels: Iterable[tuple[str, Label]]) -> None:
    """Two messages can share a hash (two addresses sent in one minute are both `<email>`); they then share every kind."""
    merged: dict[str, Label] = {}
    for message, label in labels:
        if message in merged:
            both = {*merged[message].kinds, *label.kinds}
            label = Label(tuple(k for k in KINDS_ORDER if k in both), label.judge, label.models)
        merged[message] = label
    write_private(path, "".join(json.dumps({"message": m, "kinds": x.kinds, "judge": x.judge, "models": x.models}) + "\n"
                                for m, x in merged.items()).encode("utf-8"), replace=True)


def windows(wanted: Sequence[int], n: int) -> list[tuple[int, int, list[int]]]:
    """(start, end, wanted) slices of a thread of `n` messages that hold the `wanted` ones and their context, overlapping
    slices joined. All messages wanted gives the whole thread, so a first import sends what it always sent."""
    out: list[tuple[int, int, list[int]]] = []
    for i in wanted:
        a, b = max(0, i - CONTEXT_BEFORE), min(n, i + CONTEXT_AFTER + 1)
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], b, [*out[-1][2], i])
        else:
            out.append((a, b, [i]))
    return out
