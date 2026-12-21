"""Synthetic Records, Grants and a frozen manifest for the Voice export and trainer tests. Every text is invented placeholder words."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from splinter.eval.testset import FrozenTestSet, manifest_hash
from splinter.voice.export import GrantScope, TrainRecord

BASE = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
T = datetime(2026, 3, 1, tzinfo=timezone.utc)
OWNER = "owner"


def rid(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def rec(name: str, minutes: int = 0, *, author: str = OWNER, thread: str = "Thread-aaaa", text: str | None = None, facet: str = "general",
        trainable: bool | None = None, when: datetime | None = None) -> TrainRecord:
    return TrainRecord(rid(name), when or BASE + timedelta(minutes=minutes), author, thread, text if text is not None else f"invented words {name}",
                       "whatsapp", facet, author == OWNER if trainable is None else trainable)


def grants(*facet_sets: tuple[str, ...], status: str = "active") -> list[GrantScope]:
    return [GrantScope(f"g{i}", status, tuple(fs)) for i, fs in enumerate(facet_sets)]


def frozen(ids=(), context=(), sha="f" * 64) -> FrozenTestSet:
    return FrozenTestSet([rid(i) for i in ids] or [rid("sentinel-test-item")], sha256=sha, context_ids=[rid(c) for c in context])


def write_frozen(path: Path, ids=(), context=(), t: str = "2026-03") -> str:
    manifest = {"version": 3, "t": t, "items": [{"kind": "style_pairwise", "record_ids": [rid(i) for i in ids] or [rid("sentinel-test-item")],
                                                  "context_ids": [rid(c) for c in context]}]}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_hash(manifest)


def write_records(path: Path, records) -> None:
    path.write_text("".join(json.dumps({"content_hash": r.content_hash, "event_date": r.event_date.isoformat(), "author": r.author,
                                        "thread": r.thread, "text": r.text, "source_kind": r.source_kind, "facet_id": r.facet_id,
                                        "trainable": r.trainable}) + "\n" for r in records), encoding="utf-8")


def write_grants(path: Path, gs) -> None:
    path.write_text(json.dumps([{"id": g.id, "status": g.status, "facet_ids": list(g.facet_ids)} for g in gs]), encoding="utf-8")
