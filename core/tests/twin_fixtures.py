"""Shared builders for the Twin foundation tests: synthetic Owners, Records, a fake embedder."""

from __future__ import annotations

import hashlib
import tempfile
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from splinter.ingestion import ingest
from splinter.ingestion.model import content_hash
from splinter.privacy import Contact, Detector, Pseudonymiser, process
from splinter.privacy.process import RecordOut
from splinter.synthetic import generate

OWNER_A = "00000000-0000-4000-8000-00000000000a"
OWNER_B = "00000000-0000-4000-8000-00000000000b"
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config" / "owners"


@lru_cache(maxsize=None)
def synthetic_records(seed: int) -> tuple[RecordOut, ...]:
    """The real path: synthetic chats -> ingestion -> Privacy -> RecordOut (distinct ids)."""
    with tempfile.TemporaryDirectory() as d:
        m = generate(Path(d), seed=seed, messages_per_chat=40)
        contacts = [Contact(p["handle"]) for p in m["counterparts"]]
        consent = {c.identity: "full" for c in contacts}
        raw = []
        for path in sorted(Path(d).glob("*.txt")):
            ingest(path, owner_handles=[m["owner"]["handle"]], tz=ZoneInfo("Asia/Kolkata"), seen_hashes=set(), write=raw.append)
    out: list[RecordOut] = []
    process(raw, detector=Detector(contacts), pseudonyms=Pseudonymiser(b"synthetic-key-" + bytes([seed]) * 4),
            consent=consent, write=out.append, vault=lambda v: None)
    unique = {r.content_hash: r for r in out}
    return tuple(unique.values())


def make_record(n: int, *, thread: str = "Person-aaaaaaaa", text: str | None = None, author: str = "owner") -> RecordOut:
    when = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=n)
    body = text if text is not None else f"synthetic message number {n}"
    return RecordOut("whatsapp", when, author, thread, body, True, author == "owner",
                     content_hash("whatsapp", thread, author, when, body))


class FakeEmbedder:
    """Deterministic 1024-dim unit vectors from the text; no model download."""

    def __init__(self, name: str = "fake/embed-v1", dim: int = 1024):
        self.name, self.dim = name, dim

    def embed(self, texts, *, query: bool):
        import numpy as np

        rows = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256((self.name + t).encode()).digest()[:8], "big")
            v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows)
