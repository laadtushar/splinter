"""Synthetic Owner corpus feeds Ingestion end to end (FR-8.4)."""

from __future__ import annotations

from zoneinfo import ZoneInfo

from splinter.ingestion import ingest
from splinter.synthetic import generate


def test_deterministic(tmp_path):
    a = generate(tmp_path / "a", seed=7)
    b = generate(tmp_path / "b", seed=7)
    assert a == b


def test_ground_truth_has_every_label_kind(tmp_path):
    m = generate(tmp_path, seed=1, messages_per_chat=80)
    kinds = {s["kind"] for msg in m["messages"] for s in msg["spans"]}
    labels = {msg["label"] for msg in m["messages"]} - {None}
    assert kinds == {"name", "stranger", "phone", "email"}
    assert labels == {"health", "secret", "vice", "third_party_health"}
    assert {p["consent"] for p in m["counterparts"]} == {"none", "context-only", "full"}


def test_spans_point_at_values(tmp_path):
    m = generate(tmp_path, seed=3)
    for msg in m["messages"]:
        for s in msg["spans"]:
            assert msg["text"][s["start"] : s["end"]] == s["value"]


def test_corpus_ingests_end_to_end_with_employer_excluded(tmp_path):
    m = generate(tmp_path, seed=2)
    owner = m["owner"]["handle"]
    seen: set[bytes] = set()
    written = []
    totals = {"parsed": 0, "excluded": 0, "failed": 0}
    for path in sorted(tmp_path.glob("*.txt")):
        report = ingest(
            path,
            owner_handles=[owner],
            tz=ZoneInfo("Asia/Kolkata"),
            seen_hashes=seen,
            write=written.append,
            is_excluded=lambda r: r.thread_ref.endswith("(work)"),
        )
        for k in totals:
            totals[k] += getattr(report, k)
    employer = sum(msg["employer"] for msg in m["messages"])
    assert totals["failed"] == 0
    assert totals["excluded"] == employer
    assert totals["parsed"] == len(m["messages"]) - employer
    assert sum(r.author_role == "owner" for r in written) == sum(
        msg["author"] == owner and not msg["employer"] for msg in m["messages"]
    )
