"""Synthetic inputs for the elicitation arms: the elicited export, a profile file, the exemplar bank and the held-out bank. Invented text."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from learner_fakes import FakeProfileLLM
from splinter.eval import elicitation_arms as ea
from splinter.ingestion.model import content_hash
from splinter.twin.vignettes import HeldOutSet

UTC = timezone.utc
ELICIT_AT = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
CLOSED = datetime(2026, 1, 12, tzinfo=UTC)  # E
AS_OF = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)  # after E
ANSWERS = [("interview", "What do you value most?", "quiet mornings and honest friends zzvalue"),
           ("interview", "How do you decide about money?", "slowly, and I save first zzmoney"),
           ("attitudes", "On a free evening", "walk by the canal zzevening")]


def elicited_rows(n: int | None = None, start: datetime = ELICIT_AT) -> list[dict]:
    rows = []
    for i, (thread, prompt, answer) in enumerate(ANSWERS[:n]):
        when = start + timedelta(minutes=i * 5)
        text = f'Asked "{prompt}", I answered:\n{answer}'
        rows.append({"source_kind": "elicitation", "event_date": when.isoformat(), "author": "owner", "thread": thread, "text": text,
                     "quotable": True, "trainable": True, "content_hash": content_hash("elicitation", thread, "owner", when, text).hex()})
    return rows


def write_jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return path


def elicited_file(tmp: Path, rows=None, name="elicited.jsonl") -> tuple[Path, str]:
    path = write_jsonl(tmp / name, rows if rows is not None else elicited_rows())
    return path, ea.file_sha256(path)


def elicited(tmp: Path) -> ea.ElicitedRecords:
    path, sha = elicited_file(tmp)
    return ea.load_elicited(path, sha, CLOSED)


def profile_file(tmp: Path, el: ea.ElicitedRecords) -> tuple[Path, str]:
    data = ea.build_profile(el, FakeProfileLLM(), model="fake-profile-model")
    path = tmp / "profile.json"
    path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    return path, ea.file_sha256(path)


EXEMPLAR_BANK = {"version": "ex-v1", "vignettes": [
    {"id": "ex1", "scenario": "A synthetic offer arrives for a pottery weekend.", "options": {"a": "go to the pottery weekend", "b": "stay home and read"}},
    {"id": "ex2", "scenario": "The synthetic bakery has one loaf left.", "options": {"a": "buy it", "b": "leave it for the next person"}},
]}
HELDOUT_ROWS = [
    {"id": "h1", "scenario": "A synthetic ferry leaves in ten minutes and you are an hour from the quay with zzvalue on your mind.",
     "options": {"a": "run for it", "b": "take the next one"}, "probe": {"type": "value_pair"}, "contrast_seen": True, "riskier_option": "A"},
    {"id": "h2", "scenario": "A synthetic friend asks for a loan of a small sum, and zzmoney is tight.",
     "options": {"a": "lend it", "b": "decline kindly"}, "probe": {"type": "decision_style"}, "contrast_seen": False, "riskier_option": "A"},
    {"id": "h3", "scenario": "A synthetic job abroad is offered with a short deadline.",
     "options": {"a": "take it", "b": "stay"}, "probe": {"type": "risk"}, "contrast_seen": True, "riskier_option": "neither"},
]


def exemplar_events(at: datetime = ELICIT_AT + timedelta(hours=2)) -> list[dict]:
    def ev(vid, chosen, reason=None):
        ans = {"chosen": chosen, "rejected": "b" if chosen == "a" else "a", "vignette_version": "ex-v1", "answered_at": at.isoformat()}
        return {"decision_prompt_id": vid, "decision_answer": ans | ({"reason": reason} if reason else {})}

    return [ev("ex1", "a", "new things are worth a weekend"), ev("ex2", "b")]


def bank_files(tmp: Path, answered_at: datetime | None = None) -> SimpleNamespace:
    """The private files an E3 run reads: exemplar bank, the Owner's decision events, held-out items and their manifest."""
    (tmp / "exemplars.json").write_text(json.dumps(EXEMPLAR_BANK), encoding="utf-8")
    items = write_jsonl(tmp / "heldout.jsonl", HELDOUT_ROWS)
    manifest = tmp / "heldout_manifest.json"
    manifest.write_text(json.dumps(HeldOutSet.from_rows("ho-v1", HELDOUT_ROWS).to_dict()), encoding="utf-8")
    return SimpleNamespace(bank=tmp / "exemplars.json", answers=write_jsonl(tmp / "decisions.jsonl", exemplar_events(answered_at) if answered_at else exemplar_events()), items=items,
                           items_sha=ea.file_sha256(items), manifest=manifest)
