"""Run the H2a instrument over a set of replies and keep what it said (pre-registration Amendment 1d, item 3).

  python -m splinter.eval.h2a extract --items items.jsonl --out extractions.jsonl
  python -m splinter.eval.h2a score --hypothesis h2a --from-extractions extractions.jsonl --items items.jsonl \\
      [--check-sheet sheet.jsonl --check-key key.jsonl] [--holm-alpha 0.0125]    (the check: `h2a_check`)
  python -m splinter.eval.h2a annotation-sheets --items items.jsonl --human-out sheets.jsonl --adjudication-out adj.jsonl \
      --judge-verdicts-out verdicts.jsonl [--extractions extractions.jsonl]

Items, one per line: {"reply_id", "prompt_message", "reply_text", "evidence_lines": [str, ...]}.
Extractions, one per line, append-only: {"reply_id", "instrument_sha256", "model", "claims": [str], "supported": [bool],
"usage": {token counts}}. Each reply is extracted once; the judge, the validation and H2a all use these stored claims.

`--out` is required and has no default: real data lives in a private repository, never in this one.
Exit status of `extract`: 0 when every item has an extraction, 1 when some call failed (re-run to retry only those),
2 on bad input or an instrument mismatch. Nothing here logs reply text, evidence or claims; errors name a line number or a reply_id.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, TextIO

from ..private_files import PublicRepoError, appending, read_rows, write_private
from ..twin.errors import UpstreamError
from ..twin.pricing import Usage
from .h2a_instrument import BlindedExtractor, EvidenceJudge, instrument_sha256, score_reply

USAGE_KEYS = tuple(f.name for f in fields(Usage))


class ItemsError(ValueError):
    """A malformed items or extractions line; names the line number or reply_id only, never its content."""


class InstrumentMismatch(ValueError):
    """The output file holds lines written by another instrument version."""


@dataclass(frozen=True)
class Item:
    reply_id: str
    prompt_message: str
    reply_text: str
    evidence_lines: tuple[str, ...]


def load_items(source: Path | bytes) -> list[Item]:
    items, seen = [], set()
    for no, row in read_rows(source, "items", ItemsError):
        ok = (all(isinstance(row.get(k), str) for k in ("reply_id", "prompt_message", "reply_text"))
              and isinstance(row.get("evidence_lines"), list) and all(isinstance(e, str) for e in row["evidence_lines"]))
        if not ok:
            raise ItemsError(f"items line {no}: need reply_id, prompt_message, reply_text (strings) and evidence_lines (list of strings)")
        if row["reply_id"] in seen:
            raise ItemsError(f"items line {no}: duplicate reply_id")
        seen.add(row["reply_id"])
        items.append(Item(row["reply_id"], row["prompt_message"], row["reply_text"], tuple(row["evidence_lines"])))
    return items


def load_extractions(source: Path | bytes) -> list[dict]:
    rows, seen = [], set()
    for no, row in read_rows(source, "extractions", ItemsError):
        ok = (isinstance(row.get("reply_id"), str) and isinstance(row.get("instrument_sha256"), str)
              and isinstance(row.get("claims"), list) and all(isinstance(c, str) for c in row["claims"])
              and isinstance(row.get("supported"), list) and all(isinstance(s, bool) for s in row["supported"])
              and len(row["claims"]) == len(row["supported"]))
        if not ok:
            raise ItemsError(f"extractions line {no}: need reply_id, instrument_sha256, claims (strings) and supported (booleans, one per claim)")
        if row["reply_id"] in seen:
            raise ItemsError(f"extractions line {no}: duplicate reply_id")
        seen.add(row["reply_id"])
        rows.append(row)
    return rows


def check_complete(items: Sequence["Item"], rows: Sequence[dict]) -> None:
    """ItemsError unless the extractions are exactly the items' replies, made by one instrument."""
    want, got = {i.reply_id for i in items}, {r["reply_id"] for r in rows}
    if want != got:
        raise ItemsError(f"{len(want - got)} of {len(want)} items have no extraction and {len(got - want)} extractions are of no item: "
                         "H2a is scored on every item or not at all")
    if len({r["instrument_sha256"] for r in rows}) > 1:
        raise ItemsError("the extractions come from more than one instrument")


def extraction_clusters(rows: Sequence[dict]) -> list[tuple[int, int]]:
    """Per reply, (claims, ungrounded): a claim that is not supported is ungrounded; replies are the clusters."""
    return [(len(r["claims"]), sum(not s for s in r["supported"])) for r in rows]


def _check_sha(rows: Sequence[dict], sha: str) -> None:
    if any(r["instrument_sha256"] != sha for r in rows):
        raise InstrumentMismatch("the output file holds lines from a different instrument version; use a new --out file")


def _record(item: Item, sha: str, model: str, claims: Sequence[str], supported: Sequence[bool], usages: Sequence[Usage]) -> dict:
    total = {k: sum(getattr(u, k) for u in usages) for k in USAGE_KEYS}
    return {"reply_id": item.reply_id, "instrument_sha256": sha, "model": model, "claims": list(claims),
            "supported": list(supported), "usage": total}


@dataclass(frozen=True)
class ExtractSummary:
    items: int
    skipped: int
    extracted: int
    failed: int


def extract_all(items: Sequence[Item], out_path: Path, *, extractor: BlindedExtractor, judge: EvidenceJudge,
                log: TextIO | None = None) -> ExtractSummary:
    """Extract and judge every item not already in `out_path`, appending one line per reply as it finishes.

    A failed call writes nothing for that reply; its reply_id and the error class go to `log`, never any text.
    A later run retries it. Raises InstrumentMismatch before any call when the file has another instrument's lines."""
    log = log if log is not None else sys.stderr
    sha = instrument_sha256()
    existing = load_extractions(out_path) if out_path.exists() else []
    _check_sha(existing, sha)
    done = {r["reply_id"] for r in existing}
    skipped = extracted = failed = 0
    with appending(out_path) as add:
        for item in items:
            if item.reply_id in done:
                skipped += 1
                continue
            try:
                s = score_reply(extractor, judge, prompt_message=item.prompt_message, reply_text=item.reply_text,
                                evidence_lines=item.evidence_lines)
            except UpstreamError as e:
                failed += 1
                print(f"extract failed: reply_id={item.reply_id} error={type(e).__name__}", file=log)
                continue
            add(_record(item, sha, extractor.model, s.claim_texts, s.supported, s.usage))
            extracted += 1
    return ExtractSummary(len(items), skipped, extracted, failed)


def _write_new(path: Path, rows: Iterable[dict]) -> None:
    """Write JSONL to a path that must not exist yet: a sheet is never silently overwritten."""
    if path.exists():
        raise ItemsError(f"{path.name}: already exists; refusing to overwrite")
    write_private(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def human_sheet_rows(items: Sequence[Item]) -> list[dict]:
    """Blind sheets: what the marker (the Owner) sees. No instrument claims, verdicts or model ids."""
    return [{"reply_id": i.reply_id, "prompt_message": i.prompt_message, "reply_text": i.reply_text,
             "evidence_lines": list(i.evidence_lines), "human_claims": []} for i in items]


def adjudication_rows(items: Sequence[Item], extractions: Sequence[dict] | None) -> list[dict]:
    """The file `h2a_validation.load_annotations` reads, instrument side prefilled, human side empty.
    Each instrument claim carries its `text` so the Owner can fill `matches`, and not the judge's verdict (`judge_rows`)."""
    by_id = {r["reply_id"]: r for r in extractions or []}
    rows = []
    for i in items:
        inst: list[dict[str, Any]] = []
        if extractions is not None:
            if i.reply_id not in by_id:
                raise ItemsError(f"reply_id {i.reply_id}: no extraction; run extract first")
            r = by_id[i.reply_id]
            inst = [{"text": t, "matches": None} for t in r["claims"]]
        rows.append({"reply_id": i.reply_id, "human_claims": [], "instrument_claims": inst})
    return rows


def judge_rows(items: Sequence[Item], extractions: Sequence[dict] | None) -> list[dict]:
    """The judge's verdicts, one line per reply, apart from the file the Owner opens (Amendment 2k item 4)."""
    by_id = {r["reply_id"]: r for r in extractions or []}
    empty = {"claims": [], "supported": []}
    return [{"reply_id": i.reply_id, "claims": [{"text": t, "supported": s} for t, s in
                                                zip(by_id.get(i.reply_id, empty)["claims"], by_id.get(i.reply_id, empty)["supported"], strict=True)]}
            for i in items]


def write_annotation_sheets(items: Sequence[Item], extractions: Sequence[dict] | None, human_out: Path, adjudication_out: Path,
                            judge_out: Path) -> None:
    rows = adjudication_rows(items, extractions)  # may raise before any file exists
    paths = (human_out, adjudication_out, judge_out)
    if any(p.exists() for p in paths) or len(set(paths)) != len(paths):
        raise ItemsError("an output path already exists or two are the same; refusing to overwrite")
    _write_new(human_out, human_sheet_rows(items))
    _write_new(adjudication_out, rows)
    _write_new(judge_out, judge_rows(items, extractions))


def _make_client():
    """The only place an Anthropic client is created: reads ANTHROPIC_API_KEY from the environment."""
    import anthropic

    return anthropic.Anthropic()


def cli_extract(items_path: str, out_path: str) -> int:
    try:
        items = load_items(Path(items_path))
        client = _make_client()
        summary = extract_all(items, Path(out_path), extractor=BlindedExtractor(client), judge=EvidenceJudge(client))
    except (ItemsError, InstrumentMismatch, PublicRepoError, OSError) as e:
        print(f"error: {e if not isinstance(e, OSError) else type(e).__name__}", file=sys.stderr)
        return 2
    print(json.dumps(asdict(summary), sort_keys=True))
    return 1 if summary.failed else 0


def cli_annotation_sheets(items_path: str, extractions_path: str | None, human_out: str, adjudication_out: str, judge_out: str) -> int:
    try:
        items = load_items(Path(items_path))
        ext = load_extractions(Path(extractions_path)) if extractions_path else None
        write_annotation_sheets(items, ext, Path(human_out), Path(adjudication_out), Path(judge_out))
    except (ItemsError, PublicRepoError, OSError) as e:
        print(f"error: {e if not isinstance(e, OSError) else type(e).__name__}", file=sys.stderr)
        return 2
    print(json.dumps({"replies": len(items), "instrument_claims_prefilled": ext is not None}))
    return 0
