"""The Owner-written opinion prompts (preregistration §3 "Opinion"; H8 and the ranking subtask): seal them, and keep the real answers apart.

  python -m splinter.eval.opinions build --authored opinion_authored.jsonl --as-of 2026-12-22T09:00:00+05:30 \\
      --out opinion_manifest.json --answers-out opinion_answers.jsonl [--counts-out c.json]

**Input** (private): one JSON line per prompt, `{prompt, answer}`, both written by the Owner; exactly 60 (`--count`). Duplicate
prompts and empty texts are refused. `--as-of` is the moment before the Owner began answering, with a zone: one for every item.

**The manifest** (private: it holds the prompts; only its sha256 is published): {format, as_of, count, items: [{item_id, prompt,
answer_sha256}]}, never an answer. The item id is a hash of the prompt. **The answers file** holds `{item_id, real_answer}`, what
`rating_trials build --opinion-answers` reads.

**Replay**: `replay items --opinion-manifest` writes the items (no Record ids: no Record holds the answer) and `replay run
--opinion-manifest` runs them on the live index, As-of `as_of`, arms A0, A2 and A3 only. `rating_trials build` checks the replies
and the answers against the same manifest.

Both outputs go outside the public repo, mode 600, to a new file; stdout holds counts and hashes only. Errors name a line or item,
never content. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..feedback.export import PublicRepoError, refuse_public_repo
from .frozen import FreezeError, is_sha256
from .mqa_score import ScoreError, read_jsonl, sha256_bytes
from .questions import write_private
from .rating_trials import OPINION_PROMPTS
from .replay import OPINION_KIND
from .testset import canonical_bytes, manifest_hash

FORMAT = "opinion_prompts/1"


class OpinionError(ValueError):
    """An input the builder refuses; names a line number or a count, never content."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def item_id(prompt: str) -> str:
    return "opinion:" + _sha(prompt)[:16]


def _as_of(value: object) -> datetime | None:
    """An ISO 8601 instant with a zone, or None."""
    try:
        d = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo is not None else None


def build_manifest(rows: Sequence[Mapping], as_of: str, *, count: int = OPINION_PROMPTS) -> tuple[dict, list[dict]]:
    """(manifest, answers rows) from the Owner's {prompt, answer} rows, in the order given."""
    when = _as_of(as_of)
    if when is None:
        raise OpinionError("--as-of is an ISO 8601 date and time with a zone")
    items, answers, seen = [], [], set()
    for no, r in enumerate(rows, start=1):
        prompt, answer = r.get("prompt"), r.get("answer")
        if not (isinstance(prompt, str) and prompt.strip() and isinstance(answer, str) and answer.strip()):
            raise OpinionError(f"authored line {no}: need a prompt and an answer, both non-empty text")
        prompt, answer = prompt.strip(), answer.strip()
        if prompt.casefold() in seen:
            raise OpinionError(f"authored line {no}: the prompt repeats an earlier one")
        seen.add(prompt.casefold())
        items.append({"item_id": item_id(prompt), "prompt": prompt, "answer_sha256": _sha(answer)})
        answers.append({"item_id": item_id(prompt), "real_answer": answer})
    if len(items) != count:
        raise OpinionError(f"{len(items)} opinion prompts given, {count} needed")
    return {"format": FORMAT, "as_of": when.isoformat(), "count": count, "items": items}, answers


@dataclass(frozen=True)
class VerifiedOpinions:
    manifest: dict
    sha256: str


def load_verified(path: str | Path | None, expected_sha256: str | None) -> VerifiedOpinions:
    """The opinion manifest at `path`, checked against the sha256 `build` printed, and item by item."""
    if path is None:
        raise FreezeError("no opinion manifest given")
    if not is_sha256(expected_sha256):
        raise FreezeError("the opinion manifest sha256 (64 lower-case hex characters, printed by `opinions build`) is required")
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FreezeError(f"the opinion manifest cannot be read ({type(e).__name__})") from None
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT or not isinstance(manifest.get("items"), list) or not manifest["items"]:
        raise FreezeError("not an opinion manifest with items")
    got = manifest_hash(manifest)
    if got != expected_sha256:
        raise FreezeError(f"the opinion manifest hashes to {got[:12]}..., not the given {expected_sha256[:12]}...: refusing to run")
    if _as_of(manifest.get("as_of")) is None or manifest.get("count") != len(manifest["items"]):
        raise FreezeError("the opinion manifest has no as_of with a zone, or its count is wrong: refusing to run")
    seen = set()
    for n, it in enumerate(manifest["items"], start=1):
        ok = (isinstance(it, dict) and isinstance(it.get("prompt"), str) and it["prompt"].strip() and is_sha256(it.get("answer_sha256"))
              and it.get("item_id") == item_id(it["prompt"]) and it["item_id"] not in seen)
        if not ok:
            raise FreezeError(f"opinion manifest item {n}: not a prompt with its own id and an answer digest")
        seen.add(it["item_id"])
    return VerifiedOpinions(manifest, got)


def replay_items(manifest: Mapping) -> list[dict]:
    """The replay items (`replay.load_items` lines) of a verified manifest: each prompt, As-of the manifest's `as_of`."""
    return [{"item_id": it["item_id"], "prompt_message": it["prompt"], "as_of": manifest["as_of"], "record_ids": [], "kind": OPINION_KIND}
            for it in manifest["items"]]


def check_replay_items(items: Sequence, manifest: Mapping) -> None:
    """Every replay item is an item of the verified opinion manifest, unchanged: same id, prompt, As-of, and no Record."""
    by_id = {it["item_id"]: it for it in manifest["items"]}
    when = _as_of(manifest["as_of"])
    for item in items:
        m = by_id.get(item.item_id)
        if m is None or item.kind != OPINION_KIND or item.record_ids or item.prompt_message != m["prompt"] or item.as_of != when:
            raise FreezeError(f"item {item.item_id}: not an item of the verified opinion manifest")


def check_rating_inputs(manifest: Mapping, sha256: str, rows: Sequence[Mapping], answers: Mapping[str, str]) -> None:
    """For `rating_trials build`: every opinion reply was replayed from this manifest, unchanged, and every answer is the sealed one."""
    by_id = {it["item_id"]: it for it in manifest["items"]}
    when = _as_of(manifest["as_of"])
    for r in rows:
        m = by_id.get(r["item_id"])
        if (m is None or r.get("opinion_manifest_sha256") != sha256 or r.get("prompt_message") != m["prompt"]
                or _as_of(r.get("as_of")) != when):
            raise FreezeError(f"item {r['item_id']}: the opinion reply is not one of this opinion manifest")
    if set(answers) != set(by_id):
        raise FreezeError("the opinion answers are not for exactly the manifest's prompts")
    for i, text in answers.items():
        if _sha(text) != by_id[i]["answer_sha256"]:
            raise FreezeError(f"item {i}: the answer is not the one the manifest sealed")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.opinions", description="Seal the Owner-written opinion prompts and their answers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="the opinion manifest and the answers file from the Owner's {prompt, answer} lines")
    b.add_argument("--authored", type=Path, required=True, help="the Owner's private JSON Lines, {prompt, answer}")
    b.add_argument("--as-of", required=True, help="the moment before the Owner began answering, ISO 8601 with a zone")
    b.add_argument("--count", type=int, default=OPINION_PROMPTS)
    b.add_argument("--out", type=Path, required=True, help="the manifest (private: it holds the prompts)")
    b.add_argument("--answers-out", type=Path, required=True, help="the answers file `rating_trials build` reads (private)")
    b.add_argument("--counts-out", type=Path, help="also write the manifest's item count and sha256 (no prompt) to a new file")
    args = ap.parse_args(argv)
    try:
        outs = [p for p in (args.out, args.answers_out, args.counts_out) if p is not None]
        if len({p.resolve() for p in outs}) != len(outs) or any(p.exists() for p in outs):
            raise OpinionError("the manifest and the answers file must be two new files, and --counts-out a third")
        for p in outs:
            refuse_public_repo(p.parent)  # before either is written
        manifest, answers = build_manifest(read_jsonl(args.authored.read_bytes(), "authored"), args.as_of, count=args.count)
        data = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in answers).encode("utf-8")
        write_private(args.out, canonical_bytes(manifest))
        write_private(args.answers_out, data)
        if args.counts_out is not None:
            counts = {"items": len(manifest["items"]), "opinion_manifest_sha256": manifest_hash(manifest)}
            write_private(args.counts_out, (json.dumps(counts, sort_keys=True) + "\n").encode("utf-8"))
    except (OpinionError, ScoreError, PublicRepoError, FileExistsError, OSError, UnicodeDecodeError) as e:
        print(f"error: {type(e).__name__ if isinstance(e, UnicodeDecodeError) else e}", file=sys.stderr)
        return 2
    print(json.dumps({"items": len(manifest["items"]), "as_of": manifest["as_of"], "opinion_manifest_sha256": manifest_hash(manifest),
                      "answers_sha256": sha256_bytes(data)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
