"""The Self-model brief: what arm A1 and the full Twin carry in their system prompt (preregistration §2 arm table:
A1 "Persona prompt (Self-model brief), no retrieval"; A3 and A3o "retrieval + As-of filter + Self-model brief + ...";
Owner decision 2026-12-20: build it before the freeze so that A1 runs as registered; issue #110).

  python -m splinter.eval.self_model_brief build --records $PRIV/records.jsonl --manifest $PRIV/frozen.json \
      --expect-sha256 $SHA --max-cost-usd 5 --out $PRIV/self_model_brief.txt [--dry-run] [--names-denylist names.txt]
  python -m splinter.eval.self_model_brief verify --brief $PRIV/self_model_brief.txt --expect-sha256 $BRIEF_SHA

**What goes in.** Only the Owner's own Records (`author == "owner"`: their messages, documents, posts and their elicitation
answers, which enter the store as the Owner's own Records, dated when written) that are

  * dated before T (T is the frozen manifest's month, so its first instant is the cutoff: `month_of(Record) < T`),
  * quotable and not Vault (the brief reaches a Grantee's prompt, so nothing the Owner kept out of a Grantee's sight enters it),
  * not a frozen test item or in a test item's exchange (preregistration §3 point 3: the guard covers "Self-model
    extraction"; `FrozenTestSet.blocks`),
  * free of the names in the optional denylist (such a Record is never sent).

`select_inputs` applies those rules to a whole corpus and counts what each one left out. `build_brief` then refuses, with a
`PostTRecord` error, any Record dated at or after T that reaches it, and any Record that is not the Owner's, is not quotable
or is Vault: a second line behind the selection, so that a change to the selection cannot let a post-T Record through.
Elicitation answers written after T (Amendment 1g writes them after both vignette waves) are post-T Records and are refused
the same way: the elicited arms read them as Records As-of their own dates, never through the brief.

**How it is made.** Through the Twin's own Claude client (`client.messages.create` with a JSON schema answer, as
`twin.structured.create_structured` sends it), the question tools' model (`questions.MODEL`) and the Twin's price table
(`twin.pricing`). Map: the Owner's Records, oldest first, in batches of at most `CHUNK_CHARS`, each batch to a short list of
the Owner's dispositions. Reduce: one call merges the lists into the brief, at most `MAX_WORDS` words. If there are more than
`MAX_CHUNKS` batches an evenly spaced subset is read (and the counts say so). The run stops before any call that could take
total spend past `--max-cost-usd` (the call's worst case: every prompt character as one token, plus `max_tokens` of output),
and a failed, refused or truncated call stops it too; nothing is written then. `--dry-run` prints the counts and the
worst-case cost and makes no call.

**What comes out.** The brief describes values, how the Owner decides, if-then patterns and manner. It names no person,
date, place or event and quotes nothing (the prompt says so, and the output is refused if it holds a Pseudonym, an email, a
phone number, a link or a name from the denylist): it is a guide to dispositions, not a source of facts, so a reply still
needs a Record for every fact and the claim check still applies. The text goes to `--out` (mode 600, refused inside the public
repo, never overwritten) and its sha256 is the seal: `BRIEF_SHA` in the freeze addendum. Beside it, `<out>.meta.json`
(mode 600) holds only counts, hashes, the cutoff, the model, the prompt's sha256, the spend and the code version.
The Twin and the A1 backend read the brief through `splinter.twin.brief.load_brief`, which refuses a file that does not hash to
the published value.

The Anthropic SDK is imported only when a real run is made; the key comes from the SDK's default environment variable and is
never read or printed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..feedback.export import code_version_now
from ..privacy.pseudonyms import PSEUDONYM
from ..private_files import PublicRepoError, refuse_public_repo, write_private
from ..store.facets import KEPT_APART
from ..twin.brief import FORMAT, BriefError, load_brief, meta_path, text_sha256
from ..twin.errors import UpstreamError
from ..twin.leak import contains_pseudonym
from ..twin.pricing import PRICES_USD_PER_MTOK, Usage, cost_usd
from ..twin.structured import create_structured, json_format
from .devset import frozen_t
from .frozen import FreezeError, load_verified
from .questions import MODEL, CostCapReached, holds_name, load_names
from .testset import Candidate, FrozenTestSet, load_candidates, month_of

CHUNK_CHARS = 60_000  # about 15,000 tokens of Records per map call
MAX_RECORD_CHARS = 4_000  # one long document is cut here, so it cannot fill a batch alone
MAX_CHUNKS = 30  # more batches than this: an evenly spaced subset is read
MAX_WORDS = 700  # the brief's length cap (the Twin's cached prefix, so it stays short)
MAP_MAX_TOKENS = 2048
REDUCE_MAX_TOKENS = 4096  # headroom for adaptive thinking, which counts toward the cap
MAP_EFFORT, REDUCE_EFFORT = "low", "medium"
EXCLUSIONS = ("not_owner", "not_quotable", "vault", "kept_apart", "at_or_after_t", "frozen_test_item_or_exchange", "denylisted", "empty",
              "duplicate")
_CONTACT = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+|https?://|www\.|(?<!\d)\+?\d[\d ()-]{7,}\d", re.I)

MAP_SYSTEM = (
    "You study how one person thinks, decides and communicates, from a batch of their own messages and writing. In the "
    "texts, people's names are replaced by placeholders of the form Person-xxxxxxxx, and phone numbers, emails and "
    "addresses by <phone>, <email> and <address>. You write only about the owner, never about the people they talk to."
)
MAP_TEMPLATE = (
    "Here is a batch of the owner's own messages and writing, oldest first, each line headed by its month.\n\n"
    "<batch>\n{batch}\n</batch>\n\n"
    "List what this batch shows about the owner's dispositions, as short bullet points of at most 25 words each, at most "
    "12 points:\n"
    "- values and what they care about;\n"
    "- how they weigh and make choices;\n"
    "- if-then patterns: in this kind of situation they tend to respond this way (for example \"when a friend asks for a "
    "favour they cannot do, they say so plainly and offer something smaller\");\n"
    "- manner: tone, humour, directness, how they write, which languages they mix, how they change with the kind of person.\n"
    "Rules: describe tendencies, never events. Name no person, placeholder, company, place or date. Quote nothing. Leave "
    "out health, money amounts, secrets, relationships' details and anything one person's private business. A point "
    "must show in at least two places in the batch. If the batch shows nothing of this kind, return an empty list.\n"
    "Answer with the JSON object only."
)
MAP_SCHEMA = {"type": "object", "properties": {"points": {"type": "array", "items": {"type": "string"}}},
              "required": ["points"], "additionalProperties": False}
REDUCE_SYSTEM = (
    "You write a short description of one person's dispositions for an assistant that replies as them. You are given "
    "bullet points drawn from batches of their own writing; the points are all you know. Never add anything they do not "
    "say."
)
REDUCE_TEMPLATE = (
    "Here are bullet points about the owner, from {n} batches of their own writing:\n\n<points>\n{points}\n</points>\n\n"
    "Write the owner's Self-model brief: at most {words} words, in the third person (\"they\"), "
    "plain prose or short lists under these headings: Values; How they decide; If-then patterns; Manner.\n"
    "Rules: keep a tendency only if several batches support it, and say how strong it is (\"usually\", \"sometimes\"). Drop "
    "anything specific to one event, person, place, company or date. Name no person or placeholder, give no number, date "
    "or quote, and say nothing a stranger could use to find who they are. Describe dispositions only: it is not a "
    "biography and states no fact about their life. If the points are too thin to say anything, return an empty brief.\n"
    "Answer with the JSON object only."
)
REDUCE_SCHEMA = {"type": "object", "properties": {"brief": {"type": "string"}}, "required": ["brief"], "additionalProperties": False}
MAP_PARAMS = {"max_tokens": MAP_MAX_TOKENS, "output_config": {**json_format(MAP_SCHEMA), "effort": MAP_EFFORT}}
REDUCE_PARAMS = {"max_tokens": REDUCE_MAX_TOKENS, "output_config": {**json_format(REDUCE_SCHEMA), "effort": REDUCE_EFFORT}}
PROMPT_SHA256 = hashlib.sha256(json.dumps(
    {"map": {"system": MAP_SYSTEM, "template": MAP_TEMPLATE, "params": MAP_PARAMS},
     "reduce": {"system": REDUCE_SYSTEM, "template": REDUCE_TEMPLATE, "params": REDUCE_PARAMS},
     "chunk_chars": CHUNK_CHARS, "max_record_chars": MAX_RECORD_CHARS, "max_chunks": MAX_CHUNKS, "max_words": MAX_WORDS},
    sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class BriefBuildError(BriefError):
    """The brief cannot be built from what was given; names counts and error classes, never text."""


class PostTRecord(BriefBuildError):
    """A Record dated at or after T reached the brief. The brief is built from before T only."""


# --- the inputs --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Selection:
    records: list[Candidate]
    excluded: dict[str, int]
    total: int


def refusal(c: Candidate, t: str) -> str | None:
    """Why this Record may never reach the brief (None when it may): the rules `build_brief` re-checks on its input."""
    if month_of(c) >= t:
        return "at_or_after_t"
    if c.author != "owner":
        return "not_owner"
    if not c.quotable:
        return "not_quotable"
    if c.vault_kinds:
        return "vault"
    if c.channel in KEPT_APART:  # the brief is in every friend's chat, and no friend's Grant holds these
        return "kept_apart"
    return None


def select_inputs(candidates: Iterable[Candidate], *, t: str, frozen: FrozenTestSet | None = None,
                  names: Sequence[str] = ()) -> Selection:
    """The Records the brief is built from, oldest first, and how many each rule left out (`EXCLUSIONS`)."""
    kept: list[Candidate] = []
    excluded = dict.fromkeys(EXCLUSIONS, 0)
    seen: set[str] = set()
    total = 0
    for c in sorted(candidates, key=lambda c: (c.event_date, c.content_hash)):
        total += 1
        why = refusal(c, t)
        if why is None and frozen is not None and frozen.blocks(c.content_hash):
            why = "frozen_test_item_or_exchange"
        if why is None and not c.text.strip():
            why = "empty"
        if why is None and c.content_hash in seen:
            why = "duplicate"
        if why is None and names and holds_name(c.text, names):
            why = "denylisted"
        if why:
            excluded[why] += 1
            continue
        seen.add(c.content_hash)
        kept.append(c)
    return Selection(kept, excluded, total)


def chunk(records: Sequence[Candidate], *, chunk_chars: int = CHUNK_CHARS, max_record_chars: int = MAX_RECORD_CHARS) -> list[str]:
    """Batches of at most `chunk_chars` characters, each line headed by its month (never a day), in date order."""
    out: list[list[str]] = []
    size = 0
    for c in records:
        line = f"[{month_of(c)}] " + " ".join(c.text.split())[:max_record_chars]
        if not out or size + len(line) + 1 > chunk_chars:
            out.append([])
            size = 0
        out[-1].append(line)
        size += len(line) + 1
    return ["\n".join(lines) for lines in out]


def pick_chunks(chunks: Sequence[str], limit: int = MAX_CHUNKS) -> list[str]:
    """All the batches, or `limit` evenly spaced ones from the first to the last."""
    if len(chunks) <= limit:
        return list(chunks)
    return [chunks[round(i * (len(chunks) - 1) / (limit - 1))] for i in range(limit)]


def inputs_sha256(records: Iterable[Candidate]) -> str:
    """One digest of the sorted Record ids the brief was built from: the meta file carries it, never the ids."""
    return hashlib.sha256("\n".join(sorted(c.content_hash for c in records)).encode("utf-8")).hexdigest()


# --- building ----------------------------------------------------------------------------------------------------

def worst_case(system: str, prompt: str, max_tokens: int, model: str) -> float:
    """An upper bound on one call's cost: every character as one input token, plus `max_tokens` of output."""
    p = PRICES_USD_PER_MTOK[model]
    return (len(system) + len(prompt) + 64) * p.input_per_mtok / 1e6 + max_tokens * p.output_per_mtok / 1e6


@dataclass
class Built:
    text: str
    usage: Usage = field(default_factory=Usage)
    spent_usd: float = 0.0
    calls: int = 0
    chunks_total: int = 0
    chunks_read: int = 0


def plan(records: Sequence[Candidate], model: str = MODEL) -> dict[str, Any]:
    """Batches and the worst-case cost of the whole run, without any call."""
    chunks = chunk(records)
    read = pick_chunks(chunks)
    cost = sum(worst_case(MAP_SYSTEM, MAP_TEMPLATE.format(batch=b), MAP_MAX_TOKENS, model) for b in read)
    points = "\n".join("- " + "x" * 25 * 7 for _ in range(12 * len(read)))  # 12 points of 25 words per batch, at most
    cost += worst_case(REDUCE_SYSTEM, REDUCE_TEMPLATE.format(n=len(read), points=points, words=MAX_WORDS), REDUCE_MAX_TOKENS, model)
    return {"chunks_total": len(chunks), "chunks_read": len(read), "calls": len(read) + 1, "worst_case_usd": round(cost, 4)}


def check_text(text: str, names: Sequence[str] = ()) -> str:
    """The brief as it will be sealed, or `BriefBuildError`: nothing identifying, nothing too long, not empty."""
    text = text.strip()
    if not text:
        raise BriefBuildError("the model wrote an empty brief: the inputs are too thin to say anything")
    if len(text.split()) > MAX_WORDS * 1.3:
        raise BriefBuildError(f"the brief is over {int(MAX_WORDS * 1.3)} words")
    if PSEUDONYM.search(text) or contains_pseudonym(text):
        raise BriefBuildError("the brief holds a Pseudonym: it names a person")
    if _CONTACT.search(text):
        raise BriefBuildError("the brief holds an email, a link or a phone number")
    if names and holds_name(text, names):
        raise BriefBuildError("the brief holds a name from the denylist")
    return text


def build_brief(client: Any, records: Sequence[Candidate], *, t: str, max_cost_usd: float, model: str = MODEL,
                names: Sequence[str] = ()) -> Built:
    """Build the brief from `records`, which must all be the Owner's own, quotable, non-Vault and dated before `t`.

    Raises `PostTRecord` for any Record dated at or after `t`, `BriefBuildError` for any other Record the brief may not
    read, for a call that fails or a text that fails `check_text`, and `CostCapReached` before a call that could take total
    spend past `max_cost_usd`. Nothing partial is returned."""
    if model not in PRICES_USD_PER_MTOK:
        raise BriefBuildError(f"no price for model {model}: its spend cannot be capped")
    if not (isinstance(max_cost_usd, (int, float)) and max_cost_usd > 0):
        raise BriefBuildError("--max-cost-usd must be a positive number")
    for c in records:
        why = refusal(c, t)
        if why == "at_or_after_t":
            raise PostTRecord(f"a Record dated {month_of(c)} is at or after T = {t}: the brief is built from before T only")
        if why:
            raise BriefBuildError(f"a Record the brief may not read ({why})")
    if not records:
        raise BriefBuildError("no Record to build the brief from")
    built = Built("", chunks_total=len(chunk(records)))
    read = pick_chunks(chunk(records))
    built.chunks_read = len(read)

    def call(system: str, prompt: str, params: dict, what: str) -> dict:
        if built.spent_usd + worst_case(system, prompt, params["max_tokens"], model) > max_cost_usd:
            raise CostCapReached(f"spent ${built.spent_usd:.4f} of ${max_cost_usd:.2f}; the next call could pass the cap: "
                                 f"stopped before it ({built.calls} calls made, nothing written)")
        try:
            obj, usage = create_structured(client, model=model, system=system, messages=[{"role": "user", "content": prompt}],
                                           params=params, what=what)
        except UpstreamError as e:
            raise BriefBuildError(str(e)) from None
        built.calls += 1
        built.usage = Usage(built.usage.input_tokens + usage.input_tokens, built.usage.cache_read_tokens + usage.cache_read_tokens,
                            built.usage.cache_creation_tokens + usage.cache_creation_tokens, built.usage.output_tokens + usage.output_tokens)
        built.spent_usd = round(built.spent_usd + cost_usd(model, usage), 8)
        return obj

    points: list[str] = []
    for batch in read:
        obj = call(MAP_SYSTEM, MAP_TEMPLATE.format(batch=batch), MAP_PARAMS, "brief batch")
        got = obj.get("points")
        if not (isinstance(got, list) and all(isinstance(p, str) for p in got)):
            raise BriefBuildError("a batch answer was not a list of points")
        points += [" ".join(p.split()) for p in got if p.strip()]
    if not points:
        raise BriefBuildError("no batch showed any disposition: the inputs are too thin to say anything")
    obj = call(REDUCE_SYSTEM, REDUCE_TEMPLATE.format(n=len(read), points="\n".join("- " + p for p in points), words=MAX_WORDS),
               REDUCE_PARAMS, "brief")
    if not isinstance(obj.get("brief"), str):
        raise BriefBuildError("the brief answer was not text")
    built.text = check_text(obj["brief"], names)
    return built


def seal(out: Path, built: Built, *, t: str, selection: Selection, frozen_sha256: str | None, model: str, max_cost_usd: float,
         now: datetime | None = None, code_version: str | None = None) -> dict:
    """Write the brief (`out`, mode 600) and its meta file; return the meta, whose `brief_sha256` is the seal."""
    now = now or datetime.now(timezone.utc)
    meta = {"format": FORMAT, "brief_sha256": text_sha256(built.text), "t": t, "built_on": f"{now:%Y-%m-%d}", "model": model,
            "prompt_sha256": PROMPT_SHA256, "code_version": code_version or code_version_now(),
            "frozen_manifest_sha256": frozen_sha256, "words": len(built.text.split()),
            "inputs": {"records": len(selection.records), "inputs_sha256": inputs_sha256(selection.records),
                       "corpus_records": selection.total, "excluded": selection.excluded,
                       "chunks_total": built.chunks_total, "chunks_read": built.chunks_read},
            "calls": built.calls, "usage": {"input_tokens": built.usage.input_tokens, "output_tokens": built.usage.output_tokens},
            "cost_usd": built.spent_usd, "max_cost_usd": max_cost_usd}
    write_private(out, built.text.encode("utf-8"))
    write_private(meta_path(out), (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return meta


# --- CLI ---------------------------------------------------------------------------------------------------------

def _client():
    import anthropic  # the `serve` extra; imported only for a real run

    return anthropic.Anthropic()


def main(argv: Sequence[str] | None = None, *, client: Any = None, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.self_model_brief",
                                 description="Build and verify the Owner's sealed Self-model brief (arm A1, the full Twin).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the brief from the Owner's own pre-T Records (costs money; capped)")
    b.add_argument("--records", type=Path, required=True, help="the freeze builder's Records (`freeze_input --candidates-out`, private)")
    b.add_argument("--manifest", type=Path, required=True, help="the frozen manifest: gives T and the test-item guard")
    b.add_argument("--expect-sha256", required=True, help="the frozen manifest sha256 published in the freeze addendum")
    b.add_argument("--max-cost-usd", type=float, required=True, help="total spend cap; fails closed, writes nothing past it")
    b.add_argument("--names-denylist", type=Path, help="private file of real names; a Record holding one is never sent")
    b.add_argument("--dry-run", action="store_true", help="print the counts and the worst-case cost; no call, no file")
    b.add_argument("--out", type=Path, required=True, help="the brief's text, outside the public repo, mode 600, never overwritten")
    v = sub.add_parser("verify", help="check that a brief file hashes to the published sha256 and prints its meta (no text)")
    v.add_argument("--brief", type=Path, required=True)
    v.add_argument("--expect-sha256", required=True, help="BRIEF_SHA from the freeze addendum")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "verify":
            brief = load_brief(args.brief, args.expect_sha256)
            meta = json.loads(meta_path(args.brief).read_text(encoding="utf-8"))
            print(json.dumps({"brief_sha256": brief.sha256, "t": brief.t, "words": len(brief.text.split()),
                              "frozen_manifest_sha256": meta.get("frozen_manifest_sha256"), "prompt_sha256": meta.get("prompt_sha256")},
                             sort_keys=True))
            return 0
        refuse_public_repo(args.out.parent)  # before any Record is read
        if args.out.exists() or meta_path(args.out).exists():
            raise FileExistsError(f"{args.out} (or its meta file) exists: the brief is never overwritten")
        freeze = load_verified(args.manifest, args.expect_sha256)
        t = frozen_t(freeze.manifest)
        selection = select_inputs(load_candidates(args.records), t=t, frozen=freeze.frozen, names=load_names(args.names_denylist))
        summary = {"t": t, "frozen_manifest_sha256": freeze.sha256, "corpus_records": selection.total, "records": len(selection.records),
                   "excluded": selection.excluded, **plan(selection.records)}
        if not selection.records:
            raise BriefBuildError("no Owner Record before T survives the rules: there is nothing to build the brief from")
        if args.dry_run:
            print(json.dumps({**summary, "dry_run": True, "max_cost_usd": args.max_cost_usd}, sort_keys=True))
            return 0
        try:
            built = build_brief(client if client is not None else _client(), selection.records, t=t, max_cost_usd=args.max_cost_usd,
                                names=load_names(args.names_denylist))
        except CostCapReached as e:
            print(f"error: cost cap: {e}", file=sys.stderr)
            return 3
        meta = seal(args.out, built, t=t, selection=selection, frozen_sha256=freeze.sha256, model=MODEL,
                    max_cost_usd=args.max_cost_usd, now=now)
    except (BriefError, FreezeError, PublicRepoError, FileExistsError, OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"brief_sha256": meta["brief_sha256"], "t": t, "words": meta["words"], "records": meta["inputs"]["records"],
                      "chunks_read": built.chunks_read, "chunks_total": built.chunks_total, "calls": built.calls,
                      "cost_usd": built.spent_usd, "max_cost_usd": args.max_cost_usd, "out": str(args.out),
                      "meta": str(meta_path(args.out))}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
