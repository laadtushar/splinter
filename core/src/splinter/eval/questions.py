"""Memory-QA questions for both sets: Claude drafts one per anchor, the Owner approves, edits or rejects each
(Owner decision 2026-12-19; preregistration §3 "Memory QA", §7 step 3).

One tool serves the pre-T development set (`devset anchors`) and the frozen memory-QA set (`frozen_qa anchors`): both
write anchors as JSON Lines {record_id, relationship_class, channel, style_pool}.

  python -m splinter.eval.questions draft --anchors <dir>/dev_anchors.jsonl --records records.jsonl --set dev \
      --max-cost-usd 5 --out <dir>/dev_drafts.jsonl
  python -m splinter.eval.questions review --drafts <dir>/dev_drafts.jsonl --records records.jsonl --out <dir>/dev_review.csv
  (the Owner fills `decision` and, where they change the question, `edited_query`, in batches, over days, following
  the guide written beside the CSV, `dev_review.csv.README.txt`)
  python -m splinter.eval.questions apply --review <dir>/dev_review.csv --drafts <dir>/dev_drafts.jsonl \
      --out <dir>/dev_queries.jsonl

`draft` sends each anchor Record's text, and nothing else of it, to `MODEL` with the fixed prompt below, and asks for a
question the Owner might plausibly ask that this Record answers, in other words than the Record's. The text is the
Record store's: Privacy wrote it with Pseudonyms in place of names and placeholders in place of phone numbers, emails and
addresses (`privacy.process.RecordOut`), and `records.jsonl` (the freeze builder's input) carries that text. This module
never reads a Pseudonym key and takes no raw text; `--names-denylist` (one real name per line, private) refuses any
Record that still holds one, so it is never sent. Each draft row records the prompt's sha256 (`PROMPT_SHA256`), the
model asked for and the model that answered, the token usage and the cost (`twin.pricing`). The run stops before any call
that could take total spend past `--max-cost-usd` (the call's worst case: its whole prompt, counted as one token per
character, and `max_tokens` of output), so it fails closed; a re-run resumes, counting the spend already in the file.

Lexical overlap: for each draft, the share of its content words (stop words and Pseudonyms left out) that occur in the
Record, and the longest run of words it shares with the Record. A draft at or above `--overlap-threshold` (share) or
`--max-shared-run` (words) is flagged in the review file, so the Owner can reword it; the overlap of the final questions
is reported by `apply`, for the paper.

`apply` writes {record_id, query, decision} lines, `decision` "approved" (the draft as written) or "edited" (the Owner's
text, which always wins over the draft); rejected, unreviewed and invalid rows are dropped and counted. The queries file
is what `devset build --queries` and `frozen_qa build --queries` read. A summary (counts, the share edited, overlap, the
prompt sha256, model and drafting cost) is written beside it for the freeze addendum.

Every output goes outside the public repo (`refuse_public_repo`), mode 600, and is never overwritten (the drafts file is
appended to, for resumption). Nothing is printed but counts, ids and error class names. No database driver; the
Anthropic SDK is imported only by the CLI when it drafts for real.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import statistics
import sys
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..privacy.pseudonyms import PSEUDONYM
from ..twin.pricing import PRICES_USD_PER_MTOK, Usage, cost_usd
from .testset import Candidate, load_candidates

MODEL = "claude-sonnet-5-5"  # Owner decision 2026-12-19; Claude 5.x takes no temperature or seed
MAX_TOKENS = 2048  # headroom for adaptive thinking (counted in output) plus a one-line JSON answer
EFFORT = "low"  # one short question per call; effort is the only depth control on this model
OVERLAP_THRESHOLD = 0.5  # share of the draft's content words found in the Record
MAX_SHARED_RUN = 4  # a run of this many words copied from the Record is a quote
SETS = ("dev", "frozen")
ANCHOR_FIELDS = ("record_id", "relationship_class", "channel", "style_pool")

SYSTEM = (
    "You write evaluation questions for a memory test of a personal assistant that answers its owner's questions from "
    "the owner's own message history. In the messages, people's names are replaced by placeholders of the form "
    "Person-xxxxxxxx, and phone numbers, emails and addresses by <phone>, <email> and <address>. Treat a placeholder "
    "as the name it stands for and keep it exactly as written."
)
TEMPLATE = (
    "Here is one message from the owner's history (channel: {channel}).\n\n"
    "<message>\n{record}\n</message>\n\n"
    "Write one question the owner might plausibly ask their assistant months later, whose answer is in this message.\n"
    "- The question must be answerable from this message alone, and its answer specific to it: a fact, plan, opinion, "
    "event or detail the message states.\n"
    "- Ask it as the owner would, in their own voice (for example \"When did I ...\", \"What did Person-... say "
    "about ...\").\n"
    "- Do not reuse the message's distinctive wording: paraphrase, use other words for its key terms, and never copy a "
    "run of three or more words from it. Placeholders such as Person-xxxxxxxx may be kept as they are.\n"
    "- One sentence, under 25 words, in English unless the message is entirely in another language.\n"
    "- If the message holds nothing a person could sensibly ask about later (a greeting, a reaction, a bare "
    "acknowledgement), set answerable to false and question to an empty string.\n"
    "Answer with the JSON object only."
)
SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}, "answerable": {"type": "boolean"}},
    "required": ["question", "answerable"],
    "additionalProperties": False,
}
PARAMS = {"max_tokens": MAX_TOKENS, "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}, "effort": EFFORT}}
PROMPT_SHA256 = hashlib.sha256(json.dumps({"system": SYSTEM, "template": TEMPLATE, "params": PARAMS}, sort_keys=True,
                                          ensure_ascii=False).encode("utf-8")).hexdigest()
REVIEW_COLUMNS = ("row", "record_id", "set", "channel", "relationship_class", "record_text", "draft", "answerable",
                  "overlap_share", "longest_shared_run", "flag", "decision", "edited_query", "note")
DECISIONS = {"approve": "approve", "approved": "approve", "a": "approve", "yes": "approve", "y": "approve",
             "edit": "edit", "edited": "edit", "e": "edit",
             "reject": "reject", "rejected": "reject", "r": "reject", "no": "reject", "n": "reject"}
_STOP = frozenset(
    "a an the and or but if of to in on at by for with from about as into over after before than then so that this these "
    "those it its is are was were be been being am do does did done have has had having i me my mine we us our you your "
    "he him his she her they them their what when where which who whom whose why how did can could would should will "
    "shall may might must not no yes there here any some all ever just also very much more most up down out off".split())
_WORD = re.compile(r"\w+", re.UNICODE)


class CostCapReached(RuntimeError):
    """The next call could take total spend past the cap: the run stops before making it."""


class QuestionsError(ValueError):
    """A malformed input line or a mismatched file; names the line number or record id only, never content."""


# --- private files ---------------------------------------------------------------------------------------------

def write_private(path: Path, data: bytes) -> None:
    """Write a new file outside the public repo, mode 600; never overwrites."""
    from ..feedback.export import refuse_public_repo

    refuse_public_repo(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(data)


def _open_append_private(path: Path):
    from ..feedback.export import refuse_public_repo

    refuse_public_repo(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


def _jsonl(path: Path, what: str) -> Iterable[tuple[int, Any]]:
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if raw.strip():
            try:
                yield no, json.loads(raw)
            except ValueError:
                raise QuestionsError(f"{what} line {no}: not JSON") from None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- inputs ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Anchor:
    record_id: str
    relationship_class: str
    channel: str
    style_pool: str


def load_anchors(path: Path) -> list[Anchor]:
    out, seen = [], set()
    for no, r in _jsonl(path, "anchors"):
        if not (isinstance(r, dict) and all(isinstance(r.get(k), str) for k in ANCHOR_FIELDS)):
            raise QuestionsError(f"anchors line {no}: need {', '.join(ANCHOR_FIELDS)}")
        if r["record_id"] in seen:
            raise QuestionsError(f"anchors line {no}: a second anchor for the same Record")
        seen.add(r["record_id"])
        out.append(Anchor(*(r[k] for k in ANCHOR_FIELDS)))
    if not out:
        raise QuestionsError("no anchors")
    return out


def load_names(path: Path | None) -> list[str]:
    """Real names that must never reach the model or a query (private file, one per line; '#' starts a comment)."""
    if path is None:
        return []
    names = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        n = _fold(raw.split("#", 1)[0])
        if n:
            names.append(n)
    return names


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def holds_name(text: str, names: Sequence[str]) -> bool:
    folded = _fold(text)
    return any(re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", folded) for n in names)


# --- overlap ---------------------------------------------------------------------------------------------------

def _words(text: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(PSEUDONYM.sub(" ", text))]


def overlap(question: str, record: str) -> dict:
    """{share: content words of the question found in the Record, run: longest run of question words that occurs, in
    order and contiguous, in the Record}. Pseudonyms are left out of both: naming the person is allowed."""
    q, r = _words(question), _words(record)
    content = [w for w in q if w not in _STOP and len(w) > 1]
    rset = set(r)
    share = round(sum(w in rset for w in content) / len(content), 4) if content else 0.0
    best = 0
    for i in range(len(q)):  # questions are short: a quadratic scan is fine
        for j in range(len(r)):
            k = 0
            while i + k < len(q) and j + k < len(r) and q[i + k] == r[j + k]:
                k += 1
            best = max(best, k)
    return {"share": share, "run": best}


def flagged(ov: Mapping, *, threshold: float, max_run: int) -> bool:
    return ov["share"] >= threshold or ov["run"] >= max_run


# --- drafting --------------------------------------------------------------------------------------------------

def render(record_text: str, channel: str) -> str:
    return TEMPLATE.format(channel=channel, record=record_text)


def worst_case_cost(prompt: str, *, model: str = MODEL) -> float:
    """An upper bound on one call's cost: every character of system and prompt as one input token (Claude tokens
    average several characters), plus `MAX_TOKENS` of output."""
    p = PRICES_USD_PER_MTOK[model]
    return (len(SYSTEM) + len(prompt) + 64) * p.input_per_mtok / 1e6 + MAX_TOKENS * p.output_per_mtok / 1e6


@dataclass
class DraftRun:
    drafted: int = 0
    no_question: int = 0
    failed: int = 0
    skipped_done: int = 0
    denylisted: int = 0
    missing_record: int = 0
    flagged: int = 0
    spent_usd: float = 0.0
    stopped_by_cap: bool = False
    rows: list[dict] = field(default_factory=list)


def _usage_dict(u: Usage) -> dict:
    return {"input_tokens": u.input_tokens, "cache_read_tokens": u.cache_read_tokens,
            "cache_creation_tokens": u.cache_creation_tokens, "output_tokens": u.output_tokens}


def call_model(client: Any, prompt: str, *, model: str = MODEL) -> tuple[dict | None, str, Usage, str]:
    """(parsed answer or None, status, usage, served model). Never raises on a bad answer and never keeps its text:
    status "ok", "refusal", "max_tokens", "invalid" or "error:<class>"."""
    try:
        r = client.messages.create(model=model, system=SYSTEM, messages=[{"role": "user", "content": prompt}], **PARAMS)
    except Exception as e:  # SDK errors can echo request details: keep the class name only
        return None, f"error:{type(e).__name__}", Usage(), model
    usage = Usage.from_api(getattr(r, "usage", None))
    served = str(getattr(r, "model", None) or model)
    stop = getattr(r, "stop_reason", None)
    if stop in ("refusal", "max_tokens"):
        return None, stop, usage, served
    text = next((b.text for b in getattr(r, "content", []) if getattr(b, "type", "") == "text"), "")
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return None, "invalid", usage, served
    if not (isinstance(obj, dict) and isinstance(obj.get("question"), str) and isinstance(obj.get("answerable"), bool)):
        return None, "invalid", usage, served
    return obj, "ok", usage, served


def read_drafts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [r for _, r in _jsonl(path, "drafts")]


def latest_drafts(rows: Iterable[dict]) -> dict[str, dict]:
    """The last row per record id (a re-run appends a retry after a failed row)."""
    out: dict[str, dict] = {}
    for r in rows:
        out[r["record_id"]] = r
    return out


DONE = ("ok", "no_question")


def draft(client: Any, anchors: Sequence[Anchor], records: Mapping[str, Candidate], out: Path, *, max_cost_usd: float,
          set_name: str, anchors_sha256: str, names: Sequence[str] = (), threshold: float = OVERLAP_THRESHOLD,
          max_run: int = MAX_SHARED_RUN, model: str = MODEL) -> DraftRun:
    """Draft one question per anchor into `out` (JSON Lines, appended, mode 600). Resumes: an anchor already drafted is
    skipped, and the spend already recorded counts toward `max_cost_usd`. Raises `CostCapReached` (after writing every
    finished row) before a call that could pass the cap."""
    if model not in PRICES_USD_PER_MTOK:
        raise QuestionsError(f"no price for model {model}: its spend cannot be capped")
    if set_name not in SETS:
        raise QuestionsError(f"--set must be one of {', '.join(SETS)}")
    if not (isinstance(max_cost_usd, (int, float)) and max_cost_usd > 0):
        raise QuestionsError("--max-cost-usd must be a positive number")
    previous = read_drafts(out)
    for r in previous:
        if r.get("prompt_sha256") != PROMPT_SHA256 or r.get("model") != model or r.get("set") != set_name \
                or r.get("anchors_sha256") != anchors_sha256:
            raise QuestionsError("the drafts file was made with another prompt, model, set or anchors file: use a new --out")
    run = DraftRun(spent_usd=round(sum(float(r.get("cost_usd", 0.0)) for r in previous), 8))
    done = {rid for rid, r in latest_drafts(previous).items() if r.get("status") in DONE}
    with _open_append_private(out) as f:
        for a in anchors:
            if a.record_id in done:
                run.skipped_done += 1
                continue
            c = records.get(a.record_id)
            base = {"record_id": a.record_id, "set": set_name, "anchors_sha256": anchors_sha256, "relationship_class": a.relationship_class,
                    "channel": a.channel, "style_pool": a.style_pool, "prompt_sha256": PROMPT_SHA256, "model": model,
                    "overlap_threshold": threshold, "max_shared_run": max_run}
            if c is None:
                run.missing_record += 1
                row = {**base, "status": "missing_record", "draft": "", "answerable": False, "served_model": None,
                       "usage": _usage_dict(Usage()), "cost_usd": 0.0, "overlap": None, "flag": False}
            elif names and holds_name(c.text, names):
                run.denylisted += 1  # never sent
                row = {**base, "status": "denylisted", "draft": "", "answerable": False, "served_model": None,
                       "usage": _usage_dict(Usage()), "cost_usd": 0.0, "overlap": None, "flag": False}
            else:
                prompt = render(c.text, a.channel)
                if run.spent_usd + worst_case_cost(prompt, model=model) > max_cost_usd:
                    run.stopped_by_cap = True
                    raise CostCapReached(f"spent ${run.spent_usd:.4f} of ${max_cost_usd:.2f}; the next call could pass the cap: "
                                         f"stopped before it ({run.drafted} drafted this run)")
                obj, status, usage, served = call_model(client, prompt, model=model)
                cost = cost_usd(model, usage)
                run.spent_usd = round(run.spent_usd + cost, 8)
                question = obj["question"].strip() if obj else ""
                if status == "ok" and (not obj["answerable"] or not question):
                    status = "no_question"
                ov = overlap(question, c.text) if question else None
                flag = bool(ov and flagged(ov, threshold=threshold, max_run=max_run))
                row = {**base, "status": status, "draft": question if status == "ok" else "",
                       "answerable": bool(obj and obj["answerable"]), "served_model": served, "usage": _usage_dict(usage),
                       "cost_usd": cost, "overlap": ov if status == "ok" else None, "flag": flag and status == "ok"}
                if status == "ok":
                    run.drafted += 1
                    run.flagged += int(row["flag"])
                elif status == "no_question":
                    run.no_question += 1
                else:
                    run.failed += 1
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            f.flush()
            run.rows.append(row)
    return run


def draft_summary(rows: Iterable[dict]) -> dict:
    all_rows = list(rows)
    latest = latest_drafts(all_rows)
    ok = [r for r in latest.values() if r.get("status") == "ok"]
    shares = [r["overlap"]["share"] for r in ok]
    statuses: dict[str, int] = {}
    for r in latest.values():
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    return {"anchors": len(latest), "status": dict(sorted(statuses.items())), "flagged": sum(bool(r.get("flag")) for r in ok),
            "overlap_share_mean": round(statistics.fmean(shares), 4) if shares else None,
            "overlap_share_median": round(statistics.median(shares), 4) if shares else None,
            "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in all_rows), 6),
            "prompt_sha256": PROMPT_SHA256, "model": MODEL,
            "served_models": sorted({r["served_model"] for r in all_rows if r.get("served_model")})}


# --- review ----------------------------------------------------------------------------------------------------

def _cell(text: str) -> str:
    """A display cell a spreadsheet will not read as a formula."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def review_rows(drafts: Iterable[dict], records: Mapping[str, Candidate]) -> list[dict]:
    rows = []
    for n, (rid, d) in enumerate(sorted(latest_drafts(drafts).items(), key=lambda kv: (kv[1].get("flag") is not True, kv[0])), 1):
        c = records.get(rid)
        ov = d.get("overlap") or {}
        rows.append({"row": n, "record_id": rid, "set": d.get("set", ""), "channel": d.get("channel", ""),
                     "relationship_class": d.get("relationship_class", ""), "record_text": _cell(c.text if c else ""),
                     "draft": _cell(d.get("draft", "")), "answerable": d.get("answerable", False),
                     "overlap_share": ov.get("share", ""), "longest_shared_run": ov.get("run", ""),
                     "flag": "high overlap" if d.get("flag") else ("" if d.get("status") == "ok" else d.get("status", "")),
                     "decision": "", "edited_query": "", "note": ""})
    return rows


REVIEW_GUIDE = """How to review these questions (one row per Record; work in batches, save, come back later).

decision      approve  - keep the draft exactly as written
              edit     - write your own question in edited_query (it replaces the draft)
              reject   - drop this Record (no good question exists, or the Record is not worth asking about)
              (blank)  - not reviewed yet; dropped if you apply now, kept for later
edited_query  your wording; it always wins over the draft when it differs from it.

A good question is one you might really ask months later, whose answer is in this Record, in other words than the
Record's. Rows flagged "high overlap" copy the Record's wording: reword them (edit) or reject them.
Keep every Person-xxxxxxxx placeholder exactly as written: the Records are searched in that form, so never put a real
name, phone number, email or address into a question. Edit only the decision and edited_query columns (and note).
When done for the day, save as CSV (UTF-8) and run `python -m splinter.eval.questions apply ...` whenever you like.
"""


def review_csv(rows: Sequence[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=REVIEW_COLUMNS, lineterminator="\r\n")
    w.writeheader()
    w.writerows(rows)
    return ("\ufeff" + buf.getvalue()).encode("utf-8")  # BOM, so a spreadsheet reads UTF-8


# --- apply -----------------------------------------------------------------------------------------------------

@dataclass
class Applied:
    queries: list[dict]
    counts: dict[str, int]
    summary: dict


def read_review(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    missing = {"record_id", "decision", "edited_query"} - set(reader.fieldnames or ())
    if missing:
        raise QuestionsError(f"the review file has no {', '.join(sorted(missing))} column")
    return list(reader)


def apply_review(review: Sequence[Mapping[str, str]], drafts: Iterable[dict], *, names: Sequence[str] = (),
                 threshold: float = OVERLAP_THRESHOLD, max_run: int = MAX_SHARED_RUN,
                 records: Mapping[str, Candidate] | None = None) -> Applied:
    """The Owner's decisions as queries. Approved: the draft as `draft` wrote it (the review file's draft column is display
    only). Edited: `edited_query`, which wins over the draft whenever it is filled and differs from it. Rejected,
    unreviewed (blank decision) and invalid rows (an unknown decision, `edit` with no text, `approve` with no draft, a
    record id `draft` never drafted) are dropped and counted; so is a query holding a denylisted name."""
    drafts = list(drafts)
    drafted = latest_drafts(drafts)
    counts = dict.fromkeys(("approved", "edited", "rejected", "unreviewed", "invalid", "denylisted"), 0)
    out, seen = [], set()
    for n, row in enumerate(review, start=2):  # line 1 is the header
        rid = (row.get("record_id") or "").strip()
        if rid in seen:
            raise QuestionsError(f"review line {n}: a second row for the same Record")
        seen.add(rid)
        d = drafted.get(rid)
        raw = (row.get("decision") or "").strip().casefold()
        edited = (row.get("edited_query") or "").strip()
        if d is None:
            counts["invalid"] += 1
            continue
        if not raw:
            counts["unreviewed"] += 1
            continue
        decision = DECISIONS.get(raw)
        if decision is None:
            counts["invalid"] += 1
            continue
        if decision == "reject":
            counts["rejected"] += 1
            continue
        draft_text = (d.get("draft") or "").strip() if d.get("status") == "ok" else ""
        if edited and edited != draft_text:
            query, kind = edited, "edited"
        elif decision == "edit" and not edited:
            counts["invalid"] += 1
            continue
        elif draft_text:
            query, kind = draft_text, "approved"
        else:
            counts["invalid"] += 1
            continue
        if names and holds_name(query, names):
            counts["denylisted"] += 1
            continue
        counts[kind] += 1
        out.append({"record_id": rid, "query": query, "decision": kind})
    kept = counts["approved"] + counts["edited"]
    summary: dict[str, Any] = {
        "queries": kept, **counts, "review_rows": len(review),
        "share_edited": round(counts["edited"] / kept, 4) if kept else None,
        "prompt_sha256": PROMPT_SHA256, "model": MODEL,
        "drafting_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in drafts), 6),
        "sets": sorted({d.get("set") for d in drafted.values() if d.get("set")}),
    }
    if records is not None:
        ovs = [overlap(q["query"], records[q["record_id"]].text) for q in out if q["record_id"] in records]
        summary["final_overlap_share_mean"] = round(statistics.fmean(o["share"] for o in ovs), 4) if ovs else None
        summary["final_flagged"] = sum(flagged(o, threshold=threshold, max_run=max_run) for o in ovs)
    return Applied(out, counts, summary)


# --- CLI -------------------------------------------------------------------------------------------------------

def _records(path: Path) -> dict[str, Candidate]:
    return {c.content_hash: c for c in load_candidates(path)}


def _client():
    import anthropic  # the `serve` extra; imported only for a real draft run

    return anthropic.Anthropic()  # the key comes from the SDK's default environment variable; never read or printed here


def main(argv: Sequence[str] | None = None, *, client: Any = None) -> int:
    from ..feedback.export import PublicRepoError, refuse_public_repo

    ap = argparse.ArgumentParser(prog="splinter.eval.questions", description="Draft, review and apply memory-QA questions.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft", help="Claude drafts one question per anchor (costs money; capped)")
    d.add_argument("--anchors", type=Path, required=True, help="from `devset anchors` or `frozen_qa anchors`")
    d.add_argument("--records", type=Path, required=True, help="the freeze builder's Records (pseudonymised text, private)")
    d.add_argument("--set", dest="set_name", choices=SETS, required=True)
    d.add_argument("--max-cost-usd", type=float, required=True, help="total spend cap for this drafts file; fails closed")
    d.add_argument("--names-denylist", type=Path, help="private file of real names; a Record holding one is never sent")
    d.add_argument("--overlap-threshold", type=float, default=OVERLAP_THRESHOLD)
    d.add_argument("--max-shared-run", type=int, default=MAX_SHARED_RUN)
    d.add_argument("--out", type=Path, required=True, help="drafts JSON Lines, outside the public repo (appended on re-run)")
    r = sub.add_parser("review", help="write the Owner's review file (CSV)")
    r.add_argument("--drafts", type=Path, required=True)
    r.add_argument("--records", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("apply", help="turn reviewed rows into the {record_id, query} file")
    a.add_argument("--review", type=Path, required=True)
    a.add_argument("--drafts", type=Path, required=True)
    a.add_argument("--records", type=Path, help="to report the final questions' overlap")
    a.add_argument("--names-denylist", type=Path)
    a.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        refuse_public_repo(args.out.parent)
        if args.cmd == "draft":
            anchors = load_anchors(args.anchors)
            records = _records(args.records)
            try:
                run = draft(client if client is not None else _client(), anchors, records, args.out,
                            max_cost_usd=args.max_cost_usd, set_name=args.set_name, anchors_sha256=file_sha256(args.anchors),
                            names=load_names(args.names_denylist), threshold=args.overlap_threshold, max_run=args.max_shared_run)
            except CostCapReached as e:
                print(f"error: cost cap: {e}", file=sys.stderr)
                print(json.dumps(draft_summary(read_drafts(args.out)), sort_keys=True))
                return 3
            print(json.dumps({**draft_summary(read_drafts(args.out)), "this_run": {
                "drafted": run.drafted, "no_question": run.no_question, "failed": run.failed, "skipped_done": run.skipped_done,
                "denylisted": run.denylisted, "missing_record": run.missing_record, "flagged": run.flagged},
                "spent_usd": run.spent_usd, "max_cost_usd": args.max_cost_usd, "out": str(args.out)}, sort_keys=True))
            return 0
        if args.cmd == "review":
            rows = review_rows(read_drafts(args.drafts), _records(args.records))
            write_private(args.out, review_csv(rows))
            guide = args.out.with_name(args.out.name + ".README.txt")
            write_private(guide, REVIEW_GUIDE.encode("utf-8"))
            print(json.dumps({"rows": len(rows), "flagged": sum(r["flag"] == "high overlap" for r in rows), "out": str(args.out),
                              "guide": str(guide)}, sort_keys=True))
            return 0
        drafts = read_drafts(args.drafts)
        applied = apply_review(read_review(args.review), drafts, names=load_names(args.names_denylist),
                               records=_records(args.records) if args.records else None)
        if not applied.queries:
            raise QuestionsError("no approved or edited question: nothing to write")
        write_private(args.out, "".join(json.dumps(q, sort_keys=True, ensure_ascii=False) + "\n" for q in applied.queries).encode("utf-8"))
        summary_path = args.out.with_name(args.out.name + ".summary.json")
        write_private(summary_path, (json.dumps(applied.summary, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    except (QuestionsError, PublicRepoError, FileExistsError, OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({**applied.summary, "out": str(args.out), "summary": str(summary_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
