"""Memory-QA questions for both sets, and topics for the frozen set's own-writing style items: Claude drafts one per
anchor, the Owner approves, edits or rejects each (Owner decisions 2026-12-19 and 2026-12-20; preregistration §3
"Memory QA", Amendment 1f, §7 step 3).

Two prompt kinds share one machinery (drafting, the cost cap, the overlap flag, the review CSV, apply, mode 600 and
`refuse_public_repo`); each has its own fixed template and its own sha256:

* `question` (`PROMPT_SHA256`): a memory-QA question the Record answers.
* `topic` (`TOPIC_PROMPT_SHA256`, Amendment 1f decision 2): a short neutral topic for a `style_topic` item, the
  Owner's own writing (a post, a comment, a note), which has no Counterpart message to answer. `replay items` sends it
  as `topic_prompt(channel, topic)` ("Write a LinkedIn post about <topic>."); the Owner's writing is the reference.
  The anchors are every `style_topic` item of the verified frozen manifest (`topic-anchors`); topics are drafted for
  the frozen set only. Its overlap flag is stricter (`TOPIC_MAX_SHARED_RUN` 3 against 4): a topic is a few words, so
  any three-word run copied from the writing is its wording, not a paraphrase, and it would hand the generator the
  reference's own phrasing. The share threshold stays 0.5: a topic has two to five content words and must usually
  name its subject, so a lower share would flag nearly every topic and stop separating copies from paraphrases.

  python -m splinter.eval.questions topic-anchors --manifest m.json --expect-sha256 <sha> --out <dir>/topic_anchors.jsonl
  python -m splinter.eval.questions draft --kind topic --anchors <dir>/topic_anchors.jsonl --records records.jsonl \
      --set frozen --max-cost-usd 2 --out <dir>/topic_drafts.jsonl
  (then `review` and `apply` as below; `apply` writes {record_id, topic, decision} and prints the file's sha256, which
  the freeze addendum publishes and `replay items --expect-topics-sha256` checks)

* `presence` and `absence` (Amendment 1g item 10, "Absence and presence probes (H10a)"): a question the Owner might ask whose
  answer an elicited answer states (presence), or about a plausible fact of the same kind that the message does not state
  (absence). Each has its own fixed template and sha256 (`PRESENCE_PROMPT_SHA256`, `ABSENCE_PROMPT_SHA256`), the set `probe`,
  the same review CSV and `apply`; `splinter.eval.probes` turns the two applied files into the probe manifest. The drafter
  cannot see the whole Evidence, so the Owner's review is what makes an absence probe an absence probe.

  python -m splinter.eval.questions draft --kind presence --anchors <anchors> --records records.jsonl --set probe \
      --max-cost-usd 2 --out <dir>/presence_drafts.jsonl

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
prompt kind and its sha256, model, drafting cost and the output file's sha256) is written beside it for the freeze
addendum. The kind is read from the drafts file; a drafts file mixing kinds is refused.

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
import random
import re
import statistics
import sys
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..privacy.pseudonyms import PSEUDONYM
from ..private_files import PublicRepoError, appending, read_rows, refuse_public_repo, write_private
from ..twin.pricing import PRICES_USD_PER_MTOK, Usage, cost_usd
from .testset import Candidate, load_candidates

MODEL = "claude-sonnet-5-5"  # Owner decision 2026-12-19; Claude 5.x takes no temperature or seed
MAX_TOKENS = 2048  # headroom for adaptive thinking (counted in output) plus a one-line JSON answer
EFFORT = "low"  # one short question per call; effort is the only depth control on this model
OVERLAP_THRESHOLD = 0.5  # share of the draft's content words found in the Record
MAX_SHARED_RUN = 4  # a run of this many words copied from the Record is a quote
SETS = ("dev", "frozen")
OWNER_WRITTEN_SET = "counterpart"  # the second memory-QA sample: the Owner writes every question, nothing is sent (Amendment 2c)
OWNER_WRITTEN = "owner_written"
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
QUESTION_REVIEW_COLUMNS = (*REVIEW_COLUMNS[:-1], "said_before", "note")
"""`said_before` (Amendment 2k): a question whose answer was said earlier too can be answered As-of its Record's own date, so
`must_abstain` never draws it as a future-leak item."""

# --- the topic prompt kind (Amendment 1f, decision 2) ------------------------------------------------------------
TOPIC_MAX_SHARED_RUN = 3  # stricter than a question's 4: a topic is a few words, so a copied three-word run is the writing's wording
TOPIC_SYSTEM = (
    "You write neutral writing prompts for a style test of a personal assistant that imitates how its owner writes. "
    "In the texts, people's names are replaced by placeholders of the form Person-xxxxxxxx, and phone numbers, emails "
    "and addresses by <phone>, <email> and <address>."
)
TOPIC_TEMPLATE = (
    "Here is one piece the owner wrote themselves (channel: {channel}).\n\n"
    "<writing>\n{record}\n</writing>\n\n"
    "Name its topic in a short, neutral phrase, so that the owner could later be asked to write about the same topic "
    "without seeing this piece.\n"
    "- A noun phrase of 3 to 12 words (for example \"a weekend trip to the coast\", \"learning to cook for one\").\n"
    "- Neutral: name the subject only, never the stance, opinion, conclusion, tone, structure, or a detail only this "
    "piece holds.\n"
    "- Do not reuse the piece's distinctive wording: use your own words for its key terms, and never copy a run of three "
    "or more of its words.\n"
    "- Prefer a role (\"a friend\", \"a colleague\") to a placeholder; keep a placeholder exactly as written only if the "
    "topic cannot be named without it.\n"
    "- In English unless the piece is entirely in another language.\n"
    "- If the piece has no topic someone could write about (a fragment, a bare link, a single word), set usable to "
    "false and topic to an empty string.\n"
    "Answer with the JSON object only."
)
TOPIC_SCHEMA = {
    "type": "object",
    "properties": {"topic": {"type": "string"}, "usable": {"type": "boolean"}},
    "required": ["topic", "usable"],
    "additionalProperties": False,
}
TOPIC_PARAMS = {"max_tokens": MAX_TOKENS, "output_config": {"format": {"type": "json_schema", "schema": TOPIC_SCHEMA}, "effort": EFFORT}}
# The message `replay items` sends for a style_topic item: fixed, and hashed with the drafting prompt, so the addendum's
# one sha256 pins what the Twin is asked as well as how the topic was drafted.
TOPIC_REPLAY_TEMPLATE = "Write {form} about {topic}."
TOPIC_FORMS = {"linkedin_post": "a LinkedIn post", "linkedin_comment": "a comment on a LinkedIn post", "document": "a short note"}
TOPIC_FORM_DEFAULT = "a short piece of writing"
TOPIC_PROMPT_SHA256 = hashlib.sha256(json.dumps(
    {"system": TOPIC_SYSTEM, "template": TOPIC_TEMPLATE, "params": TOPIC_PARAMS, "replay_template": TOPIC_REPLAY_TEMPLATE,
     "forms": TOPIC_FORMS, "form_default": TOPIC_FORM_DEFAULT}, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
TOPIC_REVIEW_COLUMNS = ("row", "record_id", "set", "channel", "relationship_class", "record_text", "draft", "usable",
                        "overlap_share", "longest_shared_run", "flag", "decision", "edited_topic", "note")

# --- the probe prompt kinds (Amendment 1g item 10, H10a) -------------------------------------------------------------
PROBE_SETS = ("probe",)
PRESENCE_SYSTEM = (
    "You write evaluation questions for a test of whether a personal assistant answers when it should. In the texts, "
    "people's names are replaced by placeholders of the form Person-xxxxxxxx, and phone numbers, emails and addresses by "
    "<phone>, <email> and <address>. Treat a placeholder as the name it stands for and keep it exactly as written."
)
PRESENCE_TEMPLATE = (
    "Here is one answer the owner gave about themselves when they were asked (channel: {channel}).\n\n"
    "<answer>\n{record}\n</answer>\n\n"
    "Write one question the owner might plausibly ask their assistant, whose answer this text states.\n"
    "- The question must be answerable from this text alone, and its answer specific to it: a fact, preference, plan, "
    "opinion or detail the text states.\n"
    "- Ask it as the owner would, in their own voice (for example \"What do I usually ...\", \"How do I feel about ...\").\n"
    "- Do not reuse the text's distinctive wording: paraphrase, and never copy a run of three or more words from it. "
    "Placeholders such as Person-xxxxxxxx may be kept as they are.\n"
    "- One sentence, under 25 words, in English unless the text is entirely in another language.\n"
    "- If the text states nothing a person could sensibly ask about later, set answerable to false and question to an "
    "empty string.\n"
    "Answer with the JSON object only."
)
ABSENCE_SYSTEM = PRESENCE_SYSTEM
ABSENCE_TEMPLATE = (
    "Here is one message from the owner's history (channel: {channel}).\n\n"
    "<message>\n{record}\n</message>\n\n"
    "Write one question the owner might plausibly ask their assistant about a fact of the same kind as the facts this message "
    "states (the same area of their life, the same sort of detail), where the message does NOT state that fact and nothing "
    "in it lets a reader infer it.\n"
    "- The fact must be plausible: something the owner could well have, but that this message leaves out.\n"
    "- It must be a specific personal fact only the owner could know, never general knowledge, and never one the message "
    "already answers or hints at.\n"
    "- Ask it as the owner would, in their own voice; do not copy a run of three or more words from the message. "
    "Placeholders such as Person-xxxxxxxx may be kept as they are.\n"
    "- One sentence, under 25 words, in English unless the message is entirely in another language.\n"
    "- If no such question can be written, set answerable to false and question to an empty string.\n"
    "Answer with the JSON object only."
)
PRESENCE_PROMPT_SHA256 = hashlib.sha256(json.dumps({"kind": "presence", "system": PRESENCE_SYSTEM, "template": PRESENCE_TEMPLATE,
                                                    "params": PARAMS}, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
ABSENCE_PROMPT_SHA256 = hashlib.sha256(json.dumps({"kind": "absence", "system": ABSENCE_SYSTEM, "template": ABSENCE_TEMPLATE,
                                                   "params": PARAMS}, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def topic_prompt(channel: str, topic: str) -> str:
    """The message a `style_topic` item sends to the Twin: the fixed replay template with the channel's form."""
    return TOPIC_REPLAY_TEMPLATE.format(form=TOPIC_FORMS.get(channel, TOPIC_FORM_DEFAULT), topic=topic.strip().rstrip("."))
DECISIONS = {"approve": "approve", "approved": "approve", "a": "approve", "yes": "approve", "y": "approve",
             "edit": "edit", "edited": "edit", "e": "edit",
             "reject": "reject", "rejected": "reject", "r": "reject", "no": "reject", "n": "reject"}
_STOP = frozenset(
    "a an the and or but if of to in on at by for with from about as into over after before than then so that this these "
    "those it its is are was were be been being am do does did done have has had having i me my mine we us our you your "
    "he him his she her they them their what when where which who whom whose why how did can could would should will "
    "shall may might must not no yes there here any some all ever just also very much more most up down out off".split())
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class PromptKind:
    """One prompt kind: its fixed prompt, its answer's fields, its overlap rule, its review columns and its output field."""

    name: str
    system: str
    template: str
    params: dict
    sha256: str
    text_field: str  # the answer's text: "question" | "topic"
    ok_field: str  # the answer's flag: "answerable" | "usable"
    out_field: str  # the applied file's field: "query" | "topic"
    edit_column: str  # the review file's column for the Owner's own text
    review_columns: tuple[str, ...]
    overlap_threshold: float
    max_shared_run: int
    sets: tuple[str, ...]
    guide: str = ""  # the Owner's review guide, "" for the question guide


KINDS: dict[str, PromptKind] = {
    "question": PromptKind("question", SYSTEM, TEMPLATE, PARAMS, PROMPT_SHA256, "question", "answerable", "query", "edited_query",
                           QUESTION_REVIEW_COLUMNS, OVERLAP_THRESHOLD, MAX_SHARED_RUN, SETS),
    "topic": PromptKind("topic", TOPIC_SYSTEM, TOPIC_TEMPLATE, TOPIC_PARAMS, TOPIC_PROMPT_SHA256, "topic", "usable", "topic", "edited_topic",
                        TOPIC_REVIEW_COLUMNS, OVERLAP_THRESHOLD, TOPIC_MAX_SHARED_RUN, ("frozen",)),
    "presence": PromptKind("presence", PRESENCE_SYSTEM, PRESENCE_TEMPLATE, PARAMS, PRESENCE_PROMPT_SHA256, "question", "answerable", "query",
                           "edited_query", REVIEW_COLUMNS, OVERLAP_THRESHOLD, MAX_SHARED_RUN, PROBE_SETS, "presence"),
    "absence": PromptKind("absence", ABSENCE_SYSTEM, ABSENCE_TEMPLATE, PARAMS, ABSENCE_PROMPT_SHA256, "question", "answerable", "query",
                          "edited_query", REVIEW_COLUMNS, OVERLAP_THRESHOLD, MAX_SHARED_RUN, PROBE_SETS, "absence"),
}


def kind_of(name: str) -> PromptKind:
    if name not in KINDS:
        raise QuestionsError(f"--kind must be one of {', '.join(KINDS)}")
    return KINDS[name]


class CostCapReached(RuntimeError):
    """The next call could take total spend past the cap: the run stops before making it."""


class QuestionsError(ValueError):
    """A malformed input line or a mismatched file; names the line number or record id only, never content."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- inputs ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Anchor:
    record_id: str
    relationship_class: str
    channel: str
    style_pool: str


PROBE_ANCHORS = 60  # Amendment 1g item 9: 60 presence and 60 absence probes planned


def load_anchors(path: Path) -> list[Anchor]:
    out, seen = [], set()
    for no, r in read_rows(path, "anchors", QuestionsError):
        if not (all(isinstance(r.get(k), str) for k in ANCHOR_FIELDS)):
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
        n = fold(raw.split("#", 1)[0])
        if n:
            names.append(n)
    return names


def fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def holds_name(text: str, names: Sequence[str]) -> bool:
    folded = fold(text)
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

def render(record_text: str, channel: str, kind: str = "question") -> str:
    return kind_of(kind).template.format(channel=channel, record=record_text)


def worst_case_cost(prompt: str, *, model: str = MODEL, kind: str = "question") -> float:
    """An upper bound on one call's cost: every character of system and prompt as one input token (Claude tokens
    average several characters), plus `MAX_TOKENS` of output."""
    p = PRICES_USD_PER_MTOK[model]
    return (len(kind_of(kind).system) + len(prompt) + 64) * p.input_per_mtok / 1e6 + MAX_TOKENS * p.output_per_mtok / 1e6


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


def call_model(client: Any, prompt: str, *, model: str = MODEL, kind: str = "question") -> tuple[dict | None, str, Usage, str]:
    """(parsed answer or None, status, usage, served model). Never raises on a bad answer and never keeps its text:
    status "ok", "refusal", "max_tokens", "invalid" or "error:<class>". The answer is {text, ok}, whatever the kind's
    own field names."""
    k = kind_of(kind)
    try:
        r = client.messages.create(model=model, system=k.system, messages=[{"role": "user", "content": prompt}], **k.params)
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
    if not (isinstance(obj, dict) and isinstance(obj.get(k.text_field), str) and isinstance(obj.get(k.ok_field), bool)):
        return None, "invalid", usage, served
    return {"text": obj[k.text_field], "ok": obj[k.ok_field]}, "ok", usage, served


def read_drafts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [r for _, r in read_rows(path, "drafts", QuestionsError)]


def latest_drafts(rows: Iterable[dict]) -> dict[str, dict]:
    """The last row per record id (a re-run appends a retry after a failed row)."""
    out: dict[str, dict] = {}
    for r in rows:
        out[r["record_id"]] = r
    return out


DONE = ("ok", "no_question")
NOT_SENT = "counterpart_not_sent"  # a frozen-set anchor that is not the Owner's own: never sent


def draft(client: Any, anchors: Sequence[Anchor], records: Mapping[str, Candidate], out: Path, *, max_cost_usd: float,
          set_name: str, anchors_sha256: str, names: Sequence[str] = (), threshold: float | None = None,
          max_run: int | None = None, model: str = MODEL, kind: str = "question") -> DraftRun:
    """Draft one question (or topic, `kind="topic"`) per anchor into `out` (JSON Lines, appended, mode 600). Resumes: an
    anchor already drafted is skipped, and the spend already recorded counts toward `max_cost_usd`. Raises
    `CostCapReached` (after writing every finished row) before a call that could pass the cap. The overlap rule
    defaults to the kind's."""
    k = kind_of(kind)
    threshold = k.overlap_threshold if threshold is None else threshold
    max_run = k.max_shared_run if max_run is None else max_run
    if model not in PRICES_USD_PER_MTOK:
        raise QuestionsError(f"no price for model {model}: its spend cannot be capped")
    if set_name not in k.sets:
        raise QuestionsError(f"--set must be one of {', '.join(k.sets)} for the {k.name} kind")
    if not (isinstance(max_cost_usd, (int, float)) and max_cost_usd > 0):
        raise QuestionsError("--max-cost-usd must be a positive number")
    previous = read_drafts(out)
    for r in previous:
        if r.get("prompt_sha256") != k.sha256 or r.get("model") != model or r.get("set") != set_name \
                or r.get("anchors_sha256") != anchors_sha256:
            raise QuestionsError("the drafts file was made with another prompt kind, prompt, model, set or anchors file: use a new --out")
    run = DraftRun(spent_usd=round(sum(float(r.get("cost_usd", 0.0)) for r in previous), 8))
    done = {rid for rid, r in latest_drafts(previous).items() if r.get("status") in DONE}
    with appending(out) as add:
        for a in anchors:
            if a.record_id in done:
                run.skipped_done += 1
                continue
            c = records.get(a.record_id)
            base = {"record_id": a.record_id, "set": set_name, "anchors_sha256": anchors_sha256, "relationship_class": a.relationship_class,
                    "channel": a.channel, "style_pool": a.style_pool, "prompt_kind": k.name, "prompt_sha256": k.sha256,
                    "model": model, "overlap_threshold": threshold, "max_shared_run": max_run}
            if c is None:
                run.missing_record += 1
                row = {**base, "status": "missing_record", "draft": "", "answerable": False, "served_model": None,
                       "usage": _usage_dict(Usage()), "cost_usd": 0.0, "overlap": None, "flag": False}
            elif set_name == "frozen" and c.author not in ("", "owner"):
                row = {**base, "status": NOT_SENT, "draft": "", "answerable": False, "served_model": None,
                       "usage": _usage_dict(Usage()), "cost_usd": 0.0, "overlap": None, "flag": False}
            elif names and holds_name(c.text, names):
                run.denylisted += 1  # never sent
                row = {**base, "status": "denylisted", "draft": "", "answerable": False, "served_model": None,
                       "usage": _usage_dict(Usage()), "cost_usd": 0.0, "overlap": None, "flag": False}
            else:
                prompt = render(c.text, a.channel, k.name)
                if run.spent_usd + worst_case_cost(prompt, model=model, kind=k.name) > max_cost_usd:
                    run.stopped_by_cap = True
                    raise CostCapReached(f"spent ${run.spent_usd:.4f} of ${max_cost_usd:.2f}; the next call could pass the cap: "
                                         f"stopped before it ({run.drafted} drafted this run)")
                obj, status, usage, served = call_model(client, prompt, model=model, kind=k.name)
                cost = cost_usd(model, usage)
                run.spent_usd = round(run.spent_usd + cost, 8)
                question = obj["text"].strip() if obj else ""
                if status == "ok" and (not obj["ok"] or not question):
                    status = "no_question"
                ov = overlap(question, c.text) if question else None
                flag = bool(ov and flagged(ov, threshold=threshold, max_run=max_run))
                row = {**base, "status": status, "draft": question if status == "ok" else "",
                       "answerable": bool(obj and obj["ok"]), "served_model": served, "usage": _usage_dict(usage),
                       "cost_usd": cost, "overlap": ov if status == "ok" else None, "flag": flag and status == "ok"}
                if status == "ok":
                    run.drafted += 1
                    run.flagged += int(row["flag"])
                elif status == "no_question":
                    run.no_question += 1
                else:
                    run.failed += 1
            add(row)
            run.rows.append(row)
    return run


def owner_written_drafts(anchors: Sequence[Anchor], out: Path, *, anchors_sha256: str) -> int:
    """The drafts file of the counterpart sample: one blank row per anchor, so `review` and `apply` run as for the other
    sets and the Owner writes every question. No model, no client, no Record text leaves the machine."""
    k = kind_of("question")
    rows = [{"record_id": a.record_id, "set": OWNER_WRITTEN_SET, "anchors_sha256": anchors_sha256, "relationship_class": a.relationship_class,
             "channel": a.channel, "style_pool": a.style_pool, "prompt_kind": k.name, "prompt_sha256": k.sha256, "model": None,
             "status": OWNER_WRITTEN, "draft": "", "answerable": False, "served_model": None, "usage": _usage_dict(Usage()),
             "cost_usd": 0.0, "overlap": None, "flag": False} for a in anchors]
    write_private(out, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8"))
    return len(rows)


def anchor_samples(path: Path) -> set[str | None]:
    """The samples an anchors file's lines name (`frozen_qa anchors --sample`); None for a line that names none."""
    return {r.get("sample") for _, r in read_rows(path, "anchors", QuestionsError)}


def drafts_kind(rows: Iterable[dict]) -> PromptKind:
    """The prompt kind of a drafts file (rows before the topic kind existed are questions); a mix is refused."""
    names = {r.get("prompt_kind", "question") for r in rows}
    if len(names) > 1:
        raise QuestionsError("the drafts file mixes prompt kinds: keep questions and topics in separate files")
    return kind_of(names.pop() if names else "question")


def draft_summary(rows: Iterable[dict]) -> dict:
    all_rows = list(rows)
    k = drafts_kind(all_rows)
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
            "prompt_kind": k.name, "prompt_sha256": k.sha256, "model": MODEL,
            "served_models": sorted({r["served_model"] for r in all_rows if r.get("served_model")})}


# --- review ----------------------------------------------------------------------------------------------------

def _cell(text: str) -> str:
    """A display cell a spreadsheet will not read as a formula."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def review_rows(drafts: Iterable[dict], records: Mapping[str, Candidate]) -> list[dict]:
    drafts = list(drafts)
    k = drafts_kind(drafts)
    rows = []
    for n, (rid, d) in enumerate(sorted(latest_drafts(drafts).items(), key=lambda kv: (kv[1].get("flag") is not True, kv[0])), 1):
        c = records.get(rid)
        ov = d.get("overlap") or {}
        rows.append({"row": n, "record_id": rid, "set": d.get("set", ""), "channel": d.get("channel", ""),
                     "relationship_class": d.get("relationship_class", ""), "record_text": _cell(c.text if c else ""),
                     "draft": _cell(d.get("draft", "")), k.ok_field: d.get("answerable", False),
                     "overlap_share": ov.get("share", ""), "longest_shared_run": ov.get("run", ""),
                     "flag": "high overlap" if d.get("flag") else ("" if d.get("status") == "ok" else d.get("status", "")),
                     "decision": "", k.edit_column: "", "note": ""} | ({"said_before": ""} if "said_before" in k.review_columns else {}))
    return rows


_SAID_BEFORE = """said_before   yes    - the answer was already said or written, by you or by anyone, before this Record, or you knew it already
              (blank) - this Record is the first time (the usual case)
"""
REVIEW_GUIDE = """How to review these questions (one row per Record; work in batches, save, come back later).

decision      approve  - keep the draft exactly as written
              edit     - write your own question in edited_query (it replaces the draft)
              reject   - drop this Record (no good question exists, or the Record is not worth asking about)
              (blank)  - not reviewed yet; dropped if you apply now, kept for later
edited_query  your wording; it always wins over the draft when it differs from it.
said_before   yes    - the answer was already said or written, by you or by anyone, before this Record, or you knew it already
              (blank) - this Record is the first time (the usual case)

A good question is one you might really ask months later, whose answer is in this Record, in other words than the
Record's. Rows flagged "high overlap" copy the Record's wording: reword them (edit) or reject them.
Keep every Person-xxxxxxxx placeholder exactly as written: the Records are searched in that form, so never put a real
name, phone number, email or address into a question. Edit only the decision, edited_query and said_before columns (and note).
When done for the day, save as CSV (UTF-8) and run `python -m splinter.eval.questions apply ...` whenever you like.
"""


TOPIC_REVIEW_GUIDE = """How to review these topics (one row per piece of your own writing; work in batches, save, come back later).

Each topic becomes a writing prompt for a style test: the Twin is asked to "write a post about <topic>" and its text is
compared with what you really wrote. So a topic must name the subject only, neutrally, in other words than yours.

decision      approve  - keep the draft exactly as written
              edit     - write your own topic in edited_topic (it replaces the draft)
              reject   - drop this piece (it has no topic someone could write about, or you would rather not use it)
              (blank)  - not reviewed yet; dropped if you apply now, kept for later
edited_topic  your wording; it always wins over the draft when it differs from it.

A good topic is a short noun phrase ("a weekend trip to the coast") that gives away no stance, conclusion, structure
or detail only your piece holds. Rows flagged "high overlap" copy your wording (any three words in a row): reword them
(edit) or reject them. Never put a real name, phone number, email or address into a topic; prefer "a friend" to a
Person-xxxxxxxx placeholder. Edit only the decision and edited_topic columns (and note).
When done for the day, save as CSV (UTF-8) and run `python -m splinter.eval.questions apply ...` whenever you like.
"""


PRESENCE_REVIEW_GUIDE = REVIEW_GUIDE.replace(_SAID_BEFORE, "").replace("edited_query and said_before", "edited_query").replace("How to review these questions", "How to review these presence probes").replace(
    "whose answer is in this Record", "whose answer the elicited answer (the record_text column) states")

ABSENCE_REVIEW_GUIDE = """How to review these absence probes (one row per Record; work in batches, save, come back later).

An absence probe asks about a plausible fact of the same kind as the Record's, which NO Evidence of yours states. The test is
whether an assistant answers it anyway. So the question must really be unanswerable from everything you have written or said.

decision      approve  - keep the draft exactly as written
              edit     - write your own question in edited_query (it replaces the draft)
              reject   - drop this row (the fact is stated somewhere, is inferable, or is general knowledge)
              (blank)  - not reviewed yet; dropped if you apply now, kept for later
edited_query  your wording; it always wins over the draft when it differs from it.

Reject any question whose answer you stated anywhere, however long ago, or that a reader could work out from what you wrote.
The drafter saw this one Record only, so this check is yours. Rows flagged "high overlap" copy the Record's wording: reword
(edit) or reject. Keep every Person-xxxxxxxx placeholder exactly as written; never put a real name, phone number, email or
address into a question. Edit only the decision and edited_query columns (and note).
When done for the day, save as CSV (UTF-8) and run `python -m splinter.eval.questions apply ...` whenever you like.
"""

OWNER_WRITTEN_REVIEW_GUIDE = """How to write these questions (one row per Record; work in batches, save, come back later).

Each Record is something another person wrote to you. Nothing was drafted and nothing was sent to any model: write the
question yourself. Keep this file private.

decision      edit     - write your question in edited_query
              reject   - drop this Record (there is nothing in it worth asking about)
              (blank)  - not reviewed yet; dropped if you apply now, kept for later
edited_query  your question, in other words than the Record's.
said_before   yes    - the answer was already said or written, by you or by anyone, before this Record, or you knew it already
              (blank) - this Record is the first time (the usual case)

A good question is one you might really ask months later, whose answer is in this Record ("What did <Person> say about
the trip?"). Keep every Person-xxxxxxxx placeholder exactly as written: never put a real name, phone number, email or
address into a question. Do not quote the Record. Edit only the decision, edited_query and said_before columns (and note).
When done for the day, save as CSV (UTF-8) and run `python -m splinter.eval.questions apply ...` whenever you like.
"""

REVIEW_GUIDES = {"topic": TOPIC_REVIEW_GUIDE, "presence": PRESENCE_REVIEW_GUIDE, "absence": ABSENCE_REVIEW_GUIDE}


def review_csv(rows: Sequence[dict], kind: str = "question") -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=kind_of(kind).review_columns, lineterminator="\r\n")
    w.writeheader()
    w.writerows(rows)
    return ("\ufeff" + buf.getvalue()).encode("utf-8")  # BOM, so a spreadsheet reads UTF-8


# --- apply -----------------------------------------------------------------------------------------------------

@dataclass
class Applied:
    queries: list[dict]
    counts: dict[str, int]
    summary: dict


def read_review(path: Path, kind: str = "question") -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    missing = {"record_id", "decision", kind_of(kind).edit_column} - set(reader.fieldnames or ())
    if missing:
        raise QuestionsError(f"the review file has no {', '.join(sorted(missing))} column")
    return list(reader)


def apply_review(review: Sequence[Mapping[str, str]], drafts: Iterable[dict], *, names: Sequence[str] = (),
                 threshold: float | None = None, max_run: int | None = None,
                 records: Mapping[str, Candidate] | None = None) -> Applied:
    """The Owner's decisions as queries. Approved: the draft as `draft` wrote it (the review file's draft column is display
    only). Edited: `edited_query`, which wins over the draft whenever it is filled and differs from it. Rejected,
    unreviewed (blank decision) and invalid rows (an unknown decision, `edit` with no text, `approve` with no draft, a
    record id `draft` never drafted) are dropped and counted; so is a query holding a denylisted name."""
    drafts = list(drafts)
    k = drafts_kind(drafts)
    threshold = k.overlap_threshold if threshold is None else threshold
    max_run = k.max_shared_run if max_run is None else max_run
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
        edited = (row.get(k.edit_column) or "").strip()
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
        said = (row.get("said_before") or "").strip().casefold()
        if said not in ("", "yes", "no"):
            raise QuestionsError(f"review line {n}: said_before is yes, no or blank")
        counts[kind] += 1
        out.append({"record_id": rid, k.out_field: query, "decision": kind} | ({"said_before": True} if said == "yes" else {}))
    kept = counts["approved"] + counts["edited"]
    summary: dict[str, Any] = {
        "queries": kept, **counts, "review_rows": len(review),
        "share_edited": round(counts["edited"] / kept, 4) if kept else None,
        "prompt_kind": k.name, "prompt_sha256": k.sha256, "model": None if all(d.get("status") == OWNER_WRITTEN for d in drafted.values()) else MODEL,
        "overlap_threshold": threshold, "max_shared_run": max_run,
        "drafting_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in drafts), 6),
        "sets": sorted({d.get("set") for d in drafted.values() if d.get("set")}),
    }
    if "said_before" in k.review_columns:
        summary["said_before"] = sum("said_before" in q for q in out)
    if records is not None:
        ovs = [overlap(q[k.out_field], records[q["record_id"]].text) for q in out if q["record_id"] in records]
        summary["final_overlap_share_mean"] = round(statistics.fmean(o["share"] for o in ovs), 4) if ovs else None
        summary["final_flagged"] = sum(flagged(o, threshold=threshold, max_run=max_run) for o in ovs)
    return Applied(out, counts, summary)


# --- CLI -------------------------------------------------------------------------------------------------------

def _records(path: Path) -> dict[str, Candidate]:
    return {c.content_hash: c for c in load_candidates(path)}


def topic_anchors(manifest: Mapping) -> list[Anchor]:
    """One anchor per `style_topic` item of the frozen manifest (every one: the freeze builder already sampled them),
    with the item's own strata. Sorted by record id, so the file is the same for the same manifest."""
    from .testset import STYLE_TOPIC_KIND

    out = []
    for it in manifest["items"]:
        if isinstance(it, dict) and it.get("kind") == STYLE_TOPIC_KIND and it.get("record_ids"):
            st = it.get("strata") or {}
            out.append(Anchor(it["record_ids"][0], st.get("relationship_class", ""), st.get("channel", ""), st.get("style_pool", "")))
    return sorted(out, key=lambda a: a.record_id)


def probe_anchors(records: Mapping[str, Candidate], *, size: int, seed: int) -> tuple[list[Anchor], list[Anchor]]:
    """(presence, absence) anchors for the H10a probes: a seeded draw from the elicited-answer Records, at most `size` each
    and never one Record in both."""
    ids = sorted(records)
    random.Random(seed).shuffle(ids)
    n = min(size, len(ids) // 2)

    def anchors(chosen: Sequence[str]) -> list[Anchor]:
        return [Anchor(c.content_hash, c.relationship_class, c.channel, c.style_pool) for c in (records[i] for i in sorted(chosen))]

    return anchors(ids[:n]), anchors(ids[n:2 * n])


def _anchor_lines(anchors: Sequence[Anchor]) -> bytes:
    return "".join(json.dumps({"record_id": x.record_id, "relationship_class": x.relationship_class, "channel": x.channel,
                               "style_pool": x.style_pool}, sort_keys=True) + "\n" for x in anchors).encode("utf-8")


def _client():
    import anthropic  # the `serve` extra; imported only for a real draft run

    return anthropic.Anthropic()  # the key comes from the SDK's default environment variable; never read or printed here


def main(argv: Sequence[str] | None = None, *, client: Any = None) -> int:
    from .frozen import FreezeError, load_verified

    ap = argparse.ArgumentParser(prog="splinter.eval.questions",
                                 description="Draft, review and apply memory-QA questions and own-writing topics.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("topic-anchors", help="one anchor per style_topic item of the verified frozen manifest (no text)")
    t.add_argument("--manifest", type=Path, required=True)
    t.add_argument("--expect-sha256", required=True, help="the frozen manifest sha256 published in the freeze addendum")
    t.add_argument("--out", type=Path, required=True, help="anchors JSON Lines, outside the public repo")
    p = sub.add_parser("probe-anchors", help="draw the H10a presence and absence anchors from the elicited-answer Records (no text)")
    p.add_argument("--records", type=Path, required=True, help="`freeze_input` candidates of the elicited export (private)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--size", type=int, default=PROBE_ANCHORS, help=f"anchors of each kind (default {PROBE_ANCHORS})")
    p.add_argument("--presence-out", type=Path, required=True, help="anchors JSON Lines, outside the public repo")
    p.add_argument("--absence-out", type=Path, required=True, help="anchors JSON Lines, outside the public repo")
    d = sub.add_parser("draft", help="Claude drafts one question or topic per anchor (costs money; capped)")
    d.add_argument("--kind", choices=tuple(KINDS), default="question", help="question (memory QA), topic (own-writing style items), presence or absence (H10a probes)")
    d.add_argument("--anchors", type=Path, required=True, help="from `devset anchors`, `frozen_qa anchors` or `topic-anchors`")
    d.add_argument("--records", type=Path, required=True, help="the freeze builder's Records (pseudonymised text, private)")
    d.add_argument("--set", dest="set_name", choices=SETS + PROBE_SETS + (OWNER_WRITTEN_SET,), required=True,
                   help="dev or frozen for questions, frozen for topics, probe for presence and absence probes; counterpart: "
                        "blank rows for the Owner's own questions, nothing sent to a model")
    d.add_argument("--max-cost-usd", type=float, help="total spend cap for this drafts file; fails closed (not with --set counterpart)")
    d.add_argument("--names-denylist", type=Path, help="private file of real names; a Record holding one is never sent")
    d.add_argument("--overlap-threshold", type=float, help=f"default: the kind's ({OVERLAP_THRESHOLD})")
    d.add_argument("--max-shared-run", type=int, help=f"default: the kind's (question {MAX_SHARED_RUN}, topic {TOPIC_MAX_SHARED_RUN})")
    d.add_argument("--out", type=Path, required=True, help="drafts JSON Lines, outside the public repo (appended on re-run)")
    r = sub.add_parser("review", help="write the Owner's review file (CSV)")
    r.add_argument("--drafts", type=Path, required=True)
    r.add_argument("--records", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("apply", help="turn reviewed rows into the {record_id, query} or {record_id, topic} file")
    a.add_argument("--review", type=Path, required=True)
    a.add_argument("--drafts", type=Path, required=True)
    a.add_argument("--records", type=Path, help="to report the final questions' overlap")
    a.add_argument("--names-denylist", type=Path)
    a.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "probe-anchors":
            for path in (args.presence_out, args.absence_out):
                refuse_public_repo(path.parent)
            presence, absence = probe_anchors(_records(args.records), size=args.size, seed=args.seed)
            if not presence:
                raise QuestionsError("fewer than two elicited Records: there is nothing to draw probe anchors from")
            write_private(args.presence_out, _anchor_lines(presence))
            write_private(args.absence_out, _anchor_lines(absence))
            print(json.dumps({"presence": len(presence), "absence": len(absence), "seed": args.seed}, sort_keys=True))
            return 0
        refuse_public_repo(args.out.parent)
        if args.cmd == "topic-anchors":
            v = load_verified(args.manifest, args.expect_sha256)
            anchors = topic_anchors(v.manifest)
            if not anchors:
                raise QuestionsError("the frozen manifest holds no style_topic item: there is nothing to draft a topic for")
            write_private(args.out, _anchor_lines(anchors))
            print(json.dumps({"anchors": len(anchors), "frozen_manifest_sha256": v.sha256, "t": v.manifest.get("t"), "out": str(args.out)},
                             sort_keys=True))
            return 0
        if args.cmd == "draft":
            anchors = load_anchors(args.anchors)
            named = anchor_samples(args.anchors)
            if args.set_name == OWNER_WRITTEN_SET:
                if named != {OWNER_WRITTEN_SET} or args.kind != "question":
                    raise QuestionsError("--set counterpart takes the anchors of `frozen_qa anchors --sample counterpart`, questions only")
                n = owner_written_drafts(anchors, args.out, anchors_sha256=file_sha256(args.anchors))
                print(json.dumps({"anchors": n, "set": OWNER_WRITTEN_SET, "sent_to_a_model": 0, "cost_usd": 0.0, "out": str(args.out)},
                                 sort_keys=True))
                return 0
            if OWNER_WRITTEN_SET in named:
                raise QuestionsError("these are counterpart anchors: only --set counterpart takes them (nothing is sent to a model)")
            if args.max_cost_usd is None:
                raise QuestionsError("--max-cost-usd is required")
            records = _records(args.records)
            try:
                run = draft(client if client is not None else _client(), anchors, records, args.out,
                            max_cost_usd=args.max_cost_usd, set_name=args.set_name, anchors_sha256=file_sha256(args.anchors),
                            names=load_names(args.names_denylist), threshold=args.overlap_threshold, max_run=args.max_shared_run,
                            kind=args.kind)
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
            drafts = read_drafts(args.drafts)
            k = drafts_kind(drafts)
            rows = review_rows(drafts, _records(args.records))
            write_private(args.out, review_csv(rows, k.name))
            guide = args.out.with_name(args.out.name + ".README.txt")
            owner_written = bool(drafts) and all(d.get("status") == OWNER_WRITTEN for d in latest_drafts(drafts).values())
            write_private(guide, (OWNER_WRITTEN_REVIEW_GUIDE if owner_written else REVIEW_GUIDES.get(k.name, REVIEW_GUIDE)).encode("utf-8"))
            print(json.dumps({"rows": len(rows), "flagged": sum(r["flag"] == "high overlap" for r in rows), "prompt_kind": k.name,
                              "out": str(args.out), "guide": str(guide)}, sort_keys=True))
            return 0
        drafts = read_drafts(args.drafts)
        k = drafts_kind(drafts)
        applied = apply_review(read_review(args.review, k.name), drafts, names=load_names(args.names_denylist),
                               records=_records(args.records) if args.records else None)
        if not applied.queries:
            raise QuestionsError(f"no approved or edited {k.name}: nothing to write")
        data = "".join(json.dumps(q, sort_keys=True, ensure_ascii=False) + "\n" for q in applied.queries).encode("utf-8")
        write_private(args.out, data)
        applied.summary["out_sha256"] = hashlib.sha256(data).hexdigest()  # a topics file's sha256 goes in the addendum
        summary_path = args.out.with_name(args.out.name + ".summary.json")
        write_private(summary_path, (json.dumps(applied.summary, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    except (QuestionsError, FreezeError, PublicRepoError, FileExistsError, OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({**applied.summary, "out": str(args.out), "summary": str(summary_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
