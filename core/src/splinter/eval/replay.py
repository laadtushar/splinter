"""S9 eval runner: replay frozen-set items through the live Twin path and keep the results (spec #65 S9).

  python -m splinter.eval.replay items --manifest m.json --expect-sha256 <sha> --records records.jsonl \
      --topics topics.jsonl --expect-topics-sha256 <sha> --out items.jsonl
  python -m splinter.eval.replay run --manifest m.json --expect-sha256 <sha> --items items.jsonl \
      --owner-id <uuid> --claims-json owner_claims.json --out results.jsonl [--max-cost-usd 20]

The frozen memory-QA items (`frozen_qa build`) replay the same way, from their own verified manifest, on the
evaluation index (`store.evaluation`):

  python -m splinter.eval.replay items --manifest m.json --expect-sha256 <sha> --qa-manifest qa.json \
      --expect-qa-sha256 <qa sha> --out qa_items.jsonl
  python -m splinter.eval.replay run --manifest m.json --expect-sha256 <sha> --qa-manifest qa.json \
      --expect-qa-sha256 <qa sha> --items qa_items.jsonl --owner-id <uuid> --claims-json owner_claims.json \
      --out qa_results.jsonl [--max-cost-usd 20]

Each item goes through `AskService.ask` as an Owner chat does (except as said below: expansion, retrieval with the frozen set
loaded, style pool, generation, claim check, name swap, one `twin_turn`), as the Owner, As-of the item's date, in a
new conversation of its own, with `replay=True`. That marks the turn (`twin_turn.replay`), so:
  * it is not Grantee traffic: the caller is the Owner (`grant_id` null), and the daily caps skip it;
  * it never enters the Owner's review queue (S7) or the preference export (S8);
  * its cost is real and counts toward the Owner's monthly budget like any turn.

**Who else reads the reply.** Raters read the replies to style and opinion items, so arms A2, A3 and A3o write them under a
friend's rules (`AskService.ask(..., reader=)`), and `run` needs `--roster` (and SPLINTER_VAULT_INDEX) for such items: a style
item of a roster Grantee's conversation is written for that friend, an opinion or own-writing item for anybody, both from the
default Facet alone. Memory-QA, must-abstain, dev items and style items of conversations nobody rates have no reader. Each row of
those arms carries `reader` ("friend", "anyone" or null) and, with a reader, `facets`; a results file written for another reader
is refused. The A0, A0o, A1 and A1o rows carry neither: they read no Records.

Items (JSON Lines, private): {item_id, prompt_message, as_of (ISO 8601 with a zone), record_ids: [manifest test-item
ids], relationship?, kind?}. Every item but an opinion item must name test items of the verified frozen manifest, or nothing runs.

A `style_topic` item (the Owner's own writing, Amendment 1f) is prompted by its Owner-approved topic, read from the
private topics file `questions apply` writes for the topic prompt kind; the file must hash to the sha256 published in
the freeze addendum (`--expect-topics-sha256`), and `items` refuses a manifest with style_topic items and no topics file.

Memory-QA items (preregistration §3, Memory QA; H3b, H3c). The live store hides every frozen test item and its
exchange neighbours from retrieval, and a frozen memory-QA item asks about exactly such a Record, so these items run on
the evaluation index: the live pipeline unchanged (`AskService.ask`, `replay=True`, as the Owner), with a record store
that also sees the frozen set, still As-of filtered per item, Owner-only and never built by the live service. Each
item asks its Owner-approved question As-of the item's `as_of`, one microsecond after the answer's exchange
(`testset.answerable_as_of`). `run --qa-manifest` checks every item against the verified memory-QA manifest; a
memory-QA item in a run without it is refused (on the live index its answer cannot be found). Style items keep the
live index. Each memory-QA row adds `index` ("evaluation"), `answer_retrieved` (the answer Record was among the Records
shown to the generator), `answer_reachable` (its exchange is retrievable As-of on this index, whatever the ranking
did) and `qa_manifest_sha256`; a results file of another memory-QA manifest, or of style items, is refused.

Must-abstain items (H3a, `must_abstain`) replay the same way as memory QA, from their own verified manifest, on the
evaluation index, each As-of its item's `as_of` (where the answer is not yet retrievable): `items --abstain-manifest`
(with `--qa-manifest` for the future-leak questions and `--authored` for the Owner-written ones, each checked against
the manifest's digests) and `run --abstain-manifest`. Rows add `abstain_kind` and `abstain_manifest_sha256`; a
must-abstain item without `--abstain-manifest` is refused, as is a results file of another one.

Opinion items (H8 and the ranking subtask, `opinions`) are the Owner-written prompts, from their own verified manifest:
`items --opinion-manifest` and `run --opinion-manifest`. No Record holds their answer (`record_ids` is empty), so there is
no evaluation index: they run on the live one, frozen set hidden, As-of the manifest's one `as_of`, arms A0, A2 and A3 only
(the ranking pool's). Rows add `kind: "opinion"` and `opinion_manifest_sha256`; an opinion item without
`--opinion-manifest` is refused, as is a results file of another one.

Arms (preregistration §2). `run` replays through the live Twin, arm A3o, by default. `run --arm A1 --generator local
--base-model PATH --adapter PATH [--decoding JSON]` replays the same items, unchanged and As-of the same dates, through arm A1, the
persona prompt with no retrieval on A3's own base model and adapter (`arm_a1`, Amendment 2e), H3a's comparison; its rows have the
same fields and the `generator` block. A1 without `--generator local` or without `--adapter` is refused. `run --arm A1o` is that
prompt with Claude generating: descriptive only, replayed on the memory-QA and must-abstain items only (`--qa-manifest` or
`--abstain-manifest`). Every row carries `arm`; a row without one was written before arms were
recorded and is A3o. A results file holds one arm: resuming it with the other arm is refused.

Style dev items (Amendment 1c, item 3: the H2a instrument's validation) replay from their own verified manifest
(`devset style-build`), on the live index, each As-of the reply's own date: `items --style-dev-manifest --expect-style-dev-sha256
--arm A3|A3o --records` writes that arm's items, and `run` takes the same two flags. An item is replayed only by the arm it is
assigned to. Rows add `style_dev_manifest_sha256`; `load_results` refuses such a row unless its caller asks for it, so no scorer
of frozen-set results reads one (`h2a_sample validation-items` does).

`run --arm A3 --generator local --base-model PATH [--adapter PATH] [--decoding JSON] [--load-in-4bit] [--merge-adapter] [--batch-size N]` replays the same
items through the full Twin with the fine-tuned 4B model generating (`voice.generate.LocalGenerator`; offline, preregistration
Amendment 1 item 4 and 1l): the same service, retrieval, As-of filter, brief, style pool and claim check, only the generator
differs (`--generator local` alone implies `--arm A3`; `--arm A3` needs `--generator local`, and A3o and A1o refuse it).
`run --arm A2 --generator local --base-model PATH [--decoding JSON]` (Amendment 1n, H3b's comparator) is that same pipeline with the
base model and **no adapter** (`--adapter` is refused for A2) and **no style block** in the prompt (`AskService(style_layer=False)`):
retrieval, As-of filter, brief, claim check and query expansion are A3's. Its rows are labelled `A2`, carry the `generator` block
(adapter sha256 null, `style_layer` false) and a top-level `style_layer: false`; A2 without the local generator is refused. Its rows
add `generator`: the model id and every parameter the A3 addendum records (adapter sha256, base model revision, seed, decoding
settings, prompt template sha256). A results file holds one generator: resuming it with another adapter or decoding is refused.
`run --arm A0 --generator local --base-model PATH [--decoding JSON] --bio FILE --expect-bio-sha256 SHA` and `run --arm A0o --bio FILE
--expect-bio-sha256 SHA` (Amendment 1q, `arm_a0`: H1's comparator and its descriptive Claude twin) replay the style items through one
generation call with a fixed instruction, the As-of date and the sealed bio, and nothing else. A0 is the untrained base (`--adapter` is
refused, its rows record an adapter sha256 of null), A0o needs Claude (`--generator local` is refused); both refuse memory-QA and
must-abstain items and an item As-of before the bio's cutoff (A0 also replays the opinion items; A0o does not). Every row carries `bio_sha256` and `instruction_sha256`; resuming a file with
another bio or instruction is refused.
`--batch-size N` (N > 1) replays the items in chunks of N, cut from the items file in its order. The turns of a chunk run at once and
their generate calls go to the model as one batch, in item order (`voice.generate.OrderedBatch`); the claim check's regenerations of a
chunk form its next batch. A sampled reply depends on the prompts it shares a batch with (RESEARCH_LOG 2026-12-21), so each row
adds `generator_batches`: the item ids, in order, of every batch the item was in. A chunk's rows are written, in item order, when the whole
chunk is done; the spend ceiling is checked before each chunk. Chunk borders depend on the items file only, so a resumed run cuts the same
chunks, but a chunk that was left part-done re-runs only its missing items, in a smaller batch, which `generator_batches` shows.
`--decoding` is a JSON object (or a path to one) laid over `DEFAULT_DECODING`. A local reply costs nothing (the Haiku claim
check and the query expansion still do), and carries no claim tags: H2a counts claims with the blinded extractor.

Results (JSON Lines, append-only, one line per item as it finishes, private: they hold reply and evidence text;
created mode 600): {item_id, arm, run_id, manifest_sha256, code_version, embed_model, embed_revision, turn_id, conversation_id, as_of, model_id, step_down, guard_outcome,
blocked, cost_usd, prompt_message, reply_text, evidence_ids, evidence_lines, claims, claim_checks}. `evidence_lines`
are the Records the pipeline retrieved and showed the generator, rendered as the claim checker renders them (the H2a
evidence, Amendment 1c item 1), with the role after each Pseudonym, since the saved reply has roles in place of Pseudonyms
(Amendment 2a item 7); `claim_checks` holds every claim-check verdict of both drafts (H2b's flags).
A re-run skips items already in the file (resumable) and retries failed ones. A step-down turn (spend past the
Owner's step-down level) is written, then the run stops: later items would be generated by the other model.

This module imports no database driver: the AskService it is given owns the connection (`store.Database`).
Nothing is logged except item ids, counts and error class names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, TextIO

from ..feedback.export import code_version_now
from ..private_files import PublicRepoError, appending, read_rows, refuse_public_repo, write_private
from ..twin.paid import paid_calls
from .counterpart_qa import guarded, on_modal, sample_of
from .frozen import FreezeError, is_sha256, load_verified
from .testset import KIND as STYLE_KIND
from .testset import MEMORY_QA_KIND, STYLE_TOPIC_KIND, FrozenTestSet, nearest_prompt

TWIN_ARM = "A3o"  # the live path, `s9_grader.LIVE_ARM`; a results row without `arm` is this one
ARM_A3 = "A3"  # the full Twin with the fine-tuned 4B model generating (`voice.generate.LocalGenerator`), the registered arm
ARM_A1 = "A1"  # the persona prompt, no retrieval, on A3's model and adapter (Amendment 2e, `arm_a1`): H3a's comparator
ARM_A1O = "A1o"  # the same prompt with Claude generating (Amendment 2e): descriptive only, memory-QA and must-abstain items
ARM_A2 = "A2"  # A3's pipeline with the base 4B model, no adapter and no style block (Amendment 1n): H3b's comparator
ARM_A0 = "A0"  # the untrained 4B base with a bio from the sealed brief, one call, no retrieval (Amendment 1q, `arm_a0`): H1's comparator
ARM_A0O = "A0o"  # the same prompt with Claude generating (Amendment 1q): descriptive only
ARMS = (TWIN_ARM, ARM_A3, ARM_A2, ARM_A1, ARM_A1O, ARM_A0, ARM_A0O)
LOCAL_ARMS = (ARM_A3, ARM_A2, ARM_A1, ARM_A0)  # the arms the local 4B generates
MUST_ABSTAIN_KIND = "must_abstain"  # `must_abstain.MUST_ABSTAIN_KIND`: H3a's items, replayed on the evaluation index like memory QA
EVALUATION_KINDS = (MEMORY_QA_KIND, MUST_ABSTAIN_KIND)
OPINION_KIND = "opinion"  # `opinions`: the Owner-written prompts, replayed on the live index (no Record holds their answer)
OPINION_ARMS = (ARM_A0, ARM_A2, ARM_A3)  # the registered ranking pool's arms (preregistration §3)
READER_ARMS = (TWIN_ARM, ARM_A3, ARM_A2)  # the arms that read Records: what others read of theirs is written under a friend's rules
FRIEND_MARK = "<friend>"  # stands for the friend's name while a reply is written: no real name is on this path
RATED_KINDS = (STYLE_KIND, STYLE_TOPIC_KIND, OPINION_KIND)  # the kinds raters are shown (memory questions and must-abstain are not)


class ReplayInputError(ValueError):
    """A malformed items or results line; names the line number or item id only, never content."""


class ReplayMismatch(ValueError):
    """The results file belongs to another frozen manifest (or memory-QA, must-abstain or opinion manifest, or arm)."""


def arm_of(row: Mapping) -> str:
    """A results row's arm; rows written before arms were recorded are the live path's."""
    return str(row.get("arm") or TWIN_ARM)


class IndexNotReady(RuntimeError):
    """The Owner's index holds vectors from a model other than the configured one: replaying would measure a
    half-swapped index."""


@dataclass(frozen=True)
class ReplayItem:
    item_id: str
    prompt_message: str
    as_of: datetime
    record_ids: tuple[str, ...]
    relationship: str | None = None
    kind: str | None = None
    abstain_kind: str | None = None  # a must-abstain item's As-of kind (future_leak, historical_state, pre_knowledge)
    top_up: bool = False  # a rating top-up (Amendment 1y): its row says so, and the graders of the stratified sample leave it out


def load_items(source: Path | bytes, frozen, *, what: str = "the frozen manifest") -> list[ReplayItem]:
    """Items checked against the frozen set: each names only test items of the manifest (`FrozenTestSet.contains`). A style
    dev run passes its own manifest's Records as that set, and `what` names it."""
    items, seen = [], set()
    for no, r in read_rows(source, "items", ReplayInputError):
        ok = (isinstance(r.get("item_id"), str) and isinstance(r.get("prompt_message"), str)
              and r["prompt_message"].strip() and isinstance(r.get("as_of"), str) and isinstance(r.get("record_ids"), list)
              and (r["record_ids"] or r.get("kind") == OPINION_KIND) and all(isinstance(x, str) for x in r["record_ids"])
              and (r.get("relationship") is None or isinstance(r.get("relationship"), str))
              and (r.get("kind") is None or isinstance(r.get("kind"), str))
              and (r.get("abstain_kind") is None or isinstance(r.get("abstain_kind"), str)))
        if not ok:
            raise ReplayInputError(f"items line {no}: need item_id, prompt_message, as_of and record_ids (non-empty list)")
        try:
            as_of = datetime.fromisoformat(r["as_of"])
        except ValueError:
            raise ReplayInputError(f"items line {no}: as_of is not ISO 8601") from None
        if as_of.tzinfo is None:
            raise ReplayInputError(f"items line {no}: as_of needs a time zone")
        label = sample_of(r["item_id"]) if r.get("kind") in EVALUATION_KINDS else None
        if not all(guarded(frozen, x, label) for x in r["record_ids"]):
            raise FreezeError(f"items line {no}: names a Record that is not a test item of {what}")
        if r["item_id"] in seen:
            raise ReplayInputError(f"items line {no}: duplicate item_id")
        seen.add(r["item_id"])
        items.append(ReplayItem(r["item_id"], r["prompt_message"], as_of, tuple(r["record_ids"]), r.get("relationship"), r.get("kind"),
                                r.get("abstain_kind"), bool(set(r["record_ids"]) & getattr(frozen, "top_up_ids", frozenset()))))
    if not items:
        raise ReplayInputError("no items")
    return items


def _jsonl_bytes(rows: Iterable[Mapping]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def topic_prompt(channel: str, topic: str) -> str:
    """The message a `style_topic` item sends: the fixed replay template of the topic prompt kind, filled with the
    item's channel and its Owner-approved topic (`questions.topic_prompt`, hashed into `TOPIC_PROMPT_SHA256`)."""
    from .questions import topic_prompt as _fill

    return _fill(channel, topic)


def load_topics(path: Path, manifest: dict, expected_sha256: str | None) -> dict[str, str]:
    """{record id: approved topic} from `questions apply`'s topics file, checked against the published sha256; every
    line must name a `style_topic` item of the manifest."""
    if not is_sha256(expected_sha256):
        raise FreezeError("--topics needs --expect-topics-sha256: the topics file's sha256 from the freeze addendum")
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != expected_sha256:
        raise FreezeError(f"the topics file hashes to {got[:12]}..., not the published {expected_sha256[:12]}...: refusing to run")
    topic_ids = {it["record_ids"][0] for it in manifest["items"] if it.get("kind") == STYLE_TOPIC_KIND and it.get("record_ids")}
    out: dict[str, str] = {}
    for no, r in read_rows(data, "topics", ReplayInputError):
        if not (isinstance(r.get("record_id"), str) and isinstance(r.get("topic"), str) and r["topic"].strip()):
            raise ReplayInputError(f"topics line {no}: need record_id and topic")
        if r["record_id"] not in topic_ids:
            raise FreezeError(f"topics line {no}: names a Record that is not a style_topic item of the frozen manifest")
        if r["record_id"] in out:
            raise ReplayInputError(f"topics line {no}: a second topic for the same Record")
        out[r["record_id"]] = r["topic"].strip()
    return out


def build_items(manifest: dict, records: Sequence[dict], topics: Mapping[str, str] | None = None, *,
                top_ups: bool = False) -> tuple[list[dict], dict[str, int]]:
    """Replay items from the manifest and the private Records (JSON Lines rows with content_hash, event_date, thread,
    order, text and optionally author). Returns (items, counts of items skipped by reason). Rating top-ups (Amendment 1y) are
    left out unless `top_ups`: these are the items of the stratified sample; `rating_trials assign` lists the top-ups per arm.

    * an item with a `query` (memory QA) asks the query As-of the item's `as_of`;
    * a `style_topic` item (the Owner's own writing, Amendment 1f) sends its Owner-approved topic (`topics`, record id
      -> topic) in the fixed replay template, As-of the writing's own date; with no approved topic it is skipped;
    * otherwise (style pairwise) the item's Record is the Owner's real reply: the prompt is the nearest earlier
      message in its thread written by someone else (`testset.nearest_prompt`, the rule the freeze builder samples by;
      any earlier message if the rows carry no author), and the Twin answers As-of the reply's own date, so the reply
      itself is never retrievable."""
    by_id = {r["content_hash"]: r for r in records}
    threads: dict[str, list[dict]] = {}
    for r in records:
        threads.setdefault(r.get("thread", ""), []).append(r)
    topics = topics or {}
    out, skipped = [], {"no_record": 0, "no_prompt": 0, "no_as_of": 0, "no_topic": 0}
    for n, it in enumerate(manifest["items"]):
        if it.get("top_up") and not top_ups:
            continue
        item_id = str(it.get("item_id", f"manifest:{n}"))
        strata = it.get("strata") or {}
        rel = strata.get("relationship_class")
        if isinstance(it.get("query"), str):
            if not it.get("as_of"):
                skipped["no_as_of"] += 1
                continue
            out.append({"item_id": item_id, "prompt_message": it["query"], "as_of": it["as_of"], "record_ids": list(it["record_ids"]),
                        "relationship": rel, "kind": it.get("kind")})
            continue
        ref = by_id.get(it["record_ids"][0])
        if it.get("kind") == STYLE_TOPIC_KIND:
            topic = topics.get(it["record_ids"][0])
            if ref is None:
                skipped["no_record"] += 1
            elif topic is None:
                skipped["no_topic"] += 1
            else:
                channel = ref.get("channel") or ref.get("source_kind") or strata.get("channel", "")
                out.append({"item_id": item_id, "prompt_message": topic_prompt(channel, topic), "as_of": ref["event_date"],
                            "record_ids": list(it["record_ids"]), "relationship": rel, "kind": STYLE_TOPIC_KIND})
            continue
        if ref is None or not ref.get("thread"):
            skipped["no_record"] += 1
            continue
        prompt = nearest_prompt(int(ref.get("order", 0)), threads[ref["thread"]])
        if prompt is None:
            skipped["no_prompt"] += 1
            continue
        out.append({"item_id": item_id, "prompt_message": prompt["text"], "as_of": ref["event_date"],
                    "record_ids": list(it["record_ids"]), "relationship": rel, "kind": it.get("kind")})
    return out, skipped


# --- the run -----------------------------------------------------------------------------------------------------

class ReplayBackend(Protocol):
    def replay(self, item: ReplayItem) -> dict[str, Any]:
        """Run one item through the Twin; return the result fields (everything but the run's own provenance). A backend
    may name its arm in an `arm` attribute (default `TWIN_ARM`). One with a `batch_size` above 1 is replayed in chunks: its
    `ordered_batch(n)` returns a `voice.generate.OrderedBatch`, and each `replay` of the chunk runs in one of its slots."""


class TwinReplayBackend:
    """Arm A3o, the live path: `AskService.ask(OwnerCaller, None, prompt, as_of, replay=True)`, then the written turn's model,
    step-down flag and cost, and the retrieved evidence as the claim checker renders it, read back as the Owner."""

    arm = TWIN_ARM

    def __init__(self, ask_service, caller, *, arm: str = TWIN_ARM, roster: Sequence[Mapping] | None = None):
        """`roster` (`rating_trials.load_roster`): with it `plan` decides who else reads each
        item's reply; without it nobody does.
        `arm` A3o (the service's Claude generator), A3 (its generator must be a `LocalGenerator`: it has `provenance()`) or A2
        (a `LocalGenerator` with no adapter, and a service built with `style_layer=False`; A3 needs the style layer on)."""
        if getattr(caller, "grant_id", None) is not None:
            raise ValueError("the replay runs as the Owner")
        local = hasattr(ask_service.generator, "provenance")
        if arm not in (TWIN_ARM, ARM_A3, ARM_A2) or (arm in LOCAL_ARMS) != local:
            raise ValueError(f"arm {arm} needs {'a local generator' if arm in LOCAL_ARMS else 'the Claude generator'}")
        if arm == ARM_A2 and getattr(ask_service.generator, "adapter_sha256", None) is not None:
            raise ValueError("arm A2 is the base model: it takes no adapter")
        if (arm == ARM_A2) == bool(getattr(ask_service, "style_layer", True)):
            raise ValueError("arm A2 needs a service with the style layer off, and the other arms need it on")
        self.ask, self.caller, self.arm = ask_service, caller, arm
        self.roster, self.readers = roster, {}

    @property
    def batch_size(self) -> int:
        """How many items the generator takes per batch: the local generator's `batch_size`, 1 for Claude."""
        return self.ask.generator.batch_size if self.arm in LOCAL_ARMS else 1

    def ordered_batch(self, n: int):
        return self.ask.generator.ordered_batch(n)

    def provenance(self) -> dict | None:
        """The generator's recorded parameters (A3), None for the Claude generator."""
        fn = getattr(self.ask.generator, "provenance", None)
        if not fn:
            return None
        return fn() | ({"style_layer": False} if self.arm == ARM_A2 else {})

    def preflight(self) -> None:
        """Refuse to start unless every live exchange vector is the configured embedder's (S9: no mixed models)."""
        svc = self.ask
        with svc.database.session() as conn:
            records, _ = svc.database.owner_stores(conn, svc.config.owner_id, svc.embedder, svc.frozen)
            models = records.index_models(self.caller)
        other = sorted(set(models) - {svc.embedder.name})
        if other:
            raise IndexNotReady(f"the index holds vectors from {other}, not only {svc.embedder.name!r}: finish the re-embed and swap first")

    def plan(self, items: Sequence[ReplayItem]) -> dict[str, dict]:
        """Decide each item's reader (`seams.Reader`) and return the fields its results row will carry. An opinion or own-writing
        item: anybody. A style item of a roster Grantee's conversation: that friend. Every other item: the Owner alone."""
        from ..twin.seams import GranteeLabel, Reader

        self.readers = {}
        if self.roster is not None:
            friends = [r for r in self.roster if r["group"] == "grantee"]
            pairwise = [i for i in items if i.kind == STYLE_KIND]
            svc = self.ask
            with svc.database.session() as conn:
                records, _ = svc.database.owner_stores(conn, svc.config.owner_id, svc.embedder, svc.frozen)
                held = records.conversations(self.caller, [bytes.fromhex(x) for i in pairwise for x in i.record_ids[:1]])
            for item in items:
                if item.kind in (STYLE_TOPIC_KIND, OPINION_KIND):
                    self.readers[item.item_id] = Reader(None)
            for item in pairwise:
                found = held.get(bytes.fromhex(item.record_ids[0]))
                if found is None:
                    raise ReplayInputError(f"item {item.item_id}: its Record is not in the store, so whose conversation it is is unknown")
                thread, writers = found
                whose = [r for r in friends if thread in r["threads"]]
                if not whose:
                    continue
                # the friend's Pseudonym is who wrote there: a thread's label is a Pseudonym of the thread, not of the person
                pseudonyms = writers if len(writers) == 1 else tuple(w for w in writers if w == thread)
                if len(whose) > 1 or len(pseudonyms) != 1:
                    raise ReplayInputError(f"roster: a conversation of {', '.join(r['rater_id'] for r in whose)} is not one friend's "
                                           "one-to-one chat with the Owner")
                self.readers[item.item_id] = Reader(GranteeLabel(pseudonyms[0], FRIEND_MARK))
        return {i.item_id: self._reader_fields(i.item_id) for i in items}

    def _reader_fields(self, item_id: str) -> dict:
        """What a row says about who reads the reply; never who the friend is."""
        from ..store.facets import DEFAULT_FACET

        reader = self.readers.get(item_id)
        if reader is None:
            return {"reader": None}
        return {"reader": "friend" if reader.label else "anyone", "facets": [DEFAULT_FACET]}

    def replay(self, item: ReplayItem) -> dict[str, Any]:
        from ..twin.leak import label_roles
        from ..twin.prompts import render_record_line

        svc, cfg = self.ask, self.ask.config
        rel = item.relationship if item.relationship in set(cfg.relationship_classes.values()) else None
        reader = self.readers.get(item.item_id)
        res = svc.ask(self.caller, None, item.prompt_message, item.as_of, relationship=rel, replay=True, reader=reader)
        # a live chat shows the friend their own name; a row holds their Pseudonym, as the evidence lines beside it do
        reply = res.reply.replace(FRIEND_MARK, reader.label.pseudonym) if reader is not None and reader.label else res.reply
        answer: dict[str, Any] = self._reader_fields(item.item_id)
        with svc.database.session() as conn:
            records, turns = svc.database.owner_stores(conn, cfg.owner_id, svc.embedder, svc.frozen)
            turn = turns.replayed_turn(self.caller, res.turn_id) if res.turn_id else None
            lines = records.load_records(self.caller, res.evidence_ids, item.as_of) if res.evidence_ids else []
            evaluation = hasattr(records, "reachable")  # the evaluation index (`store.evaluation`), memory-QA runs only
            if item.kind in EVALUATION_KINDS:  # memory QA (the answer should be reachable) and must-abstain (it must not be)
                wanted = sorted({bytes.fromhex(i) for i in item.record_ids})
                answer |= {"index": "evaluation" if evaluation else "live",
                           # the pipeline showed the generator the answer Record ...
                           "answer_retrieved": bool(set(wanted) & {bytes(i) for i in res.evidence_ids}),
                           # ... and could have: its exchange is wholly before As-of and visible on this index
                           "answer_reachable": bool(records.reachable(self.caller, wanted, item.as_of)) if evaluation else False}
        if res.turn_id is None or turn is None or not turn.replay:
            raise RuntimeError("the replayed turn was not written as a replay")
        final_draft = max((c["draft"] for c in res.claim_checks), default=0)
        from ..store.embedding import served_pair

        embed_model, embed_revision = served_pair(cfg, svc.embedder)  # the pair that retrieved, beside the generator's model_id
        gen = self.provenance()
        answer = answer | ({"generator": gen} if gen is not None else {}) | ({"style_layer": False} if self.arm == ARM_A2 else {})
        return answer | {"embed_model": embed_model, "embed_revision": embed_revision, "turn_id": res.turn_id, "conversation_id": res.conversation_id, "model_id": turn.model_id, "step_down": turn.step_down,
                "guard_outcome": turn.guard_outcome, "blocked": res.blocked, "cost_usd": turn.cost_usd, "reply_text": reply,
                "evidence_ids": [bytes(i).hex() for i in res.evidence_ids], "evidence_lines": [render_record_line(replace(ln, text=label_roles(ln.text, cfg)), cfg) for ln in lines],
                "claims": [c for c in res.claim_checks if c["draft"] == final_draft], "claim_checks": list(res.claim_checks)}


@dataclass(frozen=True)
class ReplaySummary:
    items: int
    skipped: int
    replayed: int
    failed: int
    cost_usd: float
    stopped: str | None  # "step_down" or "max_cost" when the run stopped early


def load_results(source: Path | bytes, *, style_dev: bool = False) -> list[dict]:
    """A results file's rows. A style dev row is refused unless `style_dev`: it is a pre-T reply for validating the
    instrument, never a result."""
    rows, seen = [], set()
    for no, r in read_rows(source, "results", ReplayInputError):
        if not (isinstance(r.get("item_id"), str) and isinstance(r.get("manifest_sha256"), str)
                and isinstance(r.get("reply_text"), str) and isinstance(r.get("evidence_lines"), list)
                and isinstance(r.get("claim_checks"), list)):
            raise ReplayInputError(f"results line {no}: not a replay result")
        if not style_dev and "style_dev_manifest_sha256" in r:
            raise ReplayInputError(f"results line {no}: a replay of the pre-T style dev set (H2a instrument validation) is not a result; "
                                   "only `h2a validation-items` reads it")
        if r["item_id"] in seen:
            raise ReplayInputError(f"results line {no}: duplicate item_id")
        seen.add(r["item_id"])
        rows.append(r)
    return rows


@dataclass(frozen=True)
class _Failed:
    error: str
    cost_usd: float  # what its model calls had cost before it failed


def _attempt(replay: Callable[[], dict[str, Any]]) -> dict[str, Any] | _Failed:
    with paid_calls() as paid:
        try:
            return replay()
        except Exception as e:  # noqa: BLE001 - the caller logs its class and goes on
            return _Failed(type(e).__name__, paid.cost_usd)


def _replay_chunk(backend, items: Sequence[ReplayItem]) -> list[dict[str, Any] | _Failed]:
    """One chunk, its turns at once: each item's result (or how it failed), in item order."""
    batch = backend.ordered_batch(len(items))

    def slot(i: int) -> dict[str, Any]:
        with batch.slot(i):
            return backend.replay(items[i])

    def one(i: int) -> dict[str, Any] | _Failed:
        return _attempt(lambda: slot(i))

    with ThreadPoolExecutor(len(items), thread_name_prefix="replay") as pool:
        futures = [pool.submit(one, i) for i in range(len(items))]
    out: list[dict[str, Any] | _Failed] = []
    for i, future in enumerate(futures):
        got = future.result()
        out.append(got if isinstance(got, _Failed) else
                   got | {"generator_batches": [[items[j].item_id for j in call] for call in batch.calls if i in call]})
    return out


def replay_all(items: Sequence[ReplayItem], out_path: Path, *, backend: ReplayBackend, manifest_sha256: str,
               run_id: str | None = None, code_version: str | None = None, max_cost_usd: float | None = None,
               stop_on_step_down: bool = True, log: TextIO | None = None, qa_manifest_sha256: str | None = None,
               abstain_manifest_sha256: str | None = None, opinion_manifest_sha256: str | None = None,
               style_dev_manifest_sha256: str | None = None) -> ReplaySummary:
    """Replay every item not yet in `out_path`, appending one line per item as it finishes (fsync'd). A memory-QA run
    passes its memory-QA manifest's sha256, a must-abstain or opinion run its own manifest's; every row then carries it, and
    a results file of another one is refused. Every row carries the backend's arm; a results file of another arm is
    refused. A backend with a `batch_size` above 1 is replayed in chunks of that many items (module docstring). A new results file is
    created mode 600."""
    log = log if log is not None else sys.stderr
    arm = getattr(backend, "arm", TWIN_ARM)
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    existing = load_results(out_path, style_dev=True) if out_path.exists() else []
    if any(r.get("style_dev_manifest_sha256") != style_dev_manifest_sha256 for r in existing):
        raise ReplayMismatch("the results file holds replays of another style dev manifest (or of other items); use a new --out file")
    if any(r["manifest_sha256"] != manifest_sha256 for r in existing):
        raise ReplayMismatch("the results file holds replays of another frozen manifest; use a new --out file")
    if any(r.get("qa_manifest_sha256") != qa_manifest_sha256 for r in existing):
        raise ReplayMismatch("the results file holds replays of another memory-QA manifest (or of style items); use a new --out file")
    if any(r.get("abstain_manifest_sha256") != abstain_manifest_sha256 for r in existing):
        raise ReplayMismatch("the results file holds replays of another must-abstain manifest (or of other items); use a new --out file")
    if any(r.get("opinion_manifest_sha256") != opinion_manifest_sha256 for r in existing):
        raise ReplayMismatch("the results file holds replays of another opinion manifest (or of other items); use a new --out file")
    if any(arm_of(r) != arm for r in existing):
        raise ReplayMismatch(f"the results file holds replays of another arm, not {arm}; use a new --out file")
    fixed = dict(getattr(backend, "fixed_fields", None) or {})  # what every row of an arm carries (A0, A0o: the bio's and instruction's sha256)
    if any(r.get(k) != v for r in existing for k, v in fixed.items()):
        raise ReplayMismatch("the results file holds replays with another bio or instruction (or none); use a new --out file")
    gen = backend.provenance() if hasattr(backend, "provenance") else None
    if gen is not None and any(r.get("generator") != gen for r in existing):
        raise ReplayMismatch("the results file holds replays of another generator (adapter, base model or decoding); use a new --out file")
    asked = {i.item_id: (i.prompt_message, i.as_of.isoformat(), list(i.record_ids)) for i in items}
    changed = sum(r["item_id"] in asked and (r.get("prompt_message"), r.get("as_of"), r.get("record_ids")) != asked[r["item_id"]] for r in existing)
    if changed:
        raise ReplayMismatch(f"the results file holds a reply to another version of {changed} of these questions; use a new --out file")
    done = {r["item_id"] for r in existing}
    if hasattr(backend, "preflight"):
        backend.preflight()
    if hasattr(backend, "plan"):
        planned = backend.plan(items)
        other = sum(any(r.get(k) != planned[r["item_id"]].get(k) for k in ("reader", "facets")) for r in existing if r["item_id"] in planned)
        if other:
            raise ReplayMismatch(f"the results file holds {other} of these replies written for another reader; use a new --out file")
    run_id, code_version = run_id or str(uuid.uuid4()), code_version or code_version_now()
    spent = sum(float(r.get("cost_usd", 0)) for r in existing)
    skipped = replayed = failed = 0
    stopped = None
    size = getattr(backend, "batch_size", 1)
    with appending(out_path) as add:
        for start in range(0, len(items), size):
            chunk = [i for i in items[start:start + size] if i.item_id not in done]
            skipped += len(items[start:start + size]) - len(chunk)
            if not chunk:
                continue
            if max_cost_usd is not None and spent >= max_cost_usd:
                stopped = "max_cost"
                break
            for item, result in zip(chunk, _replay_chunk(backend, chunk) if size > 1 else [_attempt(lambda: backend.replay(chunk[0]))]):
                if isinstance(result, _Failed):  # one item's failure must not lose the others; re-run retries it
                    failed += 1
                    spent += result.cost_usd
                    print(f"replay failed: item_id={item.item_id} error={result.error} cost_usd={result.cost_usd:.6f}", file=log)
                    continue
                row = {"item_id": item.item_id, "arm": arm, "run_id": run_id, "manifest_sha256": manifest_sha256, "code_version": code_version,
                       "as_of": item.as_of.isoformat(), "record_ids": list(item.record_ids), "prompt_message": item.prompt_message} | result | fixed
                if item.kind is not None:
                    row["kind"] = item.kind
                if item.top_up:
                    row["top_up"] = True
                if item.abstain_kind is not None:
                    row["abstain_kind"] = item.abstain_kind
                if qa_manifest_sha256 is not None:
                    row["qa_manifest_sha256"] = qa_manifest_sha256
                if abstain_manifest_sha256 is not None:
                    row["abstain_manifest_sha256"] = abstain_manifest_sha256
                if opinion_manifest_sha256 is not None:
                    row["opinion_manifest_sha256"] = opinion_manifest_sha256
                if style_dev_manifest_sha256 is not None:
                    row["style_dev_manifest_sha256"] = style_dev_manifest_sha256
                add(row)
                replayed += 1
                spent += float(result.get("cost_usd", 0))
                if stop_on_step_down and result.get("step_down"):
                    stopped = "step_down"  # the rest of its chunk was run beside it: written too, being the same model's replies
                    print(f"replay stopped: item_id={item.item_id} was generated by the step-down model; raise the ceiling and re-run",
                          file=log)
            if stopped:
                break
    return ReplaySummary(len(items), skipped, replayed, failed, round(spent, 6), stopped)


# --- memory-QA items -----------------------------------------------------------------------------------------------

LIVE_QA_REFUSED = ("memory-QA items replay on the evaluation index only (on the live index the frozen set hides every "
                   "answer): give --qa-manifest and --expect-qa-sha256")
LIVE_ABSTAIN_REFUSED = ("must-abstain items replay on the evaluation index only (on the live index the frozen set, not As-of, "
                        "would hide their answers): give --abstain-manifest and --expect-abstain-sha256")
UNSEALED_OPINION_REFUSED = "opinion items replay from their sealed manifest only: give --opinion-manifest and --expect-opinion-sha256"


def qa_replay_items(qa_manifest: Mapping) -> list[dict]:
    """The replay items of a verified frozen memory-QA manifest (`frozen_qa.load_verified_frozen_qa`): each asks its
    Owner-approved question As-of the item's `as_of` (`testset.answerable_as_of`: just after the answer's exchange)."""
    items, skipped = build_items(qa_manifest, [])
    if any(skipped.values()):
        raise ReplayInputError(f"memory-QA items that cannot be replayed: {skipped}")
    return items


def check_qa_items(items: Sequence[ReplayItem], qa_manifest: Mapping) -> None:
    """Every item is an item of the verified memory-QA manifest, unchanged: same id, Records, question and As-of."""
    by_id = {it["item_id"]: it for it in qa_manifest["items"]}
    for item in items:
        m = by_id.get(item.item_id)
        if (m is None or item.kind != MEMORY_QA_KIND or list(item.record_ids) != list(m["record_ids"])
                or item.prompt_message != m["query"].strip() or item.as_of != datetime.fromisoformat(m["as_of"])):
            raise FreezeError(f"item {item.item_id}: not an item of the verified memory-QA manifest")


# --- style dev items -----------------------------------------------------------------------------------------------

def check_style_dev_items(items: Sequence[ReplayItem], manifest: Mapping, arm: str) -> None:
    """Every item is an item of the verified style dev manifest, unchanged, and assigned to `arm`."""
    by_id = {it["item_id"]: it for it in manifest["items"]}
    for item in items:
        m = by_id.get(item.item_id)
        if (m is None or item.kind != m["kind"] or list(item.record_ids) != list(m["record_ids"])
                or item.as_of != datetime.fromisoformat(m["as_of"])):
            raise FreezeError(f"item {item.item_id}: not an item of the verified style dev manifest")
        if m["arm"] != arm:
            raise FreezeError(f"item {item.item_id}: assigned to arm {m['arm']}, not {arm}: a style dev item is replayed by its own arm only")


# --- CLI ---------------------------------------------------------------------------------------------------------

def _build_service(owner_id: str, frozen, *, evaluation_caller=None, generator=None, style_layer: bool = True, vault=None):
    """The Owner's AskService exactly as `twin.serve.build_app` builds it (needs the db, serve and bench extras). With
    `evaluation_caller` (the memory-QA run) its database is the evaluation index (`store.evaluation`), for that Owner. With
    `generator` (arm A3: a `voice.generate.LocalGenerator`) it generates instead of the Claude generator; the query expansion
    and the claim check stay Claude's. `style_layer` False (arm A2) leaves the style block out of the prompt. `vault` is the Vault
    index, for a run whose replies others read (`leak.vault_from_env`)."""
    import anthropic

    from ..store.database import Database
    from ..store.embedding import embedder_for
    from ..store.sealed import owner_at_start, refuse_missing_from_store
    from ..twin.ask import AskService
    from ..twin.brief import brief_from_env
    from ..twin.claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker
    from ..twin.config import OwnerConfig
    from ..twin.expand import HaikuQueryExpander
    from ..twin.generate import ClaudeGenerator
    from ..twin.mail import mailer_from_env
    from ..twin.prompts import templates_for

    config = OwnerConfig.load(owner_id)
    templates = templates_for(config)
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY from the environment, SDK default
    if evaluation_caller is None:
        database = Database(os.environ["DATABASE_URL"])
    else:
        from ..store.evaluation import EvaluationDatabase

        database = EvaluationDatabase(os.environ["DATABASE_URL"], caller=evaluation_caller)
    if frozen is not None:
        with database.session() as conn:
            refuse_missing_from_store(conn, config.owner_id, frozen, caller=evaluation_caller or owner_at_start(config.owner_id))
    return AskService(config=config, database=database, embedder=embedder_for(config),
                      expander=HaikuQueryExpander(client, templates.get(config.owner_id, "expand").text), templates=templates,
                      generator=generator or ClaudeGenerator(client, model=config.generation_model),
                      checker=HaikuClaimChecker(client), extractor=HaikuClaimExtractor(client), sensitive_checker=HaikuSensitiveChecker(client),
                      frozen=frozen, vault=vault,
                      mailer=mailer_from_env(os.environ, friend_chat=False),  # replays are real spend: the alerts apply
                      budget_settings=lambda: OwnerConfig.load_budget(config.owner_id),
                      brief=brief_from_env(os.environ), style_layer=style_layer)  # SPLINTER_SELF_MODEL_BRIEF(+_SHA256): the sealed brief, as `serve` reads it


def _readers_of(path: Path | None) -> tuple[list[dict], Any]:
    """(the rating roster, the Vault index or None for its deliberate opt-out): what a run needs whose replies others read.
    Refused on Modal: the check needs the Vault index, which is never sent to Modal."""
    from ..twin.leak import vault_from_env
    from .rating_trials import load_roster  # here: rating_trials imports this module

    if on_modal():
        raise ReplayInputError("raters read this run's style and opinion replies, which are checked against the Vault index: it is never "
                               "sent to a rented GPU, so replay these items on the Owner's machine, not on Modal")
    if path is None:
        raise ReplayInputError("raters read this run's style and opinion replies, which are written under a friend's rules: give "
                               "--roster, the rating roster")
    try:
        roster = load_roster(Path(path).read_bytes())
    except ValueError as e:
        raise ReplayInputError(str(e)) from None
    try:
        return roster, vault_from_env(os.environ, friend_chat=True)
    except RuntimeError as e:
        raise ReplayInputError(f"a reply that others read is checked against the Vault: {e}") from None


def _load_decoding(arg: str | None) -> dict | None:
    """`--decoding`: a JSON object, or the path of a file holding one."""
    if arg is None:
        return None
    text = arg if arg.lstrip().startswith("{") else Path(arg).read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
    except ValueError:
        raise ReplayInputError("--decoding is not JSON") from None
    if not isinstance(obj, dict):
        raise ReplayInputError("--decoding must be a JSON object")
    return obj


def main(argv: Sequence[str] | None = None, *, backend_factory=None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.replay", description="S9: replay frozen-set items through the live Twin")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("items", "run"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", required=True)
        p.add_argument("--expect-sha256", required=True, help="the manifest sha256 published in the freeze addendum")
        p.add_argument("--out", required=True, type=Path, help="private output file (refused inside the public repo)")
        p.add_argument("--qa-manifest", type=Path, help="the frozen memory-QA manifest (`frozen_qa build`): replay its items, "
                                                         "on the evaluation index")
        p.add_argument("--expect-qa-sha256", help="the memory-QA manifest sha256 published in the freeze addendum")
        p.add_argument("--abstain-manifest", type=Path, help="the must-abstain manifest (`must_abstain build`): replay its items, "
                                                              "on the evaluation index")
        p.add_argument("--expect-abstain-sha256", help="the must-abstain manifest sha256 published in the freeze addendum")
        p.add_argument("--opinion-manifest", type=Path, help="the opinion manifest (`opinions build`): replay its prompts, on the live "
                                                             "index, arms A0, A2 and A3")
        p.add_argument("--expect-opinion-sha256", help="the opinion manifest sha256 published in the freeze addendum")
        p.add_argument("--style-dev-manifest", type=Path, help="the pre-T style dev manifest (`devset style-build`): replay its items for "
                                                               "the H2a instrument's validation")
        p.add_argument("--expect-style-dev-sha256", help="the style dev manifest sha256 `devset style-build` printed")
    sub.choices["items"].add_argument("--records", help="private Records, JSON Lines (style items; not with --qa-manifest)")
    sub.choices["items"].add_argument("--topics", type=Path, help="the approved topics of the style_topic items (`questions apply`, topic kind)")
    sub.choices["items"].add_argument("--expect-topics-sha256", help="the topics file's sha256 published in the freeze addendum")
    sub.choices["items"].add_argument("--authored", type=Path, help="the Owner's must-abstain authoring file (with --abstain-manifest)")
    sub.choices["items"].add_argument("--arm", choices=(ARM_A3, TWIN_ARM), help="with --style-dev-manifest: write this arm's items")
    run = sub.choices["run"]
    run.add_argument("--items", required=True)
    run.add_argument("--owner-id", required=True)
    run.add_argument("--claims-json", required=True, help="the Owner's verified JWT claims (row-level security sees the Owner)")
    run.add_argument("--roster", type=Path, help="the rating roster (private; `rating_trials`): arms A2, "
                     "A3 and A3o need it for style and opinion items, whose replies raters read; SPLINTER_VAULT_INDEX must be set with it")
    run.add_argument("--max-cost-usd", type=float, help="stop once this run's replays have cost this much")
    run.add_argument("--arm", choices=ARMS, help="A2: A3's pipeline with the base model, no adapter and no style block (needs --generator local; "
                                                "no --adapter); A3o: the live Twin with Claude generating (default); A3: the Twin with the "
                                                "fine-tuned 4B model generating (needs --generator local); A1: the persona prompt with "
                                                "no retrieval on A3's model and adapter (needs --generator local and --adapter), H3a's "
                                                "comparison, on the same items; A1o: that prompt with Claude, descriptive (memory-QA and "
                                                "must-abstain items only)")
    run.add_argument("--generator", choices=("claude", "local"), default="claude", help="who generates: Claude (default) or the "
                     "local fine-tuned model (arms A3, A2, A1 and A0; --base-model needed)")
    run.add_argument("--base-model", help="local generator: the base model's directory (Hugging Face snapshot)")
    run.add_argument("--adapter", help="local generator: the LoRA adapter's directory (its sha256 is recorded in every row)")
    run.add_argument("--decoding", help="local generator: JSON object (or a path to one) of decoding settings over the defaults: "
                                        "temperature, top_p, max_new_tokens, seed")
    run.add_argument("--load-in-4bit", action="store_true", help="local generator: load the base model in 4-bit")
    run.add_argument("--merge-adapter", action="store_true", help="local generator: merge the LoRA into the base weights at load "
                     "(faster decoding; not with --load-in-4bit; recorded in every row)")
    run.add_argument("--batch-size", type=int, default=1, help="local generator: replay the items in chunks of N, in file order, "
                     "each chunk's replies generated as one batch (default 1). Recorded in every row; a resumed run must use the same value")
    run.add_argument("--bio", type=Path, help="arms A0 and A0o: the sealed bio (`arm_a0 build-bio`)")
    run.add_argument("--expect-bio-sha256", help="arms A0 and A0o: the bio's sha256 published in the freeze addendum")
    args = ap.parse_args(argv)
    try:
        refuse_public_repo(args.out)
        v = load_verified(args.manifest, args.expect_sha256)
        qa = ab = op = sdev = None
        if args.style_dev_manifest is not None or args.expect_style_dev_sha256 is not None:
            from .devset import load_verified_style_dev  # standard library only, like this module

            if any(x is not None for x in (args.qa_manifest, args.expect_qa_sha256, args.abstain_manifest, args.expect_abstain_sha256,
                                           args.opinion_manifest, args.expect_opinion_sha256)):
                raise ReplayInputError("--style-dev-manifest goes alone: no memory-QA, must-abstain or opinion manifest")
            sdev = load_verified_style_dev(args.style_dev_manifest, args.expect_style_dev_sha256, v)
        if args.qa_manifest is not None or args.expect_qa_sha256 is not None:
            from .frozen_qa import load_verified_frozen_qa  # standard library only, like this module

            qa = load_verified_frozen_qa(args.qa_manifest, args.expect_qa_sha256, v)
        if args.abstain_manifest is not None or args.expect_abstain_sha256 is not None:
            from . import must_abstain  # standard library only, like this module

            ab = must_abstain.load_verified_abstain(args.abstain_manifest, args.expect_abstain_sha256, v)
        if args.opinion_manifest is not None or args.expect_opinion_sha256 is not None:
            from . import opinions  # standard library only, like this module

            op = opinions.load_verified(args.opinion_manifest, args.expect_opinion_sha256)
            if qa is not None or ab is not None:
                raise ReplayInputError("--opinion-manifest goes alone: no --qa-manifest or --abstain-manifest")
        if args.cmd == "items" and op is not None:
            if any(x is not None for x in (args.records, args.topics, args.authored)):
                raise ReplayInputError("--opinion-manifest builds opinion items only: give no --records, --topics or --authored")
            items = opinions.replay_items(op.manifest)
            write_private(args.out, _jsonl_bytes(items))
            print(json.dumps({"items": len(items), "by_kind": {OPINION_KIND: len(items)}, "opinion_manifest_sha256": op.sha256}, sort_keys=True))
            return 0
        if args.cmd == "items" and ab is not None:
            if args.records is not None or args.topics is not None:
                raise ReplayInputError("--abstain-manifest builds must-abstain items only: give no --records or --topics")
            authored = must_abstain.load_authored(args.authored) if args.authored is not None else None
            if qa is not None and ab.manifest.get("qa_manifest_sha256") != qa.sha256:
                raise FreezeError("the must-abstain manifest was drawn from another memory-QA manifest: refusing to run")
            items = must_abstain.replay_items(ab.manifest, qa.manifest if qa is not None else None, authored)
            write_private(args.out, _jsonl_bytes(items))
            by_abstain_kind = {k: sum(it["abstain_kind"] == k for it in items) for k in must_abstain.KINDS}
            print(json.dumps({"items": len(items), "by_kind": {MUST_ABSTAIN_KIND: len(items)}, "by_abstain_kind": by_abstain_kind,
                              "abstain_manifest_sha256": ab.sha256}, sort_keys=True))
            return 0
        if args.cmd == "items" and sdev is not None:
            if args.arm is None or args.records is None or args.topics is not None or args.authored is not None:
                raise ReplayInputError("--style-dev-manifest needs --records and --arm, and takes no --topics or --authored")
            rows = [r for _, r in read_rows(Path(args.records), "records", ReplayInputError)]
            assigned = [it for it in sdev.manifest["items"] if it["arm"] == args.arm]
            items, skipped = build_items({"items": assigned}, rows)
            write_private(args.out, _jsonl_bytes(items))
            print(json.dumps({"items": len(items), "skipped": skipped, "arm": args.arm, "style_dev_manifest_sha256": sdev.sha256}, sort_keys=True))
            return 0
        if args.cmd == "items":
            if args.arm is not None:
                raise ReplayInputError("--arm on `items` goes with --style-dev-manifest only")
            if args.authored is not None:
                raise ReplayInputError("--authored goes with --abstain-manifest only")
            if qa is not None:
                if args.records is not None or args.topics is not None:
                    raise ReplayInputError("--qa-manifest builds memory-QA items only: give no --records or --topics")
                items, skipped = qa_replay_items(qa.manifest), dict.fromkeys(("no_record", "no_prompt", "no_as_of", "no_topic"), 0)
            else:
                if args.records is None:
                    raise ReplayInputError("give --records (style items) or --qa-manifest (memory-QA items)")
                rows = [r for _, r in read_rows(Path(args.records), "records", ReplayInputError)]
                n_topic = sum(it.get("kind") == STYLE_TOPIC_KIND for it in v.manifest["items"])
                if n_topic and args.topics is None:
                    raise FreezeError(f"the manifest holds {n_topic} style_topic item(s): give --topics and --expect-topics-sha256")
                topics = load_topics(args.topics, v.manifest, args.expect_topics_sha256) if args.topics is not None else None
                items, skipped = build_items(v.manifest, rows, topics)
            write_private(args.out, _jsonl_bytes(items))
            by_kind: dict[str, int] = {}
            for it in items:
                by_kind[str(it.get("kind"))] = by_kind.get(str(it.get("kind")), 0) + 1
            report = {"items": len(items), "skipped": skipped, "by_kind": by_kind}
            if qa is not None:
                report["qa_manifest_sha256"] = qa.sha256
            print(json.dumps(report, sort_keys=True))
            return 0
        if sdev is None:
            items = load_items(Path(args.items), v.frozen)
        else:
            drawn = FrozenTestSet(i for it in sdev.manifest["items"] for i in it["record_ids"])
            items = load_items(Path(args.items), drawn, what="the style dev manifest")
        if on_modal() and any(sample_of(i.item_id) for i in items):
            raise ReplayInputError("the counterpart memory-QA sample is not replayed on Modal (Amendment 1l allows no post-T "
                                   "Counterpart text there): run it on the Owner's machine")
        if qa is not None and ab is not None:
            raise ReplayInputError("run memory-QA items (--qa-manifest) and must-abstain items (--abstain-manifest) as two runs")
        if op is not None:
            opinions.check_replay_items(items, op.manifest)
        elif any(i.kind == OPINION_KIND for i in items):
            raise FreezeError(UNSEALED_OPINION_REFUSED)
        elif ab is not None:
            must_abstain.check_replay_items(items, ab.manifest)
        elif qa is not None:
            check_qa_items(items, qa.manifest)
        elif any(i.kind == MEMORY_QA_KIND for i in items):
            raise FreezeError(LIVE_QA_REFUSED)
        elif any(i.kind == MUST_ABSTAIN_KIND for i in items):
            raise FreezeError(LIVE_ABSTAIN_REFUSED)
        from ..twin.caller import OwnerCaller

        caller = OwnerCaller(args.owner_id, json.loads(Path(args.claims_json).read_text(encoding="utf-8")))
        local = args.generator == "local"
        if args.arm is None:
            args.arm = ARM_A3 if local else TWIN_ARM
        if (args.arm in LOCAL_ARMS) != local:
            raise ReplayInputError("arms A3, A2, A1 and A0 need --generator local (and --generator local runs those arms only)")
        if args.roster is not None and args.arm not in READER_ARMS:
            raise ReplayInputError(f"--roster goes with arms {', '.join(READER_ARMS)}: the other arms read no Records")
        if op is not None and args.arm not in OPINION_ARMS:
            raise ReplayInputError(f"opinion items are replayed by arms {', '.join(OPINION_ARMS)} only, not {args.arm}")
        if args.arm in (ARM_A2, ARM_A0) and args.adapter is not None:
            raise ReplayInputError(f"arm {args.arm} is the base model: --adapter is refused")
        if args.arm == ARM_A1 and not args.adapter:
            raise ReplayInputError("arm A1 runs on A3's adapter: give --adapter (the base model alone is never labelled A1)")
        if args.arm == ARM_A1O and qa is None and ab is None:
            raise ReplayInputError("arm A1o is replayed on the memory-QA and must-abstain items only (--qa-manifest or --abstain-manifest)")
        if local and args.base_model is None:
            raise ReplayInputError("--generator local needs --base-model")
        if not local and (args.load_in_4bit or args.merge_adapter or args.batch_size != 1
                          or any(x is not None for x in (args.base_model, args.adapter, args.decoding))):
            raise ReplayInputError("--base-model, --adapter, --decoding, --load-in-4bit, --merge-adapter and --batch-size go with --generator local")
        if (args.bio is not None or args.expect_bio_sha256 is not None) != (args.arm in (ARM_A0, ARM_A0O)):
            raise ReplayInputError("--bio and --expect-bio-sha256 go with arms A0 and A0o, and those arms need both")
        if sdev is not None:
            check_style_dev_items(items, sdev.manifest, args.arm)
        roster = vault = None
        if sdev is None and args.arm in READER_ARMS and any(i.kind in RATED_KINDS for i in items):  # the dev set is never rated
            roster, vault = _readers_of(args.roster)
        generator = None
        if local:
            from ..voice.generate import LocalGenerator

            try:
                generator = LocalGenerator(args.base_model, args.adapter, decoding=_load_decoding(args.decoding),
                                           load_in_4bit=args.load_in_4bit, merge_adapter=args.merge_adapter,
                                           batch_size=args.batch_size)
            except ValueError as e:  # a bad decoding setting or adapter path: name it, never content
                raise ReplayInputError(str(e)) from None
        if args.arm in (ARM_A1, ARM_A1O):
            from .arm_a1 import PersonaReplayBackend

            # A1 and A1o retrieve nothing, so they read no index: the live service's database for the budget and the turn only
            default = lambda: PersonaReplayBackend(_build_service(args.owner_id, v.frozen, generator=generator), caller, arm=args.arm)  # noqa: E731
        elif args.arm in (ARM_A0, ARM_A0O):
            from .arm_a0 import A0ReplayBackend, check_items, load_bio

            if qa is not None or ab is not None:
                raise ReplayInputError("arms A0 and A0o are replayed on the style items only")
            bio = load_bio(args.bio, args.expect_bio_sha256)
            check_items(items, bio)  # an item As-of before the bio's cutoff stops the run before any reply
            default = lambda: A0ReplayBackend(_build_service(args.owner_id, v.frozen, generator=generator), caller, bio, arm=args.arm)  # noqa: E731
        else:
            evaluation_caller = caller if qa is not None or ab is not None else None
            default = lambda: TwinReplayBackend(_build_service(args.owner_id, v.frozen, evaluation_caller=evaluation_caller,  # noqa: E731
                                                               generator=generator, style_layer=args.arm != ARM_A2, vault=vault),
                                                caller, arm=args.arm, roster=roster)
        backend = (backend_factory or default)()
        if getattr(backend, "arm", TWIN_ARM) != args.arm:
            raise ReplayInputError(f"the backend is arm {getattr(backend, 'arm', TWIN_ARM)}, not --arm {args.arm}")
        summary = replay_all(items, args.out, backend=backend, manifest_sha256=v.sha256, max_cost_usd=args.max_cost_usd,
                             qa_manifest_sha256=qa.sha256 if qa is not None else None,
                             abstain_manifest_sha256=ab.sha256 if ab is not None else None,
                             opinion_manifest_sha256=op.sha256 if op is not None else None,
                             style_dev_manifest_sha256=sdev.sha256 if sdev is not None else None)
    except (FreezeError, ReplayInputError, ReplayMismatch, IndexNotReady, PublicRepoError, FileExistsError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(asdict(summary), sort_keys=True))
    return 1 if summary.failed or summary.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
