"""The decision-arm runner: put every held-out vignette to one arm and write the choice file `eval.decisions` scores
(pre-registration Amendment 1g, items 5, 7 and 10; Amendment 1l for where training ran).

  python -m splinter.eval.decision_runner run --arm E3 --items heldout.jsonl --expect-items-sha256 <sha> --heldout-manifest heldout.json \\
      --freeze-manifest freeze.json --expect-freeze-sha256 <sha> --owner-id <uuid> --claims-json claims.json --as-of 2027-02-01T00:00:00+00:00 \\
      --elicited-records elicited.jsonl --expect-elicited-sha256 <sha> --elicitation-closed 2027-01-25T00:00:00+00:00 \\
      --profile profile.json --expect-profile-sha256 <sha> --exemplar-bank exemplars.json --exemplar-answers decisions.jsonl \\
      --base-model PATH --adapter A3_ADAPTER --out choices_e3.jsonl
  (one invocation per arm: E0 E1 E2 E3 Cø Clen W1 W2 B1 B2 B3 A0; Clen also takes --e3-results choices_e3.jsonl and --passive-records,
  B2 --b2-candidates, B3 --a3-adapter with its DPO adapter as --adapter; A0 takes --bio and --expect-bio-sha256, and no --adapter)
  python -m splinter.eval.decisions seal --replies E0=choices_e0.jsonl ... --out seal.json   (before the answers file is opened)

**The descriptive sets** (`--item-set real_decisions` or `habit_probe`, items from that `eval` module's `build`): arms on items that are
not the held-out bank, in place of the registered-bank check. `real_decisions` is what the Owner logged after E (every arm);
`habit_probe` the Owner's answered situations (E0, E3, W1 and A0 only). The As-of is the first instant after E, read from the items
file, and `--as-of` is refused.

**What it does.** Each held-out vignette is put, in the bank's stored option order (A is the item's `a`, B its `b`), through the
arm's service as the Owner, as a replay, As-of `--as-of` (a date after the elicitation closed), with the fixed decision prompt
(`twin/templates/decision.txt`, its sha256 in every row). The reply's first line is read for the letter A or B (`parse_choice`); a
reply that does not start with one breaks the requested format and is written with `choice: null`, which `decisions.py` scores as
not agreeing. Cø is the generator alone: no system prompt, no brief, no Records, no Twin turn. A0 (H5b) is the base model with no adapter, called
the same way with one system block: `arm_a0.DECISION_INSTRUCTION`, the As-of date and the sealed bio. One reply per item at the registered
decoding; a re-run skips the items already in the file and retries the failed ones, and a file holds one arm, one item set, one
generator and one As-of.

**Blind join.** The runner reads the held-out *items* (scenario and options) and never the Owner's answers. `decisions seal` hashes
each arm's file before `decisions score` opens the answers.

**Refused before anything runs.** An items file that is not the registered held-out bank (its ids and scenario digests differ from the
held-out manifest's); an exemplar bank that holds a held-out item by id or scenario text, or an exemplar decision on a held-out id
(`twin.guidance.ExemplarSet.build`); an items file whose sha256 is not the published one.

**Rows** (JSON Lines, private, mode 600, fsync'd as written): the fields `decisions.load_replies` reads, `id`, `choice` and `text`, plus arm,
items_sha256, run_id, code_version, as_of, the generator provenance block, `decision_template_sha256`, what the turn recorded (turn_id,
cost_usd, blocked, embed model and revision, evidence_ids) and `context`: the arm's facts (the elicited export's, the profile's and the
exemplar set's sha256, the guidance block's template and text hashes, E3's added tokens, Clen's target and what it added).

**The two extra measures** (Amendment 1g item 10; #134). Both read the prompt of the turn's first draft, exactly as the arm sent it, and
call only the local model: no Claude call and no new Twin turn.
  * `p_a`, the probability the model puts on option A, averaged over both option orders. In each order it is P(A) / (P(A) + P(B)) for the
    letters as the reply's first token. The swapped order puts the bank's `b` under the letter A and changes nothing else, so the retrieved
    Records, brief and guidance are those of the stored order. `letter_probs` keeps the four raw probabilities.
  * `samples`, five more choices in the stored order at the registered temperature and top-p, drawn one at a time from the five
    seeds after the registered one. Each is cut at 16 tokens, which hold the letter the choice is read from; `sample_texts` keeps them. They skip
    the claim check, so they are draws from the model's first draft.

**B2** asks A3 as E0 does, then its reranker picks between candidates (`--b2-candidates`): `samples`, the choices of the reply and
of the five samples; `options`, both options, whatever A3 replied. `choice` and `text` are the pick's; A3's own choice, `p_a` and
samples are kept as `a3_choice`, `a3_p_a` and `a3_samples`, since they are not the arm's probabilities. A tie keeps A3's choice.

No question or reply text is logged; a failed item is named by its id and the error's class.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, TextIO

from ..feedback.export import PublicRepoError, code_version_now, refuse_public_repo
from ..twin.paid import paid_calls
from ..twin.prompts import BundledPromptTemplates
from ..twin.vignettes import MAX_FIELD_CHARS, CHOICES as OPTION_KEYS, HeldOutSet, VignetteError
from . import arm_a0
from . import elicitation_arms as ea
from .decisions import ARMS
from .elicitation_arms import ArmContext, ArmError
from .frozen import FreezeError, load_verified

TEMPLATE_NAME = "decision"
LETTERS = {"a": "A", "b": "B"}
N_SAMPLES = 5  # Amendment 1g item 10: "agreement with itself over five samples"
REAL_SET = "real_decisions"  # the items' mark: the Owner's logged Decisions, never a vignette bank
HABIT_SET = "habit_probe"  # the items' mark: the habit probe's situations
SET_ARMS = {REAL_SET: ARMS, HABIT_SET: ("E0", "E3", "W1", "A0")}  # the descriptive sets (`--item-set`, each named as its `eval` module) and their arms
SAMPLE_TOKENS = 16  # `parse_choice` reads the start of the first line only
_CHOICE = re.compile(r"^\W{0,3}(?i:option\s+)?\(?([AB])\)?\s*(?:$|[.:,;!)*\"'\-–—])")


class DecisionRunnerError(ValueError):
    """A run the runner refuses: a wrong arm, items, generator or As-of for the results file, a bad option. Names no text."""


@dataclass(frozen=True)
class HeldOutItem:
    id: str
    scenario: str
    options: Mapping[str, str]  # {"a": ..., "b": ...}
    item_set: str | None = None  # a key of `SET_ARMS` for a descriptive set; None for a vignette bank
    as_of: str | None = None  # that set's one As-of


def load_items(path: Path, expect_sha256: str) -> tuple[list[HeldOutItem], str]:
    """The held-out bank's items (JSON Lines: `id`, `scenario`, `options` {a, b}; other fields, such as `eval.decisions`' strata, are
    ignored), checked against the sha256 published in the addendum. DecisionRunnerError for a malformed or repeated item."""
    got = ea.file_sha256(path)
    if got != expect_sha256:
        raise DecisionRunnerError(f"the items file hashes to {got[:12]}..., not the published {str(expect_sha256)[:12]}...: refusing to run")
    items, seen = [], set()
    for no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            raise DecisionRunnerError(f"items line {no}: not JSON") from None
        opts = r.get("options") if isinstance(r, dict) else None
        if not (isinstance(r, dict) and all(isinstance(r.get(k), str) and r[k].strip() for k in ("id", "scenario")) and isinstance(opts, dict)
                and set(opts) == set(OPTION_KEYS) and all(isinstance(x, str) and x.strip() for x in opts.values())):
            raise DecisionRunnerError(f"items line {no}: need id, scenario and options {{a, b}} (non-empty strings)")
        if max(len(r["id"]), len(r["scenario"]), *(len(x) for x in opts.values())) > MAX_FIELD_CHARS:
            raise DecisionRunnerError(f"items line {no}: a field is longer than {MAX_FIELD_CHARS} characters")
        if r["id"] in seen:
            raise DecisionRunnerError(f"items line {no}: repeated id")
        seen.add(r["id"])
        marks = [r[k] if isinstance(r.get(k), str) else None for k in ("item_set", "as_of")]
        items.append(HeldOutItem(r["id"], r["scenario"], {k: opts[k] for k in OPTION_KEYS}, *marks))
    if not items:
        raise DecisionRunnerError("the items file holds no item")
    return items, got


def check_registered_bank(items: Sequence[HeldOutItem], manifest: HeldOutSet) -> None:
    """DecisionRunnerError unless the items are exactly the held-out manifest's: the same ids and the same scenario digests."""
    from ..twin.vignettes import scenario_digest

    if any(i.item_set for i in items):
        raise DecisionRunnerError("the items file is not the registered held-out bank: it is marked as another set (--item-set is for those)")
    ids = {i.id for i in items}
    digests = {scenario_digest(i.scenario) for i in items}
    if ids != set(manifest.ids) or digests != set(manifest.digests):
        raise DecisionRunnerError("the items file is not the registered held-out bank: its ids or scenario digests differ from the "
                                  "held-out manifest's")


def check_item_set(items: Sequence[HeldOutItem], item_set: str) -> datetime:
    """The one As-of of a descriptive set, or DecisionRunnerError unless every item is that set's `build`'s and says it."""
    if any(i.item_set != item_set for i in items) or len({i.as_of for i in items}) != 1:
        raise DecisionRunnerError(f"--item-set {item_set} takes only the items `python -m splinter.eval.{item_set} build` wrote")
    try:
        return _parse_as_of(items[0].as_of or "")
    except DecisionRunnerError:
        raise DecisionRunnerError(f"the {item_set} items hold no readable As-of: build them again") from None


def render_decision(template_text: str, item: HeldOutItem) -> str:
    """The fixed decision prompt filled for one item: the scenario, then A and B in the item's stored order."""
    return (template_text.replace("{scenario}", item.scenario.strip()).replace("{option_a}", item.options["a"].strip())
            .replace("{option_b}", item.options["b"].strip()).strip())


def swapped(item: HeldOutItem) -> HeldOutItem:
    """The same item with its two options in the other order: the bank's `b` is shown as option A."""
    return HeldOutItem(item.id, item.scenario, {"a": item.options["b"], "b": item.options["a"]})


def replace_question(messages: Sequence[dict], question: str, other: str) -> list[dict]:
    """`messages` with the question that ends the last one replaced: the rest of the prompt, evidence included, is untouched."""
    last = messages[-1]
    if last["role"] != "user" or not isinstance(last["content"], str) or not last["content"].endswith(question):
        raise DecisionRunnerError("the turn's prompt does not end with the decision question")
    return [*messages[:-1], {"role": "user", "content": last["content"][: -len(question)] + other}]


def parse_choice(reply: str) -> str | None:
    """"A" or "B" when the first non-empty line of `reply` begins with that letter, alone or before punctuation ("B.", "(A)", "Option B:");
    None otherwise. "A bit tired" is not an A: a reply that does not start with a letter breaks the requested format."""
    first = next((ln.strip() for ln in reply.splitlines() if ln.strip()), "")
    m = _CHOICE.match(first)
    return m.group(1) if m else None


class DecisionBackend(Protocol):
    arm: str

    def reply(self, item: HeldOutItem, as_of: datetime) -> dict[str, Any]:
        """Put one item to the arm; return {reply_text, ...turn facts}. Raises on a failed generation."""

    def provenance(self) -> dict | None:
        """The generator's recorded parameters (a block every row carries), or None."""


class ArmDecisionBackend:
    """One arm of the decision run. E0 to E3, Clen, W1 and W2 ask the arm's service as the Owner (`elicitation_arms.ask_as_owner`);
    Cø calls the generator alone with the decision prompt as its only message."""

    def __init__(self, ctx: ArmContext, caller, *, clen_targets: Mapping[str, int] | None = None):
        if ctx.arm not in ARMS:
            raise DecisionRunnerError(f"unknown arm {ctx.arm!r}")
        if getattr(caller, "grant_id", None) is not None:
            raise DecisionRunnerError("the decision run is the Owner's")
        if ctx.spec.filler and clen_targets is None:
            raise DecisionRunnerError("arm Clen needs E3's added tokens per item (--e3-results)")
        if not hasattr(ctx.generator, "provenance"):
            raise DecisionRunnerError(f"arm {ctx.arm} needs the local generator (base model and adapter)")
        if ctx.spec.bio and ctx.generator.adapter_sha256 is not None:
            raise DecisionRunnerError("arm A0 is the untrained base model: it takes no adapter")
        self.ctx, self.caller, self.arm, self.targets = ctx, caller, ctx.arm, clen_targets
        self.template = BundledPromptTemplates().get(ctx.service.config.owner_id, TEMPLATE_NAME)

    def provenance(self) -> dict | None:
        return self.ctx.generator.provenance()

    def preflight(self, as_of: datetime) -> None:
        if self.ctx.spec.bare:
            return
        ea.check_index_ready(self.ctx.service, self.caller)
        ea.preflight_elicited_stored(self.ctx, self.caller, as_of)

    def reply(self, item: HeldOutItem, as_of: datetime) -> dict[str, Any]:
        message = render_decision(self.template.text, item)
        with self.ctx.generator.recorded_prompts() as prompts:
            got = self._answer(item, message, as_of)
        got = got | self._extra_measures(item, message, *prompts[0])
        return self._rerank(item, as_of, got) if self.ctx.reranker is not None else got

    def _rerank(self, item: HeldOutItem, as_of: datetime, got: dict[str, Any]) -> dict[str, Any]:
        """B2's pick (module docstring): the highest-scoring candidate choice, as the arm's reply."""
        own = parse_choice(got["reply_text"])
        drawn = [c for c in (own, *got["samples"]) if c is not None]
        candidates = list(LETTERS.values()) if self.ctx.b2_candidates == "options" else sorted(set(drawn))
        scores, fit = self.ctx.reranker.scores(self.ctx.service.config.owner_id, as_of, None, item.scenario.strip(),
                                               [item.options["a"].strip(), item.options["b"].strip()])
        by_letter = dict(zip(LETTERS.values(), scores or (0.0, 0.0)))  # no pair visible: all tied
        pick = max(candidates, key=lambda c: (by_letter[c], c == own), default=None)
        texts = [(own, got["reply_text"]), *zip(got["samples"], got["sample_texts"])]
        text = next((t for c, t in texts if c == pick and t.strip()), f"{pick}.") if pick else got["reply_text"]
        kept = {k: v for k, v in got.items() if k not in ("p_a", "samples", "sample_texts")}
        return kept | {"reply_text": text, "a3_reply_text": got["reply_text"], "a3_choice": own, "a3_p_a": got["p_a"],
                       "a3_samples": got["samples"], "rerank": fit | {"candidates": candidates, "scores": by_letter}}

    def _extra_measures(self, item: HeldOutItem, message: str, system: list, messages: list) -> dict[str, Any]:
        """`p_a` and `samples` for the prompt of the turn's first draft (module docstring)."""
        gen, letters = self.ctx.generator, list(LETTERS.values())
        other = replace_question(messages, message, render_decision(self.template.text, swapped(item)))
        stored, swap = gen.first_token_probs(system, messages, letters), gen.first_token_probs(system, other, letters)
        if not sum(stored) > 0 or not sum(swap) > 0:
            raise ValueError("the model puts no probability on either letter")
        texts = gen.sample_starts(system, messages, n=N_SAMPLES, seed=gen.decoding["seed"] + 1, max_new_tokens=SAMPLE_TOKENS)
        return {"p_a": (stored[0] / sum(stored) + swap[1] / sum(swap)) / 2,  # option A is under the letter B in the swapped order
                "letter_probs": {"stored": dict(zip(letters, stored)), "swapped": dict(zip(letters, swap))},
                "samples": [parse_choice(t) for t in texts], "sample_texts": texts}

    def _answer(self, item: HeldOutItem, message: str, as_of: datetime) -> dict[str, Any]:
        if self.ctx.spec.bare:
            bio = self.ctx.bio
            system = [{"type": "text", "text": arm_a0.system_text(bio, as_of, arm_a0.DECISION_INSTRUCTION)}] if bio else []
            gen = self.ctx.generator.generate(system, [{"role": "user", "content": message}])
            return {"reply_text": gen.reply, "model_id": gen.model, "cost_usd": 0.0, "blocked": False, "context": dict(self.ctx.facts)}
        if self.ctx.plan is not None:
            if item.id not in self.targets:
                raise DecisionRunnerError("E3's results hold no added-token count for an item")
            self.ctx.plan.begin(item.id, self.targets[item.id])
        return ea.ask_as_owner(self.ctx.service, self.caller, message, as_of, ctx=self.ctx)


@dataclass(frozen=True)
class RunSummary:
    items: int
    skipped: int
    written: int
    failed: int
    format_breaks: int
    cost_usd: float
    stopped: str | None  # "max_cost" or "step_down" when the run stopped early


def load_rows(path: Path) -> list[dict]:
    rows, seen = [], set()
    for no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            raise DecisionRunnerError(f"results line {no}: not JSON") from None
        if not (isinstance(r, dict) and isinstance(r.get("id"), str) and isinstance(r.get("arm"), str) and isinstance(r.get("text"), str)
                and r.get("choice") in (None, *LETTERS.values())):
            raise DecisionRunnerError(f"results line {no}: not a decision result")
        if r["id"] in seen:
            raise DecisionRunnerError(f"results line {no}: repeated id")
        seen.add(r["id"])
        rows.append(r)
    return rows


def run_decisions(items: Sequence[HeldOutItem], out_path: Path, *, backend: DecisionBackend, items_sha256: str, as_of: datetime,
                  run_id: str | None = None, code_version: str | None = None, max_cost_usd: float | None = None,
                  log: TextIO | None = None) -> RunSummary:
    """Put every item to `backend`, appending one row per item not yet in `out_path`. Refuses a results file of another arm, item
    set, generator, decision prompt or As-of, and a row for an item not in `items`."""
    log = log if log is not None else sys.stderr
    arm = getattr(backend, "arm", None)
    if arm not in ARMS:
        raise DecisionRunnerError(f"unknown arm {arm!r}")
    if as_of.tzinfo is None:
        raise DecisionRunnerError("--as-of needs a time zone")
    existing = load_rows(out_path) if Path(out_path).exists() else []
    gen = backend.provenance() if hasattr(backend, "provenance") else None
    tmpl = getattr(getattr(backend, "template", None), "sha256", None)
    def sealed(context) -> tuple:  # A0's bio and instruction; (None, None) for every other arm
        return tuple((context or {}).get(k) for k in ("bio_sha256", "instruction_sha256"))

    facts = getattr(getattr(backend, "ctx", None), "facts", None)
    checks = (("arm", lambda r: r["arm"] != arm, f"the results file holds replies of another arm, not {arm}"),
              ("items", lambda r: r.get("items_sha256") != items_sha256, "the results file holds replies to another item set"),
              ("items", lambda r: r["id"] not in {i.id for i in items}, "the results file holds an item the item set does not"),
              ("generator", lambda r: r.get("generator") != gen, "the results file holds replies of another generator (adapter, base model or decoding)"),
              ("prompt", lambda r: r.get("decision_template_sha256") != tmpl, "the results file holds replies to another decision prompt"),
              ("as_of", lambda r: r.get("as_of") != as_of.isoformat(), "the results file holds replies As-of another date"),
              ("bio", lambda r: sealed(r.get("context")) != sealed(facts), "the results file holds replies from another bio or instruction"))
    for _, bad, why in checks:
        if any(bad(r) for r in existing):
            raise DecisionRunnerError(why + "; use a new --out file")
    done = {r["id"] for r in existing}
    if hasattr(backend, "preflight"):
        backend.preflight(as_of)
    run_id, code_version = run_id or str(uuid.uuid4()), code_version or code_version_now()
    spent = sum(float(r.get("cost_usd") or 0) for r in existing)
    skipped = written = failed = breaks = 0
    stopped = None
    with os.fdopen(os.open(out_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a", encoding="utf-8") as f:
        for it in items:
            if it.id in done:
                skipped += 1
                continue
            if max_cost_usd is not None and spent >= max_cost_usd:
                stopped = "max_cost"
                break
            try:
                with paid_calls() as paid:
                    got = backend.reply(it, as_of)
                    text = got.get("reply_text")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("empty reply")
            except Exception as e:  # noqa: BLE001 - one item's failure must not lose the others; a re-run retries it
                failed += 1
                spent += paid.cost_usd
                print(f"decision failed: id={it.id} error={type(e).__name__} cost_usd={paid.cost_usd:.6f}", file=log)
                continue
            choice = parse_choice(text)
            breaks += choice is None
            row = {"id": it.id, "arm": arm, "items_sha256": items_sha256, "run_id": run_id, "code_version": code_version, "as_of": as_of.isoformat(),
                   "generator": gen, "decision_template_sha256": tmpl} | {k: v for k, v in got.items() if k != "reply_text"} | {
                       "choice": choice, "text": text}
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
            written += 1
            spent += float(got.get("cost_usd") or 0)
            if got.get("step_down"):
                stopped = "step_down"
                print(f"decision run stopped: id={it.id} was generated by the step-down model; raise the ceiling and re-run", file=log)
                break
    return RunSummary(len(items), skipped, written, failed, breaks, round(spent, 6), stopped)


def clen_targets(path: Path, items: Sequence[HeldOutItem], items_sha256: str) -> dict[str, int]:
    """E3's added tokens per item, from E3's results file (the same item set; every item answered)."""
    rows = load_rows(path)
    if any(r["arm"] != "E3" for r in rows) or any(r.get("items_sha256") != items_sha256 for r in rows):
        raise DecisionRunnerError("--e3-results is not an E3 results file for this item set")
    out = {r["id"]: (r.get("context") or {}).get("e3_added_tokens") for r in rows}
    missing = [i.id for i in items if not isinstance(out.get(i.id), int) or isinstance(out.get(i.id), bool)]
    if missing:
        raise DecisionRunnerError(f"--e3-results has no added-token count for {len(missing)} item(s): finish E3's run first")
    return out


def _parse_as_of(text: str) -> datetime:
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        raise DecisionRunnerError("--as-of is not an ISO 8601 time") from None
    if when.tzinfo is None:
        raise DecisionRunnerError("--as-of needs a time zone")
    return when


def _default_service(args, frozen):
    """The Owner's AskService as replay builds A3's, with the arm's local generator (the base model and `--adapter`)."""
    from ..voice.generate import LocalGenerator
    from .elicitation_arms import SPECS
    from .replay import _build_service, _load_decoding

    try:
        generator = LocalGenerator(args.base_model, args.adapter, decoding=_load_decoding(args.decoding), load_in_4bit=args.load_in_4bit,
                                   under=args.a3_adapter if SPECS[args.arm].generator == "W1" else None)
    except ValueError as e:  # a bad decoding setting or adapter path: name it, never content
        raise DecisionRunnerError(str(e)) from None
    return _build_service(args.owner_id, frozen, generator=generator)


def main(argv: Sequence[str] | None = None, *, service_factory=None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.decision_runner", description="Put the held-out vignettes to one arm (Amendment 1g)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="write one arm's choice file (`eval.decisions seal` and `score` read it)")
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--items", type=Path, required=True, help="the held-out bank's items (JSON Lines: id, scenario, options {a, b})")
    run.add_argument("--expect-items-sha256", required=True, help="its sha256, from the elicitation addendum")
    run.add_argument("--freeze-manifest", required=True, help="the frozen test-set manifest: its exchanges stay hidden from retrieval")
    run.add_argument("--expect-freeze-sha256", required=True, help="the freeze addendum's manifest sha256")
    run.add_argument("--owner-id", required=True)
    run.add_argument("--claims-json", required=True, help="the Owner's verified JWT claims (row-level security sees the Owner)")
    run.add_argument("--as-of", help="the As-of of every item: ISO 8601 with a zone, after the elicitation closed (required, unless --item-set)")
    run.add_argument("--item-set", choices=tuple(SET_ARMS), help="the items are that descriptive set's (`eval.<name> build`), not the "
                     "held-out bank; their As-of is in the file")
    run.add_argument("--out", type=Path, required=True, help="private choice file (refused inside the public repo)")
    run.add_argument("--base-model", required=True, help="the base model's directory (Hugging Face snapshot)")
    run.add_argument("--adapter", help="W1, W2: the adapter trained on the elicitation package; B3: its DPO adapter; A0: none (refused); "
                     "every other arm: A3's adapter")
    run.add_argument("--decoding", help="JSON object (or a path to one) of decoding settings over the defaults; the same as A3's run")
    run.add_argument("--load-in-4bit", action="store_true")
    run.add_argument("--max-cost-usd", type=float, help="stop once this run's turns have cost this much")
    run.add_argument("--e3-results", type=Path, help="Clen: E3's choice file, whose per-item added tokens Clen matches")
    ea.add_arm_arguments(run)
    args = ap.parse_args(argv)
    try:
        refuse_public_repo(args.out)
        if ea.SPECS[args.arm].bio and args.adapter:
            raise DecisionRunnerError("arm A0 is the untrained base model: it takes no --adapter")
        if not ea.SPECS[args.arm].bio and not args.adapter:
            raise DecisionRunnerError(f"arm {args.arm} needs --adapter")
        if args.item_set and args.arm not in SET_ARMS[args.item_set]:
            raise DecisionRunnerError(f"--item-set {args.item_set} is run with {', '.join(SET_ARMS[args.item_set])} only, not {args.arm}")
        if args.item_set and args.as_of:
            raise DecisionRunnerError("--item-set takes no --as-of: the items file holds it")
        as_of = None if args.item_set else _parse_as_of(_required(args, "as_of"))
        items, items_sha = load_items(args.items, args.expect_items_sha256)
        if args.item_set:
            as_of = check_item_set(items, args.item_set)
        else:
            check_registered_bank(items, HeldOutSet.load(_required(args, "heldout_manifest")))
        v = load_verified(args.freeze_manifest, args.expect_freeze_sha256)
        inputs = ea.load_arm_inputs(args, args.arm, args.owner_id)  # before any model is loaded
        ea.check_as_of(inputs, as_of)
        if args.item_set:
            if inputs.elicited is not None and as_of != inputs.elicited.closed + timedelta(microseconds=1):
                raise DecisionRunnerError("the items were built with another E than --elicitation-closed")
            if inputs.exemplars is not None and any(e.ts >= as_of for e in inputs.exemplars.items):
                raise DecisionRunnerError("an exemplar answer is dated after E: the elicitation had not closed")
        targets = clen_targets(args.e3_results, items, items_sha) if args.arm == "Clen" and args.e3_results else None
        if args.arm == "Clen" and targets is None:
            raise DecisionRunnerError("arm Clen needs --e3-results")
        from ..twin.caller import OwnerCaller

        caller = OwnerCaller(args.owner_id, json.loads(Path(args.claims_json).read_text(encoding="utf-8")))
        base = (service_factory or _default_service)(args, v.frozen)
        ctx = ea.build_arm(args.arm, base, elicited=inputs.elicited, profile=inputs.profile, exemplars=inputs.exemplars,
                           passive=inputs.passive, clen_seed=inputs.clen_seed, b2_candidates=inputs.b2_candidates, b3=inputs.b3, w1=inputs.w1,
                           bio=inputs.bio)
        backend = ArmDecisionBackend(ctx, caller, clen_targets=targets)
        summary = run_decisions(items, args.out, backend=backend, items_sha256=items_sha, as_of=as_of, max_cost_usd=args.max_cost_usd)
    except (DecisionRunnerError, ArmError, VignetteError, FreezeError, PublicRepoError, FileExistsError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - IndexNotReady and similar refusals; name the class, never content
        if type(e).__name__ == "IndexNotReady":
            print(f"error: {e}", file=sys.stderr)
            return 2
        raise
    print(json.dumps(asdict(summary), sort_keys=True))
    return 1 if summary.failed or summary.stopped else 0


def _required(args, flag: str):
    value = getattr(args, flag)
    if value in (None, ""):
        raise DecisionRunnerError(f"--{flag.replace('_', '-')} is required")
    return value


if __name__ == "__main__":
    sys.exit(main())
