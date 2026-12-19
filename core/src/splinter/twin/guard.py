"""Claim check of one generated reply (spec §6 step 8). Decides pass or fail per claim; the turn
policy (regenerate once, dodge, defer) lives in `ask.py`.

Per claim, in order, and only the last step costs a model call:
  1. no cited Record                          -> fails, reason `no_citation`
  2. a cited label this turn's evidence never had -> `not_in_evidence` (the model may not cite a
     Record it was not shown)
  3. a cited Record the caller cannot load (RLS, dated on or after As-of, blocked by the frozen
     set)                                      -> `record_unavailable`
  4. one checker call for every claim that got this far: `supported` passes; `unsupported`,
     `contradicted` or a missing verdict (`no_verdict`) fails.
With the untagged-fact switch on, one independent extractor call runs per reply; each claim it finds that the reply
did not tag fails as `untagged` (no checker call: it cites nothing).

Commitments never reach the checker: they are always replaced, so there is nothing to check.
Nothing here logs or stores text.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from ..store.retrieval import Line
from .claimcheck import SUPPORTED, ClaimChecker, ClaimExtractor
from .contract import ReplyContract
from .pricing import Usage

NO_CITATION, NOT_IN_EVIDENCE, UNAVAILABLE, NO_VERDICT, UNTAGGED = (
    "no_citation", "not_in_evidence", "record_unavailable", "no_verdict", "untagged")


@dataclass(frozen=True)
class ClaimResult:
    text: str
    record_ids: tuple[bytes, ...]  # the cited Records that resolved to this turn's evidence
    cited: tuple[str, ...]  # the labels as the model wrote them
    passed: bool
    reason: str  # a verdict, or one of the codes above
    source: str = "model"  # "model" (tagged by the reply) or "extractor" (found untagged)


@dataclass(frozen=True)
class CallRecord:
    purpose: str  # generation | claim_check | extraction
    model: str
    usage: Usage


@dataclass
class Evaluation:
    claims: list[ClaimResult]
    commitments: tuple[str, ...]
    calls: list[CallRecord] = field(default_factory=list)

    @property
    def failed(self) -> list[ClaimResult]:
        return [c for c in self.claims if not c.passed]


Loader = Callable[[Sequence[bytes]], Sequence[Line]]  # RecordStore.load_records as the caller, As-of bound in
Renderer = Callable[[Line], str]


def evaluate(contract: ReplyContract, *, labels: Mapping[str, bytes], load: Loader, render: Renderer,
             checker: ClaimChecker, extractor: ClaimExtractor | None) -> Evaluation:
    calls: list[CallRecord] = []
    results: list[ClaimResult | None] = []
    pending: list[tuple[int, str, list[bytes], tuple[str, ...]]] = []
    for claim in contract.claims:
        if not claim.record_ids:
            results.append(ClaimResult(claim.text, (), (), False, NO_CITATION))
        elif any(label not in labels for label in claim.record_ids):
            results.append(ClaimResult(claim.text, tuple(labels[x] for x in claim.record_ids if x in labels), claim.record_ids,
                                       False, NOT_IN_EVIDENCE))
        else:
            results.append(None)
            pending.append((len(results) - 1, claim.text, [labels[x] for x in claim.record_ids], claim.record_ids))

    if pending:
        loaded = {ln.record_id: ln for ln in load(sorted({i for _, _, ids, _ in pending for i in ids}))}
        checkable = []
        for slot, text, ids, cited in pending:
            if all(i in loaded for i in ids):
                checkable.append((slot, text, ids, cited))
            else:
                results[slot] = ClaimResult(text, tuple(ids), cited, False, UNAVAILABLE)
        if checkable:
            out = checker.check([(text, [render(loaded[i]) for i in ids]) for _, text, ids, _ in checkable])
            calls.append(CallRecord("claim_check", out.model, out.usage))
            for n, (slot, text, ids, cited) in enumerate(checkable):
                verdict = out.verdicts.get(n)
                results[slot] = ClaimResult(text, tuple(ids), cited, verdict == SUPPORTED, verdict or NO_VERDICT)

    claims = [r for r in results if r is not None]
    if extractor is not None:
        found = extractor.extract(contract.reply_text, [c.text for c in contract.claims])
        calls.append(CallRecord("extraction", found.model, found.usage))
        claims += [ClaimResult(t, (), (), False, UNTAGGED, "extractor") for t in found.claims]
    return Evaluation(claims, contract.commitments, calls)
