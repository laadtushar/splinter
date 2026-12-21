"""Behaviour guidance in the prompt (pre-registration Amendment 1g, item 7: arms E2 and E3).

`AskService(guidance=GuidanceInput(...))` puts, in one system block after the Self-model brief and before the style block:

  * E2's **learned profile**: what a `Learner` (ADR 0006's seam; `learners.LearnedProfile`) says of the Owner as of the turn's
    As-of date, built from the elicited Records only;
  * E3's **exemplar decision pairs with their reasons**: the Owner's answers to the exemplar bank (`ExemplarSet`), each written
    as `learners.feedback.decision_pair` writes Evidence text, those answered strictly before the As-of date.

The block is rendered by one fixed template (`templates/guidance.txt`); its sha256, and the sha256 of the rendered text, are
recorded in the turn's `params` (`PARAM_KEY`) and returned on `AskResult.guidance`, so every result row names them as the other
templates' hashes are named. A section with nothing to say is left out whole (the template's `[[profile]]` and `[[exemplars]]`
markers), and a turn with neither gets no block and records null.

**Owner only.** The guidance holds the Owner's own decisions and a profile of them, so it is never put in a Grantee's turn.

**The exemplar bank, never the held-out bank.** An `ExemplarSet` is built only from decision events whose vignette is in the exemplar
bank, and only after `VignetteBank.check_heldout` has run against the held-out manifest (by id and by scenario text): a bank holding
a held-out item is refused, and so is any event naming a held-out id. Passing no manifest is refused too, unless `unchecked=True`
says so on purpose (tests).

Standard library plus the learner seam; nothing here is logged.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime

from ..learners import Evidence, Learner, Scope
from ..learners.feedback import decision_pair
from .seams import PromptTemplate
from .vignettes import CHOICES, HeldOutSet, VignetteBank, VignetteError

TEMPLATE_NAME = "guidance"
PARAM_KEY = "behaviour_guidance"  # the key a turn's `params` carries when a service is configured with guidance
MAX_REASON_CHARS = 2000
_SECTION = re.compile(r"\[\[(profile|exemplars)\]\](.*?)\[\[/\1\]\]", re.S)


def _one_line(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class Exemplar:
    """One answered exemplar-bank vignette: the situation, the option chosen and the one rejected (their texts) and the reason."""

    id: str  # the vignette id
    ts: datetime  # when it was answered (timezone-aware)
    scenario: str
    chosen: str
    rejected: str
    reason: str = ""

    def evidence(self) -> Evidence:
        return decision_pair(self.id, self.ts, Scope(), situation=self.scenario, chosen=self.chosen, rejected=self.rejected, reason=self.reason)


@dataclass(frozen=True)
class ExemplarSet:
    """The Owner's answers to the exemplar bank, joined to the bank's text. Build it with `ExemplarSet.build`."""

    bank_version: str
    items: tuple[Exemplar, ...]

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(e.id for e in self.items)

    @property
    def sha256(self) -> str:
        rows = [[e.id, e.ts.isoformat(), e.scenario, e.chosen, e.rejected, e.reason] for e in self.items]
        return hashlib.sha256(json.dumps([self.bank_version, rows], ensure_ascii=False).encode("utf-8")).hexdigest()

    @classmethod
    def build(cls, bank: VignetteBank, events: Iterable[Mapping], *, heldout: HeldOutSet | None, unchecked: bool = False) -> ExemplarSet:
        """`events`: the Owner's `decision` feedback events, each `{decision_prompt_id, decision_answer: {chosen: "a"|"b",
        rejected?, reason?, answered_at, vignette_version}}` (the columns of `twin.feedback_event`; revoked events are not passed).
        VignetteError for a held-out bank or id, an id outside the bank, a version other than the bank's, a second answer to
        one vignette, or a malformed event."""
        if heldout is None and not unchecked:
            raise VignetteError("the exemplar set must be checked against the held-out manifest (pass it, or unchecked=True on purpose)")
        if heldout is not None:
            bank.check_heldout(heldout)
        items, seen = [], set()
        for n, ev in enumerate(events):
            vid, ans = ev.get("decision_prompt_id") if isinstance(ev, Mapping) else None, ev.get("decision_answer") if isinstance(ev, Mapping) else None
            if not isinstance(vid, str) or not isinstance(ans, Mapping):
                raise VignetteError(f"decision {n}: needs decision_prompt_id and decision_answer")
            if heldout is not None and vid in heldout.ids:
                raise VignetteError(f"decision {n}: a held-out vignette is never an exemplar")
            v = bank.get(vid)
            if v is None:
                raise VignetteError(f"decision {n}: not a vignette of the exemplar bank")
            if vid in seen:
                raise VignetteError(f"decision {n}: a vignette is answered once")
            seen.add(vid)
            if ans.get("vignette_version") != bank.version:
                raise VignetteError(f"decision {n}: answered against another bank version than the exemplar bank's")
            chosen = ans.get("chosen")
            if chosen not in CHOICES:
                raise VignetteError(f"decision {n}: 'chosen' must be one of {', '.join(CHOICES)}")
            reason = ans.get("reason") or ""
            if not isinstance(reason, str) or len(reason) > MAX_REASON_CHARS:
                raise VignetteError(f"decision {n}: 'reason' must be a string of at most {MAX_REASON_CHARS} characters")
            try:
                when = datetime.fromisoformat(str(ans.get("answered_at")))
            except ValueError:
                raise VignetteError(f"decision {n}: 'answered_at' is not an ISO 8601 time") from None
            if when.tzinfo is None:
                raise VignetteError(f"decision {n}: 'answered_at' needs a time zone")
            other = "b" if chosen == "a" else "a"
            items.append(Exemplar(vid, when, _one_line(v.scenario), _one_line(v.options[chosen]), _one_line(v.options[other]), _one_line(reason)))
        items.sort(key=lambda e: (e.ts, e.id))
        return cls(bank.version, tuple(items))


@dataclass(frozen=True)
class RenderedGuidance:
    text: str
    template_sha256: str
    text_sha256: str
    cited: tuple[str, ...] = ()  # Evidence ids the profile text rests on
    exemplar_ids: tuple[str, ...] = ()  # exemplar vignettes in the block

    def facts(self) -> dict:
        """What a turn's `params` and a result row record: hashes and counts, never the text."""
        return {"template_sha256": self.template_sha256, "text_sha256": self.text_sha256, "profile_cited": len(self.cited),
                "exemplars": len(self.exemplar_ids)}


def fill_guidance(template: PromptTemplate, owner_name: str, profile: str, exemplars: str) -> str:
    """The template's text with `{owner_name}` filled, a section with nothing in it removed, and the rest inserted verbatim."""
    values = {"profile": profile, "exemplars": exemplars}
    base = template.text.replace("{owner_name}", owner_name)

    def section(m: re.Match) -> str:
        value = values[m.group(1)]
        return m.group(2).replace("{" + m.group(1) + "}", value) if value else ""

    return _SECTION.sub(section, base).strip()


@dataclass(frozen=True)
class GuidanceInput:
    """What a service may add to the prompt beyond the Records: E2's `learner`, E3's `exemplars` (either, both or neither)."""

    learner: Learner | None = None
    exemplars: ExemplarSet | None = None

    def render(self, owner_id: str, as_of: datetime, context: str, template: PromptTemplate, owner_name: str) -> RenderedGuidance | None:
        """The block for one turn As-of `as_of` (None when neither part has anything to say): the learner's guidance for the Owner's own
        audience, and the exemplars answered strictly before `as_of`."""
        profile, cited = "", ()
        if self.learner is not None:
            g = self.learner.guidance(owner_id, as_of, None, context)
            profile, cited = g.text.strip(), tuple(g.cited)
        chosen = [e for e in (self.exemplars.items if self.exemplars else ()) if e.ts < as_of]
        lines = "\n".join("- " + _one_line(e.evidence().text) for e in chosen)
        if not profile and not lines:
            return None
        text = fill_guidance(template, owner_name, profile, lines)
        return RenderedGuidance(text, template.sha256, hashlib.sha256(text.encode("utf-8")).hexdigest(), cited, tuple(e.id for e in chosen))


def with_guidance_params(params: Mapping, configured: GuidanceInput | None, used: RenderedGuidance | None) -> dict:
    """A turn's `params` with the guidance's hashes beside the other templates'. Unchanged when no guidance is configured; with one
    configured the key is always present, null when this turn's block was empty."""
    out = dict(params)
    if configured is not None:
        out[PARAM_KEY] = used.facts() if used is not None else None
    return out
