"""The learned-profile adapter (ADR 0006): a written profile of the Owner (values, habits,
decisions, tastes) in which every statement cites the Evidence ids it rests on.

Built by an injected model from the Owner's Records and dated feedback, and updated
incrementally: each batch of new Evidence is shown to the model with the current statements,
which returns the revised list. Each revision is kept as a snapshot dated by its newest
Evidence, so `guidance(as_of)` uses only what existed then.

Scope (ADR 0002 spirit): a statement reaches a Grant only if every Evidence id it cites is
visible to that Grant. A statement mixing Vault and Facet Evidence is therefore withheld
whole, since its wording may carry the Vault part; the Owner audience sees all of them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from .llm import LLM
from .seam import Evidence, Grant, Guidance, OwnerId, visible

SECTIONS = ("values", "habits", "decisions", "tastes")
BATCH = 40

SYSTEM = """You maintain a short written profile of one person from their own messages and dated feedback.
Sections: values, habits, decisions (how they decide, incl. what they changed in drafts and chose between options), tastes.
You get JSON {"current": [statements], "new": [items]}. Each item has id, ts, kind (record, rewrite, decision_pair, thumb) and text.
Return JSON {"statements": [{"section", "text", "cites"}]}: the revised full list. Every statement must cite the ids of the items it rests on, taken from current statements or new items only.
Describe tendencies, not one-off facts; revise or drop a statement the new items contradict; never invent; keep each statement to one sentence."""


@dataclass(frozen=True)
class Statement:
    section: str
    text: str
    cites: tuple[str, ...]

    @property
    def id(self) -> str:
        return hashlib.sha1(f"{self.section}\x1f{self.text}".encode()).hexdigest()[:12]


@dataclass
class _Owner:
    evidence: dict[str, Evidence] = field(default_factory=dict)
    snapshots: list[tuple[datetime, tuple[Statement, ...]]] = field(default_factory=list)  # by high-water ts


class LearnedProfile:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm
        self._owners: dict[OwnerId, _Owner] = {}

    def observe(self, owner: OwnerId, items: Sequence[Evidence]) -> None:
        st = self._owners.setdefault(owner, _Owner())
        new = sorted({e.id: e for e in items if e.id not in st.evidence}.values(), key=lambda e: (e.ts, e.id))
        for i in range(0, len(new), BATCH):
            chunk = new[i:i + BATCH]
            current = st.snapshots[-1][1] if st.snapshots else ()
            known = {**st.evidence, **{e.id: e for e in chunk}}
            revised = self._revise(current, chunk, known)  # raises before any state changes
            st.evidence = known
            hw = max(c.ts for c in chunk)
            if st.snapshots:
                hw = max(hw, st.snapshots[-1][0])
            st.snapshots.append((hw, revised))

    def statements(self, owner: OwnerId, as_of: datetime, grant: Grant | None) -> tuple[Statement, ...]:
        st = self._owners.get(owner)
        if st is None:
            return ()
        snap = next((s for hw, s in reversed(st.snapshots) if hw <= as_of), ())
        return tuple(s for s in snap if all(visible(st.evidence[c].scope, grant) for c in s.cites))

    def guidance(self, owner: OwnerId, as_of: datetime, grant: Grant | None, context: str) -> Guidance:
        stmts = self.statements(owner, as_of, grant)
        lines: list[str] = []
        for section in SECTIONS:
            mine = [s for s in stmts if s.section == section]
            if mine:
                lines.append(f"{section.capitalize()}:")
                lines.extend(f"- {s.text}" for s in mine)
        cited = tuple(sorted({c for s in stmts for c in s.cites}))
        return Guidance("\n".join(lines), cited)

    def _revise(self, current: tuple[Statement, ...], chunk: list[Evidence], known: dict[str, Evidence]) -> tuple[Statement, ...]:
        user = json.dumps({
            "current": [{"section": s.section, "text": s.text, "cites": list(s.cites)} for s in current],
            "new": [{"id": e.id, "ts": e.ts.isoformat(), "kind": e.kind, "text": e.text} for e in chunk],
        }, ensure_ascii=False, sort_keys=True)
        try:
            raw = json.loads(self._llm(SYSTEM, user))["statements"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"profile model returned unusable output: {exc}") from exc
        out: dict[str, Statement] = {}
        for r in raw:
            if not isinstance(r, dict) or r.get("section") not in SECTIONS or not str(r.get("text", "")).strip():
                continue
            cites = tuple(sorted({c for c in r.get("cites", []) if c in known}))
            if cites:  # a statement with no valid citation is dropped
                s = Statement(r["section"], str(r["text"]).strip(), cites)
                if s.id in out:  # the same statement twice: keep every citation
                    s = Statement(s.section, s.text, tuple(sorted({*out[s.id].cites, *cites})))
                out[s.id] = s
        return tuple(out.values())
