"""Builders for feedback Evidence. Only judgement rewrites exist: style edits belong to the
Voice model and fact edits go to Records, never to behaviour learning (training-protocol.md
section 3: the exporter takes style and judgement only, and no fact rows)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .seam import Evidence, Scope


def judgement_rewrite(id: str, ts: datetime, scope: Scope, *, situation: str, draft: str, rewrite: str) -> Evidence:
    return Evidence(id, ts, "rewrite", f"In '{situation}' the Twin drafted: {draft!r}. The Owner changed it to: {rewrite!r}.", scope)


@dataclass(frozen=True)
class PairEvidence(Evidence):
    """A `decision_pair` Evidence that also keeps its parts, for a learner that compares the options (the reranker)."""

    situation: str = ""
    chosen: str = ""
    rejected: str = ""


def decision_pair(id: str, ts: datetime, scope: Scope, *, situation: str, chosen: str, rejected: str, reason: str = "") -> PairEvidence:
    why = f" Reason given: {reason}." if reason else ""
    return PairEvidence(id, ts, "decision_pair", f"Situation: {situation} Chose: {chosen!r}. Rejected: {rejected!r}.{why}", scope,
                        situation, chosen, rejected)
