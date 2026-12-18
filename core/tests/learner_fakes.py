"""Test doubles for the learner seam. Names and text are invented."""

from __future__ import annotations

import json
from datetime import datetime

from splinter.learners import Evidence, Grant, Guidance, visible


class FakeProfileLLM:
    """Deterministic stand-in for the model: one statement per new item, citing it. Keeps the
    current statements. Records every request so tests can see what the model was shown."""

    def __init__(self) -> None:
        self.requests: list[dict] = []

    def __call__(self, system: str, user: str) -> str:
        req = json.loads(user)
        self.requests.append(req)
        section = {"record": "habits", "rewrite": "decisions", "decision_pair": "decisions", "thumb": "tastes"}
        out = [dict(s) for s in req["current"]]
        for item in req["new"]:
            out.append({"section": section[item["kind"]], "text": f"Tends to: {item['text']}", "cites": [item["id"]]})
        return json.dumps({"statements": out})


class FewShotDummy:
    """A second adapter: returns the latest visible item as a few-shot example."""

    def __init__(self) -> None:
        self._items: dict[str, list[Evidence]] = {}

    def observe(self, owner: str, items) -> None:
        self._items.setdefault(owner, []).extend(items)

    def guidance(self, owner: str, as_of: datetime, grant: Grant | None, context: str) -> Guidance:
        seen = [e for e in self._items.get(owner, []) if e.ts <= as_of and visible(e.scope, grant)]
        if not seen:
            return Guidance("", ())
        last = max(seen, key=lambda e: (e.ts, e.id))
        return Guidance(f"Example: {last.text}", (last.id,))
