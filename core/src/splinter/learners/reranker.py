"""The reranker adapter (ADR 0006): a Bradley-Terry reward head over frozen text embeddings, fitted on the Owner's decision
pairs, that picks between candidate replies at inference. Nothing goes into the prompt and no weights of the Twin change.

A candidate's score is `w · embed(situation + "\\n" + option)`; `w` is the L2-regularised logistic fit of "chosen beats
rejected" over the pairs visible to the Grant and dated at or before the As-of date (full-batch gradient descent from zero, so
the same pairs and embedder give the same `w`). The linear head over shared frozen features follows the reward-factorisation
line (arXiv 2503.06358, 2503.17338), with one difference: their features are learned from many raters, and there is one Owner
here, so the features are an off-the-shelf embedding (the Owner's retrieval embedder).

Needs numpy (the `db` or `bench` extra). The hyperparameters are constants, recorded with the fit (`PARAMS`).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

from .feedback import PairEvidence
from .seam import Evidence, Grant, Guidance, OwnerId, visible

L2, STEPS, LR = 0.01, 500, 0.5
PARAMS = {"model": "bradley_terry_linear", "l2": L2, "steps": STEPS, "lr": LR}

Embed = Callable[[Sequence[str]], Any]  # texts -> one L2-normalised vector per text


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95% interval of k successes in n."""
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def _fit(diffs):
    """`diffs`: (n, dim) chosen minus rejected features. Returns w."""
    import numpy as np

    w = np.zeros(diffs.shape[1])
    for _ in range(STEPS):
        pull = 0.5 * (1 - np.tanh(diffs @ w / 2))  # 1 - sigmoid, without overflow
        w += LR * (diffs.T @ pull / len(diffs) - L2 * w)
    return w


class PreferenceReranker:
    def __init__(self, embed: Embed) -> None:
        self._embed = embed
        self._pairs: dict[OwnerId, dict[str, PairEvidence]] = {}
        self._cache: dict[tuple, Any] = {}  # feature matrices by (situation, options), fits by their pairs

    def observe(self, owner: OwnerId, items: Sequence[Evidence]) -> None:
        """Keeps the decision pairs; other Evidence carries no comparison and is ignored."""
        self._pairs.setdefault(owner, {}).update({e.id: e for e in items if isinstance(e, PairEvidence)})

    def guidance(self, owner: OwnerId, as_of: datetime, grant: Grant | None, context: str) -> Guidance:
        return Guidance("", ())  # it picks between candidates (`scores`); it says nothing in the prompt

    def _seen(self, owner: OwnerId, as_of: datetime, grant: Grant | None) -> list[PairEvidence]:
        pairs = self._pairs.get(owner, {}).values()
        return sorted((e for e in pairs if e.ts <= as_of and visible(e.scope, grant)), key=lambda e: (e.ts, e.id))

    def _features(self, situation: str, options: Sequence[str]):
        import numpy as np

        key = (situation, *options)
        if key not in self._cache:
            self._cache[key] = np.asarray(self._embed([f"{situation}\n{o}" for o in options]), dtype=float)
        return self._cache[key]

    def _diffs(self, pairs: Sequence[PairEvidence]):
        import numpy as np

        return np.stack([f[0] - f[1] for f in (self._features(p.situation, (p.chosen, p.rejected)) for p in pairs)])

    def scores(self, owner: OwnerId, as_of: datetime, grant: Grant | None, context: str,
               options: Sequence[str]) -> tuple[list[float] | None, dict]:
        """A score per option for the situation `context` (higher is preferred), and the facts of the fit (pair count and the
        weights' sha256). None when no pair is visible: the caller keeps its own choice."""
        pairs = self._seen(owner, as_of, grant)
        if not pairs:
            return None, {"pairs": 0}
        key = ("fit", *pairs)
        if key not in self._cache:
            self._cache[key] = _fit(self._diffs(pairs))
        w = self._cache[key]
        return [float(x) for x in self._features(context, options) @ w], {
            "pairs": len(pairs), "weights_sha256": hashlib.sha256(w.round(12).tobytes()).hexdigest()} | PARAMS

    def pair_accuracy(self, owner: OwnerId, as_of: datetime, grant: Grant | None = None) -> dict:
        """Leave-one-pair-out accuracy with its Wilson 95% interval (`training-protocol.md`'s reranker check). It reads only the
        decision pairs, never a held-out item."""
        import numpy as np

        pairs = self._seen(owner, as_of, grant)
        if len(pairs) < 2:
            return {"n": 0}
        d = self._diffs(pairs)
        k = sum(int(d[i] @ _fit(np.delete(d, i, axis=0)) > 0) for i in range(len(d)))
        return {"n": len(d), "right": k, "accuracy": k / len(d), "wilson_95": list(wilson(k, len(d)))}
