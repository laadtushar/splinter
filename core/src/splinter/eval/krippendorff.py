"""Krippendorff's alpha for nominal data (Krippendorff 2011, "Computing Krippendorff's Alpha-Reliability",
and Krippendorff 2004, Content Analysis, ch. 11), any number of coders, missing values allowed.

alpha = 1 - D_o / D_e. With the coincidence matrix o_ck (each unit with m >= 2 values contributes
1 / (m - 1) for every ordered pair of its values), n_c = sum_k o_ck and n = sum_c n_c:

    alpha = 1 - (n - 1) * sum_{c != k} o_ck / sum_{c != k} n_c * n_k

Units with fewer than two values are not pairable and are dropped. When every pairable value is the
same category, D_e = 0 and alpha is undefined: `None` is returned and callers must say so. No text,
no I/O.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence


def krippendorff_alpha_nominal(units: Iterable[Sequence[Hashable]]) -> float | None:
    """`units`: per unit, the values the coders gave it (a coder who skipped it is simply absent)."""
    o: Counter[tuple[Hashable, Hashable]] = Counter()
    for values in units:
        vals = list(values)
        m = len(vals)
        if m < 2:
            continue
        for i, c in enumerate(vals):
            for j, k in enumerate(vals):
                if i != j:
                    o[(c, k)] += 1.0 / (m - 1)
    n_c: Counter[Hashable] = Counter()
    for (c, _), w in o.items():
        n_c[c] += w
    n = sum(n_c.values())
    if n <= 1:
        return None
    observed = sum(w for (c, k), w in o.items() if c != k)
    cats = list(n_c)
    expected = sum(n_c[c] * n_c[k] for c in cats for k in cats if c != k)
    if expected == 0:
        return None
    return 1.0 - (n - 1) * observed / expected
