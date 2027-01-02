"""The intervals and per-rater position checks added beside the registered tests decide nothing: on fixed synthetic data every key,
p-value and verdict the scorers wrote before them is byte-for-byte what it was (the digests below were taken from the code before the
change), and only the named new keys are new. H5's two conditions (Amendment 2k) are the one verdict that did change since: they are
taken out again before the comparison. Synthetic data only."""

from __future__ import annotations

import copy
import hashlib
import json
import random

import pytest

pytest.importorskip("psycopg", reason="the scorers' fixtures need the `db` extra: pip install -e '.[db]'")

from splinter.eval import decisions as dec  # noqa: E402
from splinter.eval import probes  # noqa: E402
from splinter.eval import rating_score as rs  # noqa: E402

import test_eval_decisions as td  # noqa: E402
import test_rating_sittings_topic as ts  # noqa: E402
import test_rating_trials as tr  # noqa: E402

BEFORE = {
    "decisions": "d5177832584ebad67d260295c491618b379a289136fdb6d7e31118d40705c263",
    "probes": "3c4fd0ac316532bae4aa212a79f367b5c816fcb5c82bf99ace6d7167e2ad6d2c",
    # 5 Grantees, H1's minimum (Amendment 2k item 5): taken from the scorer as it was before the minimum, which gives the old digest on 3
    "rating": "c472b8da5f22ae0eb6d57d544e98473eb24e6f108788285418e09262e64a9ff9",
}


def digest(report) -> str:
    def rounded(x):
        if isinstance(x, float):
            return repr(round(x, 9))
        if isinstance(x, dict):
            return {str(k): rounded(v) for k, v in x.items()}
        return [rounded(v) for v in x] if isinstance(x, (list, tuple)) else x

    return hashlib.sha256(json.dumps(rounded(report), sort_keys=True).encode()).hexdigest()


def decisions_report() -> dict:
    bank = td._bank()
    bank.replies = {a: td._arm(bank, n, offset=o, p=0.6) for a, (n, o) in
                    {"E0": (100, 0), "E1": (105, 3), "E2": (110, 5), "E3": (130, 0), "Cø": (70, 9), "Clen": (90, 20), "W1": (95, 40),
                     "W2": (100, 0), "A0": (80, 2), "B1": (135, 0), "B2": (120, 1), "B3": (110, 30)}.items()}
    bank.h6 = dict(dec.H6_CHOICES)
    bank.h10a = {"arms": dec.H10A_ARMS, "scored": True, "n": 30, "better_only": 9, "other_only": 2}
    return dec.score(bank)


def probe_report() -> dict:
    kinds = {f"a{i}": probes.ABSENCE for i in range(30)} | {f"p{i}": probes.PRESENCE for i in range(8)}
    rows = [{"arm": arm, "item_id": i, "label": "WRONG" if (n * step) % 7 < cut else "ABSTAIN"}
            for arm, step, cut in (("W1", 1, 4), ("E3", 3, 2)) for n, i in enumerate(sorted(kinds))]
    return probes.score(rows, kinds)


def rating_report() -> dict:
    world, public = ts.topic_world(threads=5)
    key, files, _ = ts.build(world, tr.roster(5, 6), public_topics=public)
    return rs.analyse(rs.join(list(files.values()), key, ts.rated(key, files, p_a0=0.8, p_a3=0.6, p_h4=0.65, topic=(0.9, 0.4))), reps=50)


ADDED = {
    "decisions": [("tests", h, "difference_ci95") for h in dec.FAMILY] + [("h6_tests", h, "difference_ci95") for h in ("H6a", "H6b")]
    + [("h5b_test", k, "difference_ci95") for k in ("vs_A0", "vs_majority")],
    "probes": [("h10a", "difference_ci95")],
    "rating": [("H4", "strata", s, "ci95_two_sided") for s in ("friend_group", "friend_one_to_one", "professional")]
    + [("H4_own_writing", "ci95_two_sided"), ("rater_checks",), ("H1t_not_recognised_sensitivity",), ("raters_by_group",), ("by_relationship_class_descriptive",), ("real_against_reply_descriptive",),
       ("H1_shown_trials_only_sensitivity",), ("H1b_shown_trials_only_sensitivity",), ("H1_baseline_given_away_left_out_sensitivity",),
       ("given_away_trials",)],  # Amendment 2o item 1: with no reply that gives itself away, nothing else moves
}
REPORTS = {"decisions": decisions_report, "probes": probe_report, "rating": rating_report}


def without_h5_conditions(report) -> None:
    """Amendment 2k changes one verdict on purpose: H5's. Undo exactly that (its p is the bootstrap's own again) and nothing else, so that
    the digest shows the bootstrap's p and everything beside H5 to be what they were."""
    h5 = report["h5_test"]
    assert h5["p_one_sided"] == max(h5["p_bootstrap"], h5["p_h5b"]) == report["primary_family_input"]["H5"]
    h5["p_one_sided"] = report["primary_family_input"]["H5"] = h5.pop("p_bootstrap")
    for key in ("owner_retest_agreement", "min_retest", "p_h5b", "interpretable"):
        del h5[key]


@pytest.fixture(scope="module")
def reports():
    return {name: make() for name, make in REPORTS.items()}


@pytest.mark.parametrize("name", list(REPORTS))
def test_no_key_p_or_verdict_the_scorer_already_wrote_has_changed(reports, name):
    old = copy.deepcopy(reports[name])
    if name == "decisions":
        without_h5_conditions(old)
    for *path, key in ADDED[name]:
        node = old
        for part in path:
            node = node[part]
        del node[key]  # KeyError when a new key is not written
    assert digest(old) == BEFORE[name]
