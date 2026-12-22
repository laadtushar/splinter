"""The second memory-QA sample: questions whose answer is in a Counterpart's Record (Amendment 2c).

The registered sample (`frozen_qa`, anchors drawn from the frozen manifest's test items, which are the Owner's own) and
every hypothesis on it are unchanged. This sample is separate, reported on its own, descriptive, in no Holm family and
never pooled with the registered one (decision D6). The existing commands run it, with `--sample counterpart`
(`frozen_qa`, `must_abstain` follows the memory-QA manifest, `mqa_score`); this module holds only what differs:

* **Eligibility.** An exchange neighbour (`context_ids`) of a frozen test item, written by a Counterpart (not
  "owner") with the full consent level. Full consent is the only level Privacy marks `quotable`
  (`privacy.process.process`); "none" is dropped and Counterpart sensitive content is dropped there, so neither reaches
  the Records file. `testset.eligible` (not Vault, quotable, long enough, no duplicate) and "dated at or after T" apply.
* **Already in the guard.** A neighbour of a test item is blocked by `FrozenTestSet.blocks`, so the frozen manifest,
  its sha256, the live index, tuning, training and export are untouched. It never becomes a style item (Amendment 1f).
* **One Record per exchange**, picked by the seed, then the usual stratified `testset.sample`.
* **Item ids** start `mqc:` (answerable) and `absc:` (must-abstain): they mark the sample through replay results and
  sheet keys, so the scorer can refuse to mix the two samples.

The population is Counterpart Records that share an exchange with a sampled Owner reply or writing, not every post-T
Counterpart Record. Counterpart text goes into no printed line and no error. Standard library only.
"""

from __future__ import annotations

import os
import random
from collections.abc import Iterable, Mapping

from .frozen import FreezeError, VerifiedFreeze
from .testset import OWNER, Candidate, answerable_as_of, eligible, month_of, sample

SAMPLE = "counterpart"
ANSWERABLE_PREFIX, ABSTAIN_PREFIX = "mqc", "absc"
DEFAULT_SIZE = 150  # about +-6.4 pp (Wilson 95%) at 80% accuracy; open to the Owner (Amendment 2c)
EXCLUSIONS = ("owner_or_unknown_author", "not_full_consent", "ineligible_or_duplicate", "before_t", "same_exchange")


def sample_of(item_id: object) -> str | None:
    """"counterpart" for an item of this sample, None for the registered ones."""
    return SAMPLE if str(item_id).split(":", 1)[0] in (ANSWERABLE_PREFIX, ABSTAIN_PREFIX) else None


def guarded(frozen, record_id: str, sample_label: str | None) -> bool:
    """Is this Record where the sample's answer Records must be? The registered samples': a test item. This one's: an
    exchange neighbour of a test item (blocked, but not a test item)."""
    if sample_label == SAMPLE:
        return frozen.blocks(record_id) and not frozen.contains(record_id)
    return frozen.contains(record_id)


def on_modal(env: Mapping[str, str] | None = None) -> bool:
    """Inside a Modal container (Modal sets MODAL_TASK_ID in every one). This sample's replay puts post-T Counterpart
    text in the prompt, which Amendment 1l does not allow there."""
    env = os.environ if env is None else env
    return bool(env.get("MODAL_TASK_ID") or env.get("MODAL_IS_REMOTE"))


def anchors(candidates: Iterable[Candidate], freeze: VerifiedFreeze, tests: Mapping[str, list[str]], *, t: str,
            seed: int, size: int, floor: int, min_tokens: int):
    """Seeded, stratified anchors among the Counterpart Records of the test items' exchanges, as a `FrozenQASample`.
    `tests` is `frozen_qa.manifest_test_records` of the verified frozen manifest."""
    from .frozen_qa import FrozenQASample

    exchanges: dict[str, set[str]] = {}
    for tid, ctx in tests.items():
        for n in ctx:
            exchanges.setdefault(n, set()).update((tid, *ctx))
    neighbours = {n for n in exchanges if guarded(freeze.frozen, n, SAMPLE)}
    candidates = list(candidates)
    dates = {c.content_hash: c.event_date for c in candidates}
    missing = sum(1 for n in set(exchanges) | set(tests) if n not in dates)
    if missing:
        raise FreezeError(f"{missing} Record(s) of the frozen manifest's exchanges are not in the Records file: "
                          "give the freeze builder's own input")
    excluded = dict.fromkeys(EXCLUSIONS, 0)
    found = [c for c in candidates if c.content_hash in neighbours]
    counterpart = [c for c in found if c.author not in ("", OWNER)]
    excluded["owner_or_unknown_author"] = len(found) - len(counterpart)
    full = [c for c in counterpart if c.quotable]
    excluded["not_full_consent"] = len(counterpart) - len(full)
    pool = eligible(full, min_tokens=min_tokens)
    excluded["ineligible_or_duplicate"] = len(full) - len(pool)
    recent = [c for c in pool if month_of(c) >= t]
    excluded["before_t"] = len(pool) - len(recent)
    groups: dict[str, list[str]] = {}
    for c in recent:
        groups.setdefault(min(exchanges[c.content_hash]), []).append(c.content_hash)
    by_id = {c.content_hash: c for c in recent}
    kept = [by_id[random.Random(f"{seed}:{key}").choice(sorted(ids))] for key, ids in sorted(groups.items())]
    excluded["same_exchange"] = len(recent) - len(kept)
    if not kept:
        raise ValueError("no Counterpart Record with full consent qualifies for a memory-QA anchor")
    s = sample(kept, total=size, floor=floor, seed=seed)
    mix: dict[str, int] = {}
    for c in kept:
        mix[c.relationship_class] = mix.get(c.relationship_class, 0) + 1
    drawn = [rid for ids in s.picked.values() for rid in ids]
    context = {rid: sorted(exchanges[rid] - {rid}) for rid in drawn}
    as_of = {rid: answerable_as_of(dates[rid], [dates[n] for n in context[rid]]).isoformat() for rid in drawn}
    return FrozenQASample(t, freeze.sha256, seed, size, floor, min_tokens, s.picked, s.pooled, excluded, len(kept),
                          len(tests), {c.content_hash: c for c in kept}, context, dict(sorted(mix.items())), as_of, SAMPLE)
