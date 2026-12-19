"""Which turns get a second candidate, and in which order the Owner sees the two (spec #65 S7, §12 item 9).

Both are decided by hashing the turn id, not by a random draw: the answer is the same every time it is asked, on
any instance, with no state to store, and a test can pin it. `rate` is the Owner's configured share (the Owner
chose 20%). The hash is salted with the Owner id so two Owners do not sample the same ids.

`probability_weight` is the importance weight a preference export gives a sampled pair: a pair seen with probability
p stands for 1/p turns.

Standard library only.
"""

from __future__ import annotations

import hashlib

_SCALE = 2 ** 64


def _unit(owner_id: str, turn_id: str, purpose: str) -> float:
    """A number in [0, 1) that depends only on its arguments."""
    h = hashlib.sha256(f"{purpose}\x1f{owner_id}\x1f{turn_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / _SCALE


def is_sampled(owner_id: str, turn_id: str, rate: float) -> bool:
    """True for about `rate` of turns; always for 1.0, never for 0.0."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError("a sampling rate is a probability between 0 and 1")
    return _unit(owner_id, turn_id, "pair-sample") < rate


def shown_position(owner_id: str, turn_id: str) -> int:
    """Where the reply the Grantee saw sits in the pair the Owner reviews: 0 or 1, balanced over turns, so the
    Owner cannot learn that the first one is always the Twin's own."""
    return 1 if _unit(owner_id, turn_id, "pair-order") < 0.5 else 0


def probability_weight(rate: float) -> float:
    if not 0.0 < rate <= 1.0:
        raise ValueError("a sampling probability is in (0, 1]")
    return 1.0 / rate
