"""The paid model calls of one request: what they cost, and the time they have left.

`send` is how every call to Claude in a turn is made. Inside a `paid_calls` block it
  * notes the call's cost as soon as the answer arrives, before anything can reject it, so a request that fails afterwards
    can still be charged for what it spent. A call whose answer never came (it timed out, or the connection broke) is noted at
    its worst case, because it may be billed;
  * gives the call only the time the block has left, and does not start one that cannot finish. With a time limit the retries
    are counted here: the SDK gives each of its own retries the whole timeout again. The limit is on waiting for an answer
    that does not come; one that arrives byte by byte is not cut off.
Blocks nest: an inner block's calls count in the outer one too, and an inner block never outlasts the outer. A thread
starts with no block, so work handed to a thread opens its own. Outside any block `send` is a plain call.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .errors import UpstreamError
from .pricing import CallRecord, Usage, cost_usd, worst_case_usage

SHORTEST_CALL_SECONDS = 3.0  # less time left than this: no call is started
TRIES = 3  # the SDK's own default: one call and two retries
FIRST_WAIT_SECONDS = 0.5


class PaidCalls:
    def __init__(self, seconds: float | None, outer: PaidCalls | None):
        ends = [] if seconds is None else [time.monotonic() + seconds]
        if outer is not None and outer.ends_at is not None:
            ends.append(outer.ends_at)
        self.ends_at, self.outer = min(ends, default=None), outer
        self.calls: list[CallRecord] = []
        self.conversation_id: str | None = None  # what a failure is charged to; None while nothing is owed

    @property
    def cost_usd(self) -> float:
        return round(sum(cost_usd(c.model, c.usage) for c in self.calls), 8)

    def add(self, call: CallRecord) -> None:
        self.calls.append(call)
        if self.outer is not None:
            self.outer.add(call)

    def seconds_left(self) -> float | None:
        return None if self.ends_at is None else self.ends_at - time.monotonic()


_block: ContextVar[PaidCalls | None] = ContextVar("paid_calls", default=None)


@contextmanager
def paid_calls(seconds: float | None = None) -> Iterator[PaidCalls]:
    paid = PaidCalls(seconds, _block.get())
    token = _block.set(paid)
    try:
        yield paid
    finally:
        _block.reset(token)


def send(client: Any, *, what: str, model: str, **request: Any) -> Any:
    """`client.messages.create(model=model, **request)`. Any failure is an `UpstreamError` that names `what` and the kind of
    error only: SDK errors can echo the request."""
    paid = _block.get()
    try:
        r = _create(client, paid, model=model, **request)
    except Exception as e:  # noqa: BLE001 - whatever the SDK raises, only its type may leave
        if paid is not None and _unanswered(e):
            paid.add(CallRecord(f"{what} (no answer)", model, worst_case_usage(request["max_tokens"], json.dumps(request, ensure_ascii=False, default=str))))
        raise UpstreamError(f"{what} failed: {type(e).__name__}") from None
    if paid is not None:
        paid.add(CallRecord(what, model, Usage.from_api(getattr(r, "usage", None))))
    return r


class OutOfTime(Exception):
    """The block's time is up: the call was not started."""


def _create(client: Any, paid: PaidCalls | None, **request: Any) -> Any:
    if paid is None or paid.ends_at is None:
        return client.messages.create(**request)
    wait = FIRST_WAIT_SECONDS
    for attempt in range(1, TRIES + 1):
        left = paid.seconds_left()
        if left < SHORTEST_CALL_SECONDS:
            raise OutOfTime
        try:
            return client.with_options(timeout=left, max_retries=0).messages.create(**request)
        except Exception as e:  # noqa: BLE001 - re-raised unless another try is worth it
            if attempt == TRIES or not _passing(e) or paid.seconds_left() - wait < SHORTEST_CALL_SECONDS:
                raise
        time.sleep(wait)
        wait *= 2


def _is(e: Exception, name: str) -> bool:
    """Whether `e` is the SDK's error `name` (checked by name: this package runs without the SDK installed)."""
    return any(c.__name__ == name for c in type(e).__mro__)


def _unanswered(e: Exception) -> bool:
    return _is(e, "APIConnectionError")  # a timeout is one of these; an error with an HTTP status was answered and is not billed


def _passing(e: Exception) -> bool:
    """An error another try may not meet again: overload, a rate limit, a server error, a connection that broke."""
    status = getattr(e, "status_code", None)
    return status in (408, 409, 429) or (isinstance(status, int) and status >= 500) or (_unanswered(e) and not _is(e, "APITimeoutError"))
