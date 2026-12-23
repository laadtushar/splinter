"""A paid call for tests of code that must count what a failure had spent: a stub client, and what one call to it costs."""

from types import SimpleNamespace

from splinter.twin.paid import send
from splinter.twin.pricing import Usage, cost_usd

MODEL = "claude-opus-5-5"
PRICE = cost_usd(MODEL, Usage(output_tokens=10_000))  # USD 0.20
_CLIENT = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(usage=SimpleNamespace(output_tokens=10_000))))


def pay() -> None:
    send(_CLIENT, what="generation", model=MODEL, max_tokens=10_000, messages=[])
