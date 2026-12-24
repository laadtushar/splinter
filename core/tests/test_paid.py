"""`splinter.twin.paid`: what a request's model calls cost, and the time they have left. No network beyond this machine."""

import http.server
import threading
import time
from types import SimpleNamespace

import pytest

from splinter.twin import paid as p
from splinter.twin.errors import UpstreamError
from splinter.twin.paid import paid_calls, send
from splinter.twin.pricing import Usage, cost_usd

MODEL = "claude-haiku-5-5"
ANSWER = SimpleNamespace(usage=SimpleNamespace(input_tokens=1000, output_tokens=100))
COST = cost_usd(MODEL, Usage(input_tokens=1000, output_tokens=100))


class APIConnectionError(Exception):
    pass


class APITimeoutError(APIConnectionError):
    pass


class APIStatusError(Exception):
    def __init__(self, status):
        super().__init__("secret request text")
        self.status_code = status


class Client:
    """Answers with each of `script` in turn (an exception is raised); the last one repeats. Notes the options it was given."""

    def __init__(self, *script):
        self.script, self.calls, self.options = list(script), 0, []
        self.messages = SimpleNamespace(create=self._create)

    def with_options(self, **options):
        self.options.append(options)
        return self

    def _create(self, **request):
        got = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(got, Exception):
            raise got
        return got


def call(client):
    return send(client, what="generation", model=MODEL, max_tokens=500, messages=[{"role": "user", "content": "hello"}])


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(p, "FIRST_WAIT_SECONDS", 0.0)


def test_an_answered_call_is_counted_and_an_inner_blocks_calls_count_in_the_outer_one():
    with paid_calls() as outer:
        call(Client(ANSWER))
        with paid_calls() as inner:
            call(Client(ANSWER))
        call(Client(ANSWER))
    assert (inner.cost_usd, outer.cost_usd) == (COST, pytest.approx(3 * COST))
    assert call(Client(ANSWER)) is ANSWER and len(outer.calls) == 3  # outside a block: a plain call


@pytest.mark.parametrize("error, billed", [(APITimeoutError(), True), (APIConnectionError(), True), (APIStatusError(400), False), (APIStatusError(529), False)])
def test_a_call_with_no_answer_counts_at_its_worst_case_and_a_refused_one_at_nothing(error, billed):
    with paid_calls() as paid, pytest.raises(UpstreamError) as e:
        call(Client(error))
    assert str(e.value) == f"generation failed: {type(error).__name__}"  # never the request
    assert (paid.cost_usd > cost_usd(MODEL, Usage(output_tokens=500))) is billed and len(paid.calls) == billed


def test_without_a_time_limit_the_client_keeps_its_own_timeout_and_retries():
    client = Client(ANSWER)
    with paid_calls():
        call(client)
    assert client.options == []


def test_each_try_gets_the_time_that_is_left_and_the_client_adds_no_retries_of_its_own():
    client = Client(APIStatusError(529), APIConnectionError(), ANSWER)
    with paid_calls(60) as paid:
        assert call(client) is ANSWER
    assert [o["max_retries"] for o in client.options] == [0, 0, 0] and paid.cost_usd == COST
    left = [o["timeout"] for o in client.options]
    # rounded: on Windows the clock can stand still for 15 ms, and (now + 60) - now is then 60.00000000000003
    assert left == sorted(left, reverse=True) and 59 < round(left[-1], 6) <= 60


@pytest.mark.parametrize("error, tries", [(APIStatusError(529), 3), (APIStatusError(500), 3), (APIStatusError(429), 3), (APIStatusError(400), 1), (APITimeoutError(), 1)])
def test_only_an_error_that_may_pass_is_tried_again(error, tries):
    client = Client(error)
    with paid_calls(60), pytest.raises(UpstreamError):
        call(client)
    assert client.calls == tries


def test_no_call_starts_when_the_time_is_up_and_an_inner_block_cannot_extend_it():
    client = Client(ANSWER)
    with paid_calls(p.SHORTEST_CALL_SECONDS - 1) as paid, paid_calls(1000), pytest.raises(UpstreamError, match="generation failed: OutOfTime"):
        call(client)
    assert client.calls == 0 and paid.calls == []


def test_the_real_client_stops_waiting_when_the_time_is_up_and_sends_the_request_once(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setattr(p, "SHORTEST_CALL_SECONDS", 0.1)
    hits, done = [], threading.Event()

    class Stalled(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(self.path)
            done.wait(20)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stalled)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = anthropic.Anthropic(api_key="test", base_url=f"http://127.0.0.1:{server.server_port}")
        t0 = time.monotonic()
        with paid_calls(1.0) as paid, pytest.raises(UpstreamError, match="APITimeoutError"):
            call(client)
        assert 0.9 < time.monotonic() - t0 < 3 and hits == ["/v1/messages"]
        assert paid.cost_usd > 0  # the answer never came, so it may be billed
    finally:
        done.set()
        server.shutdown()
