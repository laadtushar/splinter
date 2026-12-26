"""The Owner is told when somebody withdraws, because what is left to do (retraining, exported copies, the sign-in user) is
by hand. The mail holds the Grant id, the date and the runbook's name, nothing about the person. Needs Postgres; no network."""

from __future__ import annotations

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
pytest.importorskip("jwt", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")

from splinter.twin.mail import MailError  # noqa: E402

from test_friend_gate import GRANT, http, post, rows, seed, service  # noqa: E402
from twin_ask_fixtures import FakeAnthropic, config  # noqa: E402
from twin_fixtures import OWNER_A  # noqa: E402

pytestmark = pytest.mark.needs_pgvector_08


class Outbox:
    """Keeps what was sent and, to show the order, the Grant's status at that moment."""

    def __init__(self, db_url, error: Exception | None = None):
        self.db_url, self.error, self.sent, self.status_then = db_url, error, [], []

    def send(self, **mail):
        self.status_then.append(rows(self.db_url, "select status from access.grant where id = %s", [GRANT]))
        if self.error:
            raise self.error
        self.sent.append(mail)


def withdraw(db_url, caplog, mailer):
    seed(db_url)
    svc = service(db_url, FakeAnthropic())
    svc.mailer = mailer
    with caplog.at_level("INFO", logger="splinter.twin"):
        r = post(http(svc), {}, "/v1/withdraw")
    assert r.status_code == 200 and r.json() == {"withdrawn": True}
    assert rows(db_url, "select status from access.grant") == [("revoked",)]
    return svc, [rec.fields for rec in caplog.records if rec.event == "withdrawal_alert_failed"]


def test_one_mail_with_the_grant_id_the_date_and_the_runbook_and_nothing_else(db_url, caplog):
    outbox = Outbox(db_url)
    svc, failed = withdraw(db_url, caplog, outbox)
    day = svc.clock().date().isoformat()  # the test's clock is UTC
    assert outbox.sent == [{
        "to": config().budget.alert_email, "subject": "A Grant was withdrawn",
        "text": f"Grant {GRANT} was withdrawn on {day} (UTC). Now follow docs/runbooks/withdrawal.md.\n",
        "idempotency_key": f"twin-withdrawal-{OWNER_A}-{GRANT}"}]
    assert outbox.status_then == [[("revoked",)]] and failed == []  # sent after the commit
    assert post(http(svc), {}, "/v1/withdraw").status_code == 403 and len(outbox.sent) == 1  # nothing to withdraw, no mail


@pytest.mark.parametrize("error,named", [(MailError("Resend answered HTTP 500"), "MailError"), (RuntimeError("boom"), "RuntimeError")])
def test_a_mailer_that_raises_still_withdraws_and_is_logged(db_url, caplog, error, named):
    _, failed = withdraw(db_url, caplog, Outbox(db_url, error))
    assert failed == [{"grant_id": GRANT, "error": named}]


def test_no_mailer_still_withdraws_and_is_logged(db_url, caplog):
    _, failed = withdraw(db_url, caplog, None)
    assert failed == [{"grant_id": GRANT, "error": "no_mailer"}]
