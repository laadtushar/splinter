"""S5, the cost ceiling and model step-down, on Postgres with a fake Anthropic client and a fake mailer (no network).

Acceptance (spec #65 S5): 1 step-down at 80% (`test_79_percent_uses_opus_80_percent_uses_sonnet`), 2 the pause at
100% (`test_at_100_percent_a_grantee_is_paused...`), 3 one alert per level and month (`test_each_alert_level_...`,
`test_concurrent_turns_...`), 4 a raised ceiling lifts the pause without a deploy (`test_raising_the_ceiling_...`),
5 spend is the sum of `usage.cost_usd` and cost recomputes from the price table (`test_cost_...`, `test_spend_...`),
6 evaluation can exclude step-down turns (`test_eval_view_...`)."""

from __future__ import annotations

import dataclasses
import json
import re
import threading
import urllib.error
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
import psycopg  # noqa: E402

from splinter.eval.testset import FrozenTestSet  # noqa: E402
from splinter.store.database import Database  # noqa: E402
from splinter.store.session import as_caller  # noqa: E402
from splinter.twin.ask import AskService  # noqa: E402
from splinter.twin.budget import Budget, month_bounds, month_of  # noqa: E402
from splinter.twin.caller import GrantCaller, OwnerCaller  # noqa: E402
from splinter.twin.claimcheck import HaikuClaimChecker, HaikuSensitiveChecker  # noqa: E402
from splinter.twin.config import OwnerConfig, OwnerConfigError  # noqa: E402
from splinter.twin.errors import UpstreamError  # noqa: E402
from splinter.twin.expand import HaikuQueryExpander  # noqa: E402
from splinter.twin.generate import ClaudeGenerator  # noqa: E402
from splinter.twin.mail import MailError, ResendMailer  # noqa: E402
from splinter.twin.pricing import PRICES_USD_PER_MTOK, Usage, cost_usd  # noqa: E402

from pg_harness import claims  # noqa: E402
from twin_ask_fixtures import FakeAnthropic, config, contract  # noqa: E402
from twin_fixtures import CLASS_1, CONFIG_DIR, OWNER_A, OWNER_B, OWNER_RAW, FakeEmbedder  # noqa: E402

GRANT = "00000000-0000-4000-8000-0000000000c1"
NOW = datetime.now(timezone.utc).replace(microsecond=0)


@pytest.fixture(autouse=True)
def _now_of_this_test(monkeypatch):
    """The database stamps each turn with its own clock. A run that crosses midnight UTC would otherwise carry yesterday's
    time (or last month's) into a later test, and the day's cap or the month's spend would count other turns. It is put
    back afterwards: other test files import `NOW` and this file's `service`, whose clock must agree with it."""
    monkeypatch.setitem(globals(), "NOW", datetime.now(timezone.utc).replace(microsecond=0))


CFG = config()  # the Owner under test: every number below comes from its file, so the same tests run for either Owner
CEILING = CFG.monthly_ceiling_usd
LO, HI = sorted(CFG.alert_levels)  # the two alert levels
STEP = CFG.step_down_at
GEN, STEPPED = CFG.generation_model, CFG.step_down_model
PCT_LO, PCT_HI = str(round(LO * 100)), str(round(HI * 100))
OWNER, GRANTEE = OwnerCaller(OWNER_A, claims(OWNER_A)), GrantCaller(OWNER_A, GRANT, claims(OWNER_A, GRANT))


class FakeMailer:
    def __init__(self, fail: int = 0):
        self.sent, self.fail, self._lock = [], fail, threading.Lock()

    def send(self, *, to, subject, text, idempotency_key):
        with self._lock:
            if self.fail:
                self.fail -= 1
                raise MailError("down")
            self.sent.append({"to": to, "subject": subject, "text": text, "key": idempotency_key})


def seed_grant(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                  " values (%s, %s, 'h1', 'Person-ffffffff', 'Pat', %s, 'active')", [GRANT, OWNER_A, ["general"]])


def ledger(db_url, cost: float, *, owner=OWNER_A, step_down=False, when: datetime | None = None, n: int = 1, conversation=None, grant=None) -> str:
    """`n` synthetic turns that together cost `cost`, in one (new or given) Owner conversation."""
    with psycopg.connect(db_url, autocommit=True) as c:
        cid = conversation or str(c.execute(
            "insert into twin.conversation (owner_id, notice_version, language, as_of, style_pool_id) values (%s, 'v', 'en', now(), 'p') returning id",
            [owner]).fetchone()[0])
        for i in range(n):
            c.execute(
                "insert into twin.twin_turn (conversation_id, owner_id, grant_id, turn_index, user_message, as_of, rendered_prompt, template_sha, "
                "guard_outcome, reply_text, model_id, step_down, params, usage, created_at) "
                "select %s, %s, %s, coalesce(max(turn_index) + 1, 0), 'u', now(), '{}', 'sha', 'ok', 'r', 'claude-opus-5-5', %s, '{}', %s, %s "
                "from twin.twin_turn where conversation_id = %s",
                [cid, owner, grant, step_down, json.dumps({"cost_usd": cost / n}), when or datetime.now(timezone.utc), cid])
    return cid


def service(db_url, client=None, *, cfg=None, mailer=None, clock=lambda: NOW, budget_settings=None):
    client = client or FakeAnthropic()
    return AskService(config=cfg or config(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)), embedder=FakeEmbedder(),
                      expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client), checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client),
                      frozen=FrozenTestSet([]), clock=clock, mailer=mailer, budget_settings=budget_settings)


def grantee_turn(svc, message="hello"):
    first = svc.ask(GRANTEE, None, message, None)
    assert first.notice is not None
    return svc.ask(GRANTEE, first.conversation_id, message, None, agree=True)


def last_turn(db_url, **where):
    with psycopg.connect(db_url, autocommit=True) as c:
        return c.execute("select guard_outcome, model_id, step_down, reply_text from twin.twin_turn order by created_at desc, turn_index desc limit 1").fetchone()


def budget_for(db_url, mailer=None):
    c = psycopg.connect(db_url, autocommit=True)
    return Budget(Database.budget_store(c, OWNER_A), mailer), c


# --- acceptance 5: cost from token counts and the price table -------------------------------------------------

def test_cost_is_recomputed_from_token_counts_and_the_price_table():  # acceptance 5
    # Anthropic's pricing page, 2026-12-19, USD per million tokens: input / output / 5-minute cache write / cache read.
    page = {"claude-opus-5-5": (4.00, 20.00, 5.00, 0.20), "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
            "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01)}
    for model, (i, o, w, r) in page.items():
        p = PRICES_USD_PER_MTOK[model]
        assert (p.input_per_mtok, p.output_per_mtok, p.cache_write_5m_per_mtok, p.cache_read_per_mtok) == (i, o, w, r)
        u = Usage(input_tokens=1000, cache_read_tokens=4000, cache_creation_tokens=500, output_tokens=200)
        assert cost_usd(model, u) == pytest.approx((1000 * i + 4000 * r + 500 * w + 200 * o) / 1e6, abs=1e-9)
    assert cost_usd("claude-opus-5-5", Usage(1000, 4000, 500, 200)) == pytest.approx(0.0113)  # by hand: 4000+800+2500+4000 micro-dollars
    assert cost_usd("claude-sonnet-5-5", Usage(1000, 4000, 500, 200)) == pytest.approx(0.00565)  # the step-down is half the price


def test_spend_is_the_sum_of_usage_cost_usd_of_the_owners_turns_in_the_month(db_url):  # acceptance 5
    client = FakeAnthropic()
    svc = service(db_url, client)
    for _ in range(3):
        svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    with psycopg.connect(db_url, autocommit=True) as c:
        usages = [r[0] for r in c.execute("select usage from twin.twin_turn").fetchall()]
    # expansion (Haiku 100 in / 20 out) + generation (Opus 1000 in, 4000 cache read, 500 cache write, 200 out), recomputed by hand
    per_turn = (100 * 0.10 + 20 * 0.50) / 1e6 + (1000 * 4.00 + 4000 * 0.20 + 500 * 5.00 + 200 * 20.00) / 1e6
    assert [u["cost_usd"] for u in usages] == [pytest.approx(per_turn)] * 3
    ledger(db_url, 10.0, owner=OWNER_B)  # another Owner's turn
    ledger(db_url, 99.0, when=NOW - timedelta(days=62))  # an old month
    budget, c = budget_for(db_url)
    with c:
        assert budget.spend(OWNER, month_of(NOW)) == pytest.approx(3 * per_turn)
        assert budget.spend(OWNER, month_of(NOW - timedelta(days=62))) == pytest.approx(99.0)
        assert budget.spend(OWNER, month_of(NOW + timedelta(days=40))) == 0.0


def test_a_grantee_sees_the_owners_whole_months_spend_and_a_withdrawn_grantees_turns_still_count(db_url):
    seed_grant(db_url)
    ledger(db_url, 12.5)
    budget, c = budget_for(db_url)
    with c:
        assert budget.spend(GRANTEE, month_of(NOW)) == pytest.approx(12.5)
        with psycopg.connect(db_url, autocommit=True) as a:
            a.execute("update access.grant set status = 'revoked' where id = %s", [GRANT])
        assert budget.spend(GRANTEE, month_of(NOW)) == 0.0  # a revoked Grant reads nothing (the turn is refused earlier anyway)
        assert budget.spend(OwnerCaller(OWNER_B, claims(OWNER_B)), month_of(NOW)) == 0.0  # and Owner B sees none of Owner A's


def test_the_month_is_the_utc_calendar_month():
    edge = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone(timedelta(hours=-5)))  # already 2027-01-01 04:59 UTC
    assert month_of(edge).isoformat() == "2027-01-01"
    start, end = month_bounds(month_of(datetime(2026, 12, 5, tzinfo=timezone.utc)))
    assert (start, end) == (datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2027, 1, 1, tzinfo=timezone.utc))


# --- acceptance 1: step-down ---------------------------------------------------------------------------------

@pytest.mark.parametrize("fraction, stepped", [(STEP - 0.01, False), (STEP, True), (min(STEP + 0.05, 0.99), True)])
def test_just_below_the_step_down_level_uses_the_generation_model_and_at_it_the_step_down_model(db_url, fraction, stepped):  # acceptance 1
    model, step = (STEPPED if stepped else GEN), stepped
    ledger(db_url, fraction * CEILING)
    client = FakeAnthropic()
    svc = service(db_url, client)
    svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert [c["model"] for c in client.of("generation")] == [model]
    guard, model_id, step_down, _ = last_turn(db_url)
    assert (guard, model_id, step_down) == ("ok", model, step)
    with psycopg.connect(db_url, autocommit=True) as c:  # the turn's cost is priced at the model that ran
        (usage,) = c.execute("select usage from twin.twin_turn where usage ? 'calls'").fetchone()
    assert [x["model"] for x in usage["calls"] if x["purpose"] == "generation"] == [model]


def test_the_retry_of_a_stepped_down_turn_uses_the_step_down_model_too(db_url):
    ledger(db_url, (STEP + 0.02) * CEILING)
    gen = [contract("bold claim", claims=[("an unsupported claim", [])]), contract("synthetic reply")]
    client = FakeAnthropic(gen=gen)
    service(db_url, client).ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert [c["model"] for c in client.of("generation")] == [STEPPED] * 2


# --- acceptance 2: the pause at 100% -------------------------------------------------------------------------

def test_at_100_percent_a_grantee_is_paused_with_no_model_call_and_the_owner_still_chats(db_url):  # acceptance 2
    seed_grant(db_url)
    ledger(db_url, CEILING)
    client = FakeAnthropic()
    svc = service(db_url, client)
    r = grantee_turn(svc)
    assert r.blocked is False and r.evidence_ids == () and "chat nahi kar sakta" in r.reply
    assert client.calls == []  # not even the query expansion
    guard, model_id, step_down, reply = last_turn(db_url)
    assert (guard, model_id, reply) == ("paused", "none", r.reply)
    with psycopg.connect(db_url, autocommit=True) as c:
        assert ("cap", "monthly_budget") in c.execute("select kind, outcome from twin.failure_log").fetchall()
    o = svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)  # the Owner is never paused by the monthly ceiling
    assert o.reply == "synthetic reply" and [c["model"] for c in client.of("generation")] == [STEPPED]


def test_the_pause_lifts_when_the_month_rolls_over(db_url):
    seed_grant(db_url)
    ledger(db_url, CEILING * 1.2)
    now = {"t": NOW}
    client = FakeAnthropic()
    svc = service(db_url, client, clock=lambda: now["t"])
    assert "chat nahi kar sakta" in grantee_turn(svc).reply
    now["t"] = month_bounds(month_of(NOW))[1] + timedelta(seconds=1)  # 00:00:01 UTC on the 1st
    assert grantee_turn(svc).reply == "synthetic reply" and client.of("generation")[0]["model"] == GEN


# --- acceptance 4: the ceiling is read on every turn --------------------------------------------------------

def _owner_file(tmp_path, ceiling: float, **extra) -> None:
    text = (CONFIG_DIR / f"{OWNER_A}.toml").read_text()
    text = re.sub(r"monthly_ceiling_usd = [0-9.]+", f"monthly_ceiling_usd = {ceiling}" + "".join(f"\n{k} = {v}" for k, v in extra.items()), text, count=1)
    (tmp_path / f"{OWNER_A}.toml").write_text(text)


def test_raising_the_ceiling_in_config_lifts_the_pause_on_the_next_turn_without_a_deploy(db_url, tmp_path):  # acceptance 4
    seed_grant(db_url)
    ledger(db_url, CEILING + 5)
    _owner_file(tmp_path, CEILING)
    svc = service(db_url, budget_settings=lambda: OwnerConfig.load_budget(OWNER_A, config_dir=tmp_path))  # what serve.py passes
    assert "chat nahi kar sakta" in grantee_turn(svc).reply
    _owner_file(tmp_path, CEILING * 2)  # the Owner edits the mounted file; the service keeps running
    assert grantee_turn(svc).reply == "synthetic reply"
    _owner_file(tmp_path, CEILING)  # and lowering it pauses again
    assert "chat nahi kar sakta" in grantee_turn(svc).reply


def test_an_unreadable_config_keeps_the_last_good_budget_instead_of_failing_the_chat(db_url, tmp_path):
    seed_grant(db_url)
    ledger(db_url, CEILING + 5)
    _owner_file(tmp_path, CEILING)
    svc = service(db_url, budget_settings=lambda: OwnerConfig.load_budget(OWNER_A, config_dir=tmp_path))
    assert "chat nahi kar sakta" in grantee_turn(svc).reply
    (tmp_path / f"{OWNER_A}.toml").write_text("this is [not toml")
    assert "chat nahi kar sakta" in grantee_turn(svc).reply  # still paused on the last good ceiling


def test_the_budget_settings_are_validated():
    cfg = config()
    for bad in (dict(monthly_ceiling_usd=0), dict(step_down_model="claude-unpriced-9"), dict(alert_levels=(0.5, 0.5)),
                dict(alert_levels=(0.505,)), dict(conversation_ceiling_usd=0), dict(alert_email="nobody")):
        with pytest.raises(OwnerConfigError):
            dataclasses.replace(cfg, **bad).validate()
    b = OWNER_RAW["budget"]
    assert (cfg.monthly_ceiling_usd, cfg.alert_levels, cfg.step_down_at, cfg.step_down_model) == (
        b["monthly_ceiling_usd"], tuple(b["alert_levels"]), b["step_down_at"], b["step_down_model"])
    assert cfg.budget.alert_email == cfg.contact_email  # no alert_email in the file: the notice contact


# --- acceptance 3: one alert per level and month --------------------------------------------------------------

def test_each_alert_level_sends_exactly_one_mail_per_month(db_url):  # acceptance 3
    mailer = FakeMailer()
    svc = service(db_url, mailer=mailer)
    ledger(db_url, 0.8 * LO * CEILING)
    svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert mailer.sent == []  # below the first level: nothing yet
    ledger(db_url, (0.2 * LO + 0.02) * CEILING)  # just past the first level
    for _ in range(3):
        svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert [m["key"].rsplit("-", 1)[1] for m in mailer.sent] == [PCT_LO]
    ledger(db_url, (HI - LO) * CEILING)  # just past the second level
    for _ in range(3):
        svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert [m["key"].rsplit("-", 1)[1] for m in mailer.sent] == [PCT_LO, PCT_HI]
    ledger(db_url, (1.05 - HI) * CEILING)  # past 100%: no third alert level exists
    svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert len(mailer.sent) == 2
    first = mailer.sent[0]
    assert first["to"] == config().contact_email and f"{month_of(NOW):%Y-%m}" in first["subject"] and f"{PCT_LO}%" in first["subject"]


def test_one_turn_that_jumps_past_both_levels_sends_both_and_a_new_month_sends_again(db_url):
    mailer = FakeMailer()
    now = {"t": NOW}
    svc = service(db_url, mailer=mailer, clock=lambda: now["t"])
    ledger(db_url, (HI + 0.05) * CEILING)
    svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert sorted(m["key"].rsplit("-", 1)[1] for m in mailer.sent) == sorted([PCT_LO, PCT_HI])
    nxt = month_bounds(month_of(NOW))[1] + timedelta(days=1)
    now["t"] = nxt
    ledger(db_url, (HI + 0.05) * CEILING, when=nxt)
    svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert len(mailer.sent) == 4 and mailer.sent[2]["key"].split("-")[-2] == f"{nxt:%m}"


def test_concurrent_turns_send_one_mail_per_level(db_url):  # acceptance 3, idempotent under concurrent turns
    ledger(db_url, (HI + 0.05) * CEILING)
    mailer = FakeMailer()
    barrier = threading.Barrier(8)
    errors = []

    def run():
        budget, c = budget_for(db_url, mailer)
        with c:
            barrier.wait()
            try:
                budget.alert(OWNER, NOW, config().budget)
            except Exception as e:  # noqa: BLE001
                errors.append(e)

    threads = [threading.Thread(target=run) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and sorted(m["key"].rsplit("-", 1)[1] for m in mailer.sent) == sorted([PCT_LO, PCT_HI])


def test_a_failed_send_gives_the_claim_back_so_the_next_turn_retries_and_never_fails_the_turn(db_url):
    ledger(db_url, (LO + 0.05) * CEILING)
    mailer = FakeMailer(fail=1)
    svc = service(db_url, mailer=mailer)
    assert svc.ask(OWNER, None, "hi", None, relationship=CLASS_1).reply == "synthetic reply"
    assert mailer.sent == []
    svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert len(mailer.sent) == 1


def test_the_alert_says_the_level_month_and_spend_and_no_conversation_text(db_url):
    secret = "zebra-quokka-private-words"
    spent = (LO + 0.1) * CEILING
    ledger(db_url, spent)
    mailer = FakeMailer()
    service(db_url, FakeAnthropic(reply=f"reply about {secret}"), mailer=mailer).ask(OWNER, None, f"message {secret}", None, relationship=CLASS_1)
    (m,) = mailer.sent
    assert secret not in json.dumps(m) and f"${spent:.0f}" in m["text"] and f"${CEILING:.2f}" in m["text"] and f"{month_of(NOW):%Y-%m}" in m["text"]


def test_a_grantee_turn_that_crosses_a_level_sends_the_alert_too(db_url):
    seed_grant(db_url)
    ledger(db_url, (LO + 0.05) * CEILING)
    mailer = FakeMailer()
    grantee_turn(service(db_url, mailer=mailer))
    assert len(mailer.sent) == 1


def test_no_mailer_means_no_alerts_and_no_claim(db_url):
    ledger(db_url, (HI + 0.05) * CEILING)
    service(db_url).ask(OWNER, None, "hi", None, relationship=CLASS_1)
    with psycopg.connect(db_url, autocommit=True) as c:
        assert c.execute("select count(*) from twin.budget_alert").fetchone()[0] == 0


def test_the_alert_table_is_owner_scoped_and_a_grantee_cannot_write_it_directly(db_url):
    seed_grant(db_url)
    budget, c = budget_for(db_url)
    with c:
        assert budget.store.claim_alert(OWNER, month_of(NOW), 50) is True
        assert budget.store.claim_alert(OWNER, month_of(NOW), 50) is False
        assert budget.store.claim_alert(OwnerCaller(OWNER_B, claims(OWNER_B)), month_of(NOW), 50) is True  # keyed by Owner
        from splinter.store.session import as_caller
        with as_caller(c, GRANTEE), pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("insert into twin.budget_alert (owner_id, month, level) values (%s, %s, 80)", [OWNER_A, month_of(NOW)])
        with as_caller(c, GRANTEE):
            assert c.execute("select count(*) from twin.budget_alert").fetchone()[0] == 0  # and reads none (the Owner's policy)


# --- the Resend mailer --------------------------------------------------------------------------------------

class _Resp:
    def __init__(self, status=200):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_resend_mailer_posts_the_documented_request_and_never_shows_the_key():
    seen = []
    key = "re_" + "k" * 24  # synthetic
    mailer = ResendMailer(key, "Twin <alerts@example.com>", opener=lambda req, t: seen.append(req) or _Resp())
    mailer.send(to="owner@example.com", subject="s", text="t", idempotency_key="k-1")
    (req,) = seen
    assert req.full_url == "https://api.resend.com/emails" and req.get_method() == "POST"
    assert req.get_header("Authorization") == f"Bearer {key}" and req.get_header("Idempotency-key") == "k-1"
    assert json.loads(req.data) == {"from": "Twin <alerts@example.com>", "to": ["owner@example.com"], "subject": "s", "text": "t"}
    assert key not in repr(mailer)

    def boom(req, t):
        raise urllib.error.HTTPError(req.full_url, 403, "no", {}, None)

    with pytest.raises(MailError) as e:
        ResendMailer(key, "a@example.org", opener=boom).send(to="o@example.com", subject="s", text="t", idempotency_key="k")
    assert key not in str(e.value) and "o@example.com" not in str(e.value) and "403" in str(e.value)
    with pytest.raises(MailError):
        ResendMailer(key, "a@example.org", opener=lambda r, t: _Resp(500)).send(to="o@example.net", subject="s", text="t", idempotency_key="k")


def test_serve_builds_the_mailer_from_the_environment_and_fails_closed():
    from splinter.twin.mail import mailer_from_env

    assert mailer_from_env({}, friend_chat=False) is None
    with pytest.raises(RuntimeError):
        mailer_from_env({}, friend_chat=True)
    assert mailer_from_env({"SPLINTER_ALERT_FROM": "none"}, friend_chat=True) is None
    with pytest.raises(RuntimeError):
        mailer_from_env({"RESEND_API_KEY": "re_x"}, friend_chat=False)
    with pytest.raises(RuntimeError):
        mailer_from_env({"RESEND_API_KEY": "re_x", "SPLINTER_ALERT_FROM": "none"}, friend_chat=False)
    assert mailer_from_env({"RESEND_API_KEY": "re_x", "SPLINTER_ALERT_FROM": "T <a@example.org>"}, friend_chat=True).sender == "T <a@example.org>"


# --- the per-conversation guard ------------------------------------------------------------------------------

def test_a_runaway_conversation_is_stopped_for_any_caller_and_a_fresh_one_is_not(db_url):
    seed_grant(db_url)
    cfg = dataclasses.replace(config(), conversation_ceiling_usd=0.05)
    client = FakeAnthropic()
    svc = service(db_url, client, cfg=cfg)
    first = svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)  # a turn costs about $0.0113 + $0.0002
    for _ in range(3):
        assert svc.ask(OWNER, first.conversation_id, "again", None).reply == "synthetic reply"
    assert svc.ask(OWNER, first.conversation_id, "again", None).reply == "synthetic reply"  # about $0.046 spent: one more fits
    calls = len(client.calls)
    stopped = svc.ask(OWNER, first.conversation_id, "again", None)
    assert "baatcheet kaafi lambi" in stopped.reply and len(client.calls) == calls  # no model call for the stopped turn
    guard, model_id, _, _ = last_turn(db_url)
    assert (guard, model_id) == ("paused", "none")
    with psycopg.connect(db_url, autocommit=True) as c:
        assert ("cap", "conversation_budget") in c.execute("select kind, outcome from twin.failure_log").fetchall()
    assert svc.ask(OWNER, None, "new", None, relationship=CLASS_1).reply == "synthetic reply"  # another conversation is unaffected
    g = grantee_turn(svc)
    assert g.reply == "synthetic reply"
    with_big = ledger(db_url, 1.0, conversation=g.conversation_id, grant=GRANT)
    assert "baatcheet kaafi lambi" in svc.ask(GRANTEE, with_big, "more", None).reply


def test_the_default_conversation_ceiling_is_three_dollars():
    assert config().conversation_ceiling_usd == 3.0


# --- acceptance 6: evaluation can leave step-down turns out ---------------------------------------------------

def test_eval_view_leaves_out_step_down_and_paused_turns(db_url):  # acceptance 6
    seed_grant(db_url)
    full = ledger(db_url, 1.0, n=2)
    stepped = ledger(db_url, 1.0, step_down=True, n=2)
    ledger(db_url, 0.5, conversation=full)
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("update twin.twin_turn set guard_outcome = 'paused', model_id = 'none' where conversation_id = %s and turn_index = 2", [full])
        total = c.execute("select count(*) from twin.twin_turn").fetchone()[0]
        expect = {str(r[0]) for r in c.execute("select id from twin.twin_turn where not step_down and guard_outcome <> 'paused'").fetchall()}
        step_ids = {str(r[0]) for r in c.execute("select id from twin.twin_turn where conversation_id = %s", [stepped]).fetchall()}
    budget, c = budget_for(db_url)
    with c:
        got = budget.store.eval_turn_ids(OWNER)
        assert total == 5 and len(got) == 2 and set(got) == expect and not set(got) & step_ids
        assert budget.store.eval_turn_ids(OwnerCaller(OWNER_B, claims(OWNER_B))) == []  # the view runs under the caller's RLS


# --- a turn that fails after a paid call (laadtushar/splinter#213, gap 3) ----------------------------------------------

def spent(db_url) -> float:
    budget, c = budget_for(db_url)
    with c:
        return budget.spend(OWNER, month_of(NOW))


def failed_turns(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        return c.execute("select conversation_id::text, grant_id::text, (usage ->> 'cost_usd')::float8, usage from twin.failed_turn order by created_at").fetchall()


EXPANSION = cost_usd("claude-haiku-5-5", Usage(input_tokens=100, output_tokens=20))
GENERATION = cost_usd(GEN, Usage(1000, 4000, 500, 200))


def test_five_failed_turns_are_five_costs_in_the_month_and_the_conversation(db_url):
    svc = service(db_url, FakeAnthropic(gen=[contract("ok"), "not json"]))
    first = svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    before = spent(db_url)
    for _ in range(5):
        with pytest.raises(UpstreamError):
            svc.ask(OWNER, first.conversation_id, "again", None)
    assert spent(db_url) == pytest.approx(before + 5 * (EXPANSION + GENERATION))
    rows = failed_turns(db_url)
    assert [(cid, grant) for cid, grant, _, _ in rows] == [(first.conversation_id, None)] * 5
    assert [c["purpose"] for c in rows[0][3]["calls"]] == ["query expansion", "generation"]
    assert "again" not in json.dumps(rows[0][3])  # counts only, never text
    with svc.database.session() as conn:
        assert svc.database.budget_store(conn, OWNER_A).conversation_spend(OWNER, first.conversation_id) == pytest.approx(spent(db_url))


def test_a_turn_that_fails_in_the_claim_check_is_charged_for_the_reply_too(db_url):
    def broken(claim, lines):
        raise RuntimeError("no verdict")

    svc = service(db_url, FakeAnthropic(gen=contract("x", claims=[{"text": "he moved", "record_ids": []}]), judge=broken))
    svc.checker = SimpleNamespace(check=broken)
    svc.extractor = SimpleNamespace(extract=broken)
    with pytest.raises(RuntimeError, match="no verdict"):
        svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    ((_, _, cost, _),) = failed_turns(db_url)
    assert cost == pytest.approx(EXPANSION + GENERATION)


def test_a_finished_turn_writes_no_failed_turn_even_when_what_follows_it_breaks(db_url, monkeypatch):
    svc = service(db_url, mailer=FakeMailer())
    svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    monkeypatch.setattr(Budget, "alert", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    assert failed_turns(db_url) == [] and spent(db_url) == pytest.approx(2 * (EXPANSION + GENERATION))


def test_failed_turns_alone_reach_the_alert_and_the_pause(db_url):
    seed_grant(db_url)
    mailer = FakeMailer()
    cfg = dataclasses.replace(config(), monthly_ceiling_usd=EXPANSION + GENERATION)
    svc = service(db_url, FakeAnthropic(gen="not json"), cfg=cfg, mailer=mailer)
    first = svc.ask(GRANTEE, None, "hello", None)
    with pytest.raises(UpstreamError):
        svc.ask(GRANTEE, first.conversation_id, "hello", None, agree=True)
    assert len(mailer.sent) == 2 and failed_turns(db_url)[0][:2] == (first.conversation_id, GRANT)
    svc.ask(GRANTEE, first.conversation_id, "hello", None)
    assert last_turn(db_url)[0] == "paused"


def test_a_grantee_whose_grant_ends_during_the_turn_is_still_charged(db_url):
    seed_grant(db_url)

    def revoke(kw):
        with psycopg.connect(db_url, autocommit=True) as c:
            c.execute("update access.grant set status = 'revoked', revoked_at = now() where id = %s", [GRANT])
        return "not json"

    svc = service(db_url, FakeAnthropic(gen=revoke))
    first = svc.ask(GRANTEE, None, "hello", None)
    with pytest.raises(UpstreamError):
        svc.ask(GRANTEE, first.conversation_id, "hello", None, agree=True)
    assert spent(db_url) == pytest.approx(EXPANSION + GENERATION)


def test_a_charge_that_cannot_be_written_is_logged_with_its_amount_and_never_hides_the_error(db_url, caplog):
    svc = service(db_url, FakeAnthropic(gen="not json"))
    real, sessions = svc.database.session, []

    def session():
        sessions.append(1)
        if len(sessions) > 1:
            raise psycopg.OperationalError("down")
        return real()

    svc.database.session = session
    with caplog.at_level("INFO", logger="splinter.twin"), pytest.raises(UpstreamError):
        svc.ask(OWNER, None, "hi", None, relationship=CLASS_1)
    (lost,) = [r.fields for r in caplog.records if r.event == "failed_turn_not_charged"]
    assert lost["cost_usd"] == pytest.approx(EXPANSION + GENERATION) and (lost["error"], lost["charging_error"]) == ("UpstreamError", "OperationalError")


def test_only_the_callers_own_conversation_can_be_charged_and_nobody_writes_the_table_directly(db_url):
    seed_grant(db_url)
    svc = service(db_url)
    mine = svc.ask(OWNER, None, "hi", None, relationship=CLASS_1).conversation_id
    theirs = ledger(db_url, 0.0, owner=OWNER_B)
    usage = {"cost_usd": 1.0}
    with svc.database.session() as conn:
        store = svc.database.budget_store(conn, OWNER_A)
        assert not store.charge_failed_turn(OWNER, theirs, usage) and not store.charge_failed_turn(GRANTEE, mine, usage)
        assert store.charge_failed_turn(OWNER, mine, usage)
        assert store.conversation_spend(GRANTEE, mine) == 0  # a Grantee sees its own rows only
        for caller in (OWNER, GRANTEE):
            with pytest.raises(psycopg.errors.InsufficientPrivilege), as_caller(conn, caller):
                conn.execute("insert into twin.failed_turn (conversation_id, owner_id, usage) values (%s, %s, '{}')", [mine, OWNER_A])


def test_the_live_database_stops_a_statement_that_runs_too_long(db_url):
    with Database(db_url, statement_seconds=0.2).session() as conn, pytest.raises(psycopg.errors.QueryCanceled):
        conn.execute("select pg_sleep(5)")
    with Database(db_url).session() as conn:
        assert conn.execute("show statement_timeout").fetchone() == ("0",)  # imports and exports keep no limit
