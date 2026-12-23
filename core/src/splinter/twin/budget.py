"""The monthly cost ceiling and the model step-down (spec #65 S5, §9).

`Budget.spend` is the sum of `usage.cost_usd` over the Owner's turns, second candidates and failed turns (`twin.failed_turn`, what a
request that failed had already spent) in one UTC calendar month, read as
the caller (the store runs every statement under the caller's JWT). A month is the UTC calendar month of the
turn's `created_at`: UTC because the database clock is UTC and the Owner and friends may sit in different
zones; the month rolls over at 00:00 UTC on the 1st, and from that instant spend is zero again.

Levels, all from the Owner's config and read again on every turn (`config.BudgetSettings`):
  * spend >= step_down_at * ceiling -> generation uses the step-down model and the turn records `step_down`;
  * spend >= ceiling                 -> a Grantee gets the "can't chat right now" line (`AskService`); the Owner chats on;
  * each alert level crossed         -> one email per Owner, month and level (`alert`), however many turns race.
Fractions are compared at six decimals so 80% of $75 is exactly $60.00, not $59.999999999.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone

from ..store.budget import PostgresBudgetStore
from .caller import Caller
from .config import BudgetSettings
from .mail import Mailer
from .telemetry import log_event


def month_of(now: datetime) -> date:
    """The first day of `now`'s UTC calendar month."""
    u = now.astimezone(timezone.utc)
    return date(u.year, u.month, 1)


def month_bounds(month: date) -> tuple[datetime, datetime]:
    start = datetime(month.year, month.month, 1, tzinfo=timezone.utc)
    end = datetime(month.year + month.month // 12, month.month % 12 + 1, 1, tzinfo=timezone.utc)
    return start, end


def reached(spend: float, fraction: float, ceiling: float) -> bool:
    return round(spend, 6) >= round(fraction * ceiling, 6)


@dataclass(frozen=True)
class BudgetState:
    month: date
    spend: float
    ceiling: float
    step_down: bool  # spend has reached the step-down level
    paused: bool  # spend has reached the ceiling: Grantees wait

    @property
    def fraction(self) -> float:
        return self.spend / self.ceiling


class Budget:
    def __init__(self, store: PostgresBudgetStore, mailer: Mailer | None = None):
        self.store, self.mailer = store, mailer

    def spend(self, caller: Caller, month: date) -> float:
        """The Owner's Twin conversation spend in `month` (every caller's turns), in USD."""
        start, end = month_bounds(month)
        return self.store.month_spend(caller, start, end)

    def state(self, caller: Caller, now: datetime, settings: BudgetSettings) -> BudgetState:
        month = month_of(now)
        spend = self.spend(caller, month)
        return BudgetState(month, spend, settings.monthly_ceiling_usd,
                           step_down=reached(spend, settings.step_down_at, settings.monthly_ceiling_usd),
                           paused=reached(spend, 1.0, settings.monthly_ceiling_usd))

    def conversation_spend(self, caller: Caller, conversation_id: str) -> float:
        return self.store.conversation_spend(caller, conversation_id)

    def alert(self, caller: Caller, now: datetime, settings: BudgetSettings) -> list[int]:
        """Send the alert for every level the month's spend has reached and no mail has gone out for yet.
        Returns the levels this call sent. Idempotent under concurrent turns: the (Owner, month, level) row is
        claimed with an insert that only one caller wins, and only the winner sends. A send that fails gives
        the claim back so the next turn retries; it never fails the turn."""
        if self.mailer is None:
            return []
        month = month_of(now)
        spend = self.spend(caller, month)
        sent = []
        for level in sorted(settings.alert_levels):
            if not reached(spend, level, settings.monthly_ceiling_usd):
                continue
            pct = round(level * 100)
            if not self.store.claim_alert(caller, month, pct):
                continue
            try:
                self.mailer.send(to=settings.alert_email, subject=_subject(pct, month),
                                 text=_body(pct, month, spend, settings.monthly_ceiling_usd),
                                 idempotency_key=f"twin-budget-{caller.owner_id}-{month:%Y-%m}-{pct}")
            except Exception as e:  # noqa: BLE001 - a mail problem must not break a chat turn
                self.store.release_alert(caller, month, pct)
                log_event("budget_alert_failed", month=f"{month:%Y-%m}", level=pct, error=type(e).__name__)
                continue
            sent.append(pct)
            log_event("budget_alert_sent", month=f"{month:%Y-%m}", level=pct)
        return sent


def _subject(pct: int, month: date) -> str:
    return f"Twin conversation spend reached {pct}% of the ceiling ({month:%Y-%m})"


def _body(pct: int, month: date, spend: float, ceiling: float) -> str:
    return (f"Your Twin's conversation spend for {month:%Y-%m} (UTC) has reached {pct}% of the monthly ceiling: "
            f"${spend:.2f} of ${ceiling:.2f}.\n\n"
            "At the step-down level replies are generated by the cheaper model; at 100% friends are paused until the "
            "month rolls over or you raise the ceiling in your config (read on the next turn, no deploy).\n")
