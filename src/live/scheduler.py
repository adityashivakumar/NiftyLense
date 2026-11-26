"""NSE-session timing and bounded client polling policy."""

from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
OPEN_TIME = time(9, 15)
CLOSE_TIME = time(15, 30)


def market_session_state(now: datetime | None = None) -> dict:
    """Return NSE weekday/time state; exchange holidays require an official calendar."""
    local = (now or datetime.now(IST)).astimezone(IST)
    weekday = local.weekday() < 5
    open_now = weekday and OPEN_TIME <= local.time().replace(tzinfo=None) <= CLOSE_TIME
    return {
        "is_open": open_now,
        "as_of": local.isoformat(),
        "timezone": "Asia/Kolkata",
        "poll_interval_seconds": 60 if open_now else None,
        "hours": "09:15–15:30 IST, weekdays; public-holiday calendar is not integrated.",
    }


def validate_poll_interval(seconds: int) -> int:
    """Constrain polling interval to the requested 60–300 second range."""
    if not 60 <= seconds <= 300:
        raise ValueError("Poll interval must be between 60 and 300 seconds.")
    return seconds
