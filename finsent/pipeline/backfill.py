import exchange_calendars as xcals
import pandas as pd

from finsent.config import load_settings
from finsent.logging import get_logger
from finsent.pipeline.analyze import run_analysis
from finsent.pipeline.daily import _bootstrap_window, _latest_closed_session
from finsent.pipeline.ingest import run_ingestion
from finsent.pipeline.score import run_scoring

logger = get_logger(__name__)

# Finnhub's free plan lists about a year of company news.
MAX_BACKFILL_MONTHS = 12
_SLICE_DAYS = 30


def _slices(start: pd.Timestamp, end: pd.Timestamp, days: int) -> list[tuple[str, str]]:
    """Split ``[start, end)`` into consecutive windows of at most ``days`` days."""
    windows: list[tuple[str, str]] = []
    cursor = start
    while cursor < end:
        window_end = min(cursor + pd.Timedelta(days=days), end)
        windows.append((cursor.isoformat(), window_end.isoformat()))
        cursor = window_end
    return windows


def run_backfill(
    months: int,
    provider: str = "finnhub",
    now: pd.Timestamp | None = None,
) -> None:
    """Collect ``months`` of past news and prices, then score and analyze everything.

    The window ends at the latest closed NYSE session, like the daily run, and starts the given
    number of months earlier. News comes only from ``provider``, which must keep that much
    history. It is fetched in windows of about a month, newest first, and each one is scored as
    soon as it is stored, so an interruption leaves one block of recent history that is complete:
    scoring is also what removes the article text, which must not stay on disk. Running it again
    adds nothing that is already stored, and articles already scored are not scored again. The
    daily checkpoint is left alone.
    """
    if not 1 <= months <= MAX_BACKFILL_MONTHS:
        raise ValueError(f"months must be between 1 and {MAX_BACKFILL_MONTHS}.")

    settings = load_settings()
    calendar = xcals.get_calendar(settings.market_calendar)
    current_time = now if now is not None else pd.Timestamp.now(tz="UTC")
    target_session = _latest_closed_session(calendar, current_time.tz_convert("UTC"))
    first_day = target_session - pd.DateOffset(months=months)
    start_session, news_from, news_to, price_start, price_end = _bootstrap_window(
        calendar,
        target_session,
        (target_session - first_day).days + 1,
    )
    windows = _slices(pd.Timestamp(news_from), pd.Timestamp(news_to), _SLICE_DAYS)[::-1]
    logger.info(
        "Backfilling %d months from session %s through %s in %d windows, news from %s.",
        months,
        start_session.date(),
        target_session.date(),
        len(windows),
        provider,
    )

    for index, (window_from, window_to) in enumerate(windows, start=1):
        logger.info("Window %d of %d: %s up to %s.", index, len(windows), window_from, window_to)
        run_ingestion(
            news_from=window_from,
            news_to=window_to,
            price_start=price_start,
            price_end=price_end,
            strict=True,
            providers=[provider],
            fetch_price_history=index == 1,
        )
        run_scoring()

    run_analysis()
    logger.info("Backfill complete through %s.", target_session.date())
