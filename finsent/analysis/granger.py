import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from finsent.analysis.stats import adjust_pvalues
from finsent.logging import get_logger
from finsent.storage.schemas import GRANGER_COLUMNS

logger = get_logger(__name__)


def _sentiment_f_test(group: pd.DataFrame, lag: int) -> tuple[float, float, int] | None:
    """Test whether lagged sentiment adds to a regression of returns on lagged returns.

    The lags are shifts over the rows of ``group``, which must hold one row per
    trading session. Sessions with a missing value drop out of the regression
    instead of shifting the lags that follow them.

    Returns:
        The F statistic, its p-value and the observations used, or ``None`` when
        there are too few observations or the fit is degenerate.
    """
    returns = group["log_return"]
    sentiment = group["sentiment_index"]
    columns = {"y": returns}
    for step in range(1, lag + 1):
        columns[f"y{step}"] = returns.shift(step)
        columns[f"x{step}"] = sentiment.shift(step)
    sample = pd.DataFrame(columns).dropna()
    if len(sample) <= 3 * lag + 1:
        return None

    own_lags = [f"y{step}" for step in range(1, lag + 1)]
    all_lags = own_lags + [f"x{step}" for step in range(1, lag + 1)]
    restricted = OLS(sample["y"], add_constant(sample[own_lags])).fit()
    full = OLS(sample["y"], add_constant(sample[all_lags])).fit()
    statistic, p_value, _ = full.compare_f_test(restricted)
    if not (np.isfinite(statistic) and np.isfinite(p_value)):
        return None
    return float(statistic), float(p_value), len(sample)


def granger_causality(
    features: pd.DataFrame,
    maxlag: int = 5,
    min_observations: int = 5,
    fdr_alpha: float = 0.05,
) -> pd.DataFrame:
    """Run Granger causality tests for sentiment causing returns.

    Args:
        features: Aligned frame with ticker, session date, sentiment, and return
            columns, holding one row per trading session and ticker. Sessions
            without news carry a missing sentiment value.
        maxlag: Maximum lag order to test.
        min_observations: Minimum sessions with both a return and a sentiment
            value required per ticker.
        fdr_alpha: False discovery rate level for p-value adjustment.

    Returns:
        A frame with test statistics and p-values for each relationship.
    """
    if maxlag < 1:
        raise ValueError("maxlag must be a positive integer.")
    if features.empty:
        return pd.DataFrame(columns=GRANGER_COLUMNS)

    required = {"ticker", "session_date", "sentiment_index", "log_return"}
    missing = required - set(features.columns)
    if missing:
        raise KeyError(f"Missing columns for Granger analysis: {sorted(missing)}")

    frame = features.copy()
    if "source" not in frame.columns:
        frame["source"] = "news"
    frame["session_date"] = pd.to_datetime(frame["session_date"])
    frame = frame.sort_values(["ticker", "source", "session_date"]).reset_index(drop=True)

    rows: list[dict[str, object]] = []
    for (ticker, source), group in frame.groupby(["ticker", "source"], sort=False):
        observations = len(group[["log_return", "sentiment_index"]].dropna())
        if observations < min_observations:
            continue
        if observations <= 3 * maxlag + 1:
            logger.warning(
                "Skipping Granger test for %s/%s: %d observations are insufficient for maxlag=%d.",
                ticker,
                source,
                observations,
                maxlag,
            )
            continue

        for lag in range(1, maxlag + 1):
            try:
                test = _sentiment_f_test(group, lag)
            except Exception as exc:
                logger.warning("Skipping Granger test for %s/%s: %s", ticker, source, exc)
                continue
            if test is None:
                logger.warning(
                    "Skipping Granger test for %s/%s at lag %d: too few observations.",
                    ticker,
                    source,
                    lag,
                )
                continue

            statistic, p_value, n_obs = test
            rows.append(
                {
                    "ticker": ticker,
                    "source": source,
                    "maxlag": maxlag,
                    "lag": lag,
                    "test": "ssr_ftest",
                    "statistic": statistic,
                    "p_value": p_value,
                    "adjusted_p": float("nan"),
                    "n_obs": n_obs,
                }
            )

    if not rows:
        return pd.DataFrame(columns=GRANGER_COLUMNS)

    results = pd.DataFrame(rows, columns=GRANGER_COLUMNS)
    results["adjusted_p"] = adjust_pvalues(results["p_value"].tolist(), alpha=fdr_alpha)
    return results.sort_values(["ticker", "source", "maxlag", "lag", "test"]).reset_index(drop=True)
