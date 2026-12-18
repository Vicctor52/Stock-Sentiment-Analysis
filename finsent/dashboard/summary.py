import pandas as pd


def _lag_label(lag: int) -> str:
    if lag == 0:
        return "Same session"
    return f"Return {lag} session{'s' if lag > 1 else ''} later"


def _all_news(lead_lag: pd.DataFrame) -> pd.Series:
    """Select the rows computed from every article, not from one provider's."""
    if "source" not in lead_lag.columns:
        return pd.Series(True, index=lead_lag.index)
    return lead_lag["source"] == "news"


def describe_joint_result(lead_lag: pd.DataFrame, alpha: float = 0.05) -> list[str]:
    """Describe the all-ticker lead-lag result in plain sentences, one per lag.

    Args:
        lead_lag: Lead-lag table; the rows for ``ticker == "ALL"`` are described.
        alpha: Level below which an adjusted p-value counts as a clear result.

    Returns:
        One line per lag, or an empty list when the table has no joint result.
    """
    if lead_lag.empty or "ticker" not in lead_lag.columns:
        return []

    joint = lead_lag[(lead_lag["ticker"] == "ALL") & _all_news(lead_lag)].sort_values("lag")
    lines = []
    for row in joint.itertuples(index=False):
        verdict = (
            "different from zero after correcting for multiple tests"
            if row.adjusted_p < alpha
            else "not distinguishable from zero"
        )
        lines.append(
            f"**{_lag_label(int(row.lag))}:** average rank correlation {row.r:+.2f} "
            f"(95% interval {row.ci_low:+.2f} to {row.ci_high:+.2f}) over {int(row.n_obs)} "
            f"sessions, {verdict}."
        )
    return lines


def joint_result_by_provider(lead_lag: pd.DataFrame) -> pd.DataFrame:
    """Tabulate the all-ticker result computed from each news provider's articles alone.

    Args:
        lead_lag: Lead-lag table; rows with ``ticker == "ALL"`` and a ``news:<provider>`` source.

    Returns:
        One row per provider and lag, or an empty frame when no provider split exists.
    """
    columns = ["News source", "When", "Correlation", "95% interval", "Sessions"]
    if lead_lag.empty or not {"ticker", "source"} <= set(lead_lag.columns):
        return pd.DataFrame(columns=columns)

    split = lead_lag[
        (lead_lag["ticker"] == "ALL") & lead_lag["source"].str.startswith("news:", na=False)
    ].sort_values(["source", "lag"])
    return pd.DataFrame(
        {
            "News source": split["source"].str.removeprefix("news:").str.capitalize(),
            "When": [_lag_label(int(lag)) for lag in split["lag"]],
            "Correlation": split["r"].map("{:+.2f}".format),
            "95% interval": [
                f"{low:+.2f} to {high:+.2f}"
                for low, high in zip(split["ci_low"], split["ci_high"], strict=True)
            ],
            "Sessions": split["n_obs"].astype(int),
        }
    ).reset_index(drop=True)
