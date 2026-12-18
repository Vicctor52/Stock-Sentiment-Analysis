import pandas as pd


def _lag_label(lag: int) -> str:
    if lag == 0:
        return "Same session"
    return f"Return {lag} session{'s' if lag > 1 else ''} later"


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

    joint = lead_lag[lead_lag["ticker"] == "ALL"].sort_values("lag")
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
