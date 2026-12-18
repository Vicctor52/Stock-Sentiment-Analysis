import pandas as pd

from finsent.dashboard.summary import describe_joint_result


def _lead_lag() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["NVDA", "ALL", "ALL"],
            "lag": [0, 1, 0],
            "r": [0.5, -0.017, 0.2475],
            "ci_low": [0.2, -0.1256, 0.1685],
            "ci_high": [0.7, 0.0917, 0.3266],
            "adjusted_p": [0.01, 0.75, 0.0001],
            "n_obs": [40, 40, 41],
        }
    )


def test_describe_joint_result_covers_only_the_joint_rows_in_lag_order() -> None:
    lines = describe_joint_result(_lead_lag())

    assert len(lines) == 2
    assert lines[0].startswith("**Same session:** average rank correlation +0.25")
    assert "(95% interval +0.17 to +0.33) over 41 sessions" in lines[0]
    assert "different from zero after correcting" in lines[0]
    assert lines[1].startswith("**Return 1 session later:**")
    assert "-0.02" in lines[1]
    assert "not distinguishable from zero" in lines[1]


def test_describe_joint_result_is_empty_without_joint_rows() -> None:
    assert describe_joint_result(_lead_lag().iloc[:1]) == []
    assert describe_joint_result(pd.DataFrame()) == []
