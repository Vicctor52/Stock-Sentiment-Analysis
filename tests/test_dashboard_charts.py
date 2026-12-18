import pandas as pd

from finsent.dashboard.charts import (
    build_company_chart,
    build_correlation_heatmap,
    build_returns_chart,
    build_sentiment_chart,
)


def test_build_sentiment_chart_uses_padded_fixed_y_axis() -> None:
    frame = pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL", "NVDA", "NVDA"],
            "session_date": pd.to_datetime(
                ["2026-11-05", "2026-11-06", "2026-11-05", "2026-11-06"]
            ),
            "sentiment_index": [1.0, 0.4, -1.0, 0.2],
        }
    )

    figure = build_sentiment_chart(frame)

    assert list(figure.layout.yaxis.range) == [-1.1, 1.1]
    assert list(figure.layout.yaxis.tickvals) == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert len(figure.data) == 2


def test_build_returns_chart_starts_at_first_valid_return() -> None:
    first_return = pd.Timestamp("2026-11-19")
    last_return = pd.Timestamp("2026-11-20")
    frame = pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL", "AAPL"],
            "session_date": pd.to_datetime(["2026-11-16", first_return, last_return]),
            "log_return": [None, 0.02, -0.01],
        }
    )

    figure = build_returns_chart(frame)

    assert pd.Timestamp(figure.layout.xaxis.range[0]) == first_return
    assert pd.Timestamp(figure.layout.xaxis.range[1]) == last_return
    assert pd.to_datetime(figure.data[0].x).tolist() == [first_return, last_return]


def _lead_lag_frame() -> pd.DataFrame:
    rows = [
        ("NVDA", "pearson", 0, 0.40, 0.01),
        ("NVDA", "spearman", 0, 0.30, 0.01),
        ("NVDA", "spearman", 1, -0.10, 0.60),
        ("AAPL", "spearman", 0, 0.20, 0.50),
        ("ALL", "spearman", 0, 0.25, 0.001),
    ]
    return pd.DataFrame(
        [
            {
                "ticker": ticker,
                "source": "news",
                "method": method,
                "lag": lag,
                "r": r,
                "adjusted_p": adjusted_p,
                "n_obs": 40,
            }
            for ticker, method, lag, r, adjusted_p in rows
        ]
    )


def test_correlation_heatmap_puts_joint_result_first_and_stars_clear_results() -> None:
    figure = build_correlation_heatmap(_lead_lag_frame(), method="spearman", alpha=0.05)

    heatmap = figure.data[0]
    assert list(heatmap.y) == ["ALL", "AAPL", "NVDA"]
    assert list(heatmap.x) == ["Lag 0", "Lag 1"]
    assert [list(row) for row in heatmap.text] == [
        ["0.25*", ""],
        ["0.20", ""],
        ["0.30*", "-0.10"],
    ]


def test_correlation_heatmap_leaves_out_rows_computed_from_one_provider() -> None:
    split = _lead_lag_frame().query("ticker == 'ALL'").assign(source="news:finnhub", r=-0.9)

    figure = build_correlation_heatmap(pd.concat([_lead_lag_frame(), split]), method="spearman")

    assert [list(row) for row in figure.data[0].text][0] == ["0.25*", ""]


def test_correlation_heatmap_uses_only_the_chosen_method() -> None:
    figure = build_correlation_heatmap(_lead_lag_frame(), method="pearson")

    assert list(figure.data[0].y) == ["NVDA"]


def test_company_chart_has_a_sentiment_and_a_return_panel() -> None:
    sessions = pd.to_datetime(["2026-11-16", "2026-11-17", "2026-11-18"])
    sentiment = pd.DataFrame({"session_date": sessions[1:], "sentiment_index": [0.2, -0.4]})
    returns = pd.DataFrame({"session_date": sessions, "log_return": [None, 0.01, -0.02]})

    figure = build_company_chart(sentiment, returns)

    assert len(figure.data) == 2
    assert pd.to_datetime(figure.data[0].x).tolist() == sessions[1:].tolist()
    assert list(figure.data[1].y) == [0.01, -0.02]
    assert list(figure.data[1].marker.color) == ["#2a9d8f", "#d1495b"]
