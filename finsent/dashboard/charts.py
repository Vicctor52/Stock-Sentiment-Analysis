from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_sentiment_chart(frame: pd.DataFrame) -> go.Figure:
    """Build a sentiment line chart with a fixed, padded y-axis."""
    data = frame.copy()
    data["session_date"] = pd.to_datetime(data["session_date"])
    data = data.sort_values("session_date")

    figure = px.line(
        data,
        x="session_date",
        y="sentiment_index",
        color="ticker",
        labels={
            "session_date": "Session",
            "sentiment_index": "Sentiment index",
            "ticker": "Ticker",
        },
    )
    figure.update_yaxes(
        range=[-1.1, 1.1],
        tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0],
        zeroline=True,
        zerolinecolor="rgba(128, 128, 128, 0.45)",
        zerolinewidth=1,
    )
    figure.update_xaxes(title_text="Session")
    figure.update_layout(
        hovermode="x unified",
        legend={"title": {"text": ""}, "orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
    )
    return figure


def build_returns_chart(frame: pd.DataFrame) -> go.Figure:
    """Build a returns chart whose date range starts at the first valid return."""
    data = frame.dropna(subset=["log_return"]).copy()
    data["session_date"] = pd.to_datetime(data["session_date"])
    data = data.sort_values("session_date")

    figure = px.line(
        data,
        x="session_date",
        y="log_return",
        color="ticker",
        labels={
            "session_date": "Session",
            "log_return": "Log return",
            "ticker": "Ticker",
        },
    )
    if not data.empty:
        figure.update_xaxes(
            range=[data["session_date"].min(), data["session_date"].max()],
            title_text="Session",
        )
    figure.update_layout(
        hovermode="x unified",
        legend={"title": {"text": ""}, "orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
    )
    return figure


def build_correlation_heatmap(
    lead_lag: pd.DataFrame,
    method: str = "spearman",
    alpha: float = 0.05,
) -> go.Figure:
    """Build a heatmap of lead-lag correlations by ticker and lag.

    The joint result (``ALL``) comes first. A cell is starred when its adjusted
    p-value is below ``alpha``.
    """
    data = lead_lag[lead_lag["method"] == method]
    if "source" in data.columns:
        # Rows computed from the articles of one provider are shown separately.
        data = data[data["source"] == "news"]
    values = data.pivot_table(index="ticker", columns="lag", values="r", aggfunc="first")
    adjusted = data.pivot_table(index="ticker", columns="lag", values="adjusted_p", aggfunc="first")
    observations = data.pivot_table(index="ticker", columns="lag", values="n_obs", aggfunc="first")

    tickers = (["ALL"] if "ALL" in values.index else []) + sorted(
        ticker for ticker in values.index if ticker != "ALL"
    )
    values = values.reindex(tickers)
    adjusted = adjusted.reindex(index=tickers, columns=values.columns)
    observations = observations.reindex(index=tickers, columns=values.columns)

    labels = [
        [
            ""
            if pd.isna(value)
            else f"{value:.2f}{'*' if adjusted.iloc[row, column] < alpha else ''}"
            for column, value in enumerate(values.iloc[row])
        ]
        for row in range(len(values))
    ]
    limit = max(0.5, float(values.abs().max().max())) if not values.empty else 0.5

    figure = go.Figure(
        go.Heatmap(
            z=values.to_numpy(),
            x=[f"Lag {lag}" for lag in values.columns],
            y=tickers,
            text=labels,
            texttemplate="%{text}",
            colorscale="RdBu",
            zmid=0,
            zmin=-limit,
            zmax=limit,
            customdata=observations.to_numpy(),
            hovertemplate=(
                "%{y}, %{x}<br>correlation %{z:.2f}<br>%{customdata} observations<extra></extra>"
            ),
            colorbar={"title": "Correlation", "thickness": 12},
        )
    )
    figure.update_yaxes(autorange="reversed", type="category")
    figure.update_xaxes(type="category", side="top")
    figure.update_layout(
        height=120 + 30 * len(tickers),
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
    )
    return figure


def build_company_chart(sentiment: pd.DataFrame, returns: pd.DataFrame) -> go.Figure:
    """Build stacked sentiment and return panels for one company, sharing the session axis."""
    sentiment = sentiment.copy()
    sentiment["session_date"] = pd.to_datetime(sentiment["session_date"])
    sentiment = sentiment.sort_values("session_date")
    returns = returns.dropna(subset=["log_return"]).copy()
    returns["session_date"] = pd.to_datetime(returns["session_date"])
    returns = returns.sort_values("session_date")

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.45],
        vertical_spacing=0.1,
        subplot_titles=("Daily sentiment index", "Daily log return"),
    )
    figure.add_trace(
        go.Scatter(
            x=sentiment["session_date"],
            y=sentiment["sentiment_index"],
            mode="lines+markers",
            name="Sentiment index",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=returns["session_date"],
            y=returns["log_return"],
            name="Log return",
            marker_color=[
                "#2a9d8f" if value >= 0 else "#d1495b" for value in returns["log_return"]
            ],
        ),
        row=2,
        col=1,
    )
    figure.update_yaxes(range=[-1.1, 1.1], zeroline=True, row=1, col=1)
    figure.update_yaxes(zeroline=True, tickformat=".1%", row=2, col=1)
    figure.update_layout(
        hovermode="x unified",
        showlegend=False,
        height=520,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
    )
    return figure
