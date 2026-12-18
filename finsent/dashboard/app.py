from pathlib import Path

import pandas as pd
import streamlit as st

from finsent.config import load_settings
from finsent.dashboard.charts import (
    build_company_chart,
    build_correlation_heatmap,
    build_returns_chart,
    build_sentiment_chart,
)
from finsent.dashboard.data import DashboardData, load_dashboard_data, load_recent_headlines
from finsent.dashboard.summary import describe_joint_result, joint_result_by_provider

_DEFAULT_OVERVIEW_TICKERS = 5


@st.cache_data(ttl=60, show_spinner=False)
def _cached_dashboard_data(processed_dir: str) -> DashboardData:
    """Load dashboard tables with Streamlit's short-lived data cache."""
    return load_dashboard_data(Path(processed_dir))


@st.cache_data(ttl=60, show_spinner=False)
def _cached_headlines(processed_dir: str, ticker: str) -> pd.DataFrame:
    """Load a ticker's latest scored articles with Streamlit's short-lived data cache."""
    return load_recent_headlines(Path(processed_dir), ticker)


def _overview(data: DashboardData, alpha: float) -> None:
    """Render the headline result, key figures and the sentiment and return charts."""
    sentiment = data.daily_sentiment.copy()
    returns = data.returns.copy()
    sentiment["session_date"] = pd.to_datetime(sentiment["session_date"])
    returns["session_date"] = pd.to_datetime(returns["session_date"])

    st.markdown(
        "Does the tone of financial news say anything about how stocks move? Each article "
        "about a company is scored with FinBERT, summarised per trading session, and compared "
        "with the stock's return."
    )

    findings = describe_joint_result(data.lead_lag, alpha)
    if findings:
        st.subheader("What the data shows so far")
        for line in findings:
            st.markdown(f"- {line}")
        st.caption(
            "Each session, the tickers are ranked by sentiment and by the later return; the "
            "numbers average that rank correlation over all sessions. Moving together on the "
            "same day does not show that sentiment drives returns: news is often written "
            "about a move that has already happened."
        )

    if sentiment.empty:
        st.info("The daily sentiment file contains no observations.")
        return

    latest = sentiment["session_date"].max()
    first, second, third, fourth = st.columns(4)
    first.metric("Articles analyzed", f"{int(sentiment['n_docs'].sum()):,}")
    second.metric("Tickers", sentiment["ticker"].nunique())
    third.metric("Sessions with news", sentiment["session_date"].nunique())
    fourth.metric("Latest session", f"{latest:%b %d}")

    by_articles = sentiment.groupby("ticker")["n_docs"].sum().sort_values(ascending=False)
    chosen = st.multiselect(
        "Tickers to compare",
        options=sorted(by_articles.index),
        default=list(by_articles.index[:_DEFAULT_OVERVIEW_TICKERS]),
    )
    if not chosen:
        st.info("Choose at least one ticker.")
        return

    st.subheader("Daily sentiment index")
    st.caption(
        "Positive minus negative articles, divided by all articles that session; "
        "from -1 (all negative) to +1 (all positive). Days without news have no point."
    )
    st.plotly_chart(build_sentiment_chart(sentiment[sentiment["ticker"].isin(chosen)]))

    chosen_returns = returns[returns["ticker"].isin(chosen)]
    if chosen_returns["log_return"].notna().any():
        st.subheader("Daily log returns")
        st.plotly_chart(build_returns_chart(chosen_returns))


def _company(data: DashboardData, processed_dir: Path) -> None:
    """Render one company's sentiment, returns and latest scored headlines."""
    tickers = sorted(set(data.daily_sentiment["ticker"].dropna()))
    if not tickers:
        st.info("No company has sentiment data yet.")
        return

    ticker = st.selectbox("Company", tickers)
    sentiment = data.daily_sentiment[data.daily_sentiment["ticker"] == ticker]
    returns = data.returns[data.returns["ticker"] == ticker]

    latest = sentiment.sort_values("session_date").iloc[-1]
    first, second, third = st.columns(3)
    first.metric("Articles analyzed", f"{int(sentiment['n_docs'].sum()):,}")
    second.metric("Latest sentiment", f"{latest['sentiment_index']:+.2f}")
    third.metric("Sessions with news", f"{len(sentiment)} of {returns['session_date'].nunique()}")

    st.plotly_chart(build_company_chart(sentiment, returns))

    st.subheader("Latest scored headlines")
    headlines = _cached_headlines(str(processed_dir), ticker)
    if headlines.empty:
        st.info("No headlines are available for this company.")
        return
    st.dataframe(
        headlines,
        hide_index=True,
        column_config={
            "published_utc": st.column_config.DatetimeColumn(
                "Published (UTC)", format="MMM D, HH:mm"
            ),
            "source_name": "Source",
            "title": "Headline",
            "url": st.column_config.LinkColumn("Link", display_text="open"),
            "label": "FinBERT label",
            "score": st.column_config.NumberColumn("Score", format="%+.2f"),
        },
    )


def _lead_lag(data: DashboardData, alpha: float) -> None:
    """Render the lead-lag heatmap and the full result table."""
    if data.lead_lag.empty:
        st.info("No lead-lag results are available yet.")
        return

    st.markdown(
        "Does today's sentiment line up with the return of the same session (lag 0), the next "
        "session (lag 1) or two sessions later (lag 2)? Blue means positive, red negative. "
        f"A star marks a result that stays below {alpha:.0%} after correcting for the number "
        "of tests run. `ALL` is the joint result for every ticker."
    )
    method = st.radio("Correlation", ["spearman", "pearson"], horizontal=True)
    st.plotly_chart(build_correlation_heatmap(data.lead_lag, method=method, alpha=alpha))
    st.caption(
        "With a few dozen sessions per ticker, single cells are weak evidence: expect a few "
        "stars by chance across 15 tickers."
    )
    by_provider = joint_result_by_provider(data.lead_lag)
    if not by_provider.empty:
        st.subheader("Same result by news source")
        st.caption(
            "The joint result again, using only the articles each provider supplied. If the "
            "sources agree, where the news came from does not explain the result."
        )
        st.dataframe(by_provider, hide_index=True)
    with st.expander("Full table"):
        st.dataframe(
            data.lead_lag.sort_values(["adjusted_p", "p_value"], na_position="last"),
            hide_index=True,
        )


def _granger(data: DashboardData) -> None:
    """Render the Granger test results."""
    if data.granger.empty:
        st.info("No Granger results are available yet.")
        return

    st.markdown(
        "The Granger test asks whether past sentiment helps predict a ticker's return beyond "
        "what its own past returns already explain. A low adjusted p-value (below 0.05) would "
        "suggest it does; the adjustment accounts for running many tests at once."
    )
    st.dataframe(
        data.granger.sort_values(["adjusted_p", "p_value"], na_position="last"),
        hide_index=True,
    )


def main() -> None:
    """Render the dashboard from the pipeline's processed analysis tables."""
    st.set_page_config(
        page_title="Financial Sentiment Lab",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.title("Financial Sentiment Lab")
    st.caption(
        "News sentiment and stock returns for 15 large US companies. "
        "Updated automatically on every NYSE trading day."
    )

    settings = load_settings()
    processed_dir = Path(settings.storage.processed_dir)
    if st.sidebar.button("Reload data"):
        _cached_dashboard_data.clear()
        _cached_headlines.clear()
    data = _cached_dashboard_data(str(processed_dir))
    alpha = settings.analysis.fdr_alpha

    if data.missing_tables:
        missing = ", ".join(f"`{table}.parquet`" for table in data.missing_tables)
        st.warning(
            f"Missing results: {missing}. Run `python -m finsent analyze` "
            "after completing the ingestion and scoring stages."
        )

    overview, company, lead_lag, granger = st.tabs(["Overview", "Company", "Lead-lag", "Granger"])
    with overview:
        _overview(data, alpha)
    with company:
        _company(data, processed_dir)
    with lead_lag:
        _lead_lag(data, alpha)
    with granger:
        _granger(data)

    st.divider()
    st.caption(
        "Exploratory project, not investment advice. News from the Currents API, prices from "
        "Yahoo Finance, sentiment from the FinBERT model."
    )
