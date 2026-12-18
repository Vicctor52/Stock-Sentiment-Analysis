import pandas as pd

from finsent.nlp.relevance import relevance_mask

ALIASES = {
    "META": ["Meta", "Facebook"],
    "AAPL": ["Apple", "AAPL"],
    "DIS": ["Disney"],
}


def _news(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["ticker", "title", "description"])


def test_matches_company_in_title_or_description() -> None:
    news = _news(
        [
            ("DIS", "Disney earnings beat", ""),
            ("DIS", "Streaming results", "Shares of Disney rose"),
            ("DIS", "Poems on the Underground", "A London art project"),
        ]
    )

    assert relevance_mask(news, ALIASES).tolist() == [True, True, False]


def test_matching_is_case_sensitive_and_whole_word() -> None:
    news = _news(
        [
            ("META", "Meta loses challenge to European Commission", ""),
            ("META", "CVE-2026-1 stores metadata in the upload", ""),
            ("META", "A meta-analysis of sleep studies", ""),
            ("AAPL", "Why apple pie is hard to bake", ""),
            ("AAPL", "Apple's new iPhone", ""),
        ]
    )

    assert relevance_mask(news, ALIASES).tolist() == [True, False, False, False, True]


def test_tickers_without_aliases_are_kept() -> None:
    news = _news([("NVDA", "Anything at all", ""), ("DIS", "Anything at all", "")])

    assert relevance_mask(news, ALIASES).tolist() == [True, False]


def test_missing_text_columns_and_nulls_do_not_fail() -> None:
    news = pd.DataFrame({"ticker": ["AAPL", "AAPL"], "title": ["Apple", None]})

    assert relevance_mask(news, ALIASES).tolist() == [True, False]


def test_empty_frame_returns_empty_mask() -> None:
    news = pd.DataFrame(columns=["ticker", "title", "description"])

    assert relevance_mask(news, ALIASES).empty
