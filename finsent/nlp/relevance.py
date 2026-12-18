import re

import pandas as pd

_TEXT_COLUMNS = ("title", "description", "content")


def relevance_mask(news: pd.DataFrame, aliases: dict[str, list[str]]) -> pd.Series:
    """Flag articles that name the company they were collected for.

    An article is relevant when its title, description or content contains one
    of the ticker's aliases as a whole word. Matching is case-sensitive, so
    ``Apple`` does not match ``apple`` and ``Meta`` does not match ``metadata``
    or ``meta-analysis``. Tickers without aliases are never filtered.

    Args:
        news: Frame with a ``ticker`` column and the article text columns.
        aliases: Mapping of ticker to the names that identify its company.

    Returns:
        A boolean series aligned with ``news``.
    """
    if news.empty:
        return pd.Series(dtype=bool, index=news.index)

    patterns = {
        ticker: re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)")
        for ticker, names in aliases.items()
        if names
    }
    text = news.reindex(columns=_TEXT_COLUMNS).astype("string").fillna("").agg(" ".join, axis=1)
    return pd.Series(
        [
            ticker not in patterns or patterns[ticker].search(article) is not None
            for ticker, article in zip(news["ticker"], text, strict=True)
        ],
        index=news.index,
        dtype=bool,
    )
