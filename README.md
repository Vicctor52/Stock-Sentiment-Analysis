# Financial Sentiment Lab

Does the tone of financial news say anything about how stocks move? This project
collects news and prices for 15 large US companies every trading day, scores each
article with [FinBERT](https://huggingface.co/ProsusAI/finbert), and tests whether
sentiment lines up with, or comes before, returns.

**[Live dashboard](https://financial-sentiment-lab.streamlit.app/)**

A GitHub Actions job runs on weekdays after the NYSE close, adds the new data to
this repository, and a [Streamlit dashboard](streamlit_app.py) reads it.

## What the data shows

At the time of writing, with about two months of data:

- **Same session: yes, a clear link.** On a day when a company's news is more
  positive than the others', its stock tends to do better than theirs the same day
  (rank correlation about +0.25, 95% interval roughly +0.17 to +0.33, over 41 sessions).
  This is expected: news often reports a move that already happened.
- **Next sessions: no evidence.** One session later the correlation is about -0.02
  and two sessions later about -0.07, and neither is distinguishable from zero.
- **Per company, nothing holds up well.** Three of the 45 company-and-lag cells pass
  the multiple-testing correction, and none of the Granger tests do. With a few dozen
  sessions per company, single cells are weak evidence.

In short, **sentiment does not predict next-day returns in this data**; it mostly
describes the day it is published. These are exploratory results on a short sample,
not investment advice. The dashboard always shows the current figures; the numbers
above will move as data accumulates.

## How the result is computed

Each session, companies are ranked by that day's sentiment and by their later return,
and the Spearman correlation between the two rankings is averaged over sessions, with
a t-test across sessions. Sentiment is first centred on each company's own average, so
a company that always has good press does not drive the result. Per-company lead-lag
correlations and Granger tests are also run, with false-discovery-rate correction.

Details that matter, and are easy to get wrong:

- News published after the NYSE close belongs to the next session.
- Lags are counted in trading sessions, not rows: a company can have sessions with no news.
- An article is kept for a company only if its title, description or content names it
  (for example `Meta`, `Instagram`; the list is in `config/settings.yaml`).
- Prices are re-downloaded from the first stored session on every run, so adjusted
  closes stay correct after splits and dividends.

```mermaid
flowchart LR
    Y[yfinance] --> ING[Ingestion]
    N[Currents API] --> ING
    ING --> REL[Relevance filter + NYSE sessions]
    REL --> NLP[FinBERT]
    NLP --> DS[(Daily sentiment)]
    ING --> PR[(Prices + returns)]
    DS --> AN[Lead-lag + Granger]
    PR --> AN
    AN --> DASH[Streamlit dashboard]
```

## Data and attribution

- **News:** [Currents API](https://currentsapi.services/), free plan. The tables in
  this repository keep each article's title, link, source and sentiment score, but
  **not the article text**: the text is read for scoring and then discarded.
- **News history:** [Finnhub](https://finnhub.io/), free plan, for the months before the daily
  collection started. As with Currents, only title, link, source and score are kept here.
- **Prices:** Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance),
  for research and personal use.
- **Model:** [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert).

Articles belong to their publishers; follow the links to read them.

## Run it

### Dashboard only

The processed data is in the repository, so the dashboard runs without API keys:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Full pipeline

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/) and a
[Currents](https://currentsapi.services/) API key.

```bash
uv venv --python 3.12
uv pip install -r requirements-pipeline.txt
cp .env.example .env   # add CURRENTS_API_KEY
uv run python -m finsent daily
```

`daily` ingests, scores and analyzes up to the latest closed session, and rewrites
`data/processed`. The first run downloads FinBERT. It spends API quota, so to try
changes, work on a copy of the data. The stages can also be run on their own:

```bash
uv run python -m finsent ingest
uv run python -m finsent score
uv run python -m finsent analyze
```

Tests and lint, as in CI:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Automated collection

The [daily workflow](.github/workflows/daily_pipeline.yml) runs on weekdays at
**22:30 UTC** and can be started by hand from the Actions tab. It commits the Parquet
tables and the checkpoint to `main`, which is how data persists between runners and how
a hosted dashboard stays current.

To run your own copy: bootstrap locally with `uv run python -m finsent daily`, commit
`data/processed` with `git add -f`, add `CURRENTS_API_KEY` under **Settings → Secrets
and variables → Actions**, and set **Workflow permissions** to read and write. The
workflow refuses to run without the bootstrap files.

## Adding history

The [backfill workflow](.github/workflows/backfill.yml) adds past months of news from
Finnhub, scores them and reruns the analysis. It is started by hand from the Actions tab
(first with `months` set to 1 to check the result), needs a `FINNHUB_API_KEY` repository
secret, and runs the same steps as `uv run python -m finsent backfill --months 6`.
Each month is scored as soon as it is stored, newest first, so an interrupted run keeps
what it finished and starting it again skips articles that are already scored.

The lead-lag tab of the dashboard repeats the joint result using only the articles of each
news provider, to show whether the result depends on where the news came from.

## News providers

Currents is the default. Its free plan allows 250 requests a day, 20 results per
request, a 7-day search span and 30 days of history, and cuts descriptions at 300
characters, so the pipeline splits busy windows in halves to avoid missing articles.
GNews can be selected with `ingestion.news_provider: gnews`. Tickers, aliases, model and
lags are in `config/settings.yaml` and `config/tickers.yaml`.

## Project structure

```text
finsent/
  ingestion/   news and price clients
  storage/     schemas and Parquet persistence
  nlp/         cleaning, relevance filter, FinBERT, daily aggregation
  analysis/    session alignment, returns, lead-lag, Granger
  pipeline/    stage orchestrators
  dashboard/   Streamlit application
config/        tickers and settings
tests/         unit and synthetic tests
```

## Environment variables

- `CURRENTS_API_KEY`: required with Currents.
- `GNEWS_API_KEY`: required with GNews.
- `HF_TOKEN`: optional, for model downloads.

Never commit `.env`. In GitHub Actions, use repository secrets.

## License

[MIT](LICENSE) for the code. News content is not included and remains with its publishers.
