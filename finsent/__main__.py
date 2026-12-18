import typer
from dotenv import load_dotenv

from finsent.pipeline.analyze import run_analysis
from finsent.pipeline.backfill import MAX_BACKFILL_MONTHS, run_backfill
from finsent.pipeline.daily import run_daily_pipeline
from finsent.pipeline.ingest import run_ingestion
from finsent.pipeline.score import run_scoring

load_dotenv()

app = typer.Typer(help="Financial Sentiment Lab pipeline.")


@app.command()
def ingest() -> None:
    """Run the ingestion stage."""
    run_ingestion()


@app.command()
def score() -> None:
    """Run the sentiment scoring stage."""
    run_scoring()


@app.command()
def analyze() -> None:
    """Run the analysis stage."""
    run_analysis()


@app.command()
def daily() -> None:
    """Run the incremental pipeline through the latest completed market session."""
    run_daily_pipeline()


@app.command()
def backfill(
    months: int = typer.Option(6, min=1, max=MAX_BACKFILL_MONTHS, help="Months of history to add."),
) -> None:
    """Add past news from Finnhub, then score and analyze all the data."""
    run_backfill(months)


if __name__ == "__main__":
    app()
