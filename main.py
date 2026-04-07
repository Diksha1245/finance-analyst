#!/usr/bin/env python3
# main.py  — CLI entrypoint
"""
Run the financial analyst from the terminal.

Usage:
    python main.py AAPL "Should I buy Apple this week?"
    python main.py TSLA "Is Tesla risky right now?"
    python main.py --server          # start the API server
"""

import sys
import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

app_cli = typer.Typer(add_completion=False)
console = Console()


@app_cli.command()
def analyze(
    ticker: str   = typer.Argument(..., help="Stock ticker, e.g. AAPL"),
    question: str = typer.Argument(
        default="Should I buy or sell this stock right now?",
        help="Your investment question",
    ),
):
    """Run the full AI financial analysis pipeline."""
    from agents.graph import run_analysis

    console.print(f"\n[bold cyan]🔍 Analysing {ticker.upper()}…[/bold cyan]\n")

    state = run_analysis(ticker=ticker, question=question)

    # Print report
    console.print(Panel(
        state.get("final_report", "No report generated."),
        title=f"[bold green]📊 {ticker.upper()} — Research Report[/bold green]",
        border_style="green",
        padding=(1, 2),
    ))

    # Print metadata
    if state.get("errors"):
        console.print(f"\n[yellow]⚠ Warnings:[/yellow] {state['errors']}")

    console.print(f"\n[dim]Steps completed: {', '.join(state.get('steps_completed', []))}[/dim]")


@app_cli.command()
def server():
    """Start the FastAPI server."""
    import uvicorn
    from config.settings import settings
    console.print(f"[bold green]🚀 Starting server at http://{settings.API_HOST}:{settings.API_PORT}[/bold green]")
    uvicorn.run("api.main:app", host=settings.API_HOST, port=settings.API_PORT, reload=True)


@app_cli.command()
def build_index():
    """Build the RAG FAISS index from downloaded SEC filings."""
    from rag.indexer import build_index as _build
    console.print("[cyan]Building RAG index…[/cyan]")
    _build()


if __name__ == "__main__":
    # If first arg looks like a ticker (not a subcommand), inject "analyze"
    import sys
    subcommands = {"analyze", "server", "build-index", "build_index"}
    if len(sys.argv) > 1 and sys.argv[1] not in subcommands and not sys.argv[1].startswith("-"):
        sys.argv.insert(1, "analyze")
    app_cli()