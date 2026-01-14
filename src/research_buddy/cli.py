"""Research Buddy CLI - Main entry point."""

import json
import sys
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from research_buddy import __version__
from research_buddy.config import config
from research_buddy.doctor import run_doctor_checks


app = typer.Typer(
    name="research",
    help="Local-first CLI for automated deep-dive research with grounded citations.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)


# ============================================================================
# Doctor Command
# ============================================================================


@app.command()
def doctor(
    json_output: Annotated[
        bool, typer.Option("--json", help="Output results as JSON")
    ] = False,
) -> None:
    """Verify prerequisites and environment."""
    results = run_doctor_checks()

    if json_output:
        print(json.dumps(results, indent=2))
    else:
        table = Table(title="Research Buddy Doctor")
        table.add_column("Check", style="cyan")
        table.add_column("Status")
        table.add_column("Details")

        for check in results["checks"]:
            status = "[green]✓ PASS[/]" if check["passed"] else "[red]✗ FAIL[/]"
            table.add_row(check["name"], status, check.get("message", ""))

        console.print(table)

        if results["all_passed"]:
            console.print("\n[green]All checks passed![/]")
        else:
            console.print("\n[red]Some checks failed. See above for details.[/]")

    # Exit code per PRD: 0 = pass, 2 = fail
    sys.exit(0 if results["all_passed"] else 2)


# ============================================================================
# Query Command
# ============================================================================


@app.command()
def query(
    topic: Annotated[str, typer.Argument(help="Research topic to investigate")],
    max_results: Annotated[
        int, typer.Option("--max-results", "-n", help="Max search results")
    ] = 7,
    max_refinements: Annotated[
        int, typer.Option("--max-refinements", help="Max query refinement attempts")
    ] = 3,
    interactive: Annotated[
        bool, typer.Option("--interactive", "-i", help="Review URLs before scraping")
    ] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Output results as JSON")
    ] = False,
    session: Annotated[
        Optional[str], typer.Option("--session", "-s", help="Explicit session slug")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-scrape even if cached")
    ] = False,
    playwright: Annotated[
        bool, typer.Option("--playwright/--no-playwright", help="Enable Playwright fallback")
    ] = True,
) -> None:
    """Build or update a research session by topic."""
    from research_buddy.workflow import run_research_workflow

    result = run_research_workflow(
        topic=topic,
        max_results=max_results,
        max_refinements=max_refinements,
        interactive=interactive,
        session_slug=session,
        force=force,
        use_playwright=playwright,
    )

    if json_output:
        print(json.dumps(result, indent=2, default=str))
    else:
        console.print(f"\n[bold green]Research complete![/]")
        console.print(f"Session: [cyan]{result['topic_slug']}[/]")
        console.print(f"Sources scraped: {result['index_stats']['sources_scraped']}")
        console.print(f"Chunks created: {result['index_stats']['chunks_created']}")

        if result.get("summary"):
            console.print(f"\n[bold]Summary:[/]\n{result['summary']}")


# ============================================================================
# Ask Command
# ============================================================================


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question to ask")],
    session: Annotated[
        Optional[str], typer.Option("--session", "-s", help="Session to query")
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Output results as JSON (no streaming)")
    ] = False,
    top_vector: Annotated[
        int, typer.Option("--top-vector", help="Top N vector results")
    ] = 20,
    top_fts: Annotated[
        int, typer.Option("--top-fts", help="Top N FTS results")
    ] = 20,
) -> None:
    """Answer questions using session knowledge with strict citations."""
    from research_buddy.ask import ask_question

    result = ask_question(
        question=question,
        session_slug=session,
        top_vector=top_vector,
        top_fts=top_fts,
    )

    if json_output:
        print(json.dumps(result, indent=2, default=str))
    else:
        console.print(f"\n[bold]Answer:[/]\n{result['answer']}")

        if result.get("citations"):
            console.print("\n[bold]Citations:[/]")
            for cit in result["citations"]:
                console.print(f"  - [CIT:{cit['chunk_id']}] {cit['title']} ({cit['source_url']})")


# ============================================================================
# Session Management
# ============================================================================


session_app = typer.Typer(help="Manage research sessions")
app.add_typer(session_app, name="session")


@session_app.command("list")
def session_list(
    json_output: Annotated[
        bool, typer.Option("--json", help="Output as JSON")
    ] = False,
) -> None:
    """List all research sessions."""
    from research_buddy.session import list_sessions

    sessions = list_sessions()

    if json_output:
        print(json.dumps(sessions, indent=2, default=str))
    else:
        if not sessions:
            console.print("[yellow]No sessions found.[/]")
            return

        table = Table(title="Research Sessions")
        table.add_column("Topic", style="cyan")
        table.add_column("Sources")
        table.add_column("Chunks")
        table.add_column("Last Updated")

        for s in sessions:
            table.add_row(
                s["topic_slug"],
                str(s["source_count"]),
                str(s["chunk_count"]),
                s["last_updated"],
            )

        console.print(table)


@session_app.command("show")
def session_show(
    topic_slug: Annotated[str, typer.Argument(help="Session to show")],
    json_output: Annotated[
        bool, typer.Option("--json", help="Output as JSON")
    ] = False,
) -> None:
    """Show details of a session."""
    from research_buddy.session import get_session_details

    details = get_session_details(topic_slug)

    if json_output:
        print(json.dumps(details, indent=2, default=str))
    else:
        console.print(f"[bold]Session:[/] {details['topic_slug']}")
        console.print(f"Sources: {details['source_count']}")
        console.print(f"Chunks: {details['chunk_count']}")
        console.print(f"\n[bold]Artifacts:[/]")
        for artifact in details.get("artifacts", []):
            console.print(f"  - {artifact}")


@session_app.command("delete")
def session_delete(
    topic_slug: Annotated[str, typer.Argument(help="Session to delete")],
    force: Annotated[
        bool, typer.Option("--force", "-f", help="Skip confirmation")
    ] = False,
) -> None:
    """Delete a research session."""
    from research_buddy.session import delete_session

    if not force:
        confirm = typer.confirm(f"Delete session '{topic_slug}'?")
        if not confirm:
            raise typer.Abort()

    delete_session(topic_slug)
    console.print(f"[green]Session '{topic_slug}' deleted.[/]")


@session_app.command("export")
def session_export(
    topic_slug: Annotated[str, typer.Argument(help="Session to export")],
    output: Annotated[
        Optional[str], typer.Option("--output", "-o", help="Output zip path")
    ] = None,
) -> None:
    """Export a session as a zip archive."""
    from research_buddy.session import export_session

    zip_path = export_session(topic_slug, output)
    console.print(f"[green]Exported to: {zip_path}[/]")


@session_app.command("import")
def session_import(
    zip_path: Annotated[str, typer.Argument(help="Path to session zip")],
) -> None:
    """Import a session from a zip archive."""
    from research_buddy.session import import_session

    topic_slug = import_session(zip_path)
    console.print(f"[green]Imported session: {topic_slug}[/]")


# ============================================================================
# Version
# ============================================================================


def version_callback(value: bool) -> None:
    if value:
        print(f"research-buddy {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        Optional[bool],
        typer.Option("--version", "-v", callback=version_callback, is_eager=True),
    ] = None,
) -> None:
    """Research Buddy CLI."""
    pass


if __name__ == "__main__":
    app()
