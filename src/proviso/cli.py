"""Command-line interface for Proviso."""

import typer

from proviso import __version__

app = typer.Typer(
    name="proviso",
    help="Proviso: AI claims advisor for Indian retail health insurance.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Proviso CLI."""


@app.command()
def version() -> None:
    """Print the installed Proviso version."""
    typer.echo(f"proviso {__version__}")
