from __future__ import annotations

import logging

import typer
from rich.console import Console

from .clipboard import ClipboardError, read_clipboard_image, write_clipboard_text
from .pipeline import image_to_fen

app = typer.Typer(help="Read chessboard image from clipboard and copy FEN to clipboard.")
console = Console()


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command("from-clipboard")
def from_clipboard(output_dir: str = typer.Option("out", help="Folder to dump 64 board squares for verification.")) -> None:
    """Parse clipboard image and write FEN back to clipboard."""
    _configure_logging()
    logging.getLogger(__name__).info("Starting clipboard-to-FEN command")

    try:
        image = read_clipboard_image()
    except ClipboardError as exc:
        console.print(f"[red]Clipboard error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    result = image_to_fen(image, output_dir=output_dir)
    try:
        write_clipboard_text(result.fen)
    except ClipboardError as exc:
        console.print(f"[red]Clipboard write error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    console.print(f"[green]FEN copied:[/green] {result.fen}")
    console.print(
        "confidence: "
        f"board={result.board_confidence:.2f}, "
        f"orientation={result.orientation_confidence:.2f}, "
        f"pieces={result.piece_confidence:.2f}"
    )
    if result.note:
        console.print(f"[yellow]{result.note}[/yellow]")
    if result.uncertain_squares:
        squares = ", ".join(result.uncertain_squares)
        console.print(f"[yellow]Uncertain squares:[/yellow] {squares}")
    console.print(f"[blue]Saved board regions to:[/blue] {output_dir}")


if __name__ == "__main__":
    app()
