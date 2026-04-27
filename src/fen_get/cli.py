from __future__ import annotations

import typer
from rich.console import Console

from .clipboard import ClipboardError, read_clipboard_image, write_clipboard_text
from .pipeline import image_to_fen

app = typer.Typer(help="Read chessboard image from clipboard and copy FEN to clipboard.")
console = Console()


@app.command("from-clipboard")
def from_clipboard() -> None:
    """Parse clipboard image and write FEN back to clipboard."""
    try:
        image = read_clipboard_image()
    except ClipboardError as exc:
        console.print(f"[red]Clipboard error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    result = image_to_fen(image)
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


if __name__ == "__main__":
    app()
