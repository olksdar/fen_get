from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import cv2
import typer
from rich.console import Console

from .clipboard import ClipboardError, read_clipboard_image, write_clipboard_text
from .models import Orientation
from .pipeline import image_to_fen

app = typer.Typer(help="Read chessboard image from clipboard and copy FEN to clipboard.")
console = Console()


def _configure_logging(log_level: str = "INFO") -> None:
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _format_chesser_payload(fen: str, orientation: Orientation) -> str:
    orient = "white" if orientation == Orientation.WHITE_BOTTOM else "black"
    return "```chesser\n" + "\n".join(
        [
            f"fen: {fen}",
            "boardStyle: brown",
            f"orientation: {orient}",
            "viewOnly: false",
            "drawable: true",
        ]
    ) + "\n```"


@app.command("from-clipboard")
def from_clipboard(
    output_dir: str = typer.Option("out", help="Folder to dump 64 board squares for verification."),
    input_image: str | None = typer.Option(
        None,
        "--input-image",
        help="Optional path to image file; bypasses clipboard image input.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level: DEBUG, INFO, WARNING, ERROR.",
    ),
    save_initial_maps: bool = typer.Option(
        False,
        "--save-initial-maps",
        help="Save initial-position piece crops and light maps for template building.",
    ),
    data_dir: str = typer.Option(
        "data",
        "--data-dir",
        help="Folder where piece dataset/light maps are written.",
    ),
    shape_color_n: int = typer.Option(
        16,
        "--shape-color-n",
        help="Interior sample count for brightness-based piece color (after shape match).",
    ),
    shape_brightness_threshold: float = typer.Option(
        128.0,
        "--shape-brightness-threshold",
        help="Mean sample brightness below this => black piece; else white (0-255).",
    ),
    side: Literal["white", "black"] | None = typer.Option(
        None,
        "--side",
        help="Force side at bottom: white or black. If omitted, orientation is automatic.",
    ),
    fen_only: bool = typer.Option(
        False,
        "--fen-only",
        help="Copy only raw FEN to clipboard (legacy behavior).",
    ),
) -> None:
    """Parse image (clipboard by default) and write FEN back to clipboard."""
    _configure_logging(log_level=log_level)
    logging.getLogger(__name__).info("Starting clipboard-to-FEN command")

    if input_image:
        path = Path(input_image).expanduser().resolve()
        image = cv2.imread(str(path))
        if image is None:
            console.print(f"[red]Input image error:[/red] could not read file: {path}")
            raise typer.Exit(code=2)
        logging.getLogger(__name__).info("Using image file input: %s", path)
    else:
        try:
            image = read_clipboard_image()
        except ClipboardError as exc:
            console.print(f"[red]Clipboard error:[/red] {exc}")
            raise typer.Exit(code=2) from exc

    result = image_to_fen(
        image,
        output_dir=output_dir,
        save_initial_maps=save_initial_maps,
        data_dir=data_dir,
        shape_color_n=shape_color_n,
        shape_brightness_threshold=shape_brightness_threshold,
        force_side=side,
    )
    clipboard_text = result.fen if fen_only else _format_chesser_payload(result.fen, result.orientation)
    try:
        write_clipboard_text(clipboard_text)
    except ClipboardError as exc:
        console.print(f"[red]Clipboard write error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    if fen_only:
        console.print(f"[green]FEN copied:[/green] {result.fen}")
    else:
        console.print("[green]Chesser payload copied[/green]")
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
    if save_initial_maps:
        console.print(f"[blue]Saved initial piece dataset to:[/blue] {data_dir}")


if __name__ == "__main__":
    app()
