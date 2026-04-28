# fen-get

Local macOS CLI that reads a chessboard image from the clipboard (or a file), detects the board, infers orientation, classifies pieces, and copies **FEN** back to the clipboard.

## Requirements

- macOS
- Python 3.11+
- Tesseract (for rank/file labels on the board image):

  ```bash
  brew install tesseract
  ```

## Install

### Option A: virtualenv

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Option B: pipx

```bash
pipx install .
```

### Tests (optional)

```bash
pip install -e ".[dev]"
pytest
```

## Usage

1. Copy a chessboard image to the clipboard (or use `--input-image`).
2. Run:

   ```bash
   fen-get from-clipboard
   ```

3. Paste clipboard content into your target app.

By default, clipboard output is a Chesser-style payload:

```text
fen: <detected fen>
boardStyle: brown
orientation: white|black
viewOnly: false
drawable: true
```

Use `--fen-only` for raw FEN-only output.

The command prints **confidence** for board detection, orientation, and piece parsing, and writes debug assets under `out/` by default (see options below).

### CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `--output-dir` | `out` | Directory for warped board, per-square PNGs, and annotated input. |
| `--input-image` | _(clipboard)_ | Read from a file path instead of the clipboard. |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. Use **DEBUG** for per-square piece-color logs (`PIECE_COLOR`). |
| `--save-initial-maps` | off | Export starter crops and averaged lightmaps from the **current** board into `--data-dir` (for building templates). |
| `--data-dir` | `data` | Where `lightmaps/` and optional `samples/` live (`data/` is gitignored). |
| `--shape-color-n` | `16` | Number of interior samples for **color** after the piece **shape** is chosen (queens use a higher minimum internally). |
| `--shape-brightness-threshold` | `128.0` | **Median** interior grayscale below this ⇒ black piece (lowercase FEN); else white. |
| `--side` | _(auto)_ | Force bottom side to `white` or `black`; skips automatic orientation OCR when provided. |
| `--fen-only` | off | Copy only raw FEN to clipboard (legacy output). |

Example with a file and verbose logs:

```bash
fen-get from-clipboard --input-image ./board.png --log-level DEBUG
```

## How it works (short)

1. **Board** — Detect mesh lines, warp to a square board, split into 64 cells (`a8` … `h1` order internally).
2. **Orientation** — Tesseract on edge labels; on failure, falls back to a default with a warning.
3. **Occupancy** — Center-patch texture decides empty vs piece.
4. **Piece type** — If `data/lightmaps/<P>_lightmap.png` files exist, each square’s **normalized difference-from-border** map is compared to templates (blend of mask IoU and intensity). On **equal score**, priority is **P, N, B, R, K, Q** then lowercase equivalents (**king before queen; queen last** in each color group).
5. **Piece color** — After type is known, samples are taken in a **deep-interior** mask (distance from silhouette edge) so thin crowns do not dominate; **median** brightness vs the threshold sets uppercase vs lowercase FEN.

Output FEN uses side-to-move from detected bottom color; castling/ep/halfmove fields are placeholders (`w - - 0 1` style) unless extended later.

## Building piece lightmaps

Once you have a clean initial position on the board:

```bash
fen-get from-clipboard --save-initial-maps --data-dir data
```

That writes averaged `*_lightmap.png` under `data/lightmaps/` (and sample crops under `data/samples/`). Re-run on **your** board style for better matches.

## Shortcut integration (Automator / Shortcuts)

### macOS Shortcuts

1. Action: **Run Shell Script**
2. Script:

   ```bash
   cd /absolute/path/to/fen_get
   source .venv/bin/activate
   fen-get from-clipboard
   ```

Bind a global shortcut in **System Settings → Keyboard → Keyboard Shortcuts**.

### Automator Quick Action

Create a **Quick Action** with **Run Shell Script** using the same script, then assign a shortcut under Keyboard settings.

## Notes

- Piece confidence is an average over **all 64 squares**; empty squares use a high “confidently flat” score so the headline number is not dragged down by low texture alone.
- Recognition quality depends on lighting, piece set, and theme; tune `--shape-brightness-threshold` and templates if needed.
- `fixtures/` holds test images; see `fixtures/README.md` for conventions.
