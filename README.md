# fen-get

Local macOS CLI utility that reads a chessboard image from clipboard and writes FEN back to clipboard.

## Requirements

- macOS
- Python 3.11+
- Tesseract binary installed locally for OCR:
  - `brew install tesseract`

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

## Usage

1. Copy a chessboard image to your clipboard.
2. Run:

```bash
fen-get from-clipboard
```

3. Paste clipboard text where needed; it now contains the generated FEN string.

The command prints confidence values for board detection, orientation, and piece parsing.

## Shortcut Integration (Automator / Shortcuts)

### macOS Shortcuts

Create a shortcut with:
1. Action: **Run Shell Script**
2. Script:

```bash
cd /absolute/path/to/fen_get
source .venv/bin/activate
fen-get from-clipboard
```

Bind the shortcut to a global keyboard shortcut in System Settings.

### Automator Quick Action

Create a **Quick Action** with **Run Shell Script** and use the same script as above.
Assign a keyboard shortcut in Keyboard settings.

## Notes

- OCR failure falls back to default orientation (`white_bottom`) with a warning.
- Current piece recognition is heuristic and may need tuning per board theme.
- Output FEN currently defaults to `w - - 0 1` metadata.
