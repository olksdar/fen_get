from __future__ import annotations

from io import BytesIO

import numpy as np
from AppKit import NSPasteboard, NSPasteboardTypePNG
from PIL import Image


class ClipboardError(RuntimeError):
    """Raised when clipboard content is invalid or unavailable."""


def read_clipboard_image() -> np.ndarray:
    pasteboard = NSPasteboard.generalPasteboard()
    data = pasteboard.dataForType_(NSPasteboardTypePNG)
    if data is None:
        raise ClipboardError("Clipboard does not contain PNG image data.")

    raw = bytes(data)
    pil_image = Image.open(BytesIO(raw)).convert("RGB")
    rgb = np.array(pil_image)
    return rgb[:, :, ::-1].copy()  # Convert RGB to BGR for OpenCV


def write_clipboard_text(text: str) -> None:
    pasteboard = NSPasteboard.generalPasteboard()
    pasteboard.clearContents()
    ok = pasteboard.setString_forType_(text, "public.utf8-plain-text")
    if not ok:
        raise ClipboardError("Failed to write FEN text to clipboard.")
