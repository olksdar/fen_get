from __future__ import annotations

LOG_TAG_WIDTH = 22


def log_tag(tag: str) -> str:
    """Return a dot-padded tag with a stable visual width."""
    clean = tag.strip().upper()
    dots = "." * max(1, LOG_TAG_WIDTH - len(clean))
    return f"{clean}{dots}"
