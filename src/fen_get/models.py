from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class Orientation(str, Enum):
    WHITE_BOTTOM = "white_bottom"
    BLACK_BOTTOM = "black_bottom"


@dataclass
class BoardDetection:
    warped_board: np.ndarray
    corners: np.ndarray
    confidence: float
    x_lines: list[int] | None = None
    y_lines: list[int] | None = None


@dataclass
class BoardBoundary:
    x: int
    y: int
    width: int
    height: int
    confidence: float


@dataclass
class OcrHint:
    text: str
    x: float
    y: float
    confidence: float


@dataclass
class OrientationDecision:
    orientation: Orientation
    confidence: float
    reason: str


@dataclass
class FenResult:
    fen: str
    orientation: Orientation
    board_confidence: float
    orientation_confidence: float
    piece_confidence: float
    uncertain_squares: list[str]
    note: Optional[str] = None
