"""
Pattern modules — each exposes a single function:

    detect(df: pd.DataFrame) -> Optional[Alert]

Add a new pattern by:
  1. Creating patterns/my_pattern.py with a detect() function
  2. Importing it in main.py's PATTERNS list
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd


@dataclass
class Alert:
    symbol: str
    pattern: str        # human-readable pattern name
    alert_type: str     # stage within the pattern
    direction: str      # LONG | SHORT
    price: float
    move_pct: float     # key % move that defines the pattern
    compression_pct: float
    candles: int
    wick_ratio: Optional[float]
    note: str
    # ── Trade levels (set by each pattern's detect()) ──────────────────────────
    stop_loss: Optional[float] = field(default=None)   # suggested SL price
    take_profit_1: Optional[float] = field(default=None)  # conservative TP
    take_profit_2: Optional[float] = field(default=None)  # full measured move TP
    invalidation: Optional[str] = field(default=None)  # what would cancel the setup


def fit_trendline(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Linear regression — returns (slope, intercept)."""
    coeffs = np.polyfit(x, y, 1)
    return float(coeffs[0]), float(coeffs[1])


def candle_parts(row) -> tuple[float, float, float, float, float]:
    """Returns (open, high, low, close, body_mid)."""
    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    return o, h, l, c, (o + c) / 2
