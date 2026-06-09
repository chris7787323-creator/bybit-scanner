"""
TEMPLATE — copy this to patterns/my_pattern.py and implement detect().

Pattern name: ???
Direction:    LONG | SHORT
Description:  One line describing what the pattern looks like.

Stages (from early → confirmed):
  MY_PATTERN    — pattern is forming
  MY_SIGNAL     — stronger confirmation
  MY_CONFIRMED  — fully confirmed / actionable
"""
from typing import Optional
import numpy as np
import pandas as pd
from patterns import Alert, fit_trendline

# ── Thresholds ─────────────────────────────────────────────────────────────────
MIN_CANDLES = 15
MAX_CANDLES = 60


def detect(df: pd.DataFrame) -> Optional[Alert]:
    """
    Analyse df (OHLCV, sorted oldest→newest) and return an Alert or None.
    df columns: timestamp, open, high, low, close, volume
    """
    best = None

    for window in range(MIN_CANDLES, min(MAX_CANDLES + 1, len(df))):
        seg = df.iloc[-window:].copy().reset_index(drop=True)
        x   = seg.index.to_numpy(dtype=float)

        # ── Your pattern logic here ────────────────────────────────────────────
        # Example: fit trendlines
        # slope_h, int_h = fit_trendline(x, seg["high"].to_numpy())
        # slope_l, int_l = fit_trendline(x, seg["low"].to_numpy())

        # ── Determine alert stage ──────────────────────────────────────────────
        last  = seg.iloc[-1]
        price = float(last["close"])

        atype = "MY_PATTERN"
        note  = f"Pattern detected over {window} candles"

        candidate = Alert(
            symbol="",                  # filled by main.py
            pattern="My Pattern",       # human-readable name
            alert_type=atype,
            direction="SHORT",          # or "LONG"
            price=price,
            move_pct=0.0,              # key % move
            compression_pct=0.0,
            candles=window,
            wick_ratio=None,
            note=note,
        )

        # Keep highest-priority candidate
        # (define your own priority dict or use a simple replace)
        if best is None:
            best = candidate

    return best
