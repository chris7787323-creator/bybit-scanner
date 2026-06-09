"""
Double Bottom (W pattern) — LONG bias
SL: below the second trough (- buffer)
TP1: 50% of trough height above neckline
TP2: 100% of trough height above neckline (classic measured move)
"""
from typing import Optional
import numpy as np
import pandas as pd
from patterns import Alert

MIN_CANDLES            = 20
MAX_CANDLES            = 70
MIN_DOWNTREND_PCT      = 8.0
TROUGH_TOLERANCE       = 0.04
MIN_TROUGH_SEP         = 5
MIN_PEAK_RISE          = 0.03
NECKLINE_BREAK_PCT     = 0.5
BREAKOUT_PCT           = 2.0
MAX_SECOND_TROUGH_DROP = 0.02
SL_BUFFER              = 0.003


def find_troughs(arr: np.ndarray, min_sep: int = 3) -> list[int]:
    troughs = []
    for i in range(1, len(arr) - 1):
        if arr[i] <= arr[i-1] and arr[i] <= arr[i+1]:
            if not troughs or (i - troughs[-1]) >= min_sep:
                troughs.append(i)
            elif arr[i] < arr[troughs[-1]]:
                troughs[-1] = i
    return troughs


def detect(df: pd.DataFrame) -> Optional[Alert]:
    best: Optional[Alert] = None
    priority = {"BREAKOUT": 3, "NECKLINE_BREAK": 2, "DOUBLE_BOTTOM": 1}

    for window in range(MIN_CANDLES, min(MAX_CANDLES + 1, len(df))):
        seg = df.iloc[-window:].copy().reset_index(drop=True)
        highs  = seg["high"].to_numpy()
        lows   = seg["low"].to_numpy()
        closes = seg["close"].to_numpy()

        troughs = find_troughs(lows, min_sep=MIN_TROUGH_SEP)
        if len(troughs) < 2:
            continue

        for ti in range(len(troughs) - 1, 0, -1):
            t2_idx = troughs[ti]
            t1_idx = troughs[ti - 1]
            t1 = lows[t1_idx]
            t2 = lows[t2_idx]

            if abs(t1 - t2) / min(t1, t2) > TROUGH_TOLERANCE:
                continue
            if t2 < t1 * (1 - MAX_SECOND_TROUGH_DROP):
                continue

            pre_high = highs[:t1_idx].max() if t1_idx > 0 else highs[0]
            downtrend_pct = (pre_high - t1) / pre_high * 100
            if downtrend_pct < MIN_DOWNTREND_PCT:
                continue

            peak_slice = highs[t1_idx:t2_idx + 1]
            if len(peak_slice) == 0:
                continue
            neckline = float(peak_slice.max())

            peak_rise = (neckline - max(t1, t2)) / max(t1, t2)
            if peak_rise < MIN_PEAK_RISE:
                continue

            price = float(closes[-1])
            trough_avg    = (t1 + t2) / 2
            trough_height = neckline - trough_avg
            pct_above_neck = (price - neckline) / neckline * 100
            second_higher = t2 > t1

            # ── Trade levels ───────────────────────────────────────────────────
            # SL: below the lower of the two troughs
            sl_price = min(t1, t2) * (1 - SL_BUFFER)

            # Measured move: trough height projected above neckline
            tp1 = neckline + trough_height * 0.5
            tp2 = neckline + trough_height * 1.0

            risk    = price - sl_price
            reward2 = tp2 - price
            rr2     = reward2 / risk if risk > 0 else 0

            invalidation = f"Close below second trough ({t2:.4f})"

            atype = "DOUBLE_BOTTOM"
            note  = (f"Two troughs ~{trough_avg:.4f} ({downtrend_pct:.1f}% downtrend), "
                     f"neckline {neckline:.4f}"
                     + (", 2nd trough higher ✓" if second_higher else ""))

            if pct_above_neck >= BREAKOUT_PCT:
                atype = "BREAKOUT"
                note  = f"Broke neckline {pct_above_neck:.1f}% above {neckline:.4f}"
            elif pct_above_neck >= NECKLINE_BREAK_PCT:
                atype = "NECKLINE_BREAK"
                note  = f"Neckline broken at {neckline:.4f}, {pct_above_neck:.1f}% above"

            candidate = Alert(
                symbol="", pattern="Double Bottom", alert_type=atype, direction="LONG",
                price=price, move_pct=downtrend_pct, compression_pct=peak_rise * 100,
                candles=window, wick_ratio=None, note=note,
                stop_loss=sl_price, take_profit_1=tp1, take_profit_2=tp2,
                invalidation=invalidation,
            )
            if best is None or priority[atype] > priority[best.alert_type]:
                best = candidate
            break

    return best
