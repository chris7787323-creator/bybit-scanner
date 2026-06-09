"""
Double Top (M pattern) — SHORT bias
SL: above the second peak (+ buffer)
TP1: 50% of peak height below neckline
TP2: 100% of peak height below neckline (classic measured move)
"""
from typing import Optional
import numpy as np
import pandas as pd
from patterns import Alert

MIN_CANDLES          = 20
MAX_CANDLES          = 70
MIN_UPTREND_PCT      = 8.0
PEAK_TOLERANCE       = 0.04
MIN_PEAK_SEPARATION  = 5
MIN_VALLEY_DIP       = 0.03
NECKLINE_BREAK_PCT   = 0.5
BREAKDOWN_PCT        = 2.0
MAX_SECOND_PEAK_RISE = 0.02
SL_BUFFER            = 0.003


def find_peaks(arr: np.ndarray, min_sep: int = 3) -> list[int]:
    peaks = []
    for i in range(1, len(arr) - 1):
        if arr[i] >= arr[i-1] and arr[i] >= arr[i+1]:
            if not peaks or (i - peaks[-1]) >= min_sep:
                peaks.append(i)
            elif arr[i] > arr[peaks[-1]]:
                peaks[-1] = i
    return peaks


def detect(df: pd.DataFrame) -> Optional[Alert]:
    best: Optional[Alert] = None
    priority = {"BREAKDOWN": 3, "NECKLINE_BREAK": 2, "DOUBLE_TOP": 1}

    for window in range(MIN_CANDLES, min(MAX_CANDLES + 1, len(df))):
        seg = df.iloc[-window:].copy().reset_index(drop=True)
        highs  = seg["high"].to_numpy()
        lows   = seg["low"].to_numpy()
        closes = seg["close"].to_numpy()

        peaks = find_peaks(highs, min_sep=MIN_PEAK_SEPARATION)
        if len(peaks) < 2:
            continue

        for pi in range(len(peaks) - 1, 0, -1):
            p2_idx = peaks[pi]
            p1_idx = peaks[pi - 1]
            p1 = highs[p1_idx]
            p2 = highs[p2_idx]

            if abs(p1 - p2) / max(p1, p2) > PEAK_TOLERANCE:
                continue
            if p2 > p1 * (1 + MAX_SECOND_PEAK_RISE):
                continue

            pre_low = lows[:p1_idx].min() if p1_idx > 0 else lows[0]
            uptrend_pct = (p1 - pre_low) / pre_low * 100
            if uptrend_pct < MIN_UPTREND_PCT:
                continue

            valley_slice = lows[p1_idx:p2_idx + 1]
            if len(valley_slice) == 0:
                continue
            neckline = float(valley_slice.min())

            valley_dip = (min(p1, p2) - neckline) / min(p1, p2)
            if valley_dip < MIN_VALLEY_DIP:
                continue

            price = float(closes[-1])
            peak_avg      = (p1 + p2) / 2
            peak_height   = peak_avg - neckline
            pct_below_neck = (neckline - price) / neckline * 100
            second_lower  = p2 < p1

            # ── Trade levels ───────────────────────────────────────────────────
            # SL: above the higher of the two peaks
            sl_price = max(p1, p2) * (1 + SL_BUFFER)

            # Measured move: peak height projected below neckline
            tp1 = neckline - peak_height * 0.5
            tp2 = neckline - peak_height * 1.0

            risk    = sl_price - price
            reward2 = price - tp2
            rr2     = reward2 / risk if risk > 0 else 0

            invalidation = f"Close above second peak ({p2:.4f})"

            atype = "DOUBLE_TOP"
            note  = (f"Two peaks ~{peak_avg:.4f} ({uptrend_pct:.1f}% uptrend), "
                     f"neckline {neckline:.4f}"
                     + (", 2nd peak lower ✓" if second_lower else ""))

            if pct_below_neck >= BREAKDOWN_PCT:
                atype = "BREAKDOWN"
                note  = (f"Broke neckline {pct_below_neck:.1f}% below {neckline:.4f}")
            elif pct_below_neck >= NECKLINE_BREAK_PCT:
                atype = "NECKLINE_BREAK"
                note  = f"Neckline broken at {neckline:.4f}, {pct_below_neck:.1f}% below"

            candidate = Alert(
                symbol="", pattern="Double Top", alert_type=atype, direction="SHORT",
                price=price, move_pct=uptrend_pct, compression_pct=valley_dip * 100,
                candles=window, wick_ratio=None, note=note,
                stop_loss=sl_price, take_profit_1=tp1, take_profit_2=tp2,
                invalidation=invalidation,
            )
            if best is None or priority[atype] > priority[best.alert_type]:
                best = candidate
            break

    return best
