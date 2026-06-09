"""
Descending Triangle — SHORT bias
SL: above the descending upper trendline at current candle (+ buffer)
TP1: 50% of triangle height below support
TP2: 100% of triangle height below support (classic measured move)
"""
from typing import Optional
import numpy as np
import pandas as pd
from patterns import Alert, fit_trendline

MIN_CANDLES       = 15
MAX_CANDLES       = 60
FLAT_SLOPE_MAX    = 0.0003
MIN_DROP_PCT      = 5.0
COMPRESSION_MIN   = 0.20
SUPPORT_TOUCHES   = 3
SUPPORT_BAND      = 0.015
BREAKDOWN_PCT     = 1.0
CONTINUATION_PCT  = 3.0
SL_BUFFER         = 0.003


def detect(df: pd.DataFrame) -> Optional[Alert]:
    best: Optional[Alert] = None
    priority = {"CONTINUATION": 3, "BREAKDOWN": 2, "DESCENDING_TRIANGLE": 1}

    for window in range(MIN_CANDLES, min(MAX_CANDLES + 1, len(df))):
        seg = df.iloc[-window:].copy().reset_index(drop=True)
        x   = seg.index.to_numpy(dtype=float)

        highs = seg["high"].to_numpy()
        lows  = seg["low"].to_numpy()

        slope_h, int_h = fit_trendline(x, highs)
        slope_l, int_l = fit_trendline(x, lows)

        if slope_h >= 0:
            continue

        avg_price  = seg["close"].mean()
        norm_slope = abs(slope_l) / avg_price
        if norm_slope > FLAT_SLOPE_MAX:
            continue

        upper = slope_h * x + int_h
        lower = slope_l * x + int_l
        ch    = upper - lower
        if np.any(ch <= 0):
            continue

        drop_pct = (upper[0] - upper[-1]) / upper[0] * 100
        if drop_pct < MIN_DROP_PCT:
            continue

        compression = (ch[0] - ch[-1]) / ch[0]
        if compression < COMPRESSION_MIN:
            continue

        low_distances = np.abs(lows - lower) / lower
        touches = int(np.sum(low_distances < SUPPORT_BAND))
        if touches < SUPPORT_TOUCHES:
            continue

        body_pos = (seg["close"].to_numpy() - lower) / ch
        if np.sum((body_pos >= -0.25) & (body_pos <= 1.25)) < window * 0.70:
            continue

        last    = seg.iloc[-1]
        price   = float(last["close"])
        support = float(lower[-1])
        upper_now = float(upper[-1])
        triangle_height = upper_now - support
        pct_below_support = (support - price) / support * 100

        # ── Trade levels ───────────────────────────────────────────────────────
        # SL: above the descending resistance at current candle
        sl_price = upper_now * (1 + SL_BUFFER)

        # Measured move: project triangle height below support
        tp1 = support - triangle_height * 0.5
        tp2 = support - triangle_height * 1.0

        risk    = sl_price - price
        reward2 = price - tp2
        rr2     = reward2 / risk if risk > 0 else 0

        invalidation = f"Close above descending resistance ({upper_now:.4f})"

        atype = "DESCENDING_TRIANGLE"
        note  = (f"Flat support ~{support:.4f}, upper falling {drop_pct:.1f}%, "
                 f"{touches} touches, {window} candles")

        if pct_below_support >= CONTINUATION_PCT:
            atype = "CONTINUATION"
            note  = (f"Broke down {pct_below_support:.1f}% below support "
                     f"({support:.4f}), target {tp2:.4f}")
        elif pct_below_support >= BREAKDOWN_PCT:
            atype = "BREAKDOWN"
            note  = (f"Breaking support {support:.4f}, "
                     f"{pct_below_support:.1f}% below")

        candidate = Alert(
            symbol="", pattern="Descending Triangle", alert_type=atype, direction="SHORT",
            price=price, move_pct=drop_pct, compression_pct=compression * 100,
            candles=window, wick_ratio=None, note=note,
            stop_loss=sl_price, take_profit_1=tp1, take_profit_2=tp2,
            invalidation=invalidation,
        )
        if best is None or priority[atype] > priority[best.alert_type]:
            best = candidate

    return best
