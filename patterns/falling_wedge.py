"""
Falling Wedge — LONG bias
SL: below the capitulation low (or recent swing low if mid-pattern)
TP1: 50% of the measured move (channel height projected up)
TP2: 100% of the measured move
"""
from typing import Optional
import numpy as np
import pandas as pd
from patterns import Alert, fit_trendline

MIN_CANDLES        = 20
MAX_CANDLES        = 60
MIN_DROP_PCT       = 8.0
COMPRESSION_MIN    = 0.15
CAPITULATION_WICK  = 0.35
CAPITULATION_SPIKE = 1.5
REVERSAL_RISE      = 2.5
SL_BUFFER          = 0.003


def detect(df: pd.DataFrame) -> Optional[Alert]:
    best: Optional[Alert] = None
    priority = {"REVERSAL_UP": 3, "BREAKDOWN_BOTTOM": 2, "FALLING_WEDGE": 1}

    for window in range(MIN_CANDLES, min(MAX_CANDLES + 1, len(df))):
        seg = df.iloc[-window:].copy().reset_index(drop=True)
        x   = seg.index.to_numpy(dtype=float)

        slope_h, int_h = fit_trendline(x, seg["high"].to_numpy())
        slope_l, int_l = fit_trendline(x, seg["low"].to_numpy())

        if slope_h >= 0 or slope_l >= 0:
            continue
        if slope_h > slope_l * 0.5:
            continue

        upper = slope_h * x + int_h
        lower = slope_l * x + int_l
        ch    = upper - lower
        if np.any(ch <= 0):
            continue

        body_pos = (seg["close"].to_numpy() - lower) / ch
        if np.sum((body_pos >= -0.3) & (body_pos <= 1.3)) < window * 0.75:
            continue

        drop_pct = (upper[0] - upper[-1]) / upper[0] * 100
        if drop_pct < MIN_DROP_PCT:
            continue

        compression = (ch[0] - ch[-1]) / ch[0]
        if compression < COMPRESSION_MIN:
            continue

        last    = seg.iloc[-1]
        price   = float(last["close"])
        lo      = float(last["low"])
        body_lo = min(float(last["open"]), price)
        cr      = (float(last["high"]) - lo) or 1e-9
        lw      = (body_lo - lo) / cr

        recent_low    = seg["low"].iloc[-5:].min()
        rise_from_low = (price - recent_low) / recent_low * 100
        spike_below   = (lower[-1] - lo) / lower[-1] * 100

        # ── Trade levels ───────────────────────────────────────────────────────
        sl_price = recent_low * (1 - SL_BUFFER)

        channel_height_now = upper[-1] - lower[-1]
        tp1 = price + channel_height_now * 0.5
        tp2 = price + channel_height_now * 1.0

        risk    = price - sl_price
        reward1 = tp1 - price
        reward2 = tp2 - price
        rr1 = reward1 / risk if risk > 0 else 0
        rr2 = reward2 / risk if risk > 0 else 0

        invalidation = f"Close below lower TL ({lower[-1]:.4f})"

        atype = "FALLING_WEDGE"
        note  = f"Descending channel {window} candles, -{drop_pct:.1f}% drop"

        if lw >= CAPITULATION_WICK and spike_below >= CAPITULATION_SPIKE:
            atype = "BREAKDOWN_BOTTOM"
            note  = (f"Capitulation wick: {spike_below:.1f}% below floor, "
                     f"lower wick {lw*100:.0f}%")
        elif rise_from_low >= REVERSAL_RISE:
            atype = "REVERSAL_UP"
            note  = f"Reversal +{rise_from_low:.1f}% from low after -{drop_pct:.1f}% wedge"

        candidate = Alert(
            symbol="", pattern="Falling Wedge", alert_type=atype, direction="LONG",
            price=price, move_pct=drop_pct, compression_pct=compression * 100,
            candles=window, wick_ratio=lw if atype == "BREAKDOWN_BOTTOM" else None, note=note,
            stop_loss=sl_price, take_profit_1=tp1, take_profit_2=tp2,
            invalidation=invalidation,
        )
        if best is None or priority[atype] > priority[best.alert_type]:
            best = candidate

    return best
