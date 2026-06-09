"""
Rising Wedge — SHORT bias
SL: above the blowoff high (or recent swing high if mid-pattern)
TP1: 50% of the measured move (channel height projected down from neckline)
TP2: 100% of the measured move
"""
from typing import Optional
import numpy as np
import pandas as pd
from patterns import Alert, fit_trendline

MIN_CANDLES       = 20
MAX_CANDLES       = 60
MIN_RISE_PCT      = 8.0
COMPRESSION_MIN   = 0.15
BLOWOFF_WICK      = 0.35
BLOWOFF_SPIKE_PCT = 1.5
REJECTION_DROP    = 2.5
SL_BUFFER         = 0.003  # 0.3% beyond structure for SL


def detect(df: pd.DataFrame) -> Optional[Alert]:
    best: Optional[Alert] = None
    priority = {"REJECTION": 3, "BLOWOFF_TOP": 2, "RISING_WEDGE": 1}

    for window in range(MIN_CANDLES, min(MAX_CANDLES + 1, len(df))):
        seg = df.iloc[-window:].copy().reset_index(drop=True)
        x   = seg.index.to_numpy(dtype=float)

        slope_h, int_h = fit_trendline(x, seg["high"].to_numpy())
        slope_l, int_l = fit_trendline(x, seg["low"].to_numpy())

        if slope_h <= 0 or slope_l <= 0:
            continue
        if slope_l < slope_h * 0.5:
            continue

        upper = slope_h * x + int_h
        lower = slope_l * x + int_l
        ch    = upper - lower
        if np.any(ch <= 0):
            continue

        body_pos = (seg["close"].to_numpy() - lower) / ch
        if np.sum((body_pos >= -0.3) & (body_pos <= 1.3)) < window * 0.75:
            continue

        rise_pct = (lower[-1] - lower[0]) / lower[0] * 100
        if rise_pct < MIN_RISE_PCT:
            continue

        compression = (ch[0] - ch[-1]) / ch[0]
        if compression < COMPRESSION_MIN and slope_l < slope_h:
            continue

        last     = seg.iloc[-1]
        price    = float(last["close"])
        hi       = float(last["high"])
        body_hi  = max(float(last["open"]), price)
        cr       = (hi - float(last["low"])) or 1e-9
        uw       = (hi - body_hi) / cr

        recent_high    = seg["high"].iloc[-5:].max()
        drop_from_high = (recent_high - price) / recent_high * 100
        spike_above    = (hi - upper[-1]) / upper[-1] * 100

        # ── Trade levels ───────────────────────────────────────────────────────
        # SL: above recent swing high (blowoff spike or upper trendline + buffer)
        sl_price = recent_high * (1 + SL_BUFFER)

        # Measured move: height of channel at breakout point, projected down
        channel_height_now = upper[-1] - lower[-1]
        tp1 = price - channel_height_now * 0.5   # 50% measured move
        tp2 = price - channel_height_now * 1.0   # 100% measured move

        risk    = sl_price - price
        reward1 = price - tp1
        reward2 = price - tp2
        rr1 = reward1 / risk if risk > 0 else 0
        rr2 = reward2 / risk if risk > 0 else 0

        invalidation = f"Close above upper TL ({upper[-1]:.4f})"

        atype = "RISING_WEDGE"
        note  = f"Ascending channel {window} candles, +{rise_pct:.1f}% rise"

        if uw >= BLOWOFF_WICK and spike_above >= BLOWOFF_SPIKE_PCT:
            atype = "BLOWOFF_TOP"
            note  = (f"Blowoff: {spike_above:.1f}% above channel, "
                     f"upper wick {uw*100:.0f}%")
        elif drop_from_high >= REJECTION_DROP:
            atype = "REJECTION"
            note  = f"Rejection -{drop_from_high:.1f}% from high after +{rise_pct:.1f}% wedge"

        candidate = Alert(
            symbol="", pattern="Rising Wedge", alert_type=atype, direction="SHORT",
            price=price, move_pct=rise_pct, compression_pct=compression * 100,
            candles=window, wick_ratio=uw if atype == "BLOWOFF_TOP" else None, note=note,
            stop_loss=sl_price, take_profit_1=tp1, take_profit_2=tp2,
            invalidation=invalidation,
        )
        if best is None or priority[atype] > priority[best.alert_type]:
            best = candidate

    return best
