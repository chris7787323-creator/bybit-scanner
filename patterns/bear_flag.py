"""
Bear Flag / Descending Channel — SHORT bias
After a sharp initial drop (the pole), price consolidates in a tight
downward-sloping parallel channel (the flag), then breaks down again.

Breakout-readiness filters prevent early triggers:
  - Flag must be mature (MIN_FLAG_MATURITY candles old)
  - Price must be in lower portion of channel (coiling toward support)
  - Last candles must show bearish momentum (closes below opens)
  - Last candle volume must be above flag average (rising sell pressure)
  - Flag must not have gone stale (MAX_CANDLES cap)

Stages:
  BEAR_FLAG     — mature flag, price coiling near floor, ready to break
  FLAG_BREAK    — price closes below channel floor
  CONTINUATION  — already well below channel, trend continuing down
"""
from typing import Optional
import numpy as np
import pandas as pd
from patterns import Alert, fit_trendline

# ── Structure thresholds ────────────────────────────────────────────────────────
MIN_CANDLES        = 8
MAX_CANDLES        = 28    # stale flags get ignored
POLE_LOOKBACK      = 15
MIN_POLE_DROP      = 6.0
MIN_FLAG_DROP      = 2.0
MAX_FLAG_DROP      = 15.0
PARALLEL_RATIO     = 0.6
CHANNEL_TIGHTNESS  = 0.75
MAX_CHANNEL_PCT    = 0.60

# ── Breakout-readiness filters ──────────────────────────────────────────────────
MIN_FLAG_MATURITY  = 6    # flag must have at least this many candles
PRICE_POSITION_MAX = 0.45 # price must be in lower 45% of channel (0.0–0.45)
MOMENTUM_CANDLES   = 3    # look at last N candles for bearish momentum
MOMENTUM_MIN       = 0.60 # at least 60% of last N candles must be bearish
VOLUME_RATIO_MIN   = 1.10 # last candle volume ≥ 110% of flag average

# ── Confirmation thresholds ────────────────────────────────────────────────────
BREAKDOWN_PCT      = 0.8
CONTINUATION_PCT   = 2.5
SL_BUFFER          = 0.003


def detect(df: pd.DataFrame) -> Optional[Alert]:
    best: Optional[Alert] = None
    priority = {"CONTINUATION": 3, "FLAG_BREAK": 2, "BEAR_FLAG": 1}

    if len(df) < POLE_LOOKBACK + MIN_CANDLES:
        return None

    for flag_len in range(MIN_CANDLES, min(MAX_CANDLES + 1, len(df) - POLE_LOOKBACK)):
        flag_seg = df.iloc[-(flag_len):].copy().reset_index(drop=True)
        pole_seg = df.iloc[-(flag_len + POLE_LOOKBACK):-(flag_len)].copy()

        if len(pole_seg) < 3:
            continue

        # ── Pole: sharp drop ───────────────────────────────────────────────────
        pole_high = pole_seg["high"].max()
        pole_low  = pole_seg["low"].min()
        pole_drop = (pole_high - pole_low) / pole_high * 100
        if pole_drop < MIN_POLE_DROP:
            continue

        pole_end_close = float(pole_seg["close"].iloc[-1])
        if (pole_end_close - pole_low) / pole_high > 0.05:
            continue

        # ── Flag: tight parallel descending channel ────────────────────────────
        x = flag_seg.index.to_numpy(dtype=float)
        slope_h, int_h = fit_trendline(x, flag_seg["high"].to_numpy())
        slope_l, int_l = fit_trendline(x, flag_seg["low"].to_numpy())

        if slope_h >= 0 or slope_l >= 0:
            continue

        if slope_l == 0:
            continue
        slope_ratio = slope_h / slope_l
        if slope_ratio < PARALLEL_RATIO or slope_ratio > (1 / PARALLEL_RATIO):
            continue

        upper = slope_h * x + int_h
        lower = slope_l * x + int_l
        ch    = upper - lower
        if np.any(ch <= 0):
            continue

        body_pos = (flag_seg["close"].to_numpy() - lower) / ch
        in_ch = np.sum((body_pos >= -0.25) & (body_pos <= 1.25))
        if in_ch < flag_len * CHANNEL_TIGHTNESS:
            continue

        flag_drop = (upper[0] - upper[-1]) / upper[0] * 100
        if flag_drop < MIN_FLAG_DROP or flag_drop > MAX_FLAG_DROP:
            continue

        if ch.mean() > (pole_high - pole_low) * MAX_CHANNEL_PCT:
            continue

        # ── Breakout-readiness filters ─────────────────────────────────────────

        # 1. Flag maturity
        if flag_len < MIN_FLAG_MATURITY:
            continue

        last    = flag_seg.iloc[-1]
        price   = float(last["close"])
        floor   = float(lower[-1])
        ceiling = float(upper[-1])
        ch_now  = ceiling - floor
        pct_below = (floor - price) / floor * 100

        # 2. Price position — must be in lower portion of channel
        #    (coiling toward floor, about to break down)
        if pct_below < BREAKDOWN_PCT:
            price_in_channel = (price - floor) / ch_now if ch_now > 0 else 1
            if price_in_channel > PRICE_POSITION_MAX:
                continue

        # 3. Momentum — last N candles should be mostly bearish
        mom_seg    = flag_seg.iloc[-MOMENTUM_CANDLES:]
        bear_count = (mom_seg["close"].values < mom_seg["open"].values).sum()
        if bear_count / MOMENTUM_CANDLES < MOMENTUM_MIN:
            continue

        # 4. Volume rising — last candle above flag average
        flag_avg_vol = flag_seg["volume"].mean()
        last_vol     = float(last["volume"])
        if flag_avg_vol > 0 and last_vol < flag_avg_vol * VOLUME_RATIO_MIN:
            continue

        # ── Classify stage ─────────────────────────────────────────────────────
        price_pos_pct = ((price - floor) / ch_now * 100) if ch_now > 0 else 0

        atype = "BEAR_FLAG"
        note  = (f"Pole -{pole_drop:.1f}%, flag -{flag_drop:.1f}% {flag_len}c, "
                 f"price {price_pos_pct:.0f}% up channel, "
                 f"vol {last_vol/flag_avg_vol:.1f}x avg")

        if pct_below >= CONTINUATION_PCT:
            atype = "CONTINUATION"
            note  = (f"Broke flag floor {pct_below:.1f}% below "
                     f"(pole -{pole_drop:.1f}%, flag {flag_len}c)")
        elif pct_below >= BREAKDOWN_PCT:
            atype = "FLAG_BREAK"
            note  = (f"Breaking flag floor {pct_below:.1f}% below "
                     f"(pole -{pole_drop:.1f}%, vol {last_vol/flag_avg_vol:.1f}x)")

        # ── Trade levels ───────────────────────────────────────────────────
        # SL: above the flag ceiling (price shouldn't re-enter flag on real breakdown)
        sl_price = ceiling * (1 + SL_BUFFER)
        # TP: measured move = pole size projected downward from breakdown point
        pole_size = pole_high - pole_low
        tp1 = price - pole_size * 0.5
        tp2 = price - pole_size * 1.0
        invalidation = f"Close back above flag ceiling ({ceiling:.4f})"

        candidate = Alert(
            symbol="", pattern="Bear Flag", alert_type=atype, direction="SHORT",
            price=price, move_pct=pole_drop,
            compression_pct=(ch[0]-ch[-1])/ch[0]*100,
            candles=flag_len, wick_ratio=None, note=note,
            stop_loss=sl_price, take_profit_1=tp1, take_profit_2=tp2,
            invalidation=invalidation,
        )
        if best is None or priority[atype] > priority[best.alert_type]:
            best = candidate

    return best
