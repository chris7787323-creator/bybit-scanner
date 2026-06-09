"""
Bull Flag — LONG bias
After a sharp initial rally (the pole), price consolidates in a tight
upward-sloping or sideways/slightly-downward parallel channel (the flag),
then breaks out upward continuing the trend.

Breakout-readiness filters prevent early triggers:
  - Flag must be mature (MIN_FLAG_MATURITY candles old)
  - Price must be in upper portion of channel (coiling toward resistance)
  - Last candles must show bullish momentum (closes above opens)
  - Last candle volume must be above flag average (rising interest)
  - Flag must not have gone stale (too many candles without resolving)

Stages:
  BULL_FLAG     — mature flag, price coiling near resistance, ready to break
  FLAG_BREAK    — price closes above channel ceiling
  CONTINUATION  — already well above channel, trend continuing up
"""
from typing import Optional
import numpy as np
import pandas as pd
from patterns import Alert, fit_trendline

# ── Structure thresholds ────────────────────────────────────────────────────────
MIN_CANDLES        = 8     # minimum flag length to consider
MAX_CANDLES        = 28    # flags longer than this are probably not flags anymore
POLE_LOOKBACK      = 15   # candles before flag to measure the pole
MIN_POLE_RISE      = 6.0  # pole must rise at least 6%
MAX_FLAG_RISE      = 8.0  # flag can't drift up more than this (else it's a wedge)
MAX_FLAG_DROP      = 8.0  # flag can't drop more than this (else it's a bear flag)
PARALLEL_RATIO     = 0.5  # upper/lower slopes must be within 50% of each other
CHANNEL_TIGHTNESS  = 0.72 # 72% of candle closes must sit within channel bounds
MAX_CHANNEL_PCT    = 0.60 # flag channel height must be < 60% of pole range

# ── Breakout-readiness filters ──────────────────────────────────────────────────
MIN_FLAG_MATURITY  = 6    # flag must have at least this many candles before alerting
PRICE_POSITION_MIN = 0.55 # price must be in upper 45% of channel (0.55–1.0 = top 45%)
MOMENTUM_CANDLES   = 3    # look at last N candles for bullish momentum
MOMENTUM_MIN       = 0.60 # at least 60% of last N candles must be bullish (close > open)
VOLUME_RATIO_MIN   = 1.10 # last candle volume must be ≥ 110% of flag average

# ── Confirmation thresholds ────────────────────────────────────────────────────
BREAKOUT_PCT       = 0.8  # close X% above upper channel line = FLAG_BREAK
CONTINUATION_PCT   = 2.5  # already X% above = CONTINUATION
SL_BUFFER          = 0.003  # 0.3% below structure for SL


def detect(df: pd.DataFrame) -> Optional[Alert]:
    best: Optional[Alert] = None
    priority = {"CONTINUATION": 3, "FLAG_BREAK": 2, "BULL_FLAG": 1}

    if len(df) < POLE_LOOKBACK + MIN_CANDLES:
        return None

    for flag_len in range(MIN_CANDLES, min(MAX_CANDLES + 1, len(df) - POLE_LOOKBACK)):
        flag_seg = df.iloc[-(flag_len):].copy().reset_index(drop=True)
        pole_seg = df.iloc[-(flag_len + POLE_LOOKBACK):-(flag_len)].copy()

        if len(pole_seg) < 3:
            continue

        # ── Pole: sharp rally ──────────────────────────────────────────────────
        pole_high = pole_seg["high"].max()
        pole_low  = pole_seg["low"].min()
        pole_rise = (pole_high - pole_low) / pole_low * 100
        if pole_rise < MIN_POLE_RISE:
            continue

        # Pole must end near its high (rising into the flag)
        pole_end_close = float(pole_seg["close"].iloc[-1])
        if (pole_high - pole_end_close) / pole_high > 0.05:
            continue

        # ── Flag: tight parallel channel ───────────────────────────────────────
        x = flag_seg.index.to_numpy(dtype=float)
        slope_h, int_h = fit_trendline(x, flag_seg["high"].to_numpy())
        slope_l, int_l = fit_trendline(x, flag_seg["low"].to_numpy())

        upper = slope_h * x + int_h
        lower = slope_l * x + int_l
        ch    = upper - lower
        if np.any(ch <= 0):
            continue

        # Slopes must be roughly parallel
        if abs(slope_l) > 1e-9:
            slope_ratio = slope_h / slope_l
            if not (0.4 <= slope_ratio <= 2.5 or abs(slope_h) < 0.01):
                continue

        # Bodies must stay within channel
        body_pos = (flag_seg["close"].to_numpy() - lower) / ch
        in_ch = np.sum((body_pos >= -0.25) & (body_pos <= 1.25))
        if in_ch < flag_len * CHANNEL_TIGHTNESS:
            continue

        # Flag slope limits
        flag_move_pct = (upper[-1] - upper[0]) / upper[0] * 100
        if flag_move_pct > MAX_FLAG_RISE or flag_move_pct < -MAX_FLAG_DROP:
            continue

        # Channel must be tighter than pole
        if ch.mean() > (pole_high - pole_low) * MAX_CHANNEL_PCT:
            continue

        # ── Breakout-readiness filters ─────────────────────────────────────────

        # 1. Flag maturity — don't alert on brand-new flags
        if flag_len < MIN_FLAG_MATURITY:
            continue

        last    = flag_seg.iloc[-1]
        price   = float(last["close"])
        ceiling = float(upper[-1])
        floor   = float(lower[-1])
        ch_now  = ceiling - floor
        pct_above = (price - ceiling) / ceiling * 100

        # 2. Price position — only alert when price is in upper portion of channel
        #    (coiling against resistance, about to break)
        #    Skip this filter if already confirmed broken out
        if pct_above < BREAKOUT_PCT:
            price_in_channel = (price - floor) / ch_now if ch_now > 0 else 0
            if price_in_channel < PRICE_POSITION_MIN:
                continue

        # 3. Momentum — last N candles should be mostly bullish
        mom_seg  = flag_seg.iloc[-MOMENTUM_CANDLES:]
        bull_count = (mom_seg["close"].values > mom_seg["open"].values).sum()
        if bull_count / MOMENTUM_CANDLES < MOMENTUM_MIN:
            continue

        # 4. Volume rising — last candle volume should be above flag average
        #    (only apply if volume data looks valid — some symbols have 0 volume)
        flag_avg_vol = flag_seg["volume"].mean()
        last_vol     = float(last["volume"])
        if flag_avg_vol > 0 and last_vol < flag_avg_vol * VOLUME_RATIO_MIN:
            continue

        # ── Classify stage ─────────────────────────────────────────────────────
        if flag_move_pct < -1.0:
            flag_dir = f"declining {abs(flag_move_pct):.1f}%"
        elif flag_move_pct > 1.0:
            flag_dir = f"rising {flag_move_pct:.1f}%"
        else:
            flag_dir = "flat"

        price_pos_pct = ((price - floor) / ch_now * 100) if ch_now > 0 else 0

        atype = "BULL_FLAG"
        note  = (f"Pole +{pole_rise:.1f}%, flag {flag_dir} {flag_len}c, "
                 f"price {price_pos_pct:.0f}% up channel, "
                 f"vol {last_vol/flag_avg_vol:.1f}x avg")

        if pct_above >= CONTINUATION_PCT:
            atype = "CONTINUATION"
            note  = (f"Broke flag ceiling {pct_above:.1f}% above "
                     f"(pole +{pole_rise:.1f}%, flag {flag_len}c)")
        elif pct_above >= BREAKOUT_PCT:
            atype = "FLAG_BREAK"
            note  = (f"Breaking flag ceiling {pct_above:.1f}% above "
                     f"(pole +{pole_rise:.1f}%, vol {last_vol/flag_avg_vol:.1f}x)")

        # ── Trade levels ───────────────────────────────────────────────────
        # SL: below the flag floor (price shouldn't re-enter the flag on a real breakout)
        sl_price = floor * (1 - SL_BUFFER)
        # TP: measured move = pole size projected upward from breakout point
        pole_size = pole_high - pole_low
        tp1 = price + pole_size * 0.5
        tp2 = price + pole_size * 1.0
        invalidation = f"Close back below flag floor ({floor:.4f})"

        candidate = Alert(
            symbol="", pattern="Bull Flag", alert_type=atype, direction="LONG",
            price=price, move_pct=pole_rise,
            compression_pct=(ch[0]-ch[-1])/ch[0]*100 if ch[0] > 0 else 0,
            candles=flag_len, wick_ratio=None, note=note,
            stop_loss=sl_price, take_profit_1=tp1, take_profit_2=tp2,
            invalidation=invalidation,
        )
        if best is None or priority[atype] > priority[best.alert_type]:
            best = candidate

    return best
