#!/usr/bin/env python3
"""
Bybit Pattern Scanner — main.py
Scans the Breakout Trading watchlist on 15m candles every 5 minutes.
Sends Telegram alerts for any registered pattern.

Config:  /home/chris/data/config.toml
Database:/home/chris/data/trades.db
Logs:    /home/chris/data/scanner.log

To add a new pattern:
  1. Create patterns/my_pattern.py with a detect(df) -> Optional[Alert] function
  2. Import it and add to PATTERNS list below
"""

import os
import sys
import time
import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import requests
from pybit.unified_trading import HTTP

# ── Config (must load before anything else) ───────────────────────────────────
import config as cfg_module
CONFIG = cfg_module.load()

# ── Logging — file + console ──────────────────────────────────────────────────
log = logging.getLogger("scanner")
log.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s  %(levelname)-8s %(message)s", "%Y-%m-%d %H:%M:%S")

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(fmt)
log.addHandler(console_handler)

log_path = os.path.join(CONFIG["DATA_DIR"], "scanner.log")
try:
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(fmt)
    log.addHandler(file_handler)
except Exception as e:
    log.warning(f"Could not open log file {log_path}: {e}")

# ── Database ──────────────────────────────────────────────────────────────────
import db as db_module
DB_PATH = os.path.join(CONFIG["DATA_DIR"], "trades.db")
conn    = db_module.init_db(DB_PATH)

# ── Pattern registry — add new patterns here ──────────────────────────────────
from patterns import Alert
from patterns import rising_wedge
from patterns import falling_wedge
from patterns import descending_triangle
from patterns import bear_flag
from patterns import bull_flag
from patterns import double_top
from patterns import double_bottom

PATTERNS = [
    rising_wedge,
    falling_wedge,
    descending_triangle,
    bear_flag,
    bull_flag,
    double_top,
    double_bottom,
]

# ── Priority: higher = preferred when multiple patterns fire on same symbol ────
ALERT_PRIORITY = {
    "REJECTION":            10,
    "REVERSAL_UP":          10,
    "CONTINUATION":         9,
    "BREAKOUT":             9,
    "BLOWOFF_TOP":          8,
    "BREAKDOWN_BOTTOM":     8,
    "NECKLINE_BREAK":       8,
    "BREAKDOWN":            7,
    "FLAG_BREAK":           7,
    "DOUBLE_TOP":           5,
    "DOUBLE_BOTTOM":        5,
    "RISING_WEDGE":         4,
    "FALLING_WEDGE":        4,
    "BULL_FLAG":            3,
    "BEAR_FLAG":            3,
    "DESCENDING_TRIANGLE":  3,
}

BREAKOUT_TRADING_SYMBOLS = [
    "AAVEUSDT", "ADAUSDT", "AIXBTUSDT", "ALGOUSDT", "APTUSDT",
    "ARBUSDT", "ASTERUSDT", "ATOMUSDT", "AVAXUSDT", "BCHUSDT",
    "BNBUSDT", "BTCUSDT", "CRVUSDT", "DOGEUSDT", "DOTUSDT",
    "ETCUSDT", "ETHUSDT", "FARTCOINUSDT", "FILUSDT", "GRASSUSDT",
    "HBARUSDT", "HYPEUSDT", "INJUSDT", "IPUSDT", "JTOUSDT",
    "JUPUSDT", "KAITOUSDT", "LDOUSDT", "LINKUSDT", "LTCUSDT",
    "MOODENGUSDT", "NEARUSDT", "ONDOUSDT", "OPUSDT", "PENGUUSDT",
    "PNUTUSDT", "POLUSDT", "POPCATUSDT", "PUMPUSDT", "RENDERUSDT",
    "SUSDT", "SOLUSDT", "STXUSDT", "SUIUSDT", "TAOUSDT",
    "TIAUSDT", "TONUSDT", "TRUMPUSDT", "TRXUSDT", "UNIUSDT",
    "VIRTUALUSDT", "WIFUSDT", "WLDUSDT", "XPLUSDT", "XRPUSDT",
    "ZECUSDT",
]

# ─────────────────────────── BYBIT ────────────────────────────────────────────

def get_symbols(client: HTTP) -> list[str]:
    try:
        resp      = client.get_tickers(category="linear")
        available = {t["symbol"] for t in resp["result"]["list"]}
        symbols   = [s for s in BREAKOUT_TRADING_SYMBOLS if s in available]
        missing   = [s for s in BREAKOUT_TRADING_SYMBOLS if s not in available]
        log.info(f"Watchlist: {len(symbols)} symbols on Bybit")
        if missing:
            log.warning(f"  Not listed: {missing}")
        return symbols
    except Exception as e:
        log.error(f"Ticker fetch failed: {e}")
        return BREAKOUT_TRADING_SYMBOLS


def fetch_candles(client: HTTP, symbol: str) -> Optional[pd.DataFrame]:
    try:
        resp = client.get_kline(
            category="linear",
            symbol=symbol,
            interval=CONFIG["CANDLE_TF"],
            limit=CONFIG["CANDLE_LOOKBACK"],
        )
        data = resp["result"]["list"]
        if not data:
            return None
        df = pd.DataFrame(data, columns=[
            "timestamp", "open", "high", "low", "close", "volume", "turnover"
        ])
        df = df.astype({
            "timestamp": "int64",
            "open": "float64", "high": "float64",
            "low": "float64",  "close": "float64",
            "volume": "float64",
        })
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.sort_values("timestamp", inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df
    except Exception as e:
        log.warning(f"  [{symbol}] fetch error: {e}")
        return None

# ─────────────────────────── PATTERN RUNNER ───────────────────────────────────

def run_patterns(df: pd.DataFrame) -> Optional[Alert]:
    best: Optional[Alert] = None
    for pattern_module in PATTERNS:
        try:
            alert = pattern_module.detect(df)
        except Exception as e:
            log.debug(f"  Pattern {pattern_module.__name__} error: {e}")
            continue
        if alert is None:
            continue
        if best is None:
            best = alert
        elif ALERT_PRIORITY.get(alert.alert_type, 0) > ALERT_PRIORITY.get(best.alert_type, 0):
            best = alert
    return best

# ─────────────────────────── R:R FILTER ───────────────────────────────────────

def _rr_float(price: float, sl: Optional[float], tp: Optional[float]) -> float:
    if sl is None or tp is None:
        return 0.0
    risk   = abs(price - sl)
    reward = abs(tp - price)
    return reward / risk if risk > 0 else 0.0


def passes_rr_filter(alert: Alert) -> bool:
    """Return False if the best R:R doesn't meet the configured minimum."""
    min_rr = CONFIG["MIN_RR_TP1"]
    rr1    = _rr_float(alert.price, alert.stop_loss, alert.take_profit_1)
    rr2    = _rr_float(alert.price, alert.stop_loss, alert.take_profit_2)
    best   = max(rr1, rr2)
    if best < min_rr:
        log.debug(f"  Skipped — R:R {best:.2f} below minimum {min_rr}")
        return False
    return True

# ─────────────────────────── TELEGRAM ─────────────────────────────────────────

DIRECTION_EMOJI = {"SHORT": "🩸", "LONG": "💚"}

ALERT_EMOJI = {
    "RISING_WEDGE":         "📐🔴",
    "BLOWOFF_TOP":          "🚀💥",
    "REJECTION":            "🔻",
    "FALLING_WEDGE":        "📐🟢",
    "BREAKDOWN_BOTTOM":     "🕳️💥",
    "REVERSAL_UP":          "🔺",
    "DESCENDING_TRIANGLE":  "📉▽",
    "BREAKDOWN":            "⬇️💢",
    "CONTINUATION_SHORT":   "📉📉",
    "CONTINUATION_LONG":    "📈📈",
    "CONTINUATION":         "📉📉",
    "BEAR_FLAG":            "🚩🔴",
    "FLAG_BREAK":           "🚩⬇️",
    "FLAG_BREAK_LONG":      "🚩⬆️",
    "BULL_FLAG":            "🚩🟢",
    "DOUBLE_TOP":           "🏔️🏔️",
    "NECKLINE_BREAK":       "📛⬇️",
    "DOUBLE_BOTTOM":        "🪣🪣",
    "BREAKOUT":             "📗⬆️",
}

OUTCOME_EMOJI = {
    "TP2_HIT":      "✅✅",
    "TP1_HIT":      "✅",
    "SL_HIT":       "❌",
    "EXPIRED":      "⏰",
    "INVALIDATED":  "🚫",
}


def _pct(a: float, b: float) -> str:
    if b == 0: return "0.00%"
    return f"{(a - b) / b * 100:+.2f}%"

def _rr_str(price: float, sl: Optional[float], tp: Optional[float]) -> str:
    v = _rr_float(price, sl, tp)
    return f"{v:.1f}R"

def _post(token: str, chat: str, msg: str) -> bool:
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat, "text": msg, "parse_mode": "Markdown"},
            timeout=10,
        )
        return resp.status_code == 200
    except Exception as e:
        log.error(f"  Telegram error: {e}")
        return False


def send_alert_telegram(alert: Alert, trade_id: int) -> bool:
    token = CONFIG["TELEGRAM_BOT_TOKEN"]
    chat  = CONFIG["TELEGRAM_CHAT_ID"]
    if token == "YOUR_BOT_TOKEN":
        log.warning("Telegram not configured")
        return False

    emoji_key = f"{alert.alert_type}_{alert.direction}"
    emoji  = ALERT_EMOJI.get(emoji_key, ALERT_EMOJI.get(alert.alert_type, "⚠️"))
    demoji = DIRECTION_EMOJI.get(alert.direction, "")
    sign   = "+" if alert.direction == "LONG" else "-"

    rr1 = _rr_float(alert.price, alert.stop_loss, alert.take_profit_1)
    rr2 = _rr_float(alert.price, alert.stop_loss, alert.take_profit_2)

    msg = (
        f"{emoji} *{alert.alert_type}* — `{alert.symbol}`\n"
        f"{demoji} *{alert.direction}* | _{alert.pattern}_ | #T{trade_id}\n"
        f"├ Price:  `${alert.price:,.5f}`\n"
        f"├ Move:   `{sign}{alert.move_pct:.1f}%` over `{alert.candles}` × 15m\n"
    )
    if alert.wick_ratio is not None:
        msg += f"├ Wick:   `{alert.wick_ratio*100:.0f}%` of candle\n"
    if alert.stop_loss is not None:
        msg += f"│\n"
        msg += f"├ 🛑 SL:  `${alert.stop_loss:,.5f}` ({_pct(alert.stop_loss, alert.price)})\n"
    if alert.take_profit_1 is not None:
        msg += f"├ 🎯 TP1: `${alert.take_profit_1:,.5f}` ({_pct(alert.take_profit_1, alert.price)}) [{rr1:.1f}R]\n"
    if alert.take_profit_2 is not None:
        msg += f"├ 🎯 TP2: `${alert.take_profit_2:,.5f}` ({_pct(alert.take_profit_2, alert.price)}) [{rr2:.1f}R]\n"
    if alert.invalidation is not None:
        msg += f"└ ❌ Inv:  _{alert.invalidation}_\n"
    msg += f"\n_{alert.note}_"

    ok = _post(token, chat, msg)
    if ok:
        log.info(f"  ✅ Alert sent: {alert.symbol} {alert.alert_type} #T{trade_id}")
    return ok


def send_outcome_telegram(trade, status: str, outcome_price: float, cfg: dict):
    """Called by db.py when a trade hits TP or SL."""
    token = cfg["TELEGRAM_BOT_TOKEN"]
    chat  = cfg["TELEGRAM_CHAT_ID"]
    if token == "YOUR_BOT_TOKEN":
        return

    emoji   = OUTCOME_EMOJI.get(status, "📊")
    entry   = trade["entry_price"]
    pnl_pct = (outcome_price - entry) / entry * 100
    if trade["direction"] == "SHORT":
        pnl_pct = -pnl_pct

    sl  = trade["stop_loss"]
    rr  = None
    if sl and sl != entry:
        risk = abs(entry - sl)
        rr   = (outcome_price - entry) / risk if trade["direction"] == "LONG" else (entry - outcome_price) / risk

    rr_str = f"{rr:.2f}R" if rr is not None else "—"

    msg = (
        f"{emoji} *{status}* — `{trade['symbol']}` #T{trade['id']}\n"
        f"_{trade['pattern']} · {trade['alert_type']}_\n"
        f"├ Entry:   `${entry:,.5f}`\n"
        f"├ Exit:    `${outcome_price:,.5f}`\n"
        f"├ PnL:     `{pnl_pct:+.2f}%` | `{rr_str}`\n"
        f"└ Dir:     {trade['direction']}\n"
    )

    _post(token, chat, msg)
    log.info(f"  📬 Outcome notification: #T{trade['id']} {status} {pnl_pct:+.2f}%")

# ─────────────────────────── MAIN LOOP ────────────────────────────────────────

STATS_EVERY_N_SCANS = 20   # print performance summary every N scans

def main():
    log.info("=" * 60)
    log.info(f"  Bybit Pattern Scanner  |  {len(PATTERNS)} patterns loaded")
    for p in PATTERNS:
        log.info(f"    • {p.__name__}")
    log.info(f"  Config:   {cfg_module.CONFIG_PATH}")
    log.info(f"  Database: {DB_PATH}")
    log.info(f"  Min R:R:  {CONFIG['MIN_RR_TP1']} (TP1) / {CONFIG['MIN_RR_TP2']} (TP2)")
    log.info("=" * 60)

    client   = HTTP(testnet=CONFIG["BYBIT_TESTNET"])
    cooldown: dict[str, datetime] = {}
    scan_count = 0

    while True:
        scan_start  = datetime.now(timezone.utc)
        scan_count += 1
        log.info(f"\n🔍 Scan #{scan_count} at {scan_start.strftime('%H:%M:%S UTC')}")

        # ── Check open trades first ────────────────────────────────────────────
        resolved = db_module.check_open_trades(conn, client)
        if resolved:
            log.info(f"  📊 {resolved} trade(s) resolved this scan")

        # ── Scan symbols ───────────────────────────────────────────────────────
        symbols     = get_symbols(client)
        alerts_sent = 0
        skipped_rr  = 0

        for symbol in symbols:
            if symbol in cooldown:
                elapsed = (datetime.now(timezone.utc) - cooldown[symbol]).total_seconds() / 60
                if elapsed < CONFIG["COOLDOWN_MINUTES"]:
                    continue

            df = fetch_candles(client, symbol)
            if df is None or len(df) < 20:
                continue

            alert = run_patterns(df)
            if not alert:
                log.debug(f"  [ ] {symbol}: no pattern")
                continue

            alert.symbol = symbol

            # R:R filter
            if not passes_rr_filter(alert):
                skipped_rr += 1
                log.info(f"  ⚠️  {symbol} {alert.alert_type} skipped — R:R too low")
                continue

            log.info(f"  🎯 {symbol}: {alert.pattern} → {alert.alert_type}")

            # Save to DB
            trade_id = db_module.insert_trade(conn, alert, timeframe=f"{CONFIG['CANDLE_TF']}m")

            # Send Telegram
            if send_alert_telegram(alert, trade_id):
                cooldown[symbol] = datetime.now(timezone.utc)
                alerts_sent += 1

            time.sleep(0.15)

        elapsed_s = (datetime.now(timezone.utc) - scan_start).total_seconds()
        db_module.record_scan(conn, len(symbols), alerts_sent, elapsed_s)

        log.info(f"\n✅ Scan #{scan_count} done — {alerts_sent} alert(s), "
                 f"{skipped_rr} skipped (R:R), {elapsed_s:.1f}s")

        # Periodic performance summary
        if scan_count % STATS_EVERY_N_SCANS == 0:
            log.info("\n📈 Performance summary:")
            db_module.print_stats(conn)

        sleep_s = max(0, CONFIG["INTERVAL_MINUTES"] * 60 - elapsed_s)
        log.info(f"💤 Next scan in {sleep_s:.0f}s\n")
        time.sleep(sleep_s)


if __name__ == "__main__":
    main()
