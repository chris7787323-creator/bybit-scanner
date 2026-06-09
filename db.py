"""
db.py — SQLite trade database
Stored at /home/chris/data/trades.db (outside code dir).

Tables:
  trades       — one row per alert fired; outcome updated when TP/SL is hit
  scans        — one row per scanner run (audit log)

Trade lifecycle:
  OPEN   → TP1_HIT / TP2_HIT / SL_HIT / EXPIRED (no resolution after 48h)
"""

import sqlite3
import logging
from datetime import datetime, timezone
from typing import Optional
from patterns import Alert

log = logging.getLogger("scanner")


# ─────────────────────────── SCHEMA ───────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,

    -- Alert metadata
    alerted_at      TEXT NOT NULL,          -- ISO UTC timestamp
    symbol          TEXT NOT NULL,
    pattern         TEXT NOT NULL,          -- e.g. "Bull Flag"
    alert_type      TEXT NOT NULL,          -- e.g. "FLAG_BREAK"
    direction       TEXT NOT NULL,          -- LONG | SHORT
    timeframe       TEXT NOT NULL,          -- e.g. "15m"
    candles         INTEGER,

    -- Prices at alert time
    entry_price     REAL NOT NULL,
    stop_loss       REAL,
    take_profit_1   REAL,
    take_profit_2   REAL,
    move_pct        REAL,                   -- pattern move % (pole rise, wedge rise, etc)
    compression_pct REAL,
    wick_ratio      REAL,

    -- R:R at alert time
    rr_tp1          REAL,
    rr_tp2          REAL,

    -- Pattern details
    note            TEXT,
    invalidation    TEXT,

    -- Outcome (filled in by trade tracker)
    status          TEXT NOT NULL DEFAULT 'OPEN',
                                            -- OPEN | TP1_HIT | TP2_HIT | SL_HIT | EXPIRED | INVALIDATED
    outcome_at      TEXT,                   -- ISO UTC timestamp when resolved
    outcome_price   REAL,                   -- price when resolved
    pnl_pct         REAL,                   -- % gain/loss from entry to outcome
    pnl_r           REAL,                   -- outcome in R (1R = risk from entry to SL)
    max_favorable   REAL,                   -- best price reached before resolution
    max_adverse     REAL                    -- worst price reached before resolution
);

CREATE TABLE IF NOT EXISTS scans (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scanned_at      TEXT NOT NULL,
    symbols_checked INTEGER,
    alerts_fired    INTEGER,
    duration_secs   REAL
);

CREATE INDEX IF NOT EXISTS idx_trades_symbol   ON trades(symbol);
CREATE INDEX IF NOT EXISTS idx_trades_status   ON trades(status);
CREATE INDEX IF NOT EXISTS idx_trades_pattern  ON trades(pattern);
CREATE INDEX IF NOT EXISTS idx_trades_alerted  ON trades(alerted_at);
"""


# ─────────────────────────── CONNECTION ───────────────────────────────────────

def get_conn(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")   # safe for concurrent reads
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: str) -> sqlite3.Connection:
    conn = get_conn(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    log.info(f"Database ready: {db_path}")
    return conn


# ─────────────────────────── WRITE ────────────────────────────────────────────

def _rr_value(price: float, sl: Optional[float], tp: Optional[float]) -> Optional[float]:
    if sl is None or tp is None:
        return None
    risk   = abs(price - sl)
    reward = abs(tp - price)
    return round(reward / risk, 2) if risk > 0 else None


def insert_trade(conn: sqlite3.Connection, alert: Alert, timeframe: str = "15m") -> int:
    """Insert a new trade alert. Returns the new trade ID."""
    now = datetime.now(timezone.utc).isoformat()
    rr1 = _rr_value(alert.price, alert.stop_loss, alert.take_profit_1)
    rr2 = _rr_value(alert.price, alert.stop_loss, alert.take_profit_2)

    cur = conn.execute("""
        INSERT INTO trades (
            alerted_at, symbol, pattern, alert_type, direction, timeframe, candles,
            entry_price, stop_loss, take_profit_1, take_profit_2,
            move_pct, compression_pct, wick_ratio,
            rr_tp1, rr_tp2,
            note, invalidation,
            status
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        now, alert.symbol, alert.pattern, alert.alert_type,
        alert.direction, timeframe, alert.candles,
        alert.price, alert.stop_loss, alert.take_profit_1, alert.take_profit_2,
        alert.move_pct, alert.compression_pct, alert.wick_ratio,
        rr1, rr2,
        alert.note, alert.invalidation,
        "OPEN",
    ))
    conn.commit()
    trade_id = cur.lastrowid
    log.info(f"  📝 Trade #{trade_id} recorded: {alert.symbol} {alert.alert_type}")
    return trade_id


def record_scan(conn: sqlite3.Connection, symbols: int, alerts: int, duration: float):
    conn.execute("""
        INSERT INTO scans (scanned_at, symbols_checked, alerts_fired, duration_secs)
        VALUES (?,?,?,?)
    """, (datetime.now(timezone.utc).isoformat(), symbols, alerts, round(duration, 2)))
    conn.commit()


# ─────────────────────────── OUTCOME TRACKER ──────────────────────────────────

def get_open_trades(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return all OPEN trades."""
    return conn.execute("""
        SELECT * FROM trades
        WHERE status = 'OPEN'
        ORDER BY alerted_at
    """).fetchall()


def update_trade_outcome(
    conn: sqlite3.Connection,
    trade_id: int,
    status: str,           # TP1_HIT | TP2_HIT | SL_HIT | EXPIRED | INVALIDATED
    outcome_price: float,
    max_favorable: Optional[float] = None,
    max_adverse: Optional[float]   = None,
):
    """Resolve a trade with its outcome."""
    now = datetime.now(timezone.utc).isoformat()

    trade = conn.execute("SELECT * FROM trades WHERE id=?", (trade_id,)).fetchone()
    if not trade:
        log.warning(f"  Trade #{trade_id} not found for update")
        return

    entry   = trade["entry_price"]
    sl      = trade["stop_loss"]
    pnl_pct = (outcome_price - entry) / entry * 100
    if trade["direction"] == "SHORT":
        pnl_pct = -pnl_pct

    pnl_r = None
    if sl and sl != entry:
        risk  = abs(entry - sl)
        pnl_r = round((outcome_price - entry) / risk, 2)
        if trade["direction"] == "SHORT":
            pnl_r = round((entry - outcome_price) / risk, 2)

    conn.execute("""
        UPDATE trades
        SET status=?, outcome_at=?, outcome_price=?,
            pnl_pct=?, pnl_r=?,
            max_favorable=?, max_adverse=?
        WHERE id=?
    """, (
        status, now, outcome_price,
        round(pnl_pct, 4), pnl_r,
        max_favorable, max_adverse,
        trade_id,
    ))
    conn.commit()
    log.info(f"  📊 Trade #{trade_id} → {status} | PnL: {pnl_pct:+.2f}% ({pnl_r}R)")


def expire_old_trades(conn: sqlite3.Connection, max_hours: int = 48):
    """Mark OPEN trades older than max_hours as EXPIRED."""
    from datetime import timedelta
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=max_hours)).isoformat()
    rows = conn.execute("""
        UPDATE trades SET status='EXPIRED', outcome_at=?
        WHERE status='OPEN' AND alerted_at < ?
    """, (datetime.now(timezone.utc).isoformat(), cutoff))
    if rows.rowcount > 0:
        conn.commit()
        log.info(f"  ⏰ Expired {rows.rowcount} stale trade(s) (>{max_hours}h old)")


# ─────────────────────────── PRICE CHECKER ────────────────────────────────────

def check_open_trades(conn: sqlite3.Connection, client) -> int:
    """
    For each OPEN trade, fetch the latest price and check if TP/SL was hit.
    Returns number of trades resolved.
    """
    trades  = get_open_trades(conn)
    if not trades:
        return 0

    resolved = 0
    for trade in trades:
        symbol = trade["symbol"]
        try:
            resp  = client.get_tickers(category="linear", symbol=symbol)
            tdata = resp["result"]["list"]
            if not tdata:
                continue
            price     = float(tdata[0]["lastPrice"])
            high_24h  = float(tdata[0].get("highPrice24h", price))
            low_24h   = float(tdata[0].get("lowPrice24h",  price))
        except Exception as e:
            log.debug(f"  Price check error {symbol}: {e}")
            continue

        sl  = trade["stop_loss"]
        tp1 = trade["take_profit_1"]
        tp2 = trade["take_profit_2"]
        direction = trade["direction"]

        status       = None
        outcome_price = price

        if direction == "LONG":
            if tp2 and price >= tp2:
                status, outcome_price = "TP2_HIT", tp2
            elif tp1 and price >= tp1:
                status, outcome_price = "TP1_HIT", tp1
            elif sl and price <= sl:
                status, outcome_price = "SL_HIT", sl
        else:  # SHORT
            if tp2 and price <= tp2:
                status, outcome_price = "TP2_HIT", tp2
            elif tp1 and price <= tp1:
                status, outcome_price = "TP1_HIT", tp1
            elif sl and price >= sl:
                status, outcome_price = "SL_HIT", sl

        if status:
            update_trade_outcome(
                conn, trade["id"], status, outcome_price,
                max_favorable = high_24h if direction == "LONG" else low_24h,
                max_adverse   = low_24h  if direction == "LONG" else high_24h,
            )
            resolved += 1
            _send_outcome_notification(trade, status, outcome_price)

    expire_old_trades(conn)
    return resolved


# ─────────────────────────── OUTCOME NOTIFICATION ─────────────────────────────

def _send_outcome_notification(trade: sqlite3.Row, status: str, outcome_price: float):
    """Send a Telegram message when a trade resolves. Imported lazily to avoid circular import."""
    try:
        from main import CONFIG, send_outcome_telegram
        send_outcome_telegram(trade, status, outcome_price, CONFIG)
    except Exception:
        pass  # non-critical


# ─────────────────────────── STATS QUERIES ────────────────────────────────────

def print_stats(conn: sqlite3.Connection):
    """Print a summary of trade performance to the log."""
    total = conn.execute("SELECT COUNT(*) FROM trades WHERE status != 'OPEN'").fetchone()[0]
    if total == 0:
        log.info("  No resolved trades yet.")
        return

    rows = conn.execute("""
        SELECT
            pattern,
            COUNT(*)                                        AS cnt,
            ROUND(AVG(pnl_r), 2)                           AS avg_r,
            ROUND(SUM(CASE WHEN pnl_r > 0 THEN 1.0 ELSE 0 END) * 100.0 / COUNT(*), 1) AS win_pct,
            SUM(CASE WHEN status='TP2_HIT' THEN 1 ELSE 0 END) AS tp2_hits,
            SUM(CASE WHEN status='SL_HIT'  THEN 1 ELSE 0 END) AS sl_hits
        FROM trades
        WHERE status NOT IN ('OPEN','EXPIRED')
        GROUP BY pattern
        ORDER BY avg_r DESC
    """).fetchall()

    log.info("─" * 55)
    log.info(f"  {'Pattern':<22} {'Cnt':>4} {'WinR%':>6} {'AvgR':>6} {'TP2':>4} {'SL':>4}")
    log.info("─" * 55)
    for r in rows:
        log.info(f"  {r['pattern']:<22} {r['cnt']:>4} {r['win_pct']:>5.1f}% {r['avg_r']:>6.2f} {r['tp2_hits']:>4} {r['sl_hits']:>4}")
    log.info("─" * 55)

    overall = conn.execute("""
        SELECT
            COUNT(*) as cnt,
            ROUND(AVG(pnl_r), 2) as avg_r,
            ROUND(SUM(CASE WHEN pnl_r > 0 THEN 1.0 ELSE 0 END) * 100.0 / COUNT(*), 1) as win_pct,
            ROUND(SUM(COALESCE(pnl_r, 0)), 2) as total_r
        FROM trades WHERE status NOT IN ('OPEN','EXPIRED')
    """).fetchone()
    log.info(f"  Overall: {overall['cnt']} trades | {overall['win_pct']}% win rate | "
             f"avg {overall['avg_r']}R | total {overall['total_r']}R")
    log.info("─" * 55)
