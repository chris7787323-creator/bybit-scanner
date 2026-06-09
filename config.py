"""
config.py — loads /home/chris/data/config.toml
Falls back to environment variables if config file is missing.
"""
import os
import sys
import logging

log = logging.getLogger("scanner")

DATA_DIR        = "/home/chris/data"
CONFIG_PATH     = os.path.join(DATA_DIR, "config.toml")
DB_PATH         = os.path.join(DATA_DIR, "trades.db")
LOG_PATH        = os.path.join(DATA_DIR, "scanner.log")


def load() -> dict:
    """Load config from TOML file, fall back to env vars."""
    cfg = _defaults()

    if os.path.exists(CONFIG_PATH):
        try:
            import tomllib  # Python 3.11+
        except ImportError:
            try:
                import tomli as tomllib  # pip install tomli
            except ImportError:
                log.warning("tomllib not available — using env vars only. "
                            "Install tomli: pip install tomli")
                tomllib = None

        if tomllib:
            try:
                with open(CONFIG_PATH, "rb") as f:
                    data = tomllib.load(f)
                cfg["TELEGRAM_BOT_TOKEN"] = data.get("telegram", {}).get("bot_token", cfg["TELEGRAM_BOT_TOKEN"])
                cfg["TELEGRAM_CHAT_ID"]   = data.get("telegram", {}).get("chat_id",   cfg["TELEGRAM_CHAT_ID"])
                cfg["BYBIT_TESTNET"]      = data.get("bybit",    {}).get("testnet",   cfg["BYBIT_TESTNET"])
                cfg["INTERVAL_MINUTES"]   = data.get("scanner",  {}).get("interval_minutes", cfg["INTERVAL_MINUTES"])
                cfg["CANDLE_TF"]          = str(data.get("scanner",  {}).get("candle_tf",        cfg["CANDLE_TF"]))
                cfg["CANDLE_LOOKBACK"]    = data.get("scanner",  {}).get("candle_lookback",  cfg["CANDLE_LOOKBACK"])
                cfg["COOLDOWN_MINUTES"]   = data.get("scanner",  {}).get("cooldown_minutes", cfg["COOLDOWN_MINUTES"])
                cfg["MIN_RR_TP1"]         = data.get("filters",  {}).get("min_rr_tp1", cfg["MIN_RR_TP1"])
                cfg["MIN_RR_TP2"]         = data.get("filters",  {}).get("min_rr_tp2", cfg["MIN_RR_TP2"])
                cfg["DATA_DIR"]           = data.get("data",     {}).get("dir",         cfg["DATA_DIR"])
                log.info(f"Config loaded from {CONFIG_PATH}")
            except Exception as e:
                log.error(f"Failed to parse {CONFIG_PATH}: {e} — using defaults")
    else:
        log.warning(f"Config file not found at {CONFIG_PATH}")
        log.warning(f"  → Copy config.example.toml to {CONFIG_PATH} and fill in your values")
        log.warning(f"  → Falling back to environment variables")

    # Env vars always override file (useful for Docker / systemd overrides)
    if os.getenv("TELEGRAM_BOT_TOKEN"):
        cfg["TELEGRAM_BOT_TOKEN"] = os.getenv("TELEGRAM_BOT_TOKEN")
    if os.getenv("TELEGRAM_CHAT_ID"):
        cfg["TELEGRAM_CHAT_ID"] = os.getenv("TELEGRAM_CHAT_ID")

    _validate(cfg)
    return cfg


def _defaults() -> dict:
    return {
        "TELEGRAM_BOT_TOKEN": os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN"),
        "TELEGRAM_CHAT_ID":   os.getenv("TELEGRAM_CHAT_ID",   "YOUR_CHAT_ID"),
        "BYBIT_TESTNET":      False,
        "INTERVAL_MINUTES":   5,
        "CANDLE_TF":          "15",
        "CANDLE_LOOKBACK":    80,
        "COOLDOWN_MINUTES":   60,
        "MIN_RR_TP1":         1.0,
        "MIN_RR_TP2":         1.5,
        "DATA_DIR":           DATA_DIR,
    }


def _validate(cfg: dict):
    if cfg["TELEGRAM_BOT_TOKEN"] == "YOUR_BOT_TOKEN":
        log.warning("⚠️  Telegram bot token not configured — alerts won't send")
    if cfg["TELEGRAM_CHAT_ID"] == "YOUR_CHAT_ID":
        log.warning("⚠️  Telegram chat ID not configured — alerts won't send")
    os.makedirs(cfg["DATA_DIR"], exist_ok=True)
