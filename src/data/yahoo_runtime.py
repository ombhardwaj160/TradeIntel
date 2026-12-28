"""One D: cache per process so UI and research workers do not share SQLite locks."""
import os
from threading import Lock
from src.quant.control import runtime
_lock=Lock()
_configured=None


def configure_yahoo_cache():
    global _configured
    with _lock:
        if _configured is None:
            import yfinance as yf
            path=runtime()/'cache/yfinance'/str(os.getpid());path.mkdir(parents=True,exist_ok=True)
            yf.set_tz_cache_location(str(path));_configured=path
    return _configured
