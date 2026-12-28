"""Pytest configuration ensuring offline test runs never write into the repository tree."""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

_PYTEST_SANDBOX: Path | None = None


def pytest_configure(config) -> None:
    global _PYTEST_SANDBOX
    if _PYTEST_SANDBOX is not None:
        return
    sandbox = Path(tempfile.mkdtemp(prefix="tradeintel_pytest_"))
    _PYTEST_SANDBOX = sandbox
    atexit.register(lambda: shutil.rmtree(sandbox, ignore_errors=True))

    os.environ.setdefault("TRADEINTEL_RUNTIME", str(sandbox / "runtime"))
    os.environ.setdefault("TRADEINTEL_RESEARCH_HOME", str(sandbox / "research_home"))
    os.environ.setdefault("TRADEINTEL_MARKET_DATA", str(sandbox / "processed"))

    import config.settings as settings
    import src.analysis.forward_paper_trading as forward_paper_trading

    settings.PROCESSED_DATA_DIR = Path(os.environ["TRADEINTEL_MARKET_DATA"])
    settings.MANIFESTS_DIR = sandbox / "manifests"
    settings.CACHE_DIR = sandbox / "cache"
    settings.DATABASE_PATH = sandbox / "trading_journal.sqlite3"
    forward_paper_trading.DB_PATH = str(sandbox / "phase12f" / "paper_trading_journal.db")
    forward_paper_trading.CSV_TRADES_PATH = str(sandbox / "phase12f" / "forward_trades.csv")
    forward_paper_trading.CSV_SIGNALS_PATH = str(sandbox / "phase12f" / "forward_signals.csv")
