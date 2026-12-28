"""Bounded Yahoo quote batches; missing symbols remain explicit missing rows."""
import pandas as pd
import yfinance as yf
from src.data.yahoo_runtime import configure_yahoo_cache

from src.analysis.live_market import quote_from_candles


def extract_ticker_frame(download, ticker):
    if download is None or download.empty:
        return pd.DataFrame()
    if isinstance(download.columns, pd.MultiIndex):
        data = None
        for level in range(download.columns.nlevels):
            if ticker in download.columns.get_level_values(level):
                data = download.xs(ticker, level=level, axis=1).copy()
                break
        if data is None:
            return pd.DataFrame()
    else:
        data = download.copy()
    data.columns = [str(column).lower() for column in data.columns]
    data = data.reset_index()
    data = data.rename(columns={data.columns[0]: "timestamp"})
    return data


def fetch_quote_batch(symbols, now, downloader=None):
    if downloader is None:configure_yahoo_cache()
    if len(symbols) > 48:
        raise ValueError("Live requests are paginated into batches of at most 48 stocks.")
    downloader = downloader or yf.download
    error = None
    try:
        download = downloader([symbol + ".NS" for symbol in symbols], period="5d", interval="5m",
            group_by="ticker", auto_adjust=False, actions=False, progress=False, threads=4,
            prepost=False, timeout=8, multi_level_index=True)
    except Exception as exc:
        download, error = None, type(exc).__name__
    if download is not None and not download.empty and len(symbols) > 1 and not isinstance(download.columns, pd.MultiIndex):
        download, error = None, "Unlabelled multi-stock response"
    rows = []
    for symbol in symbols:
        try:
            frame = extract_ticker_frame(download, symbol + ".NS")
            row = quote_from_candles(frame, symbol, now)
        except (KeyError, TypeError, ValueError):
            row = quote_from_candles(pd.DataFrame(), symbol, now)
        if error:
            row["reason"] = "Price provider unavailable: " + error
        rows.append(row)
    return rows
