"""Official NSE end-of-day candles for gaps in the primary history feed."""

from functools import lru_cache
from io import StringIO
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


@lru_cache(maxsize=8)
def load_nse_bhavcopy(target_date):
    url = ("https://nsearchives.nseindia.com/products/content/"
           f"sec_bhavdata_full_{target_date:%d%m%Y}.csv")
    if not url.startswith("https://nsearchives.nseindia.com/"):
        raise ValueError("Only official NSE archive HTTPS URLs are permitted.")
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    # Guarded: URL scheme and NSE host explicitly validated above.
    with urlopen(request, timeout=15) as response:  # nosec B310
        body = response.read().decode("utf-8-sig")
    frame = pd.read_csv(StringIO(body), skipinitialspace=True)
    frame.columns = frame.columns.str.strip()
    required = {"SYMBOL", "SERIES", "DATE1", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE",
                "CLOSE_PRICE", "TTL_TRD_QNTY"}
    if not required.issubset(frame.columns):
        raise ValueError("The exchange response is missing required price columns.")
    frame["SYMBOL"] = frame["SYMBOL"].str.strip()
    frame["SERIES"] = frame["SERIES"].str.strip()
    dates = pd.to_datetime(frame["DATE1"].str.strip(), format="%d-%b-%Y", errors="coerce").dt.date
    if dates.isna().any() or not (dates == target_date).all():
        raise ValueError("The exchange report date does not match the requested session.")
    return frame


def fetch_nse_eod_candle(symbol, target_date):
    frame = load_nse_bhavcopy(target_date)
    selected = frame.loc[(frame["SYMBOL"] == symbol) & frame["SERIES"].isin(["EQ", "BE", "BZ"])]
    if len(selected) != 1:
        raise ValueError("No unique NSE equity price found for this symbol and session.")
    row = selected.iloc[0]
    values = [float(row[key]) for key in ("OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "TTL_TRD_QNTY")]
    if not np.isfinite(values).all():
        raise ValueError("The exchange candle contains non-finite values.")
    return pd.DataFrame([dict(timestamp=pd.Timestamp(target_date, tz="Asia/Kolkata"),
                              open=values[0], high=values[1], low=values[2], close=values[3],
                              volume=values[4], open_interest=0.0)])
