# Data Sources & Provenance

TradeIntel separates **synthetic test fixtures**, **public symbol reference catalogs**, and **user-fetched historical market data** so the open-source repository remains lightweight, reproducible, and legally compliant.

---

## 1. Included in Repository

| Path | Contents | Purpose | Redistribution Status |
| :--- | :--- | :--- | :--- |
| `data/samples/` | `sample_nifty50_daily.csv`, `sample_reliance_5min.csv`, `sample_with_anomalies.csv`, `create_samples.py` | Deterministic synthetic OHLCV fixtures (`[SYNTHETIC]`) for unit tests and CLI demos. | Safe & included (Apache-2.0) |
| `data/master/` | `indian_securities_master.json`, `nse_equities.csv` | Lightweight public NSE/BSE equity symbol catalog for offline search. | Public ticker/name reference only |

> [!WARNING]
> Synthetic sample fixtures are explicitly flagged `is_synthetic=True`. TradeIntel's `SignalGenerator` and ML pipelines **strictly refuse** to issue actionable signals from synthetic data.

---

## 2. User-Fetched External Sources (Not Bundled)

1. **Yahoo Finance (`src/data/providers/yahoo.py`)**
   - Symbols: `.NS` (NSE), `.BO` (BSE), `^NSEI` (Nifty 50), `^NSEBANK`, `^BSESN`, `^INDIAVIX`.
   - Rate limit: Throttled with exponential backoff.
   - Limitations: 15-minute delay during market hours; 1m data capped at 7 days, 5m–1h capped at 60 days; no F&O open interest; provider-adjusted splits may restate historical bars.
2. **Official NSE EOD Bhavcopy & Holidays (`src/data/providers/nse_eod.py`, `src/intelligence/daily/calendar.py`)**
   - Fetches official `sec_bhavdata_full_<DDMMYYYY>.csv` and NSE holiday master JSON via public HTTPS with SHA-256 verification and strict date/schema validation.
   - Used for independent close reconciliation in daily research workflows.
3. **Read-Only Broker Market Data Adapters (`src/intelligence/broker_data.py`)**
   - Explicit allowlisted **read-only** historical candle/quote endpoints (Angel, Upstox, Dhan, Kite).
   - Tokens must be supplied via environment variables (`TRADEINTEL_<PROVIDER>_TOKEN`) and are **never stored** in the repository. No order-routing routes exist.

---

## 3. Known Data Limitations

- **Survivorship Bias**: Public symbol lists reflect currently active listings; historical delisted/suspended constituents are not reconstructed.
- **Corporate Actions**: Unadjusted exchange bhavcopies require verified split/bonus/dividend adjustment factors before multi-year backtests can be considered survivorship- and split-clean.
- **Private Databases Excluded**: Local working `trading_journal.sqlite3`, `data/processed/`, and `<RUNTIME_DIR>/*.sqlite3` files are excluded via `.gitignore` and never published.
