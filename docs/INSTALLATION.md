# Installation & Quickstart Guide

## 1. Prerequisites

- **Python**: 3.11 or 3.12
- **OS**: Windows 10/11, Linux, or macOS
- **Memory**: 4 GB RAM minimum (8–16 GB recommended for multi-year DuckDB/LightGBM panels)
- **GPU**: Optional (all core ML models, backtesting, and dashboards run deterministically on CPU)

---

## 2. Clean Installation

```bash
git clone https://github.com/<your-github-username>/TradeIntel.git
cd TradeIntel

# Create and activate a virtual environment
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For development (testing, linting, security scanning):

```bash
pip install -r requirements-dev.txt
```

---

## 3. Environment Configuration

Copy the template environment and runtime configuration files if you want custom storage locations:

```bash
cp .env.example .env
cp config/quant_runtime.example.json config/quant_runtime.json
```

Supported environment variables:
- `TRADEINTEL_RUNTIME`: Directory for logs, research SQLite ledgers, and artifacts (defaults to `./runtime`).
- `TRADEINTEL_MARKET_DATA`: Directory for local Parquet candle partitions (defaults to `./data/processed`).
- `TRADEINTEL_RESEARCH_HOME`: Directory for daily research state (defaults to `$TRADEINTEL_RUNTIME/intelligence`).

---

## 4. Verify Installation

### Run the Offline Test Suite

```bash
pytest -c pyproject.toml tests -q
```

### Run the Reproducible Benchmark

```bash
python scripts/run_benchmark.py
```

### Run the Standalone Quickstart Example

```bash
python examples/quickstart_forecast_and_backtest.py
```

---

## 5. Launch the Local Dashboard

TradeIntel's Streamlit UI binds strictly to `127.0.0.1:8501` with telemetry disabled:

```bash
streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Then open `http://127.0.0.1:8501` in your browser.

---

## 6. Optional External Models (Not Bundled)

- **Chronos-Bolt Tiny** (`Apache-2.0`): Install `pip install -e ".[neural]"` and download `amazon/chronos-bolt-tiny` locally into `$TRADEINTEL_RUNTIME/models/chronos-bolt-tiny/`.
- **ProsusAI FinBERT** (`CC-BY-NC-SA-4.0`, noncommercial only): If used for personal noncommercial research, download `ProsusAI/finbert` locally into `$TRADEINTEL_RUNTIME/models/finbert/` and pass `noncommercial=True` to `src/quant/adapters.py::finbert()`.
