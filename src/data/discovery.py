"""
Global Stock Discovery Engine for Indian Equities, ETFs, Indices, and Derivatives.
Provides real-time multi-criteria search, exchange symbol resolution, and caching status.
"""

import csv
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import yfinance as yf

from config.settings import BASE_DIR, DATABASE_PATH, PROCESSED_DATA_DIR
from src.data.schemas import Exchange, AssetClass, generate_canonical_id
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore

MASTER_FILE = BASE_DIR / "data/master/indian_securities_master.json"
NSE_EQUITY_FILE = BASE_DIR / "data/master/nse_equities.csv"


class SearchResultItem:
    def __init__(
        self,
        symbol: str,
        name: str,
        exchange: str,
        asset_class: str = "EQUITY",
        sector: Optional[str] = None,
        industry: Optional[str] = None,
        is_fno: bool = False,
        is_cached: bool = False,
        source: str = "LOCAL_MASTER",
        latest_date: Optional[str] = None,
        bars_count: int = 0,
    ):
        self.symbol = symbol.upper()
        self.name = name
        self.exchange = exchange.upper()
        self.asset_class = asset_class.upper()
        self.sector = sector or "General"
        self.industry = industry or "General"
        self.is_fno = is_fno
        self.is_cached = is_cached
        self.source = source
        self.latest_date = latest_date
        self.bars_count = bars_count
        self.canonical_id = f"{self.exchange}:{self.symbol}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "exchange": self.exchange,
            "asset_class": self.asset_class,
            "sector": self.sector,
            "industry": self.industry,
            "is_fno": self.is_fno,
            "is_cached": self.is_cached,
            "source": self.source,
            "latest_date": self.latest_date,
            "bars_count": self.bars_count,
            "canonical_id": self.canonical_id,
        }


class GlobalStockDiscoveryEngine:
    """
    Search and discovery service allowing users to search any listed Indian security
    by company name, NSE/BSE symbol, or identifier with instant cache resolution.
    """

    def __init__(
        self,
        registry: Optional[InstrumentRegistry] = None,
        candle_store: Optional[ParquetCandleStore] = None,
        master_path: Path = MASTER_FILE,
    ):
        self.registry = registry or InstrumentRegistry(DATABASE_PATH)
        self.candle_store = candle_store or ParquetCandleStore(PROCESSED_DATA_DIR)
        self.master_path = Path(master_path)
        self._master_items: List[Dict[str, Any]] = []
        self._load_master()

    def _load_master(self) -> None:
        if self.master_path.exists():
            try:
                with open(self.master_path, "r", encoding="utf-8") as f:
                    self._master_items = json.load(f)
            except Exception:
                self._master_items = []
        else:
            self._master_items = []

        # Full offline NSE master plus refreshed exchange snapshots. Custom
        # masters used by callers/tests remain isolated from global catalogs.
        if self.master_path == MASTER_FILE:
            from src.quant.universe import Universe, parse_master
            merged = {(row['exchange'], row['symbol']): row for row in self._master_items}
            if NSE_EQUITY_FILE.is_file():
                for row in parse_master(NSE_EQUITY_FILE.read_text(encoding='utf-8-sig'), 'NSE'):
                    key = ('NSE', row['symbol'])
                    merged.setdefault(key, dict(row, asset_class='EQUITY'))
            snapshots = Universe(BASE_DIR / 'data/master/universe')
            for exchange in ('NSE', 'BSE'):
                snapshot = snapshots.latest(exchange)
                if snapshot:
                    if snapshot.get('full_snapshot'):
                        active = {row['symbol'] for row in snapshot['rows']}
                        merged = {key:value for key,value in merged.items() if key[0]!=exchange or key[1] in active}
                    for row in snapshot['rows']:
                        key = (exchange, row['symbol'])
                        previous = merged.get(key, {})
                        merged[key] = {**previous, **row, 'asset_class':'EQUITY',
                                       'is_fno':previous.get('is_fno', False),
                                       'source':snapshot['source']}
            self._master_items = list(merged.values())

    def list_nse_equities(self) -> List[Dict[str, Any]]:
        """Merge the offline catalog and active registry before applying UI filters."""
        equities = {
            item["symbol"].upper(): {
                **item,
                "symbol": item["symbol"].upper(), "name": item["name"],
                "sector": item.get("sector") or "General", "exchange": "NSE",
                "is_fno": bool(item.get("is_fno")),
            }
            for item in self._master_items
            if item["exchange"].upper() == "NSE"
            and item.get("asset_class", "EQUITY").upper() == "EQUITY"
        }
        if self.master_path == MASTER_FILE and NSE_EQUITY_FILE.is_file():
            with NSE_EQUITY_FILE.open(encoding="utf-8-sig", newline="") as file:
                for row in csv.DictReader(file):
                    symbol = row["SYMBOL"].strip().upper()
                    item = equities.setdefault(symbol, {
                        "symbol": symbol, "sector": "General", "exchange": "NSE", "is_fno": False,
                    })
                    item["name"] = row["NAME OF COMPANY"].strip()
                    item["listing_date"] = row.get(" DATE OF LISTING", row.get("DATE OF LISTING", "")).strip()
        for inst in self.registry.list_instruments(exchange=Exchange.NSE, asset_class=AssetClass.EQUITY):
            previous = equities.pop(inst.symbol, {})
            if inst.is_active:
                equities[inst.symbol] = {
                    **previous,
                    "symbol": inst.symbol, "name": inst.name or previous.get("name", inst.symbol),
                    "sector": inst.sector or previous.get("sector", "General"), "exchange": "NSE",
                    "is_fno": inst.is_fno or previous.get("is_fno", False),
                    "listing_date": previous.get("listing_date", ""),
                }
        if self.master_path == MASTER_FILE:
            from src.quant.universe import Universe
            universe = Universe(BASE_DIR / 'data/master/universe')
            snapshot = universe.latest('NSE')
            if snapshot and snapshot.get('full_snapshot'):
                active = {row['symbol'] for row in snapshot['rows']}
                equities = {key:value for key,value in equities.items() if key in active}
            fno = universe.latest('NSE_FNO')
            if fno:
                eligible = set(fno['symbols'])
                for row in equities.values():
                    row['is_fno'] = row['symbol'] in eligible
                    row['fno_observed_at'] = fno['observed_at']
        return sorted(equities.values(), key=lambda item: item["symbol"])

    def list_equities(self, exchange=None):
        """Full NSE/BSE catalog; UI pagination must happen after filtering."""
        rows = self.list_nse_equities() if exchange in (None, 'NSE') else []
        if exchange in (None, 'BSE'):
            rows.extend({**row, 'sector':row.get('sector') or 'General', 'is_fno':False}
                        for row in self._master_items if row['exchange']=='BSE'
                        and row.get('asset_class','EQUITY')=='EQUITY')
        return sorted(rows, key=lambda r:(r['exchange'], r['symbol']))

    def get_cached_inventory(self) -> Dict[str, Dict[str, Any]]:
        """Returns map of all locally stored Parquet datasets."""
        cached = {}
        root = getattr(self.candle_store, "root_dir", getattr(self.candle_store, "storage_dir", PROCESSED_DATA_DIR))
        for exch in (Exchange.NSE, Exchange.BSE):
            folder = Path(root) / exch.value / "1d"
            if folder.exists():
                for p_file in folder.glob("*.parquet"):
                    sym = p_file.stem.replace(f"{exch.value}_", "")
                    inst_id = f"{exch.value}:{sym}"
                    try:
                        df = self.candle_store.load_candles(inst_id, "1d", exch)
                        if df is not None and not df.empty:
                            cached[inst_id] = {
                                "bars": len(df),
                                "latest": str(df["timestamp"].max())[:10],
                            }
                    except Exception:
                        pass
        return cached

    def search(
        self,
        query: str,
        exchange_filter: Optional[str] = None,
        asset_class_filter: Optional[str] = None,
        limit: int = 20,
    ) -> List[SearchResultItem]:
        """
        Executes fast multi-criteria search across symbol, name, exchange, and asset class.
        Flags whether the security already has historical Parquet data cached locally.
        """
        q = query.strip().upper()
        if not q:
            # If query is empty, return top cached/catalog items
            cached_inventory = self.get_cached_inventory()
            results: List[SearchResultItem] = []
            seen_keys = set()
            for item in self._master_items:
                sym = item["symbol"].upper()
                exch = item["exchange"].upper()
                ac = item.get("asset_class", "EQUITY").upper()
                if exchange_filter and exch != exchange_filter.upper():
                    continue
                if asset_class_filter and ac != asset_class_filter.upper():
                    continue
                key = f"{exch}:{sym}"
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                cache_info = cached_inventory.get(key)
                results.append(
                    SearchResultItem(
                        symbol=item["symbol"],
                        name=item["name"],
                        exchange=exch,
                        asset_class=item.get("asset_class", "EQUITY"),
                        sector=item.get("sector"),
                        industry=item.get("industry"),
                        is_fno=item.get("is_fno", False),
                        is_cached=cache_info is not None,
                        source="LOCAL_MASTER",
                        latest_date=cache_info["latest"] if cache_info else None,
                        bars_count=cache_info["bars"] if cache_info else 0,
                    )
                )
                if len(results) >= limit:
                    break
            return results

        cached_inventory = self.get_cached_inventory()
        results: List[SearchResultItem] = []
        seen_keys = set()

        # 1. Search SQLite Registry first
        registry_matches = self.registry.search_instruments(q)
        for inst in registry_matches:
            exch_str = inst.exchange.value.upper()
            ac_str = inst.asset_class.value.upper()
            if exchange_filter and exch_str != exchange_filter.upper():
                continue
            if asset_class_filter and ac_str != asset_class_filter.upper():
                continue
            key = f"{exch_str}:{inst.symbol}"
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cache_info = cached_inventory.get(key)
            results.append(
                SearchResultItem(
                    symbol=inst.symbol,
                    name=inst.name or inst.symbol,
                    exchange=inst.exchange.value,
                    asset_class=inst.asset_class.value,
                    sector=inst.sector,
                    industry=inst.industry,
                    is_fno=inst.is_fno,
                    is_cached=cache_info is not None,
                    source="LOCAL_REGISTRY",
                    latest_date=cache_info["latest"] if cache_info else None,
                    bars_count=cache_info["bars"] if cache_info else 0,
                )
            )

        # 2. Search Offline Master Index
        for item in self._master_items:
            sym = item["symbol"].upper()
            name = item["name"].upper()
            exch = item["exchange"].upper()
            ac = item.get("asset_class", "EQUITY").upper()
            key = f"{exch}:{sym}"

            if key in seen_keys:
                continue

            if exchange_filter and exch != exchange_filter.upper():
                continue
            if asset_class_filter and ac != asset_class_filter.upper():
                continue

            # Matching logic: exact symbol, prefix, or word boundary in name
            match = False
            if sym == q or sym.startswith(q) or q in sym:
                match = True
            elif q in name or any(part.startswith(q) for part in name.split()):
                match = True

            if match:
                seen_keys.add(key)
                cache_info = cached_inventory.get(key)
                results.append(
                    SearchResultItem(
                        symbol=item["symbol"],
                        name=item["name"],
                        exchange=exch,
                        asset_class=item.get("asset_class", "EQUITY"),
                        sector=item.get("sector"),
                        industry=item.get("industry"),
                        is_fno=item.get("is_fno", False),
                        is_cached=cache_info is not None,
                        source="LOCAL_MASTER",
                        latest_date=cache_info["latest"] if cache_info else None,
                        bars_count=cache_info["bars"] if cache_info else 0,
                    )
                )

            if len(results) >= limit * 2:
                break

        # 3. Direct Symbol Resolution Fallback (User typed specific ticker e.g. HAL, DMART, BOMDYEING)
        if len(results) == 0:
            direct_res = self.probe_online_symbol(q)
            if direct_res:
                results.append(direct_res)

        # Sort: Exact match first, then cached, then prefix
        def rank_score(item: SearchResultItem) -> tuple:
            is_exact = item.symbol == q
            is_prefix = item.symbol.startswith(q)
            return (not is_exact, not is_prefix, not item.is_cached, item.symbol)

        results.sort(key=rank_score)
        return results[:limit]

    def probe_online_symbol(self, query_symbol: str) -> Optional[SearchResultItem]:
        """
        Probes public provider to check if an unregistered symbol is a valid listed security.
        Does NOT download multi-year data; checks metadata availability only.
        """
        clean = query_symbol.strip().upper()
        # Clean potential user extensions
        base_sym = clean.replace(".NS", "").replace(".BO", "")

        # Try NSE first, then BSE
        candidates = [
            (base_sym, Exchange.NSE, f"{base_sym}.NS"),
            (base_sym, Exchange.BSE, f"{base_sym}.BO"),
        ]

        for s, exch, ticker_str in candidates:
            try:
                t = yf.Ticker(ticker_str)
                hist = t.history(period="1d")
                if hist is not None and not hist.empty:
                    info = t.info or {}
                    c_name = info.get("shortName") or info.get("longName") or f"{s} Ltd"
                    sector = info.get("sector") or "General"
                    industry = info.get("industry") or "General"
                    return SearchResultItem(
                        symbol=s,
                        name=c_name,
                        exchange=exch.value,
                        asset_class="EQUITY",
                        sector=sector,
                        industry=industry,
                        is_fno=False,
                        is_cached=False,
                        source="ONLINE_PROVIDER",
                    )
            except Exception:
                continue

        return None
