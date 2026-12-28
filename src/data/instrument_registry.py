"""
Instrument Registry for NSE/BSE Equities and F&O Derivatives.
Stores and resolves canonical instrument specifications backed by SQLite.
"""

import sqlite3
from datetime import datetime, date, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any, Union

import config.settings as _settings
from src.data.schemas import (
    Exchange,
    AssetClass,
    OptionType,
    InstrumentMetadata,
    generate_canonical_id,
)


class InstrumentRegistry:
    def __init__(self, db_path: Optional[Union[str, Path]] = None):
        self.db_path = Path(db_path) if db_path is not None else Path(_settings.DATABASE_PATH)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS instruments (
                    instrument_id TEXT PRIMARY KEY,
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    name TEXT,
                    asset_class TEXT NOT NULL,
                    underlying TEXT,
                    lot_size INTEGER NOT NULL DEFAULT 1,
                    tick_size REAL NOT NULL DEFAULT 0.05,
                    expiry_date TEXT,
                    strike_price REAL,
                    option_type TEXT,
                    sector TEXT,
                    industry TEXT,
                    is_fno INTEGER NOT NULL DEFAULT 0,
                    series TEXT DEFAULT 'EQ',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            # Safe schema migration for existing databases
            cols = [c[1] for c in conn.execute("PRAGMA table_info(instruments)").fetchall()]
            if "sector" not in cols:
                conn.execute("ALTER TABLE instruments ADD COLUMN sector TEXT")
            if "industry" not in cols:
                conn.execute("ALTER TABLE instruments ADD COLUMN industry TEXT")
            if "is_fno" not in cols:
                conn.execute("ALTER TABLE instruments ADD COLUMN is_fno INTEGER NOT NULL DEFAULT 0")
            if "series" not in cols:
                conn.execute("ALTER TABLE instruments ADD COLUMN series TEXT DEFAULT 'EQ'")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_inst_exch ON instruments(exchange)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_inst_sym ON instruments(symbol)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_inst_class ON instruments(asset_class)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_inst_sector ON instruments(sector)")
            conn.commit()

    def register_instrument(self, inst: InstrumentMetadata) -> str:
        """
        Registers or updates an instrument metadata record.
        Returns the canonical instrument_id.
        """
        inst_id = inst.instrument_id or generate_canonical_id(
            exchange=inst.exchange,
            symbol=inst.symbol,
            asset_class=inst.asset_class,
            underlying=inst.underlying,
            expiry_date=inst.expiry_date,
            strike_price=inst.strike_price,
            option_type=inst.option_type,
        )

        now = datetime.now(timezone.utc).isoformat()
        exp_str = inst.expiry_date.isoformat() if isinstance(inst.expiry_date, (date, datetime)) else (str(inst.expiry_date) if inst.expiry_date else None)
        opt_t = inst.option_type.value if isinstance(inst.option_type, OptionType) else (str(inst.option_type) if inst.option_type else None)

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO instruments (
                    instrument_id, exchange, symbol, name, asset_class,
                    underlying, lot_size, tick_size, expiry_date,
                    strike_price, option_type, sector, industry, is_fno, series,
                    is_active, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(instrument_id) DO UPDATE SET
                    name=excluded.name,
                    lot_size=excluded.lot_size,
                    tick_size=excluded.tick_size,
                    expiry_date=excluded.expiry_date,
                    strike_price=excluded.strike_price,
                    option_type=excluded.option_type,
                    sector=excluded.sector,
                    industry=excluded.industry,
                    is_fno=excluded.is_fno,
                    series=excluded.series,
                    is_active=excluded.is_active,
                    updated_at=excluded.updated_at
                """,
                (
                    inst_id,
                    inst.exchange.value if isinstance(inst.exchange, Exchange) else str(inst.exchange),
                    inst.symbol.upper(),
                    inst.name,
                    inst.asset_class.value if isinstance(inst.asset_class, AssetClass) else str(inst.asset_class),
                    inst.underlying.upper() if inst.underlying else None,
                    inst.lot_size,
                    inst.tick_size,
                    exp_str,
                    inst.strike_price,
                    opt_t,
                    inst.sector,
                    inst.industry,
                    1 if inst.is_fno else 0,
                    inst.series or "EQ",
                    1 if inst.is_active else 0,
                    now,
                    now,
                ),
            )
            conn.commit()
        return inst_id

    def get_instrument(self, instrument_id: str) -> Optional[InstrumentMetadata]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM instruments WHERE instrument_id = ?", (instrument_id,)
            ).fetchone()
            if not row:
                return None
            return self._row_to_metadata(row)

    def list_instruments(
        self,
        exchange: Optional[Union[str, Exchange]] = None,
        asset_class: Optional[Union[str, AssetClass]] = None,
        is_active: Optional[bool] = None,
    ) -> List[InstrumentMetadata]:
        query = "SELECT * FROM instruments WHERE 1=1"
        params = []

        if exchange:
            exch_str = exchange.value if isinstance(exchange, Exchange) else str(exchange)
            query += " AND exchange = ?"
            params.append(exch_str)
        if asset_class:
            ac_str = asset_class.value if isinstance(asset_class, AssetClass) else str(asset_class)
            query += " AND asset_class = ?"
            params.append(ac_str)
        if is_active is not None:
            query += " AND is_active = ?"
            params.append(1 if is_active else 0)

        query += " ORDER BY symbol ASC"

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_metadata(r) for r in rows]

    def search_instruments(self, search_term: str) -> List[InstrumentMetadata]:
        term = f"%{search_term.strip().upper()}%"
        query = """
        SELECT * FROM instruments
        WHERE symbol LIKE ? OR name LIKE ? OR instrument_id LIKE ? OR underlying LIKE ?
        ORDER BY symbol ASC
        LIMIT 50
        """
        with self._get_connection() as conn:
            rows = conn.execute(query, (term, term, term, term)).fetchall()
            return [self._row_to_metadata(r) for r in rows]

    def list_universe(self, exchange: Union[str, Exchange] = Exchange.NSE) -> List[InstrumentMetadata]:
        """Returns all registered equities and indices in the primary trading universe."""
        exch_str = exchange.value if isinstance(exchange, Exchange) else str(exchange)
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM instruments WHERE exchange = ? AND asset_class IN ('EQUITY', 'INDEX') ORDER BY symbol ASC",
                (exch_str,)
            ).fetchall()
            return [self._row_to_metadata(r) for r in rows]

    def list_sectors(self) -> List[str]:
        """Returns unique sectors available across registered instruments."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT sector FROM instruments WHERE sector IS NOT NULL AND sector != '' ORDER BY sector ASC"
            ).fetchall()
            return [r[0] for r in rows]

    def get_instruments_by_sector(self, sector: str) -> List[InstrumentMetadata]:
        """Returns all instruments belonging to a specific sector."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM instruments WHERE sector = ? ORDER BY symbol ASC",
                (sector,)
            ).fetchall()
            return [self._row_to_metadata(r) for r in rows]

    def list_fno_instruments(self) -> List[InstrumentMetadata]:
        """Returns all equities or indices eligible for F&O derivatives trading."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM instruments WHERE is_fno = 1 ORDER BY symbol ASC"
            ).fetchall()
            return [self._row_to_metadata(r) for r in rows]

    def _row_to_metadata(self, row: sqlite3.Row) -> InstrumentMetadata:
        exp_d = None
        if row["expiry_date"]:
            try:
                exp_d = date.fromisoformat(row["expiry_date"][:10])
            except Exception:
                exp_d = None

        opt_t = None
        if row["option_type"]:
            opt_t = OptionType(row["option_type"])

        # Check for optional migrated columns
        keys = row.keys()
        sector = row["sector"] if "sector" in keys else None
        industry = row["industry"] if "industry" in keys else None
        is_fno = bool(row["is_fno"]) if "is_fno" in keys else False
        series = row["series"] if "series" in keys else "EQ"

        return InstrumentMetadata(
            instrument_id=row["instrument_id"],
            symbol=row["symbol"],
            name=row["name"] or "",
            exchange=Exchange(row["exchange"]),
            asset_class=AssetClass(row["asset_class"]),
            lot_size=row["lot_size"],
            tick_size=row["tick_size"],
            strike_price=row["strike_price"],
            expiry_date=exp_d,
            option_type=opt_t,
            underlying=row["underlying"],
            sector=sector,
            industry=industry,
            is_fno=is_fno,
            series=series,
            is_active=bool(row["is_active"]),
        )
