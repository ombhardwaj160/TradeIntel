"""
Initial Market Universe definitions for Indian Equities, Benchmark Indices, Sector Indices, and Derivatives Contracts.
Structured metadata foundation for Phase 12A Universe Expansion.
"""

from typing import List, Dict, Any, Optional
from datetime import date
from src.data.schemas import (
    Exchange,
    AssetClass,
    OptionType,
    InstrumentMetadata,
    generate_canonical_id,
)
from src.data.instrument_registry import InstrumentRegistry


# -------------------------------------------------------------------------
# 1. Core Benchmark Indices (4 Genuine Indices)
# -------------------------------------------------------------------------
BENCHMARK_INDICES: List[Dict[str, Any]] = [
    {
        "symbol": "NIFTY50",
        "name": "NIFTY 50 Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 25,
        "tick_size": 0.05,
        "sector": "Broad Market",
        "industry": "Benchmark Index",
        "is_fno": True,
        "yahoo_ticker": "^NSEI",
    },
    {
        "symbol": "BANKNIFTY",
        "name": "NIFTY Bank Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 15,
        "tick_size": 0.05,
        "sector": "Financial Services",
        "industry": "Banking Benchmark",
        "is_fno": True,
        "yahoo_ticker": "^NSEBANK",
    },
    {
        "symbol": "NIFTYNEXT50",
        "name": "NIFTY Next 50 Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 10,
        "tick_size": 0.05,
        "sector": "Broad Market",
        "industry": "Large-Mid Benchmark",
        "is_fno": False,
        "yahoo_ticker": "^CRSLDX",
    },
    {
        "symbol": "INDIAVIX",
        "name": "India VIX Volatility Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 1,
        "tick_size": 0.05,
        "sector": "Volatility",
        "industry": "Market Sentiment",
        "is_fno": False,
        "yahoo_ticker": "^INDIAVIX",
    },
]

# -------------------------------------------------------------------------
# 2. Sectoral Indices (8 Genuine Sector Indices)
# -------------------------------------------------------------------------
SECTOR_INDICES: List[Dict[str, Any]] = [
    {
        "symbol": "NIFTYIT",
        "name": "NIFTY IT Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 25,
        "tick_size": 0.05,
        "sector": "Information Technology",
        "industry": "IT Sector Index",
        "is_fno": False,
        "yahoo_ticker": "^CNXIT",
    },
    {
        "symbol": "NIFTYAUTO",
        "name": "NIFTY Auto Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 25,
        "tick_size": 0.05,
        "sector": "Automobile",
        "industry": "Auto Sector Index",
        "is_fno": False,
        "yahoo_ticker": "^CNXAUTO",
    },
    {
        "symbol": "NIFTYPHARMA",
        "name": "NIFTY Pharma Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 25,
        "tick_size": 0.05,
        "sector": "Healthcare",
        "industry": "Pharma Sector Index",
        "is_fno": False,
        "yahoo_ticker": "^CNXPHARMA",
    },
    {
        "symbol": "NIFTYFMCG",
        "name": "NIFTY FMCG Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 25,
        "tick_size": 0.05,
        "sector": "Consumer Staples",
        "industry": "FMCG Sector Index",
        "is_fno": False,
        "yahoo_ticker": "^CNXFMCG",
    },
    {
        "symbol": "NIFTYMETAL",
        "name": "NIFTY Metal Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 25,
        "tick_size": 0.05,
        "sector": "Materials",
        "industry": "Metals & Mining Index",
        "is_fno": False,
        "yahoo_ticker": "^CNXMETAL",
    },
    {
        "symbol": "NIFTYREALTY",
        "name": "NIFTY Realty Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 25,
        "tick_size": 0.05,
        "sector": "Real Estate",
        "industry": "Realty Sector Index",
        "is_fno": False,
        "yahoo_ticker": "^CNXREALTY",
    },
    {
        "symbol": "NIFTYENERGY",
        "name": "NIFTY Energy Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 25,
        "tick_size": 0.05,
        "sector": "Energy",
        "industry": "Energy Sector Index",
        "is_fno": False,
        "yahoo_ticker": "^CNXENERGY",
    },
    {
        "symbol": "NIFTYPSUBANK",
        "name": "NIFTY PSU Bank Index",
        "exchange": Exchange.NSE,
        "asset_class": AssetClass.INDEX,
        "lot_size": 25,
        "tick_size": 0.05,
        "sector": "Financial Services",
        "industry": "Public Banks Index",
        "is_fno": False,
        "yahoo_ticker": "^CNXPSUBANK",
    },
]

# -------------------------------------------------------------------------
# 3. 50 Highly Liquid NSE Equities (Representing Major Sectors & F&O)
# -------------------------------------------------------------------------
EQUITY_UNIVERSE_50: List[Dict[str, Any]] = [
    # Energy / Oil & Gas
    {"symbol": "RELIANCE", "name": "Reliance Industries Ltd", "sector": "Energy", "industry": "Integrated Oil & Gas / Telecom", "lot_size": 250, "is_fno": True},
    {"symbol": "ONGC", "name": "Oil & Natural Gas Corp Ltd", "sector": "Energy", "industry": "Oil Exploration & Production", "lot_size": 2250, "is_fno": True},
    {"symbol": "BPCL", "name": "Bharat Petroleum Corp Ltd", "sector": "Energy", "industry": "Refining & Marketing", "lot_size": 1800, "is_fno": True},
    {"symbol": "COALINDIA", "name": "Coal India Ltd", "sector": "Energy", "industry": "Coal Mining", "lot_size": 2100, "is_fno": True},

    # Information Technology
    {"symbol": "TCS", "name": "Tata Consultancy Services Ltd", "sector": "Information Technology", "industry": "IT Consulting & Software", "lot_size": 175, "is_fno": True},
    {"symbol": "INFY", "name": "Infosys Ltd", "sector": "Information Technology", "industry": "IT Consulting & Software", "lot_size": 400, "is_fno": True},
    {"symbol": "HCLTECH", "name": "HCL Technologies Ltd", "sector": "Information Technology", "industry": "IT Consulting & Services", "lot_size": 350, "is_fno": True},
    {"symbol": "TECHM", "name": "Tech Mahindra Ltd", "sector": "Information Technology", "industry": "Telecom & IT Services", "lot_size": 600, "is_fno": True},
    {"symbol": "WIPRO", "name": "Wipro Ltd", "sector": "Information Technology", "industry": "IT Consulting & Services", "lot_size": 1500, "is_fno": True},

    # Financial Services (Banking, NBFC, Insurance)
    {"symbol": "HDFCBANK", "name": "HDFC Bank Ltd", "sector": "Financial Services", "industry": "Private Sector Bank", "lot_size": 550, "is_fno": True},
    {"symbol": "ICICIBANK", "name": "ICICI Bank Ltd", "sector": "Financial Services", "industry": "Private Sector Bank", "lot_size": 700, "is_fno": True},
    {"symbol": "SBIN", "name": "State Bank of India", "sector": "Financial Services", "industry": "Public Sector Bank", "lot_size": 750, "is_fno": True},
    {"symbol": "KOTAKBANK", "name": "Kotak Mahindra Bank Ltd", "sector": "Financial Services", "industry": "Private Sector Bank", "lot_size": 400, "is_fno": True},
    {"symbol": "AXISBANK", "name": "Axis Bank Ltd", "sector": "Financial Services", "industry": "Private Sector Bank", "lot_size": 625, "is_fno": True},
    {"symbol": "INDUSINDBK", "name": "IndusInd Bank Ltd", "sector": "Financial Services", "industry": "Private Sector Bank", "lot_size": 500, "is_fno": True},
    {"symbol": "BAJFINANCE", "name": "Bajaj Finance Ltd", "sector": "Financial Services", "industry": "NBFC / Consumer Lending", "lot_size": 125, "is_fno": True},
    {"symbol": "BAJAJFINSV", "name": "Bajaj Finserv Ltd", "sector": "Financial Services", "industry": "Holding Company / Insurance", "lot_size": 500, "is_fno": True},
    {"symbol": "SBILIFE", "name": "SBI Life Insurance Co Ltd", "sector": "Financial Services", "industry": "Life Insurance", "lot_size": 750, "is_fno": True},
    {"symbol": "HDFCLIFE", "name": "HDFC Life Insurance Co Ltd", "sector": "Financial Services", "industry": "Life Insurance", "lot_size": 1100, "is_fno": True},

    # Consumer Discretionary & Automobile
    {"symbol": "MARUTI", "name": "Maruti Suzuki India Ltd", "sector": "Consumer Discretionary", "industry": "Passenger Cars & Utility Vehicles", "lot_size": 50, "is_fno": True},
    {"symbol": "BAJAJ-AUTO", "name": "Bajaj Auto Ltd", "sector": "Consumer Discretionary", "industry": "Two-Wheelers & Three-Wheelers", "lot_size": 125, "is_fno": True},
    {"symbol": "M&M", "name": "Mahindra & Mahindra Ltd", "sector": "Consumer Discretionary", "industry": "Automobiles & Farm Equipment", "lot_size": 350, "is_fno": True},
    {"symbol": "HEROMOTOCO", "name": "Hero MotoCorp Ltd", "sector": "Consumer Discretionary", "industry": "Two-Wheelers", "lot_size": 150, "is_fno": True},
    {"symbol": "EICHERMOT", "name": "Eicher Motors Ltd", "sector": "Consumer Discretionary", "industry": "Commercial Vehicles & Royal Enfield", "lot_size": 150, "is_fno": True},
    {"symbol": "TITAN", "name": "Titan Company Ltd", "sector": "Consumer Discretionary", "industry": "Gems, Jewellery & Watches", "lot_size": 175, "is_fno": True},
    {"symbol": "TRENT", "name": "Trent Ltd", "sector": "Consumer Discretionary", "industry": "Apparel & Retail Chains", "lot_size": 200, "is_fno": True},

    # Consumer Staples / FMCG
    {"symbol": "ITC", "name": "ITC Ltd", "sector": "Consumer Staples", "industry": "Cigarettes, FMCG, Hotels & Paper", "lot_size": 1600, "is_fno": True},
    {"symbol": "HINDUNILVR", "name": "Hindustan Unilever Ltd", "sector": "Consumer Staples", "industry": "Personal Care & Home Products", "lot_size": 300, "is_fno": True},
    {"symbol": "NESTLEIND", "name": "Nestle India Ltd", "sector": "Consumer Staples", "industry": "Packaged Foods & Dairy", "lot_size": 25, "is_fno": True},
    {"symbol": "BRITANNIA", "name": "Britannia Industries Ltd", "sector": "Consumer Staples", "industry": "Bakery & Biscuits", "lot_size": 200, "is_fno": True},
    {"symbol": "TATACONSUM", "name": "Tata Consumer Products Ltd", "sector": "Consumer Staples", "industry": "Tea, Coffee & Food Products", "lot_size": 900, "is_fno": True},
    {"symbol": "VBL", "name": "Varun Beverages Ltd", "sector": "Consumer Staples", "industry": "Beverages & PepsiCo Bottler", "lot_size": 1000, "is_fno": True},

    # Healthcare / Pharmaceuticals
    {"symbol": "SUNPHARMA", "name": "Sun Pharmaceutical Industries Ltd", "sector": "Healthcare", "industry": "Formulations & Specialty Pharma", "lot_size": 350, "is_fno": True},
    {"symbol": "CIPLA", "name": "Cipla Ltd", "sector": "Healthcare", "industry": "Respiratory & Anti-infectives", "lot_size": 650, "is_fno": True},
    {"symbol": "DRREDDY", "name": "Dr. Reddy's Laboratories Ltd", "sector": "Healthcare", "industry": "Generics & Active Ingredients", "lot_size": 125, "is_fno": True},
    {"symbol": "DIVISLAB", "name": "Divi's Laboratories Ltd", "sector": "Healthcare", "industry": "Active Pharmaceutical Ingredients", "lot_size": 100, "is_fno": True},
    {"symbol": "APOLLOHOSP", "name": "Apollo Hospitals Enterprise Ltd", "sector": "Healthcare", "industry": "Hospitals & Healthcare Services", "lot_size": 125, "is_fno": True},

    # Materials (Metals, Mining, Cement & Chemicals)
    {"symbol": "TATASTEEL", "name": "Tata Steel Ltd", "sector": "Materials", "industry": "Iron & Steel Production", "lot_size": 5500, "is_fno": True},
    {"symbol": "JSWSTEEL", "name": "JSW Steel Ltd", "sector": "Materials", "industry": "Steel Manufacturing", "lot_size": 675, "is_fno": True},
    {"symbol": "ULTRACEMCO", "name": "UltraTech Cement Ltd", "sector": "Materials", "industry": "Grey Cement & Ready Mix Concrete", "lot_size": 100, "is_fno": True},
    {"symbol": "SHREECEM", "name": "Shree Cement Ltd", "sector": "Materials", "industry": "Cement Manufacturing", "lot_size": 25, "is_fno": True},
    {"symbol": "GRASIM", "name": "Grasim Industries Ltd", "sector": "Materials", "industry": "Viscose Staple Fibre & Chemicals", "lot_size": 250, "is_fno": True},
    {"symbol": "ASIANPAINT", "name": "Asian Paints Ltd", "sector": "Materials", "industry": "Decorative & Industrial Paints", "lot_size": 200, "is_fno": True},

    # Industrials & Infrastructure
    {"symbol": "LT", "name": "Larsen & Toubro Ltd", "sector": "Industrials", "industry": "Engineering & Construction", "lot_size": 150, "is_fno": True},
    {"symbol": "BEL", "name": "Bharat Electronics Ltd", "sector": "Industrials", "industry": "Defense Aerospace & Radars", "lot_size": 2700, "is_fno": True},
    {"symbol": "ADANIENT", "name": "Adani Enterprises Ltd", "sector": "Industrials", "industry": "Diversified Trading & Incubator", "lot_size": 300, "is_fno": True},
    {"symbol": "ADANIPORTS", "name": "Adani Ports & Special Economic Zone Ltd", "sector": "Industrials", "industry": "Port Operations & Logistics", "lot_size": 400, "is_fno": True},

    # Telecommunication
    {"symbol": "BHARTIARTL", "name": "Bharti Airtel Ltd", "sector": "Telecommunication", "industry": "Wireless Telecom & Broadband", "lot_size": 475, "is_fno": True},

    # Utilities
    {"symbol": "NTPC", "name": "NTPC Ltd", "sector": "Utilities", "industry": "Thermal & Renewable Power Generation", "lot_size": 1500, "is_fno": True},
    {"symbol": "POWERGRID", "name": "Power Grid Corp of India Ltd", "sector": "Utilities", "industry": "Electricity Transmission Networks", "lot_size": 1800, "is_fno": True},
]


def seed_initial_universe(registry: InstrumentRegistry) -> Dict[str, int]:
    """
    Registers the 50 equities, 4 core benchmarks, and 8 sector indices into SQLite idempotently.
    Returns counts of registered instruments.
    """
    counts = {"equities": 0, "benchmarks": 0, "sectors": 0, "derivatives": 0}

    # 1. Register Core Benchmarks
    for b in BENCHMARK_INDICES:
        meta = InstrumentMetadata(
            symbol=b["symbol"],
            name=b["name"],
            exchange=b["exchange"],
            asset_class=b["asset_class"],
            lot_size=b["lot_size"],
            tick_size=b["tick_size"],
            sector=b["sector"],
            industry=b["industry"],
            is_fno=b["is_fno"],
            series="INDEX",
            is_active=True,
        )
        registry.register_instrument(meta)
        counts["benchmarks"] += 1

    # 2. Register Sector Indices
    for s in SECTOR_INDICES:
        meta = InstrumentMetadata(
            symbol=s["symbol"],
            name=s["name"],
            exchange=s["exchange"],
            asset_class=s["asset_class"],
            lot_size=s["lot_size"],
            tick_size=s["tick_size"],
            sector=s["sector"],
            industry=s["industry"],
            is_fno=s["is_fno"],
            series="INDEX",
            is_active=True,
        )
        registry.register_instrument(meta)
        counts["sectors"] += 1

    # 3. Register 50 Liquid Equities
    for eq in EQUITY_UNIVERSE_50:
        meta = InstrumentMetadata(
            symbol=eq["symbol"],
            name=eq["name"],
            exchange=Exchange.NSE,
            asset_class=AssetClass.EQUITY,
            lot_size=eq["lot_size"],
            tick_size=0.05,
            sector=eq["sector"],
            industry=eq["industry"],
            is_fno=eq["is_fno"],
            series="EQ",
            is_active=True,
        )
        registry.register_instrument(meta)
        counts["equities"] += 1

    return counts


def generate_standard_fno_contracts(
    registry: InstrumentRegistry,
    expiry_dates: Optional[List[date]] = None,
) -> int:
    """
    Generates contract specification metadata for core F&O derivatives (Futures and Option strikes).
    Provides structured derivative contracts without fabricating price or OI data.
    """
    if not expiry_dates:
        # Default to standard monthly expiries (last Thursday of near & next month)
        expiry_dates = [date(2026, 11, 26), date(2026, 12, 31)]

    # Key F&O Underlyings with reference strike steps
    fno_specs = {
        "NIFTY50": {"lot": 25, "atm": 23000.0, "step": 100.0, "strikes_n": 5},
        "BANKNIFTY": {"lot": 15, "atm": 49000.0, "step": 200.0, "strikes_n": 5},
        "RELIANCE": {"lot": 250, "atm": 2750.0, "step": 20.0, "strikes_n": 4},
        "TCS": {"lot": 175, "atm": 3900.0, "step": 50.0, "strikes_n": 4},
        "INFY": {"lot": 400, "atm": 1850.0, "step": 20.0, "strikes_n": 4},
        "HDFCBANK": {"lot": 550, "atm": 1700.0, "step": 20.0, "strikes_n": 4},
        "ICICIBANK": {"lot": 700, "atm": 1250.0, "step": 10.0, "strikes_n": 4},
    }

    total_created = 0

    for und, spec in fno_specs.items():
        lot = spec["lot"]
        atm = spec["atm"]
        step = spec["step"]
        n_strikes = spec["strikes_n"]

        for exp in expiry_dates:
            # 1. Futures Contract
            fut_meta = InstrumentMetadata(
                symbol=und,
                name=f"{und} {exp.strftime('%b %Y')} Future",
                exchange=Exchange.NSE,
                asset_class=AssetClass.FUTURES,
                underlying=und,
                expiry_date=exp,
                lot_size=lot,
                tick_size=0.05,
                series="FUT",
                is_active=True,
            )
            registry.register_instrument(fut_meta)
            total_created += 1

            # 2. Options Contracts (Calls and Puts across strikes)
            for s_idx in range(-n_strikes, n_strikes + 1):
                strike = round(atm + (s_idx * step), 1)
                for opt_type in (OptionType.CALL, OptionType.PUT):
                    opt_meta = InstrumentMetadata(
                        symbol=und,
                        name=f"{und} {exp.strftime('%b %Y')} {strike:.0f} {opt_type.value}",
                        exchange=Exchange.NSE,
                        asset_class=AssetClass.OPTIONS,
                        underlying=und,
                        expiry_date=exp,
                        strike_price=strike,
                        option_type=opt_type,
                        lot_size=lot,
                        tick_size=0.05,
                        series="OPT",
                        is_active=True,
                    )
                    registry.register_instrument(opt_meta)
                    total_created += 1

    return total_created
