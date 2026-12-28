"""
Tests for Instrument Registry and Canonical Identifier generation.
Verifies strict separation across exchanges, futures expiries, and option strikes.
"""

from datetime import date
import pytest

from src.data.schemas import (
    Exchange,
    AssetClass,
    OptionType,
    InstrumentMetadata,
    generate_canonical_id,
)
from src.data.instrument_registry import InstrumentRegistry


def test_canonical_id_exchange_separation():
    nse_id = generate_canonical_id(Exchange.NSE, "RELIANCE", AssetClass.EQUITY)
    bse_id = generate_canonical_id(Exchange.BSE, "RELIANCE", AssetClass.EQUITY)
    assert nse_id == "NSE:RELIANCE"
    assert bse_id == "BSE:RELIANCE"
    assert nse_id != bse_id


def test_canonical_id_futures_expiry_differentiation():
    fut1 = generate_canonical_id(
        Exchange.NSE,
        "NIFTY",
        AssetClass.FUTURES,
        underlying="NIFTY",
        expiry_date=date(2026, 10, 29),
    )
    fut2 = generate_canonical_id(
        Exchange.NSE,
        "NIFTY",
        AssetClass.FUTURES,
        underlying="NIFTY",
        expiry_date=date(2026, 11, 26),
    )
    assert fut1 == "NSE:NIFTY:FUT:2026-10-29"
    assert fut2 == "NSE:NIFTY:FUT:2026-11-26"
    assert fut1 != fut2


def test_canonical_id_options_strike_and_type_differentiation():
    opt_call = generate_canonical_id(
        Exchange.NSE,
        "NIFTY",
        AssetClass.OPTIONS,
        underlying="NIFTY",
        expiry_date=date(2026, 10, 29),
        strike_price=25000.0,
        option_type=OptionType.CALL,
    )
    opt_put = generate_canonical_id(
        Exchange.NSE,
        "NIFTY",
        AssetClass.OPTIONS,
        underlying="NIFTY",
        expiry_date=date(2026, 10, 29),
        strike_price=25000.0,
        option_type=OptionType.PUT,
    )
    opt_call_higher = generate_canonical_id(
        Exchange.NSE,
        "NIFTY",
        AssetClass.OPTIONS,
        underlying="NIFTY",
        expiry_date=date(2026, 10, 29),
        strike_price=25500.0,
        option_type=OptionType.CALL,
    )
    assert opt_call == "NSE:NIFTY:OPT:2026-10-29:25000.0:CE"
    assert opt_put == "NSE:NIFTY:OPT:2026-10-29:25000.0:PE"
    assert opt_call_higher == "NSE:NIFTY:OPT:2026-10-29:25500.0:CE"
    assert opt_call != opt_put
    assert opt_call != opt_call_higher


def test_instrument_registry_crud(tmp_path):
    db_file = tmp_path / "test_instruments.sqlite3"
    registry = InstrumentRegistry(db_file)

    inst1 = InstrumentMetadata(
        symbol="TCS",
        name="Tata Consultancy Services Ltd.",
        exchange=Exchange.NSE,
        asset_class=AssetClass.EQUITY,
        lot_size=1,
    )
    id1 = registry.register_instrument(inst1)
    assert id1 == "NSE:TCS"

    # Query back
    fetched = registry.get_instrument("NSE:TCS")
    assert fetched is not None
    assert fetched.symbol == "TCS"
    assert fetched.name == "Tata Consultancy Services Ltd."
    assert fetched.exchange == Exchange.NSE

    # Search
    results = registry.search_instruments("tata")
    assert len(results) == 1
    assert results[0].symbol == "TCS"

    # List filtering
    nse_list = registry.list_instruments(exchange=Exchange.NSE)
    assert len(nse_list) == 1
    bse_list = registry.list_instruments(exchange=Exchange.BSE)
    assert len(bse_list) == 0
