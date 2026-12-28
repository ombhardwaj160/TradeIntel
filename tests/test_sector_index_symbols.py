import pandas as pd
import pytest
from src.intelligence.providers import PublicYahooData,NSE_INDEX_TICKERS


@pytest.mark.parametrize('instrument,ticker',[
    ('NSE:NIFTYAUTO','^CNXAUTO'),('NSE:NIFTYENERGY','^CNXENERGY'),
    ('NSE:NIFTYFMCG','^CNXFMCG'),('NSE:NIFTYIT','^CNXIT'),
    ('NSE:NIFTYMETAL','^CNXMETAL'),('NSE:NIFTYPHARMA','^CNXPHARMA'),
    ('NSE:NIFTYPSUBANK','^CNXPSUBANK'),('NSE:NIFTYREALTY','^CNXREALTY'),
    ('NSE:INFY','INFY.NS'),('BSE:500209','500209.BO'),
])
def test_provider_requests_index_aliases_without_equity_suffix(instrument,ticker,monkeypatch):
    import yfinance as yf
    requested=[]
    def download(**kwargs):
        requested.extend(kwargs['tickers'])
        return pd.DataFrame(dict(Open=[100.],High=[102.],Low=[99.],Close=[101.],Volume=[1000]),index=pd.DatetimeIndex(['2026-11-27']))
    monkeypatch.setattr(yf,'download',download)
    result,errors=PublicYahooData().fetch([instrument])
    assert requested==[ticker] and instrument in result and not errors
