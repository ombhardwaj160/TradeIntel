import pytest
from src.intelligence.broker_data import ReadOnlyMarketData,angel_candles


def test_reader_never_accepts_orders_arbitrary_hosts_or_path_traversal(monkeypatch):
    reader=ReadOnlyMarketData('upstox')
    for op in ('order','place_order','cancel_order','https://example.com'):
        with pytest.raises(ValueError,match='Only allowlisted'):reader.request(op)
    with pytest.raises(ValueError,match='path'):reader.request('candles',path_suffix='../order')
    with pytest.raises(ValueError,match='Set TRADEINTEL'):reader.request('quote')


def test_authenticated_read_only_quote_uses_exact_route_without_redirects(monkeypatch):
    monkeypatch.setenv('TRADEINTEL_UPSTOX_TOKEN','test-secret')
    class Session:
        def request(self,method,url,**kw):
            assert method=='GET' and url=='https://api.upstox.com/v2/market-quote/quotes'
            assert not kw['allow_redirects'] and kw['headers']['Authorization']=='Bearer test-secret'
            class Response:
                status_code=200;content=b'{}'
                def json(self):return {'status':'success','data':{}}
            return Response()
    assert ReadOnlyMarketData('upstox',session=Session()).request('quote',{'instrument_key':'NSE_EQ|test'})['status']=='success'


def test_angel_candle_validation_does_not_fabricate_missing_bars():
    r=angel_candles({'data':[['2026-11-27T09:15:00+05:30',100,102,99,101,1000],['2026-11-27T09:25:00+05:30',101,103,100,102,900]]})
    assert len(r)==2
    with pytest.raises(ValueError):angel_candles({'data':[['2026-11-27T09:15:00+05:30',100,99,98,101,1000]]})
