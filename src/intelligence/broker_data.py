"""Explicit read-only market-data routes. This module exposes no order API."""
import os,re
import pandas as pd
import requests


ROUTES={
 'angel':{'candles':('POST','https://apiconnect.angelone.in/rest/secure/angelbroking/historical/v1/getCandleData'),'quote':('POST','https://apiconnect.angelone.in/rest/secure/angelbroking/market/v1/quote/')},
 'upstox':{'candles':('GET','https://api.upstox.com/v3/historical-candle/'),'quote':('GET','https://api.upstox.com/v2/market-quote/quotes')},
 'dhan':{'candles':('POST','https://api.dhan.co/v2/charts/historical'),'intraday':('POST','https://api.dhan.co/v2/charts/intraday'),'quote':('POST','https://api.dhan.co/v2/marketfeed/quote')},
 'kite':{'candles':('GET','https://api.kite.trade/instruments/historical/'),'quote':('GET','https://api.kite.trade/quote')},
}


class ReadOnlyMarketData:
    def __init__(self,provider,profile=None,session=None):
        if provider not in ROUTES:raise ValueError('Unsupported data provider')
        self.provider=provider;self.profile=profile or {};self.session=session or requests.Session()

    def request(self,operation,payload=None,path_suffix=''):
        if operation not in ROUTES[self.provider]:raise ValueError('Only allowlisted market-data operations are supported')
        if not re.fullmatch(r'[A-Za-z0-9_.:%|/-]*',path_suffix) or '..' in path_suffix or '//' in path_suffix:raise ValueError('Invalid market-data path')
        if path_suffix and not (operation=='candles' and self.provider in ('upstox','kite')):raise ValueError('This route has no dynamic path')
        token=os.environ.get('TRADEINTEL_'+self.provider.upper()+'_TOKEN')
        if not token:raise ValueError('Set TRADEINTEL_'+self.provider.upper()+'_TOKEN locally; never paste broker secrets into chat')
        headers={'Accept':'application/json'}
        if self.provider=='dhan':headers.update({'access-token':token,'client-id':self.profile['client_id']})
        elif self.provider=='kite':headers.update({'Authorization':'token '+self.profile['api_key']+':'+token,'X-Kite-Version':'3'})
        else:headers['Authorization']='Bearer '+token
        if self.provider=='angel':
            for key in ('api_key','local_ip','public_ip','mac'):
                if not self.profile.get(key):raise ValueError('Angel profile needs '+key+' from your own machine/account')
            headers.update({'X-PrivateKey':self.profile['api_key'],'X-UserType':'USER','X-SourceID':'WEB','X-ClientLocalIP':self.profile['local_ip'],'X-ClientPublicIP':self.profile['public_ip'],'X-MACAddress':self.profile['mac']})
        method,url=ROUTES[self.provider][operation];arguments={'params':payload} if method=='GET' else {'json':payload}
        try:
            response=self.session.request(method,url+path_suffix,headers=headers,timeout=(5,20),allow_redirects=False,**arguments)
        except requests.RequestException:raise ValueError('Market-data connection failed; credentials were not logged') from None
        if response.status_code!=200:raise ValueError(f'Market-data HTTP {response.status_code}; refresh account authorisation or check data entitlement')
        if len(response.content)>8000000:raise ValueError('Market-data response exceeds bounded size; request a shorter range')
        value=response.json()
        if value.get('status') in (False,'error') or value.get('status')=='failure':raise ValueError('Provider rejected the data request; inspect your local account entitlement')
        return value


def angel_candles(response):
    from src.intelligence.data import validate_candles
    rows=response.get('data')
    if not rows:raise ValueError('Angel returned no observed candles')
    d=pd.DataFrame(rows,columns=['timestamp','open','high','low','close','volume']);stamps=[pd.Timestamp(x) for x in d.timestamp]
    if any(x.tzinfo is None for x in stamps):raise ValueError('Provider candle timezone is missing')
    d['timestamp']=pd.to_datetime(d.timestamp,utc=True);d=d.sort_values('timestamp').reset_index(drop=True)
    timeframe='1d' if len(d)<2 or d.timestamp.diff().dropna().min()>=pd.Timedelta(hours=12) else '5m'
    return validate_candles(d,timeframe)[0]
