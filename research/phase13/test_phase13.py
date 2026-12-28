from datetime import datetime

import pytest

from event_study import classify,exchange_time,first_cutoff,publication_bucket
from fundamentals import growth,published_prior,validate_xbrl


def test_intraday_and_exact_cutoff_cannot_use_open():
    dates=['2021-07-08','2021-07-09','2021-07-12']
    assert first_cutoff(exchange_time('08-Jul-2021 08:59:59'),dates)=='2021-07-08'
    assert first_cutoff(exchange_time('08-Jul-2021 09:00:00'),dates)=='2021-07-09'
    assert first_cutoff(exchange_time('08-Jul-2021 19:54:06'),dates)=='2021-07-09'
    assert first_cutoff(exchange_time('10-Jul-2021 08:55:00'),dates)=='2021-07-12'
    assert first_cutoff(datetime(2021,7,8,8,0),dates) is None
    assert first_cutoff(None,dates) is None
    assert publication_bucket(exchange_time('08-Jul-2021 09:10:00'),dates)=='after_cutoff_before_close'
    assert publication_bucket(exchange_time('08-Jul-2021 18:00:00'),dates)=='after_market'


def test_headlines_do_not_infer_earnings_surprise_or_all_deals_positivity():
    assert classify('Quarterly financial results')[1]=='ambiguous'
    assert classify('Received a letter of award')[1]=='upside_hypothesis'
    assert classify('Rating downgraded')[1]=='downside_hypothesis'
    assert classify('Rating upgraded and production halted')[1]=='ambiguous'


def test_xbrl_requires_defined_exact_period_and_irreproducible_growth_gaps():
    xml=b"""<xbrl><unit id="INR"><measure>iso4217:INR</measure></unit>
    <context id="q"><identifier>ISSUER</identifier><startDate>2021-04-01</startDate><endDate>2021-06-30</endDate></context>
    <NatureOfReportStandaloneConsolidated contextRef="q">Consolidated</NatureOfReportStandaloneConsolidated>
    <RevenueFromOperations contextRef="q" unitRef="INR">200</RevenueFromOperations>
    <ProfitLossForPeriod contextRef="missing" unitRef="INR">40</ProfitLossForPeriod></xbrl>"""
    row=dict(symbol='ISSUER',period_start='01-Apr-2021',period_end='30-Jun-2021')
    values,missing=validate_xbrl(xml,row)
    assert values['revenue']==200 and values['profit'] is None and missing==1
    assert validate_xbrl(xml,row|{'period_end':'31-Mar-2021'})[0]['revenue'] is None
    assert growth(110,100)==pytest.approx(.1)
    assert growth(110,0) is None
    assert not published_prior(dict(isin='ISIN-A',published_ist='2021-07-10'),dict(isin='ISIN-A',published_ist='2021-07-09'))
