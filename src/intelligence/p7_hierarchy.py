"""Describe layers from the same observed information cutoff. No probability mixing."""
from datetime import datetime,timezone

from .p7_information import timestamp

TARGETS={
    'close_1':'Stock direction from close to close',
    'open_1':'Next open-to-close stock direction',
    'market_direction_1':'Nifty 50 direction',
    'sector_direction_1':'Point-in-time sector basket direction',
    'market_relative_1':'Stock return minus Nifty return',
    'sector_relative_1':'Stock return minus its eligible peer basket',
    'profit_1':'Executable net positive return under frozen fee policy',
    'vol_expansion_1':'Realised next-session volatility expansion',
    'breakout_1':'Verified intraday range break',
    'barrier_1':'Target reached before stop on verified execution path',
}


def stock_view(information, instrument):
    cutoff=timestamp(information['cutoff'])
    if cutoff>datetime.now(timezone.utc):
        raise ValueError('Research cutoff is in the future')
    market=information['market']
    stock=information['stocks'].get(instrument)
    if stock is None:
        return dict(available=False,reason='No observed stock snapshot at cutoff')
    if stock.get('observed_at') and timestamp(stock['observed_at'])>cutoff:
        raise ValueError('Stock observation postdates its research cutoff')
    sector=information['sectors'].get(stock.get('sector'),{})
    events=[dict(category=e['categories'],impact=e['directional_impact_hypothesis'],uncertainty=e['uncertainty'],
                 event_id=e['id'],source=e['source'])
            for e in information['events'] if e['instrument']==instrument and timestamp(e['available_at'])<=cutoff][:8]
    return dict(available=True,cutoff=cutoff.isoformat(),session=information['session'],instrument=instrument,
                market=dict(regime=market['regime'],advancer_share=market['advancer_share'],stress=market['stress']),
                sector=dict(name=stock.get('sector'),relative_strength_20=sector.get('relative_to_nifty_20d')),
                stock=dict(price_quality=stock['source_quality'],relative_to_market=stock.get('relative_to_nifty_1d'),
                           relative_to_sector=stock.get('relative_to_sector_1d'),relative_volume=stock.get('relative_volume_20')),
                events=events,risk=dict(qualified=False,decision='NO TRADE',reason='New intelligence needs independent forward validation'),
                synthetic_probability=None)


def ablation_proposals(evidence):
    """Stable candidate IDs and explicit gates for later independent evaluation."""
    return [dict(id='p7_ablate_'+family,family=family,baseline='frozen close_1 and price/volume control',
                 eligibility=evidence.get('reason'),status='proposed',production_promotion=False,
                 target=target,comparison='Paired Brier and rank IC by independent decision session',
                 minimum_matured_origins=120,minimum_matured_rows=3000)
            for family,target in [('benchmark_and_breadth','close_1'),('sector_relative','sector_relative_1'),
                                  ('events','market_relative_1'),('liquidity_and_delivery','profit_1'),
                                  ('cutoff_aligned_global','close_1')]]
