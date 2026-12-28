"""Future research label contract for NSE cash. Intentionally not registered in production."""
from datetime import date, time, timedelta, timezone

START=date(2026,12,7)
IST=timezone(timedelta(hours=5,minutes=30))


def close_contract(session, auction_applies, ordinary_session):
    """Require dated applicability after go-live. Special/exception days require a separate contract."""
    if not ordinary_session:
        return None
    if session<START:
        return 'legacy_official_cash_close'
    if auction_applies is True:
        return 'official_cash_close_auction_or_reference'
    if auction_applies is False:
        return 'official_cash_close_non_auction'
    return None


def eligible_final_archive(session, auction_applies, ordinary_session, archive_session, first_observed_at, verified_final):
    """Earliest plausible first observation, never a scheduled publication promise or fill."""
    contract=close_contract(session,auction_applies,ordinary_session)
    if contract is None or not verified_final or archive_session!=session or first_observed_at.tzinfo is None:
        return False
    seen=first_observed_at.astimezone(IST)
    earliest=time(15,45) if contract=='official_cash_close_auction_or_reference' else time(15,30)
    return seen.date()>session or seen.date()==session and seen.time()>=earliest
