"""Manual, offline, paper-only matched H5 validation. No fitting or order interface."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
import json
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"predictive_engine"), str(HERE.parents[1])]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from dataset import digest, read
from evaluate import block_intervals
from op_data import Panel, IDENTITY, FEATURES, intelligence_features, origin_context
from op_models import EVENTS, monotonic_probs, empirical_inputs
from op_replay import capital_screen, leg_cost
from barriers import label_paths
from src.intelligence.direction_shadow import ShadowLedger, encode, digest as fingerprint
from src.intelligence.daily.calendar import IST, SPECIAL, load
from src.intelligence.daily.state import ResearchLock
from src.intelligence.reliability import official_sources
from src.quant.control import runtime

PRODUCTION = "2782ff6a6f125899048745074305f07d77345a1e4b1abc4069c1dc5dbe8f0fb5"
PINS = dict(pooled="1d13079ca42ebd2d276c6284f9e6a3013f3dfc1019703c81563f1345b67da858",
            frozen="a8bf621b3b5b0760443bae203859a0574dbc203f59575b088a4a8840a9766270",
            overnight="5c0e9e4b30b423bf7254821223b4b728346d1d7b661abc3c4d977bd9deaeba18")
OUTPUTS = Path(os.environ.get("TRADEINTEL_H5_OUTPUTS", str(HERE / "outputs")))
PROTOCOL = dict(version="H5-forward-v1", target="h5_3_2", capital=1000, risk=.01,
                prices="NSE EQ symbol, unadjusted, INR 0.05 assumed tick", dual_touch="stop",
                classes=EVENTS, milestone=60, rolling=20, confidence=[.6,.65,.7,.75,.8,.85,.9],
                review="Positive Brier skill, paired 10-session block lower bounds above zero for "
                       "rank IC and top-decile gains vs frozen, positive IC on > half of dates, "
                       ">=80% resolution, ECE <= 0.05 and independent net economic evidence required",
                promotion=False, live_orders=False)
NAMES = [*PINS,"prevalence","price_volume","production"]
TARGET = PROTOCOL["target"]


def models(root):
    paths = dict(pooled=root/"phase10/lab_a/opportunity_engine_20261209",
                 frozen=OUTPUTS/"H5-calibrated", overnight=OUTPUTS/"H5-overnight-research")
    result = {}
    for name, folder in paths.items():
        path = folder/"model_bundle.joblib"
        if digest(path) != PINS[name]:
            raise ValueError("Artifact changed: "+name)
        b = joblib.load(path)
        if (b["policy"] != TARGET or b["classified_outcomes"] != EVENTS
                or list(b["estimator"].classes_) != [0,1,2]):
            raise ValueError("Unexpected H5 schema")
        result[name] = b
    return result


def clock():
    return datetime.now(IST)


def schedule(calendar, now):
    day = calendar.latest_closed(now)
    past = [day]
    while len(past)<31:
        prior = past[-1]-timedelta(days=1)
        while not calendar.session(prior):
            prior -= timedelta(days=1)
        past.append(prior)
    future = [calendar.following(day,k) for k in range(1,6)]
    if day in SPECIAL or any(d in SPECIAL for d in future) or not calendar.entry_window(day,now)["can_predict"]:
        raise ValueError("Closed entry window or special session")
    return list(map(str,reversed(past))), list(map(str,future))


def stamp(day, hour, minute=0):
    return pd.Timestamp(day,tz=IST)+pd.Timedelta(hours=hour,minutes=minute)


def reports(root, days, now):
    data, errors = official_sources(root,days,allow_download=False)
    if errors:
        raise ValueError(f"Missing or invalid official NSE reports: {len(errors)} (first {next(iter(errors))})")
    frames, pins = {}, {}
    for day,item in data.items():
        rec = item["record"]
        observed = pd.Timestamp(rec["first_observed_at"])
        if not stamp(day,15,30) <= observed <= now or "nsearchives.nseindia.com/" not in rec["source"]:
            raise ValueError("Incorrect report timestamp or source for "+day)
        f = item["frame"][["open","high","low","close","previous_close","volume"]].copy()
        valid = np.isfinite(f).all(axis=1) & (f>0).all(axis=1)
        valid &= f.low.le(f[["open","close"]].min(axis=1)) & f.high.ge(f[["open","close"]].max(axis=1))
        frames[day] = f[valid]
        pins[day] = [rec["sha256"],observed.isoformat()]
    return frames,pins


def production(root, day, future, now):
    folder = root/"daily/forecasts"/day
    for path in sorted(folder.glob("5d_*.json")):
        r = read(path)
        if r["model_integrity"] != PRODUCTION:
            continue
        snapshot = path.with_suffix(".parquet")
        if digest(snapshot)!=r["snapshot_sha256"] or not stamp(day,15,30)<=pd.Timestamp(r["created_at"])<=now:
            raise ValueError("Unverified production forecast")
        f = pd.read_parquet(snapshot)
        if not (f.official_close_matched & f.horizon.eq(5) & f.model_id.eq(r["id"])
                & f.origin_time.eq(stamp(day,16)) & f.entry_due.eq(stamp(future[0],9,15))
                & f.planned_exit.eq(stamp(future[-1],16)) & f.p.between(0,1)
                & f.prediction_created_at.eq(r["created_at"])).all():
            raise ValueError("Production horizon or source mismatch")
        return f.set_index("instrument",verify_integrity=True),r["snapshot_sha256"]
    raise ValueError("Pinned daily H5 production snapshot unavailable")


def features(frames, days, observed, now):
    bars = pd.concat([frames[d].reset_index().assign(day=d) for d in days],ignore_index=True)
    bars = bars.rename(columns={"previous_close":"official_previous_close"})
    bars = bars.assign(exchange="NSE",series="EQ",price_basis="as_traded",isin="EQ:"+bars.symbol)
    panel = Panel(bars,days,symbol_keys=True)
    i = len(days)-1
    f, ids, _ = panel.features(i)
    f = f.reset_index()
    if f.empty or not np.isfinite(panel.market[-20:]).all():
        raise ValueError("Incomplete continuous market window")
    f["session"] = days[-1]
    f["adv20"] = panel.v[-20:,ids].mean(0)
    for n in (5,20):
        f["market_ret"+str(n)] = np.prod(1+panel.market[-n:])-1
    market = panel.ret[i,np.isfinite(panel.ret[i])]
    f["breadth"], f["dispersion"] = (market>0).mean(), market.std()
    hi,lo = (bars.pivot(index="day",columns=IDENTITY,values=k).reindex(
        index=days,columns=panel.keys).to_numpy(float) for k in ("high","low"))
    f = origin_context(panel,hi,lo,i,ids,f)
    f = intelligence_features(panel,hi,lo,f,observed_at=observed,decision_at=now)
    return f.assign(policy=TARGET,horizon=5,target_pct=.03,stop_pct=.02,crosses_special=False)


def compare_inputs(f, prod, bundles):
    ref = prod.reindex("NSE:"+f.symbol)
    same = np.isclose(ref.close.to_numpy(),f.origin_close,atol=.005,rtol=0)
    f = f.assign(production=ref.p.to_numpy())
    keep = same & np.isfinite(f[[*FEATURES,"overnight_share","production","adv20"]]).all(axis=1)
    for b in bundles.values():
        fit = b["preprocessing"]
        x = f[[*FEATURES,*fit.get("extra",())]].to_numpy(float)
        keep &= (np.abs((x-fit["median"])/fit["spread"])>8).mean(1)<=.25
    f = f[keep].reset_index(drop=True).assign(admitted=True)
    if f.empty or f.symbol.duplicated().any():
        raise ValueError("No matched current stocks")
    pv = (f.momentum5.rank(pct=True)+f.relative_volume.rank(pct=True))/2
    rows = [dict(symbol=r.symbol, reference=r.origin_close, sigma=-r.negative_volatility20,
                 adv=r.adv20, models=dict(production=dict(score=r.production),
                                         price_volume=dict(score=float(pv.iloc[j]))))
            for j,r in enumerate(f.itertuples())]
    for name in [*PINS,"prevalence"]:
        b = bundles["pooled" if name=="prevalence" else name]
        if name=="prevalence":
            p = np.broadcast_to(b["global_prob"][TARGET],(len(f),3))
        else:
            p = monotonic_probs(f,b["estimator"],b["preprocessing"],b["temperature"])
        _, gross = empirical_inputs(b,f)
        screen = capital_screen(f,p,gross)
        for j,e in enumerate(screen.itertuples()):
            rows[j]["models"][name] = dict(score=float(p[j,0]), probabilities=p[j].tolist(),
                cash=e.cash_qty,risk=e.risk_qty,quantity=e.eligible_qty,minimum=e.minimum_viable_qty,
                reason=e.economic_reason,expected_net=e.expected_net if e.risk_qty else None,
                conditional_returns=gross[j].tolist())
    return rows


def publish(db, rows, days, future, evidence, now):
    origin = stamp(days[-1],16).isoformat()
    if now.tzinfo is None or not stamp(days[-1],18,30)<=now<stamp(future[0],9):
        raise ValueError("Invalid publication clock")
    if len(set(r["symbol"] for r in rows))!=len(rows) or not rows:
        raise ValueError("Duplicate or empty cohort")
    if any(set(r["models"])!=set(NAMES) for r in rows):
        raise ValueError("Incomplete comparison")
    if db.existing(PROTOCOL["version"],TARGET,origin):
        return 0
    sha = fingerprint(evidence)
    batch = dict(origin=origin,inputs=evidence,input_sha256=sha,protocol=PROTOCOL,rows=len(rows))
    records = [dict(model_id=PROTOCOL["version"],target=TARGET,instrument="NSE:"+r["symbol"],
                    data_asof=origin,entry_due=stamp(future[0],9,15).isoformat(),source_version=sha,
                    input_sha256=sha,body=dict(**r,sessions=future,protocol=fingerprint(PROTOCOL)))
               for r in rows]
    return db.record(records,batch,now=now)


def generate(root, path, calendar, calendar_pin):
    now = clock()
    days, future = schedule(calendar,now)
    if path.exists() and ShadowLedger(path).existing(PROTOCOL["version"],TARGET,stamp(days[-1],16).isoformat()):
        return 0
    frames,pins = reports(root,days,now)
    prod,prod_pin = production(root,days[-1],future,now)
    observed = max(pd.Timestamp(v[1]) for v in pins.values())
    f = features(frames,days,observed,now)
    bundles = models(root)
    rows = compare_inputs(f,prod,bundles)
    evidence = dict(calendar=calendar_pin,reports=pins,production_snapshot=prod_pin,
        code={s:digest(HERE/s) for s in ("prospective.py","op_replay.py","op_models.py","op_data.py","barriers.py")},
        artifacts={**PINS,"production":PRODUCTION,"prevalence":PINS["pooled"],
                   "price_volume":fingerprint("mean percentile momentum5 relative_volume v1")},
        schemas={k:[*FEATURES,*v["preprocessing"].get("extra",())] for k,v in bundles.items()},
        schema_version="NSE-EQ-symbol-v1",origin_count=len(f),production_count=len(prod))
    return publish(ShadowLedger(path),rows,days,future,evidence,clock())

def outcome(row, frames):
    days = row["sessions"]
    quotes = [frames[d].loc[row["symbol"]] if row["symbol"] in frames[d].index else None for d in days]
    previous = row["reference"]
    path = []
    for bar in quotes:
        if bar is None or abs(bar.previous_close-previous)>.00500001:
            return None
        path.append([bar.open,bar.high,bar.low,bar.close,1])
        previous = bar.close
    sigma,adv = row["sigma"],row["adv"]
    label = label_paths([path],row["reference"],.02,.03,5,
                        gap=min(.035,1.5*max(sigma,.002)),tick=.05).iloc[0]
    event = label.event
    result = dict(event=event,day=days[int(label.event_day)-1],models={})
    if event in ("cancel","ineligible"):
        return result
    if event=="ambiguous":
        event="stop"
    if event not in EVENTS:
        return None
    fees = leg_cost(label.entry,1,"buy",adv,sigma)+leg_cost(label.exit,1,"sell",adv,sigma)
    gross = label.exit-label.entry
    result.update(event=event,ambiguous=label.event=="ambiguous",entry=label.entry,
                  exit=label.exit,bar_return=label.conservative_return,
                  one_share_scenario=dict(gross=gross,fees=fees,net=gross-fees))
    for name,m in row["models"].items():
        if "probabilities" not in m:
            continue
        prob = m["probabilities"]
        item = dict(correct=EVENTS[int(np.argmax(prob))]==event,eligible=bool(m["quantity"]),
                    executed=False)
        result["models"][name]=item
        if m["quantity"]:
            f = pd.DataFrame([dict(negative_volatility20=-sigma,adv20=adv,origin_close=row["reference"],
                                   admitted=True,crosses_special=False,target_pct=.03,stop_pct=.02)])
            q = int(capital_screen(f,[prob],[m["conditional_returns"]],opening=[label.entry],
                                   reserved=[m["quantity"]]).eligible_qty.iloc[0])
            if not q or min(quotes[0].volume,quotes[int(label.event_day)-1].volume)<2*q:
                item["reason"]="opening_risk_or_volume"
                continue
            fees = leg_cost(label.entry,q,"buy",adv,sigma)+leg_cost(label.exit,q,"sell",adv,sigma)
            gross = q*(label.exit-label.entry)
            item.update(executed=True,quantity=q,gross=gross,fees=fees,net=gross-fees,
                        notional=q*label.entry)
    return result


def pending(db):
    with db.connect() as c:
        return list(c.execute("SELECT p.* FROM predictions p LEFT JOIN outcomes o ON p.id=o.prediction_id "
                              "WHERE o.prediction_id IS NULL ORDER BY p.data_asof"))


def resolve(db, root, calendar, now):
    from itertools import groupby
    counts = Counter()
    for origin, group in groupby(pending(db),key=lambda x:x["data_asof"]):
        records = list(group)
        days = json.loads(records[0]["body"])["sessions"]
        if now < stamp(days[-1],18,30):
            counts["immature"]+=len(records)
            continue
        if days != [str(calendar.following(pd.Timestamp(origin).date(),k)) for k in range(1,6)]:
            counts["calendar_conflict"]+=len(records)
            continue
        try:
            frames,pins = reports(root,days,now)
        except ValueError:
            counts["missing_report"]+=len(records)
            continue
        with db.connect() as c:
            for rec in records:
                row=json.loads(rec["body"])
                if (fingerprint(row)!=rec["sha256"] or row["sessions"]!=days
                        or row["protocol"]!=fingerprint(PROTOCOL)):
                    raise ValueError("Forecast integrity failure")
                item=outcome(row,frames)
                if item is None:
                    counts["unresolved"]+=1
                    continue
                item["reports"]=pins
                cur=c.execute("INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?,?)",
                    (rec["id"],now.isoformat(),fingerprint(pins),encode(item),fingerprint(item)))
                counts[item["event"]]+=cur.rowcount
    return dict(counts)


def mean(series):
    return float(series.mean()) if len(series) and series.notna().any() else None


def metrics(f, name, paired):
    issued = len(f)
    known = f.event.isin(EVENTS)
    v = f[known]
    daily = v.groupby("day")
    report = dict(issued=issued,resolved=len(v),dates=daily.ngroups,coverage=len(v)/issued,
                  cancellations=int(f.event.isin(["cancel","ineligible"]).sum()),
                  pending=int(f.event.isna().sum()),ranking_only=name in ("price_volume","production"))
    if not report["ranking_only"]:
        report.update(affordable=int((f.cash>0).sum()),risk_eligible=int((f.risk>0).sum()),
                      positive_expected=int((f.quantity>0).sum()),rejected=int((f.quantity==0).sum()),
                      smallest_viable_qty=int(f.minimum[f.minimum>0].min()) if (f.minimum>0).any() else None,
                      reasons=dict(Counter(f.reason)))
        report["confidence"]={}
        for level in PROTOCOL["confidence"]:
            a=f[f.score>=level]
            r=a[a.event.isin(EVENTS)]
            report["confidence"][str(level)]=dict(issued=len(a),resolved=len(r),dates=r.day.nunique(),
                hits=int(r.hit.sum()),precision=mean(r.hit),coverage=len(a)/issued)
    if v.empty:
        return report
    stats=[]
    for day,g in daily:
        if g.hit.nunique()>1:
            stats.append((day,roc_auc_score(g.hit,g.score),average_precision_score(g.hit,g.score),
                          g.score.rank().corr(g.hit) if g.score.nunique()>1 else np.nan))
    ranks=pd.DataFrame(stats,columns=["day","roc","ap","ic"]).set_index("day")
    paired[name] = {"ic":ranks.ic}
    report.update(roc_auc=mean(ranks.roc),pr_auc=mean(ranks.ap),rank_ic=mean(ranks.ic),
                  rank_dates=int(ranks.ic.count()),positive_ic_dates=int((ranks.ic>0).sum()))
    if name!="prevalence":
        ordered=f.sort_values(["day","score","symbol"],ascending=[True,False,True])
        groups=ordered.groupby("day")
        for pct in (1,5,10):
            a=ordered[groups.cumcount()<np.ceil(groups.score.transform("size")*pct/100)]
            r=a[a.event.isin(EVENTS)]
            if pct==10:
                paired[name]["precision"]=r.groupby("day").hit.mean()
            report[f"top_{pct}"]=dict(issued=len(a),resolved=len(r),coverage=len(a)/issued,
                                      precision=mean(r.groupby("day").hit.mean()))
    if not report["ranking_only"]:
        p=np.stack(v.probabilities)
        truth=v.event.map(EVENTS.index).to_numpy()
        losses=-np.log(np.maximum(p[np.arange(len(v)),truth],np.finfo(float).tiny))
        brier=(v.score-v.hit).pow(2).groupby(v.day).mean()
        prior=(v.prior-v.hit).pow(2).groupby(v.day).mean().mean()
        err=(v.score-v.hit).groupby(np.minimum((v.score*10).astype(int),9)).sum().abs().sum()/len(v)
        report.update(brier=mean(brier),brier_skill=float(1-brier.mean()/prior) if prior else None,
            log_loss=mean(pd.Series(losses,index=v.index).groupby(v.day).mean()),ece=float(err),
            correct=int(v.correct.sum()),hypothetical_fills=int(v.executed.sum()),
            gross_inr=float(v.gross.sum()),charges_inr=float(v.fees.sum()),net_inr=float(v.net.sum()),
            net_return=float(v.net.sum()/v.notional.sum()) if v.notional.sum()>0 else None)
        if len(brier)>=60:
            report["brier_blocks"]=block_intervals(brier.reindex(sorted(f.day.unique())),47)
    if ranks.ic.count()>=60:
        report["rank_blocks"]=block_intervals(ranks.ic.reindex(sorted(f.day.unique())),47)
    return report


def summary(path):
    result=dict(protocol=PROTOCOL,cohorts=0,mature_dates=0,review_only=True,
                economics="Independent paper scenarios, delivery reserve. No shared portfolio return.")
    if not path.exists():
        return result
    rows=[]
    import sqlite3
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as c:
        c.row_factory=sqlite3.Row
        for batch in c.execute("SELECT body,sha256 FROM batches"):
            info=json.loads(batch["body"])
            if fingerprint(info)!=batch["sha256"] or info["protocol"]!=PROTOCOL:
                raise ValueError("Invalid batch or protocol")
        for rec in c.execute("SELECT p.data_asof,p.body,p.sha256,o.body AS label,o.sha256 AS label_sha "
                             "FROM predictions p LEFT JOIN outcomes o ON p.id=o.prediction_id"):
            row=json.loads(rec["body"])
            label=json.loads(rec["label"] or "{}")
            if (fingerprint(row)!=rec["sha256"] or (label and fingerprint(label)!=rec["label_sha"])
                    or row["protocol"]!=fingerprint(PROTOCOL)):
                raise ValueError("Ledger integrity failure")
            for name,m in row["models"].items():
                pnl=label.get("models",{}).get(name,{})
                rows.append(dict(day=rec["data_asof"],symbol=row["symbol"],name=name,
                    event=label.get("event"),hit=int(label.get("event")=="target"),
                    prior=row["models"]["prevalence"]["score"],correct=pnl.get("correct",False),
                    executed=pnl.get("executed",False),gross=pnl.get("gross",0.),fees=pnl.get("fees",0.),
                    net=pnl.get("net",0.),notional=pnl.get("notional",0.),**m))
    if not rows:
        return result
    data=pd.DataFrame(rows)
    dates=sorted(data.day.unique())
    mature=sorted(data.loc[data.event.isin(EVENTS),"day"].unique())
    result.update(cohorts=len(dates),mature_dates=len(mature),milestone_reached=len(mature)>=60)
    for label,subset in [("cumulative",data),("rolling_20",data[data.day.isin(mature[-20:])])]:
        paired={}
        result[label]={name:metrics(f,name,paired) for name,f in subset.groupby("name")}
        if label=="cumulative" and len(mature)>=60:
            result["paired_overnight_minus_frozen"]={}
            for key in ("ic","precision"):
                diff=paired["overnight"][key]-paired["frozen"][key]
                result["paired_overnight_minus_frozen"][key]=block_intervals(diff.reindex(dates),47)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["generate","resolve","report","daily"])
    action=parser.parse_args().action
    root=runtime()
    path=root/"daily/h5_prospective/comparison.sqlite3"
    if action=="report":
        print(json.dumps(summary(path),indent=2,allow_nan=False))
        return
    result={}
    with ResearchLock(path.with_suffix(".lock")):
        calendar,receipt=load(refresh=False)
        sha=receipt["sha256"]
        raw=root/"daily/calendar"/(sha+".json")
        if digest(raw)!=sha or pd.Timestamp(receipt["fetched_at"])>clock():
            raise ValueError("Unverified calendar")
        holidays={datetime.strptime(x["tradingDate"],"%d-%b-%Y").date() for x in read(raw)["CM"]}
        if holidays!=calendar.holidays or {d.year for d in holidays}!=calendar.years:
            raise ValueError("Calendar evidence mismatch")
        if action in ("daily","resolve"):
            result["outcomes"]=resolve(ShadowLedger(path),root,calendar,clock()) if path.exists() else {}
        if action in ("daily","generate"):
            try:
                result["new_stock_forecasts"]=generate(root,path,calendar,sha)
            except (ValueError,FileNotFoundError) as error:
                result["blocked"]=str(error)
    if action=="daily":
        result["performance"]=summary(path)
    print(json.dumps(result,indent=2,allow_nan=False))
    if "blocked" in result:
        raise SystemExit(2)


if __name__=="__main__":
    main()

