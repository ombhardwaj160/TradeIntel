"""Run the registered fixed comparisons and price-bar scenarios."""
from datetime import date,datetime,timezone
from pathlib import Path

from inputs import HERE,P11,PROTOCOL,ROOT,check_time,digest,read,setup,verify,write


def metrics(frame, values, kind):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score,balanced_accuracy_score,roc_auc_score
    truth=frame.actual_1.to_numpy()
    values=np.asarray(values)
    if len(truth)==0:
        return {}
    row=dict(mean_actual=float(truth.mean()),mean_prediction=float(values.mean()))
    if kind=='ranking':
        if len(truth)<20 or np.unique(values).size<2:
            return row
        order=np.argsort(-values,kind='stable')
        count=min(20,len(order)//2)
        row.update(ic=pd.Series(values).corr(pd.Series(truth),method='spearman'),
                   top_return=truth[order[:count]].mean(),
                   spread=truth[order[:count]].mean()-truth[order[-count:]].mean(),
                   top_count=count)
    elif kind=='return':
        row.update(mae=np.abs(values-truth).mean(),up_fraction=(values>0).mean(),
                   observed_up=(truth>0).mean(),bias=(values-truth).mean())
    elif kind=='probability':
        observed=truth>0
        direction=values>=.5
        bins=np.minimum(9,(values*10).astype(int))
        error=0.
        for i in np.unique(bins):
            use=bins==i
            error+=use.mean()*abs(values[use].mean()-observed[use].mean())
        row.update(accuracy=(direction==observed).mean(),up_fraction=direction.mean(),observed_up=observed.mean(),
                   brier=((values-observed)**2).mean(),ece10=error,calibration_bias=values.mean()-observed.mean())
        if np.unique(observed).size==2:
            row.update(balanced=balanced_accuracy_score(observed,direction),auc=roc_auc_score(observed,values),
                       pr_auc=average_precision_score(observed,values))
    elif kind=='downside':
        error=truth-values
        row.update(pinball=np.maximum(.1*error,-.9*error).mean(),below=(truth<values).mean())
    return row


def correlations(frame, kind, names):
    import numpy as np
    if len(frame)<2:
        return []
    columns=frame[names]
    scores=columns.rank(pct=True)
    if kind=='ranking':
        errors=scores.sub(frame.actual_1.rank(pct=True),axis=0)
        side=scores.ge(.5)
    elif kind=='return':
        errors=columns.sub(frame.actual_1,axis=0)
        side=columns.gt(0)
    else:
        errors=columns.sub(frame.actual_1.gt(0).astype(float),axis=0)
        side=columns.ge(.5)
    scr=scores.corr()
    err=errors.corr()
    output=[]
    for i,left in enumerate(names):
        for right in names[i:]:
            disagrees=(side[left]!=side[right]).mean()
            opposite=((errors[left]*errors[right])<0).mean()
            one_correct=np.nan
            if kind=='probability':
                actual=frame.actual_1.gt(0)
                one_correct=((side[left]==actual)^(side[right]==actual)).mean()
            output.append(dict(group=kind,model_a=left,model_b=right,rows=len(frame),
                prediction_spearman=scr.at[left,right],error_pearson=err.at[left,right],
                side_disagreement=disagrees,opposite_signed_errors=opposite,one_direction_correct=one_correct))
    return output


def summarize(daily, protocol):
    import pandas as pd
    from phase11_metrics import interval
    numeric=['mean_actual','mean_prediction','ic','top_return','spread','top_count','mae',
             'up_fraction','observed_up','bias','accuracy','balanced','auc','pr_auc','brier','ece10',
             'calibration_bias','pinball','below','top20_churn']
    summaries=[]
    endpoints={'ranking':('ic',1),'return':('mae',-1),'probability':('brier',-1),'downside':('pinball',-1)}
    for (kind,method,candidate,scope),group in daily.groupby(['group','method','candidate','scope']):
        row=dict(group=kind,method=method,candidate=candidate,scope=scope,
                 eligible_slots=group.eligible.sum(),scored_rows=group.rows.sum(),
                 dates=int(group.rows.gt(0).sum()),full_dates=group.session.nunique(),
                 prediction_coverage=group.predicted.sum()/group.predictable.sum(),research_only=True)
        row['abstention_rate']=1-row['prediction_coverage']
        row['scored_cohort_fraction']=row['scored_rows']/row['eligible_slots'] if row['eligible_slots'] else None
        row.update(group[[n for n in numeric if n in group]].mean().dropna().to_dict())
        if kind!='downside' and method!='member' and candidate==method:
            value,orient=endpoints[kind]
            for baseline in protocol['benchmarks'][kind]:
                comp=daily[daily.group.eq(kind)&daily.method.eq(method)&daily.candidate.eq(baseline)&daily.scope.eq(scope)]
                x=group.set_index('session')[value]
                y=comp.set_index('session')[value]
                delta=orient*(x-y)
                prefix=f'vs_{baseline}'
                row.update({prefix+'_advantage':delta.mean(),prefix+'_paired_dates':int(delta.notna().sum())})
                for length in (5,10):
                    for kind_of_interval,alpha in [('nominal',.05),('familywise',.05/15)]:
                        lo,hi=interval(delta.to_numpy(),length,alpha)
                        row.update({f'{prefix}_{kind_of_interval}_block{length}_low':lo,
                                    f'{prefix}_{kind_of_interval}_block{length}_high':hi})
        summaries.append(row)
    return pd.DataFrame(summaries)


def execute_replay(frame,archive,source_names,protocol):
    import numpy as np
    from phase11_portfolio import ArchiveCalendar,order
    from src.intelligence.p8_portfolio import Bar,Replay
    groups=list(frame.groupby('session',sort=True))
    notes=[]
    for name in [*source_names,'no_trade']:
        check_time(protocol)
        simulator=Replay(1000,ArchiveCalendar(archive))
        proposed=affordable=0
        for session,group in groups:
            target=date.fromisoformat(group.entry_day.iloc[0])
            choice=group.nlargest(1,name,keep='first').dropna(subset=[name]) if name!='no_trade' else group.iloc[:0]
            orders,bars=[],{}
            for stock in choice.itertuples(index=False):
                instruction=order(stock,date.fromisoformat(session))
                orders.append(instruction)
                proposed+=1
                affordable+=simulator._size(stock.origin_close,instruction,200,10)>0
                prices=[stock.entry_open,stock.entry_high,stock.entry_low,stock.entry_close,
                        stock.entry_previous,stock.entry_volume]
                complete=bool(stock.execution_basis and np.isfinite(prices).all() and min(prices)>0)
                liquid=complete and stock.entry_volume>=400/stock.entry_open
                if complete:
                    bars[instruction.instrument]=Bar(stock.entry_previous,stock.entry_open,stock.entry_high,
                        stock.entry_low,stock.entry_close,stock.entry_volume,bool(liquid),True,True)
            simulator.step(target,bars,orders)
        snap=simulator.snapshot()
        notes.append(dict(method=name,proposed=proposed,affordable_at_planning=affordable,
                          executed=sum(row['status']=='BUY' for row in snap['log']),
                          charges=snap['charges_inr'],net_realised=snap['realised_pnl_inr'],
                          cash=snap['cash_inr'],scenario_only=True))
    return notes


def main():
    job=setup()
    import numpy as np
    import pandas as pd
    from collaboration import ModelBatch,align_batches,combine,historical_weights
    from phase11_metrics import interval

    protocol=read(PROTOCOL)
    receipt=read(HERE/'INPUT_RECEIPT.json')
    assert receipt['protocol_sha256']==digest(PROTOCOL)
    frame=pd.read_parquet(verify(receipt['path'],receipt['sha256']))
    check_time(protocol)
    rows, daily_correlations, weights, provenance_frames=[],[],[],[]
    rank_methods=[]
    top_state={}
    model_pins={f'v2_{key}':pin for key,pin in receipt['provenance']['v2'].items()}
    model_pins.update({key:value['artifact_sha256'] for key,value in receipt['provenance']['v3'].items()})
    for session,g in frame.groupby('session',sort=True):
        check_time(protocol)
        origin=datetime.fromisoformat(session+'T18:00:00+05:30')
        metadata=dict(session=session,slot=int(g.slot.iloc[0]),trend=g.trend.iloc[0],
                      volatility=g.volatility.iloc[0],era='early' if receipt['dates'].index(session)<30 else 'late')
        individual=set()
        output_columns=[]
        keys=pd.MultiIndex.from_frame(g[['exchange','isin','symbol','series']])
        entry=date.fromisoformat(g.entry_day.iloc[0])
        for kind,names in protocol['groups'].items():
            baselines=protocol['benchmarks'].get(kind,[])
            base_names=list(dict.fromkeys(names+baselines))
            individual.update(base_names)
            contract=(origin.date(),entry,1,'next_regular_open_to_close',kind)
            batches=[ModelBatch(name,contract,pd.Series(g[name].to_numpy(),index=keys),model_pins[name],None)
                     for name in names]
            forecasts=align_batches(keys,batches,contract,origin,retrospective=True)
            if kind=='downside':
                valid=np.isfinite(forecasts).all(axis=1)
                combined={}
            else:
                historical,n=historical_weights((),origin,len(names))
                result=combine(forecasts,kind,historical)
                valid=result['valid_members']
                combined={method:result[method] for method in result['weights']}
                weights.append(dict(session=session,group=kind,models=names,verified_history_origins=n,
                                    prior_weights_effective=False,weights={k:v.tolist() for k,v in result['weights'].items()}))
                for method,values in combined.items():
                    column=kind+'_'+method
                    g[column]=values
                    output_columns.append(column)
                g[kind+'_disagreement']=result['disagreement']
                g[kind+'_abstention_reason']=np.where(~valid,'missing_or_invalid_member',
                   np.where(np.isfinite(result['selective']),'','sign_or_disagreement'))
                output_columns.extend([kind+'_disagreement',kind+'_abstention_reason'])
                if kind=='ranking':
                    rank_methods=[kind+'_'+method for method in combined]
            label=g.actual_1.notna().to_numpy()
            finite=np.isfinite(g[base_names].to_numpy()).all(axis=1)
            full=valid&label&finite
            if full.sum()<100:
                full[:]=False
            matched=g.loc[full]
            if kind!='downside':
                daily_correlations.extend(dict(session=session,**item) for item in correlations(matched,kind,base_names))
            for method in ['member',*combined]:
                codes=base_names if method=='member' else [method,*base_names]
                scored=full.copy()
                present=valid if method=='member' else np.isfinite(combined[method])
                if method!='member':
                    scored &= present
                scope='selective_matched' if method=='selective' else 'full_matched'
                cohort=g.loc[scored]
                attribution=dict(metadata,group=kind,scope=scope,method=method,rows=len(cohort),
                                 eligible=int(full.sum()),predicted=int(present.sum()),predictable=len(g))
                for name in codes:
                    values=g[name].to_numpy() if name in base_names else combined[name]
                    result=metrics(cohort,values[scored],kind)
                    if 'ic' in result:
                        top=g.loc[present].assign(_value=values[present]).nlargest(20,'_value',keep='first')
                        saved=top_state.get((kind,method,name))
                        current=set(top['isin'])
                        result['top20_churn']=1-len(saved&current)/20 if saved and len(current)==20 else np.nan
                        top_state[(kind,method,name)]=current
                    rows.append(dict(attribution,candidate=name,**result))
        research=g[['exchange','isin','series','symbol','session','entry_day','slot','origin_close','adv20',
                    'negative_volatility20','execution_basis','entry_open','entry_high','entry_low','entry_close',
                    'entry_previous','entry_volume','reject_extreme_sigma',*sorted(individual),*output_columns]].copy()
        research['horizon']=1
        research['target']='next_regular_open_to_close'
        research['research_origin_ist']=origin.isoformat()
        research['official_observation_before_origin']=False
        research['data_quality']='retrospective_exchange_basis_no_original_observation'
        research['critic_status']='abstain'
        research['critic_reason']='historical_vintage_and_calibration_not_qualified'
        research['source_sha256']=receipt['provenance']['panel_sha256']
        research['reliability_verified_prior_dates']=0
        research['volatility_estimate_available']=False
        provenance_frames.append(research)
    daily=pd.DataFrame(rows)
    overview=summarize(daily,protocol)
    # The shipped per-model report is an independent check on the frozen transforms.
    old=pd.read_csv(P11/'V3_MODEL_COMPARISON.csv')
    for candidate,metric in [('v3_pairwise','ic'),('v3_listwise','ic'),('v3_pairwise_ablation','ic'),
                             ('v3_ridge','mae'),('v3_lgbm','mae'),('v3_logistic','brier'),('v3_downside10','pinball')]:
        # V3 original evaluation includes exact endpoint probability values if any.
        direct=np.mean([metrics(g,g[candidate],next(k for k,ns in protocol['groups'].items() if candidate in ns))[metric]
                        for _,g in frame[frame.actual_1.notna()].groupby('session')])
        expected=old.loc[old.candidate.eq(candidate)&old.partition.eq('eval'),metric].item()
        assert np.isclose(direct,expected,atol=1e-10,rtol=0),candidate
    correlation=pd.DataFrame(daily_correlations)
    aggregated=[]
    for (group,left,right),table in correlation.groupby(['group','model_a','model_b']):
        score=table.prediction_spearman
        error=table.error_pearson
        aggregated.append(dict(group=group,model_a=left,model_b=right,dates=table.session.nunique(),
            prediction_defined_dates=int(score.notna().sum()),error_defined_dates=int(error.notna().sum()),
            **table.select_dtypes(include='number').mean().dropna().to_dict(),
            score_ci10_low=interval(score,10)[0],score_ci10_high=interval(score,10)[1],
            error_ci10_low=interval(error,10)[0],error_ci10_high=interval(error,10)[1]))
    research=pd.concat(provenance_frames,ignore_index=True)
    portfolio=execute_replay(research,read(P11/'NSE_ARCHIVE_SLATE.json')['regular'],
                             list(dict.fromkeys(rank_methods+protocol['benchmarks']['ranking'])),protocol)
    check_time(protocol)
    research=research.drop(columns=['entry_open','entry_high','entry_low','entry_close',
                                    'entry_previous','entry_volume','execution_basis'])
    for name,data in [('stock_collaboration',research),('daily_comparison',daily),('daily_correlations',correlation)]:
        tmp=ROOT/f'{name}.partial'
        data.to_parquet(tmp,index=False,compression='zstd')
        tmp.replace(ROOT/f'{name}.parquet')
    regime=(daily.groupby(['group','method','candidate','scope','trend','volatility','era'])
            .agg(dates=('session','nunique'),rows=('rows','sum'),ic=('ic','mean'),mae=('mae','mean'),
                 brier=('brier','mean'),balanced=('balanced','mean')).reset_index())
    regime.to_csv(HERE/'REGIME_STABILITY.csv',index=False)
    overview[overview.method.eq('member')].to_csv(HERE/'MODEL_COMPARISON.csv',index=False)
    overview[~overview.method.eq('member')].to_csv(HERE/'ENSEMBLE_COMPARISON.csv',index=False)
    pd.DataFrame(aggregated).to_csv(HERE/'MODEL_CORRELATION_MATRIX.csv',index=False)
    write(HERE/'WEIGHT_AND_REPLAY_RECEIPT.json',dict(weights=weights,portfolio=portfolio,
        verified_v3_reproductions=7,rows=len(research),labelled=receipt['labelled'],research_origins=len(receipt['dates']),
        fit_attempts=0,calibration_fits=0,downloads=0,completed_utc=datetime.now(timezone.utc).isoformat(),job=job.status()))
    print(f'Compared {len(research):,} rows on {len(receipt["dates"])} dates; reproduced 7 frozen metrics.',flush=True)


if __name__=='__main__':
    main()
