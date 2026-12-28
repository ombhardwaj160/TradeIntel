"""Entry point for the isolated historical preparation, inference and approved fitting."""
import argparse
import os
import sys

from acquire_phase11 import APP, HERE


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['seal','zero-fit','fit'])
    parser.add_argument('--approval')
    args=parser.parse_args()
    if args.stage=='fit' and not args.approval:
        parser.error('Fitting requires a separate exact approval receipt')
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[name]='2'
    sys.path.insert(0,str(APP))
    from src.intelligence.research_job_guard import ResearchJob
    job=ResearchJob(4*2**30)

    import pandas as pd
    from phase11_panel import DESIGN, read, seal, verify, write_json

    if args.stage=='seal':
        from phase11_v3 import build
        if (HERE/'PHASE11_PANEL_RECEIPT.json').exists():
            receipt=read(HERE/'PHASE11_PANEL_RECEIPT.json')
            verify(receipt['path'],receipt['sha256'])
            verify(DESIGN,receipt['design_sha256'])
            verify(HERE/'PHASE11_ARCHIVE_RECEIPT.json',receipt['archive_receipt_sha256'])
        else:
            _,receipt=seal()
        pin,ready=build(receipt)
        print(f'V3 ready={ready}; protocol SHA-256 {pin}; research rows {receipt["rows"]}; {job.status()}',flush=True)
    elif args.stage=='zero-fit':
        from phase11_metrics import direction_summary, factor_diagnostics, summarize_ranking
        from phase11_portfolio import opportunity,portfolio

        receipt=read(HERE/'PHASE11_PANEL_RECEIPT.json')
        verify(DESIGN,receipt['design_sha256'])
        begin,end=read(DESIGN)['zero_fit_origins']
        frame=pd.read_parquet(verify(receipt['path'],receipt['sha256']),filters=[('slot','>=',begin),('slot','<',end)])
        summarize_ranking(frame)
        direction_summary(frame)
        factor_diagnostics(frame)
        print('Completed fixed horizon, regime and confidence scoring',flush=True)
        screens,_=opportunity(frame)
        portfolio(frame,screens)
        evidence=dict(job=job.status(),fit_attempts=0,protected_december_opened=False,stock_dates=len(frame),
                      open_prospective_studies=0)
        write_json(HERE/'PHASE11_ZERO_FIT_RECEIPT.json',evidence)
        print(evidence,flush=True)
    else:
        from phase11_v3 import execute

        receipt=execute(args.approval,job)
        print({k:v for k,v in receipt.items() if k!='comparison'},flush=True)


if __name__=='__main__':
    main()
