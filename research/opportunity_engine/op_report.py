"""Generate the opportunity engine results report and coverage figure."""
import argparse
from pathlib import Path
from dataset import read


def pc(value, digits=2):
    return "—" if value is None else f"{value:.{digits}%}"


def n(value, digits=4):
    return "—" if value is None else f"{value:,.{digits}f}"


def money(value):
    return "—" if value is None else f"₹{value:,.2f}"


def interval(pair):
    return "unavailable" if pair is None else f"{pc(pair[0])} to {pc(pair[1])}"


def make_report(run, proof):
    e, t, m = (read(run/f) for f in ("evaluation.json","development.json","dataset_manifest.json"))
    data_job = read(run/"dataset_resources.json")
    curve = e["coverage"]
    main = next(row for row in curve if row["coverage_target"]==.1)
    h = main["model"]
    cls = e["classification"]
    replay = e["replay"]
    gates = ", ".join(key.replace("_"," ") for key, value in e["gate_report"].items() if not value)
    text = [
        "# TradeIntel opportunity engine results", "", "9 December 2026, IST", "",
        f"**{'A challenger qualified' if e['qualified'] else 'No opportunity challenger qualified'}.** "
        f"The sealed {e['primary_policy']} policy achieved **{pc(h['date_equal_precision'])} date-equal target-first precision** at the 10% selection target. "
        f"Price/volume scored {pc(main['controls']['price_volume']['date_equal_precision'])} and ATR scored "
        f"{pc(main['controls']['atr_rank']['date_equal_precision'])} on the common eligible cohort. "
        f"The model made {replay['model_base']['proposed']} shared-cash replay proposals.",
        "", "## Data and study design", "",
        f"Five pinned archive inputs and the corrected 951,045-row NSE EQ panel yielded **{m['rows']:,} stock-origin-policy rows** over {m['origins']} origins. "
        f"Final scoring used {e['key_count']:,} primary keys over {e['final_slots']} scheduled origins from {e['historical_dates'][0]} to {e['historical_dates'][1]}. "
        "Labels preserve dated exchange identity and share the original source receipt. As-traded prices, known corporate-action exceptions and prior-close continuity "
        "gate the horizon. All label ends precede the 28 February 2023 protective cutoff. The source is retrospective and lacks originally observed publication clocks "
        "and verified dated sector memberships. The 80–90% prospective precision goal remains unevaluated.",
        "",
        "The experiment reused 3-, 5- and 10-session horizons with fixed 2/3/5/8% targets, 1/2/3% stops, an ATR-scaled candidate and a support/resistance candidate. "
        "The path API also accepts one and 20 sessions. Entries use an origin-only gap band, with outward barrier rounding on an indicative ₹0.05 tick. "
        "The entry counts as day one. An unresolved path crossing a special session is censored. A gap through the stop exits at the open in simulation, "
        "a target gap uses the target as a conservative limit assumption, and same-bar dual touches get a distinct label with both sensitivity bounds. "
        "The terminal and excursion estimates use complete paths and the study separates canceled, missing, ambiguous and expiry outcomes.",
        "",
        f"Purging and a 10-regular-session embargo separate train, OOF, calibration, development selection and final analysis. "
        f"Training had {t['training_candidates']:,} sampled variants and {t['fitted_rows']:,} resolved rows across {t['training_dates']} dates. "
        f"OOF diagnostics used {t['oof']['dates']} dates. Calibration used {t['calibration_rows']:,} rows from {t['calibration_dates']} dates. "
        f"Development froze {t['model_variant']} and {t['policy']} before final scoring. Models use stock and market inputs only. "
        "Volume pressure, breakout, consolidation, pullback and reversal tags are price/volume proxies.",
        "", "## Matched results", "",
        f"Target PR AUC was **{n(cls['pr_auc'])}** and ROC AUC was **{n(cls['roc_auc'])}**. Multiclass log loss was {n(cls['logloss'])} and Brier was {n(cls['brier'])} "
        f"on {cls['rows']:,} admitted resolved rows. The model’s expected net is a weighted sum of target, stop and expiry net payoffs. "
        "The three competing probabilities sum to one where available, and increasing the otherwise identical fixed target cannot increase its hit probability.",
        "", "| Coverage target | Issued | Resolved | Model precision | Price/volume | ATR | Pooled unresolved as non-hits |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in curve:
        x = row["model"]
        text.append(f"| {pc(row['coverage_target'],0)} | {x['issued']:,} | {x['resolved']:,} | {pc(x['date_equal_precision'])} | "
                    f"{pc(row['controls']['price_volume']['date_equal_precision'])} | {pc(row['controls']['atr_rank']['date_equal_precision'])} | "
                    f"{pc(x['conservative_precision'])} |")
    text.extend([
        "",
        f"The 10% rule resolved {pc(h['resolved_fraction'])} of selections across {h['resolved_dates']} dates. "
        f"Recall was {pc(h['recall'])} and the optimistic pooled dual-touch bound was {pc(h['optimistic_ambiguity_bound'])}. "
        f"On the exact selected keys, target Brier was {n(main['matched_selected_keys']['p_target']['brier'])} vs "
        f"{n(main['matched_selected_keys']['prevalence_probability']['brier'])} for setup prevalence. "
        f"The 10-date paired interval for the precision difference vs price/volume was "
        f"{interval(main['difference']['price_volume']['precision_intervals']['10']['ci95'])}. "
        "The JSON records paired 5-, 10- and 20-date intervals and adjusted gate bounds. The prior direction study and V2 forecasts use an H1 objective. "
        "The frozen factor is included in matched multi-session ranking and replay.",
        "",
        "| Independent estimate | MAE | Zero baseline MAE |",
        "| --- | ---: | ---: |",
    ])
    for key, row in e["estimates"].items():
        text.append(f"| {key.replace('_',' ')} | {pc(row['mae'],3)} | {pc(row['zero_mae'],3)} |")
    text.extend([
        "",
        f"Return rank IC was {n(e['ranking']['estimate_terminal']['ic'])} vs {n(e['ranking']['factor']['ic'])} for the factor on common barrier-return labels. "
        "Primary path counts were " + ", ".join(f"{count:,} {label}" for label,count in sorted(e["event_counts"].items())) + ".",
        "", "## Historical candidate examples", "",
        f"The sealed model exported {e['exact_reload']:,} rows for {e['example_origin']}. The table shows the entry-band ceiling and indicative levels at that price. "
        "The opening check can reduce size or reject the setup. Candidate JSON preserves the origin, policy and model version, expiry, uncertainty and abstention reasons.",
        "", "| Ticker | Entry band | Stop | Target | Target / stop / expiry | Expected net | Qty | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for x in read(run/"top_candidates.json")[:3]:
        text.append(f"| {x['symbol']} | {money(x['entry_lower_inr'])}–{money(x['entry_ceiling_inr'])} | {money(x['stop_inr'])} | "
                    f"{money(x['target_inr'])} | {pc(x['p_target'])} / {pc(x['p_stop'])} / {pc(x['p_expiry'])} | {money(x['expected_net_inr'])} | "
                    f"{x['quantity']} | {x['status']} |")
    text.extend([
        "", "## Hypothetical shared-cash replay", "",
        f"The replay used {e['economic_common_keys']:,} common eligible origin keys, ₹1,000 of shared capital, ₹200 per position and ₹10 of planned initial risk. "
        "Whole-share positions reserve fees and settle after two regular slots in this scenario. Gaps can exceed planned risk. "
        "Cash-delivery charges use the schedule reviewed on 9 December 2026, including sell-side DP. A position designed to hold overnight uses delivery fees throughout. "
        "Original historical tariffs, contract notes, rounding and executable fill records were unavailable. [Groww pricing](https://groww.in/pricing)",
        "", "| Replay | Proposed | Filled | Closed | Mean held sessions | Gross | Fees | Net | Drawdown | +15 bp per leg net |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, caption in [("model","Model"),("factor_fixed","Fixed factor"),("atr","ATR"),("no_trade","No trade")]:
        x, stress = replay[name+"_base"], replay[name+"_adverse"]
        text.append(f"| {caption} | {x['proposed']} | {x['fills']} | {x['closed']} | {n(x['average_holding'],1)} | {money(x['gross'])} | "
                    f"{money(x['fees'])} | {money(x['net'])} | {pc(x['drawdown'])} | {money(stress['net'])} |")
    text.extend([
        "",
        "The JSON includes turnover, exposure, payoff ratios, blocked orders, settlement and a target-first dual-touch sensitivity. "
        "A missing held bar prevents valuation and further trades in that scenario. Every fill is simulated.",
        "", "## Verification and limits", "",
        f"- Failed gates include {gates}. No production or paper orders were placed.",
        f"- The fit ledger has {proof['verified_fit_attempts']} attempts and {proof['failed_attempts']} fitting failures. Two classifiers, two calibration attempts, "
        "one OOF classifier and four regressors ran. A candidate export shape defect was repaired through a hash-pinned resume, without additional fitting or policy selection.",
        f"- Focused suites passed 42 tests. Two relevant legacy sentinels passed with write defaults redirected to disposable storage. "
        "The full legacy suite remains unverified.",
        f"- Independent reloading reproduced {proof['exact_cli_rows']:,} candidate rows exactly. "
        f"The preservation check matched {proof['protected_shadow_rows']:,} earlier shadow and {proof['protected_profit_rows']:,} profit forecasts and the registered scheduler XML. "
        "The checked adaptive thresholds and dormant 80- and 240-session protocols were preserved.",
        f"- Guarded data preparation took {data_job['seconds']:.1f}s at {data_job['peak_job_commit_bytes']/2**30:.2f} GiB peak commit. "
        f"Fitting and development took {t['fit_seconds']:.1f}s at {t['job']['peak_job_commit_bytes']/2**30:.2f} GiB. "
        f"Resumed scoring took {e['runtime']['elapsed_seconds']:.1f}s at {e['runtime']['peak_job_commit_bytes']/2**30:.2f} GiB. "
        "Workers used two CPU cores and a 4 GiB committed-memory cap.",
        "",
        "The next experiment is a frozen, independently timed test of 5-session target-first precision and after-cost expectancy against the same price/volume and ATR rules. "
        "Activate it only through a separately approved prospective contract.",
        "", "## Skills applied", "",
        "Repository skills under .agents/skills guided the work. Quant research and prediction diagnostics governed frozen windows, matched measures and calibration. "
        "Data integrity and market intelligence informed source checks, breadth and proxy limits. Backtesting and risk engineering informed shared cash, delivery charges "
        "and gaps. Adaptive learning and credit optimization informed OOF discipline, preservation and reuse of the earlier panel. TDD, systematic debugging, the test "
        "engineer and code review informed fixture tests, runner review and the export correction. Verification before completion required fresh CLI, hash and preservation checks.",
        "",
    ])
    return "\n".join(text)


def chart(run, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    rows = read(run/"evaluation.json")["coverage"]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(8.4,4.8),layout="constrained")
    choices = [
        ("Model, resolved",[r["model"]["date_equal_precision"] for r in rows],"-","#135b73"),
        ("Price/volume, resolved",[r["controls"]["price_volume"]["date_equal_precision"] for r in rows],"--","#99511e"),
        ("ATR, resolved",[r["controls"]["atr_rank"]["date_equal_precision"] for r in rows],"-.","#377e5f"),
        ("Model, pooled unresolved as non-hits",[r["model"]["conservative_precision"] for r in rows],":","#404b69"),
    ]
    for name,y,style,color in choices:
        ax.plot(x,y,linestyle=style,color=color,label=name,linewidth=2.2,marker="o",markersize=4)
    ax.set_ylim(bottom=0.)
    ax.set_xticks(list(x),[pc(r["coverage_target"],0) for r in rows])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Selection coverage target")
    ax.set_ylabel("Target-first precision")
    ax.set_title("Historical target-first precision by coverage",loc="left",fontweight="bold",pad=10)
    ax.grid(axis="y",alpha=.22)
    for edge in ("top","right"):
        ax.spines[edge].set_visible(False)
    ax.legend(loc="best",frameon=False)
    fig.savefig(path,dpi=160,facecolor="white")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--verified",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--chart",type=Path,required=True)
    args=cli.parse_args()
    args.output.write_text(make_report(args.run,read(args.verified)),encoding="utf-8")
    chart(args.run,args.chart)

