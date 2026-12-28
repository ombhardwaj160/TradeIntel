"""Run once against a closed TradeIntel historical dataset and a frozen manifest."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "2"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=datetime.fromisoformat, required=True)
    parser.add_argument("--previous-fit-ledger", type=Path,
                        help="Count attempts from a superseded execution against the same ceiling")
    parser.add_argument("--resume-score", action="store_true",
                        help="Continue from the immutable selection and model checkpoint without fitting")
    return parser.parse_args()


def main(args):
    from src.intelligence.research_job_guard import ResearchJob
    import psutil

    if args.deadline.tzinfo is None:
        raise ValueError("Use an explicit UTC budget deadline")
    remaining = (args.deadline - datetime.now(timezone.utc)).total_seconds()
    if not 0 < remaining <= 5400:
        raise TimeoutError("Invalid or exhausted overall research deadline")
    watchdog = threading.Timer(remaining, os._exit, [124])
    watchdog.daemon = True
    watchdog.start()
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:2])
    job = ResearchJob(2**32)
    began = time.monotonic()

    import joblib
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    from threadpoolctl import threadpool_limits
    from dataset import digest, read, write_json
    from economics import add_economic, fit_economic, origin_affordable, replay, scenario_labels
    from engine import KEY, STOCK, chronological_mask, predict
    from evaluate import economic_diagnostics, evaluate
    from fit_models import FitLedger, build, training

    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    out = args.out.resolve(strict=True)
    if not (out / "protected_before.json").is_file():
        raise FileNotFoundError("Read-only protected forecast baseline is missing")
    src = Path(__file__).resolve().parent
    plan = read(src / "protocol.json")
    dataset = read(out / "dataset_manifest.json")
    panel_file = out / "panel.parquet"
    if digest(panel_file) != dataset["sha256"]:
        raise ValueError("Dataset pin mismatch")
    slate = dataset["source_slate"]
    names = ["train", "calibration", "selection", "final_exploratory"]
    by_name = {name: plan["windows"][name] for name in names}
    app = Path(os.environ["PYTHONPATH"].split(os.pathsep)[-1])
    source_files = {path.name: digest(path) for path in sorted(src.glob("*.py"))}
    lock_file = out / "experiment_manifest.json"
    bundle_file = out / "model_bundle.joblib"
    selection_file = out / "development_selection.json"

    def partition(name):
        start, stop = by_name[name]
        frame = pd.read_parquet(panel_file, filters=[("session", ">=", start), ("session", "<", stop)])
        frame = frame.loc[chronological_mask(frame.session, frame.label_end, slate, start, stop,
                                             plan["embargo_sessions"])].reset_index(drop=True)
        if frame.empty or frame.duplicated(KEY).any() or frame.label_end.ge("2023-02-28").any():
            raise ValueError(f"Missing, duplicated or out-of-policy rows in {name}")
        return frame

    with threadpool_limits(limits=2):
        if not args.resume_score:
            if lock_file.exists():
                raise FileExistsError("Use the checked-in checkpoint to resume scoring. No replacement fits.")
            previous_count = 0
            previous = None
            if args.previous_fit_ledger is not None:
                import json
                previous = args.previous_fit_ledger.resolve(strict=True)
                previous_count = sum(json.loads(line)["status"] == "attempt" for line in
                                     previous.read_text(encoding="utf-8").splitlines())
            limit = min(plan["max_fit_attempts"], 32) - previous_count
            if sum(plan["fit_allocation"].values()) > limit:
                raise ValueError("Registered allocation exceeds fit ceiling")
            write_json(lock_file, plan | dict(registered_at=datetime.now(timezone.utc).isoformat(),
                deadline=args.deadline.isoformat(), dataset_sha256=dataset["sha256"],
                source_sha256=source_files, rule_source_sha256=digest(src / "protocol.json"),
                policy_sha256={name: digest(app / name) for name in ("research_policy.json", "phase4_policy.json")},
                fit_attempts_allowed=limit, previous_fit_attempts=previous_count,
                previous_fit_ledger_sha256=digest(previous) if previous else None))
            ledger = FitLedger(out, limit, args.deadline)
            train, calibration, selection = (partition(name) for name in names[:-1])
            print("Partitioned", *(f"{len(x):,}" for x in (train, calibration, selection)), "rows", flush=True)
            bundle, development = build(train, calibration, selection, slate, plan, ledger)
            development["economics_fit"] = fit_economic(bundle, training(train), plan, ledger)
            stable = selection.loc[:511].copy()
            once = add_economic(bundle, stable, predict(bundle, stable), origin_affordable(stable))
            temp = bundle_file.with_suffix(".partial")
            joblib.dump(bundle, temp, compress=3)
            temp.replace(bundle_file)
            bundle = joblib.load(bundle_file)
            twice = add_economic(bundle, stable, predict(bundle, stable), origin_affordable(stable))
            pd.testing.assert_frame_equal(once, twice, check_exact=True)
            once.to_parquet(out / "reload_expected.parquet", index=False)
            stable[[*KEY, *STOCK, "adv20", "origin_close", "market_ret1", "market_ret5",
                    "market_ret20", "market_vol20", "breadth", "dispersion"]].to_parquet(
                        out / "reload_input.parquet", index=False)
            development.update(bundle_sha256=digest(bundle_file), checked_reload_rows=len(once),
                               frozen_before_final=True, fit_attempts=ledger.attempted,
                               selection_partition=[selection.session.min(), selection.session.max()],
                               training_partition=[train.session.min(), train.session.max()],
                               calibration_partition=[calibration.session.min(), calibration.session.max()],
                               fitting_resources=job.status() | {"seconds": time.monotonic()-began})
            write_json(selection_file, development)
            print("Sealed model and selection before final evaluation.", ledger.attempted, "fit attempts.", flush=True)
            del train, calibration, selection, stable, once, twice
        else:
            lock = read(lock_file)
            development = read(selection_file)
            if (digest(bundle_file) != development["bundle_sha256"] or lock["dataset_sha256"] != dataset["sha256"]
                    or digest(src / "protocol.json") != lock["rule_source_sha256"]):
                raise ValueError("Frozen checkpoint integrity mismatch")
            for name in ("engine.py", "fit_models.py", "economics.py"):
                if source_files[name] != lock["source_sha256"][name]:
                    raise ValueError("Frozen model or economic logic changed")
            if source_files["evaluate.py"] != lock["source_sha256"]["evaluate.py"]:
                raise ValueError("Scoring code differs from the frozen protocol")
            bundle = joblib.load(bundle_file)

        if (out / "evaluation.json").exists():
            raise FileExistsError("Final evaluation already published")
        final = partition("final_exploratory")
        affordable = origin_affordable(final)
        forecasts = add_economic(bundle, final, predict(bundle, final), affordable)
        frame = final.join(forecasts.drop(columns=KEY))
        frame["actual"] = frame.target.gt(0).where(frame.target.notna())
        frame["hypothetical_net_label"] = scenario_labels(frame, affordable)
        frame["origin_affordable"] = affordable
        frame["missing_stock_input"] = frame[list(STOCK)].isna().any(axis=1)
        frame["control"] = frame.control_p.ge(.5)
        frame["prevalence"] = bundle["train_prevalence"]
        frame["zero_return"] = 0.
        start, stop = by_name["final_exploratory"]
        remove_before = int(np.searchsorted(slate, stop)) - plan["embargo_sessions"]
        permitted_ends = set(slate[:remove_before])
        pairs = [(origin, entry) for origin, entry in dataset["traded_pairs"] if start <= origin < stop
                 and entry in permitted_ends]
        date_slots, entry_days = map(list, zip(*pairs))
        result = evaluate(frame, date_slots, plan, args.prior)
        result["economic_diagnostics"] = economic_diagnostics(frame)
        economic, logs = replay(frame, entry_days, plan["paper"])
        result["economics"] = economic
        write_json(out / "paper_simulation_receipt.json", logs)
        result["final_dates"] = [date_slots[0], date_slots[-1]]
        final_cols = ["label_end", "target", "close_to_close", "downside", "hypothetical_net_label"]
        forecasts.join(frame[final_cols]).to_parquet(out / "historical_predictions.parquet", index=False, compression="zstd")
        result["hashes"] = {"panel": dataset["sha256"], "model_bundle": digest(bundle_file),
                            "historical_predictions": digest(out / "historical_predictions.parquet"),
                            "paper_simulation_receipt": digest(out / "paper_simulation_receipt.json"),
                            "experiment_manifest": digest(lock_file), "development_selection": digest(selection_file)}
        result["evaluation_resources"] = job.status() | {"seconds": time.monotonic()-began}
        write_json(out / "evaluation.json", result)
        print("Completed exploratory evaluation.", len(date_slots), "date slots.", flush=True)
    watchdog.cancel()


if __name__ == "__main__":
    main(arguments())

