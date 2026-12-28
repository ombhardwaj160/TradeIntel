"""Read-only incumbent inference replay and feature sensitivity. Never reads forward labels."""

import argparse
from contextlib import closing
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
from datetime import timedelta

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr, ndtri
from scipy.stats import spearmanr

if __package__:
    from .p7_bias_reference import verify_benchmark
else:
    from p7_bias_reference import verify_benchmark


MODEL = "alpha_1d_20261129T040637_29332d"
ORIGIN = "2026-12-01"
MARKET = ["market_ret1", "market_ret5", "market_ret20", "market_vol20",
          "hmm_risk_off", "hmm_risk_on", "hmm_high_vol",
          "breadth_above20", "breadth_advancers"]
SECTOR = ["sector_ret1", "sector_ret5", "sector_ret20"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def signed_groups(runtime):
    shadow = runtime / "phase6/shadow.sqlite3"
    with closing(sqlite3.connect(shadow.as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            """SELECT * FROM predictions WHERE model_id=? AND target='close_1'
            AND substr(data_asof,1,10)=? ORDER BY instrument""",
            ("frozen_" + MODEL, ORIGIN),
        ).fetchall()
    require(bool(rows), "No signed incumbent cohort")
    snapshots = {}
    for row in rows:
        require(sha256(row["body"].encode()).hexdigest() == row["sha256"], "Ledger body hash mismatch")
        body = json.loads(row["body"])
        require(pd.Timestamp(row["created_at"]) < pd.Timestamp(row["entry_due"]), "Late forecast")
        require(row["input_sha256"] == body["input_snapshot_sha256"], "Conflicting input hash")
        path = Path(body["input_snapshot_path"]).resolve()
        require(path.is_relative_to(runtime), "Snapshot outside runtime")
        snapshots.setdefault((path, row["input_sha256"]), []).append((row, body))
    archive = runtime / "intelligence/research.sqlite3"
    with closing(sqlite3.connect(archive.as_uri() + "?mode=ro", uri=True)) as con:
        for (path, hash_), entries in snapshots.items():
            require(digest(path) == hash_, "Feature snapshot hash mismatch")
            frame = pd.read_parquet(path).set_index("instrument", verify_integrity=True)
            frame = frame.loc[[row["instrument"] for row, _ in entries]].reset_index()
            for feature, (row, _) in zip(frame.itertuples(), entries, strict=True):
                version = con.execute(
                    "SELECT instrument,timeframe,observed_at FROM versions WHERE id=?",
                    (row["source_version"],),
                ).fetchone()
                require(version is not None and version[:2] == (row["instrument"], "1d"),
                        "Wrong source version instrument or timeframe")
                require(pd.Timestamp(version[2]) <= pd.Timestamp(row["created_at"]), "Future source version")
                require(feature.source_version == row["source_version"], "Wrong input source version")
                require(pd.Timestamp(feature.origin_time) == pd.Timestamp(row["data_asof"]), "Conflicting origin")
            yield hash_, frame, [body for _, body in entries], min(
                pd.Timestamp(row["created_at"]) for row, _ in entries
            )


def score(values, base):
    p, mu = values.p_up.to_numpy(), values.return_estimate.to_numpy()
    require(np.isfinite(p).all() and np.isfinite(mu).all(), "Nonfinite output")
    delta = p - base.p_up.to_numpy()
    rank = spearmanr(p, base.p_up).statistic
    return {
        "n": len(p), "up": int((p >= .5).sum()), "point_up": int((mu > 0).sum()),
        "p_mean": float(p.mean()), "p_std": float(p.std()),
        "p_min": float(p.min()), "p_max": float(p.max()),
        "p_48_to_52": int(((p >= .48) & (p <= .52)).sum()),
        "point_mean_pct": float(mu.mean()), "point_std_pct": float(mu.std()),
        "ood_count": int(values.ood.sum()),
        "mean_p_change_pp": float(delta.mean() * 100),
        "median_absolute_p_change_pp": float(np.median(np.abs(delta)) * 100),
        "p95_absolute_p_change_pp": float(np.quantile(np.abs(delta), .95) * 100),
        "raw_class_flips": int(((p >= .5) != (base.p_up.to_numpy() >= .5)).sum()),
        "rank_correlation_with_replay": float(rank) if np.isfinite(rank) else None,
    }


def set_context(frame, updates):
    """Apply a partial context replacement and keep derived relative returns consistent."""
    altered = frame.assign(**updates)
    for prefix in ("market", "sector"):
        for horizon in (5, 20):
            column = f"{prefix}_ret{horizon}"
            if column in updates:
                altered[f"{prefix}_relative{horizon}"] = altered[f"ret{horizon}"] - altered[column]
    return altered


def historical_donors(path, features):
    start, end = pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2023-02-28", tz="UTC")
    columns = sorted(set(features + MARKET + SECTOR + ["instrument", "origin_time"]))
    panel = pd.read_parquet(path, columns=columns, filters=[
        ("origin_time", ">=", start), ("origin_time", "<", end),
    ])
    days = panel.drop_duplicates("origin_time").set_index("origin_time")[MARKET].dropna()
    require(len(days) >= 20, "Too few development donor dates")
    low, high = days.market_ret5.quantile([.1, .9])
    mid = days.market_ret5.median()
    selection = {
        "negative_market": (days.market_ret5 - low).abs().idxmin(),
        "positive_market": (days.market_ret5 - high).abs().idxmin(),
        "high_volatility": days[(days.market_ret5 - mid).abs() <= 1.0].market_vol20.idxmax(),
    }
    return panel, days, selection


def retrospectively_match_benchmark(runtime, frame, cutoff):
    """Identify a compatible as-of vintage. The original snapshot lacks a binding."""
    from src.intelligence.reliability import official_index_source

    calendar_path = runtime / "daily/calendar/latest.json"
    calendar = json.loads(calendar_path.read_text(encoding="utf-8"))
    holiday_dates = {pd.Timestamp(date).date() for date in calendar["holidays"]}
    cursor = pd.Timestamp(ORIGIN).date()
    sessions = []
    while len(sessions) < 21:
        if cursor.weekday() < 5 and cursor not in holiday_dates:
            sessions.append(cursor)
        cursor -= timedelta(days=1)
    sessions.reverse()
    record_hashes, closes = {}, {}
    for day in sessions:
        try:
            official = official_index_source(runtime, day, allow_download=False)
        except ValueError as error:
            if str(error) != "Independent official index report unavailable":
                raise
            continue
        record = official["record"]
        if pd.Timestamp(record["first_observed_at"]) <= cutoff:
            record_hashes[day.isoformat()] = record["sha256"]
            closes[day] = official["close"]
    archive = runtime / "intelligence/research.sqlite3"
    with closing(sqlite3.connect(archive.as_uri() + "?mode=ro", uri=True)) as con:
        versions = con.execute(
            """SELECT id,observed_at,path,sha256 FROM versions
            WHERE instrument='NSE:NIFTY50' AND timeframe='1d' ORDER BY observed_at DESC"""
        ).fetchall()
    attempts = []
    for version, observed_at, path, hash_ in versions:
        if pd.Timestamp(observed_at) > cutoff:
            continue
        try:
            proof = verify_benchmark(
                frame, expected_sessions=sessions, version=version,
                observed_at=observed_at, path=Path(path), sha256=hash_, decision_time=cutoff,
                official_closes=closes,
            )
        except ValueError as error:
            attempts.append({"version": version, "reason": str(error)})
            continue
        return {
            "compatible_as_of_archive": proof,
            "original_snapshot_pinned_benchmark": False,
            "official_index_report_hashes": record_hashes,
            "calendar_fetched_at": calendar["fetched_at"],
            "failed_alternate_versions": attempts,
        }
    return {"compatible_as_of_archive": None, "original_snapshot_pinned_benchmark": False,
            "official_index_report_hashes": record_hashes,
            "calendar_fetched_at": calendar["fetched_at"], "failed_alternate_versions": attempts}


def run(runtime, source):
    sys.path.insert(0, str(source))
    from src.intelligence.alpha_ensemble import AdaptiveAlpha

    artifact = runtime / "phase3/challengers" / MODEL
    model = AdaptiveAlpha.load(artifact)  # Verifies the original native artifact checksums.
    features = model.parts[0].schema.names
    artifact_manifest = artifact / "integrity.json"

    frames, replays, evidence = [], [], []
    for hash_, frame, body, cutoff in signed_groups(runtime):
        values = model.predict(frame)
        p_error = float(np.max(np.abs(values.p_up.to_numpy() - [row["p_up"] for row in body])))
        mu_error = float(np.max(np.abs(values.return_estimate.to_numpy()
                                      - [row["expected_target_return_pct"] for row in body])))
        require(max(p_error, mu_error) < 1e-8, "Replayed outputs do not match the signed ledger")
        evidence.append({"snapshot_sha256": hash_, "stocks": len(frame),
                         "max_probability_error": p_error, "max_point_error": mu_error,
                         "qualified_decisions": sum(row["decision"] != "UNCERTAIN" for row in body),
                         "market": {c: float(frame[c].iloc[0]) for c in MARKET},
                         "benchmark_reconstruction": retrospectively_match_benchmark(runtime, frame, cutoff)})
        frames.append(frame)
        replays.append(values)
    base = pd.concat(frames, ignore_index=True)
    replay = pd.concat(replays, ignore_index=True)
    panel_path = runtime / "phase3/research_data/alpha_panel.parquet"
    panel, days, donors = historical_donors(panel_path, features)
    scenarios = {}

    def compare(name, input_frame, kind, positions=None):
        original = replay if positions is None else replay.loc[positions]
        scenarios[name] = {"kind": kind, **score(model.predict(input_frame), original)}

    for column in ["market_ret1", "market_ret5", "market_ret20", "market_vol20"]:
        for quantile in (.1, .9):
            value = float(days[column].quantile(quantile))
            compare(f"{column}_development_q{int(quantile * 100)}",
                    base.assign(**{column: value}), "isolated feature probe")
    for name, date in donors.items():
        values = days.loc[date].to_dict()
        compare(name, set_context(base, values), "observed joint market bundle with adjusted relatives")
        scenarios[name]["donor_date"] = date.date().isoformat()
        scenarios[name]["market"] = values
    for regime in ("hmm_risk_off", "hmm_risk_on", "hmm_high_vol"):
        updates = {name: float(name == regime) for name in MARKET if name.startswith("hmm_")}
        compare(f"forced_{regime}", base.assign(**updates), "isolated valid HMM probability simplex probe")
    compare("legacy_missing_market_context",
            set_context(base, {name: np.nan for name in MARKET}),
            "diagnostic reproduction of median imputation for missing common context")

    for family, columns in {
        "sector_performance": SECTOR,
        "stock_volatility": ["vol20", "vol_ratio", "ewma_vol", "range_vol", "downside_vol20", "vol_expansion"],
        "stock_momentum": ["ret1", "ret5", "ret20", "trend20", "trend60", "rsi14", "momentum_acceleration"],
        "relative_volume": [name for name in ("volume_shock","volume_ratio","rvol20","volume_z20","rank_liquidity") if name in panel],
    }.items():
        if not columns:
            continue
        order = columns[0]
        known = panel.dropna(subset=columns).sort_values(order)
        for quantile in (.1, .9):
            donor = known.iloc[int(quantile * (len(known) - 1))]
            updates = donor[columns].to_dict()
            if family == "sector_performance":
                for column in columns:
                    updates[column] = base[column].where(base[column].isna(), updates[column])
            altered = set_context(base, updates)
            if family == "stock_momentum":
                for prefix in ("market", "sector"):
                    for horizon in (5, 20):
                        total = f"ret{horizon}"
                        context = f"{prefix}_ret{horizon}"
                        altered[f"{prefix}_relative{horizon}"] = altered[total] - altered[context]
            compare(f"{family}_development_q{int(quantile * 100)}", altered,
                    "partial observed feature bundle, other correlated inputs held fixed")

    for name, date in donors.items():
        observed = panel[panel.origin_time.eq(date)].set_index("instrument", verify_integrity=True)
        positions = base.index[base.instrument.isin(observed.index)]
        matched = observed.loc[base.loc[positions, "instrument"]].reset_index()
        compare("full_observed_" + name, matched, "historical full feature vectors for matched instruments", positions)
        scenarios["full_observed_" + name]["donor_date"] = date.date().isoformat()

    raw = ndtr(replay.return_estimate.to_numpy() / max(model.scale, .2))
    scaled = model.parts[0].schema.transform(base)
    ridge = model.parts[1]
    ridge_scaled = ridge.schema.transform(base)[:, ridge.return_indices]
    ridge_terms = ridge_scaled * ridge.linear["return"].coef
    ridge_features = [ridge.schema.names[i] for i in ridge.return_indices]
    ridge_term_summary = {
        feature: {"mean_point_contribution_pct": float(ridge_terms[:, i].mean()),
                  "point_contribution_std_pct": float(ridge_terms[:, i].std())}
        for i, feature in enumerate(ridge_features)
    }
    model_summary = {
        "training_class_frequency": [part.training_frequency for part in model.parts],
        "fit_rows": [part.fit_rows for part in model.parts],
        "component_kinds": [part.kind for part in model.parts],
        "component_return_training_means_pct": [part.return_mean for part in model.parts],
        "component_constant_market_offsets_pct": [part.market_mean if part.offset_mode == "market" else None
                                                  for part in model.parts],
        "ridge_intercept_pct": model.parts[1].linear["return"].intercept,
        "ridge_largest_common_mean_point_contributions": dict(sorted(
            ((name, ridge_term_summary[name]) for name in MARKET),
            key=lambda term: abs(term[1]["mean_point_contribution_pct"]), reverse=True,
        )),
        "calibration": model.up.state(), "weights": model.weights,
        "ensemble_scale": model.scale,
        "prior_only_p_up_at_zero_point_estimate": float(model.up.predict(.5)),
        "point_threshold_for_p_up_50_pct": float(ndtri(expit(-model.up.intercept / model.up.slope)) * model.scale),
        "pre_calibration_probability_mean": float(raw.mean()),
        "pre_calibration_probability_std": float(raw.std()),
        "pre_calibration_probability_up_n": int((raw >= .5).sum()),
        "calibration_rank_correlation": float(spearmanr(raw, replay.p_up).statistic),
        "incumbent_artifact_manifest_sha256": digest(artifact_manifest),
        "incumbent_artifact_files_matched_to_manifest": len(json.loads(artifact_manifest.read_text())),
        "feature_missing": {column: {
            "fit": float(model.parts[0].schema.reference_missing[index]),
            "replay": float(base[column].isna().mean()),
            "clipped": float((np.abs(scaled[:, index]) >= 12).mean()),
        } for index, column in enumerate(features)},
    }
    return {
        "model": MODEL, "origin": ORIGIN, "target": "close_1",
        "record_provenance": "Published Phase 6 signed rows with as-of source version checks.",
        "historical_donor_panel_sha256": digest(panel_path),
        "historical_donor_date_limit": "2023-02-27",
        "historical_donor_caveat": "Retrospective current-universe panel; historical membership, sector and release vintages are unverified.",
        "no_forward_labels_read": True, "no_fits": True, "no_forecasts_written": True,
        "replayed": score(replay, replay), "snapshots": evidence,
        "model_state": model_summary, "scenarios": scenarios,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--live-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--origin", choices=['2026-12-01','2026-12-02'], default=ORIGIN)
    args = parser.parse_args()
    ORIGIN=args.origin
    report = run(args.runtime.resolve(), args.live_source.resolve())
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
