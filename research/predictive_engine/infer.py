"""Score origin-only features with the SHA-256 pinned research bundle."""
import argparse
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "2"

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from dataset import digest, read
from economics import add_economic, origin_affordable
from engine import KEY, STOCK, MARKET, predict


def infer(model_dir, features):
    bundle_path = model_dir / "model_bundle.joblib"
    seal = read(model_dir / "development_selection.json")
    # Only load locally trusted bundles from this isolated research run.
    if digest(bundle_path) != seal["bundle_sha256"]:
        raise ValueError("Research model SHA-256 mismatch")
    columns = [*KEY, *STOCK, *MARKET, "origin_close", "adv20"]
    frame = pd.read_parquet(features, columns=columns)
    with threadpool_limits(limits=2):
        bundle = joblib.load(bundle_path)
        scores = predict(bundle, frame)
        return add_economic(bundle, frame, scores, origin_affordable(frame))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="Read only the registered origin feature columns")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = infer(args.model_dir, args.features)
    result.to_parquet(args.output, index=False)
    print(f"Wrote {len(result)} research forecasts")


if __name__ == "__main__":
    main()

