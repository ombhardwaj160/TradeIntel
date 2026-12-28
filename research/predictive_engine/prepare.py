"""Reproduce the sealed TradeIntel archive panel without network access."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "2"


def main():
    from src.intelligence.research_job_guard import ResearchJob
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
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
    start = time.monotonic()

    import pyarrow as pa
    from dataset import make_panel, write_json

    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    dest = args.out / "panel.parquet"
    if dest.exists():
        raise FileExistsError(dest)
    manifest = make_panel(args.prior, dest, "2023-02-28")
    resources = job.status() | {"seconds": time.monotonic() - start}
    write_json(args.out / "dataset_resources.json", resources)
    watchdog.cancel()
    print(f"{manifest['rows']:,} historical rows", resources)


if __name__ == "__main__":
    main()

