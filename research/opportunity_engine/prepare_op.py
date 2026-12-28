"""Generate the opportunity panel from sealed historical sources."""
import argparse
from datetime import datetime
from pathlib import Path
import time

from op_run import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous-run", type=Path, required=True)
    parser.add_argument("--prior-receipts", type=Path, required=True)
    parser.add_argument("--deadline", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    guard, timer = configure(args.deadline)
    began = time.monotonic()
    import pyarrow as pa
    from op_data import create, read, write_json

    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    if (args.out/"opportunity_panel.parquet").exists():
        raise FileExistsError("Choose an empty research-output folder")
    design = read(Path(__file__).with_name("protocol.json"))
    manifest = create(args.out,args.prior_receipts,args.previous_run,design)
    resources = guard.status() | {"seconds":time.monotonic()-began}
    write_json(args.out/"dataset_resources.json",resources)
    timer.cancel()
    print(manifest["rows"], manifest["origins"], resources)


if __name__ == "__main__":
    main()

