"""Read-only check of existing forecast bodies, frozen artifacts and scheduler definition."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
from xml.etree import ElementTree

from dataset import digest, read, write_json


def forecasts(db, table, clause):
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
        rows = conn.execute(f"SELECT id, created_at, body, sha256 FROM {table} WHERE {clause} ORDER BY id").fetchall()
    pins = {}
    for key, created, body, pin in rows:
        payload = key + created + body if table == "forecasts" else body
        if sha256(payload.encode()).hexdigest() != pin:
            raise ValueError(f"Unexpected body hash for {key}")
        pins[key] = pin
    if not pins:
        raise ValueError(f"No frozen rows in {db}")
    return pins


def sample(runtime, app, prior):
    config_files = [
        app / "research_policy.json", app / "phase4_policy.json",
        app / "research/prediction_recovery/SELECTIVE_VALIDATION_DRAFT.json",
        app / "scripts/run_daily_research.py", runtime / "daily/config.json",
        runtime / "phase6/LATEST_RESEARCH.json",
        prior / "sunday_20261206/PROSPECTIVE_V2_RANKER_DRAFT.json",
        prior / "phase12/PROSPECTIVE_VALIDATION_PROTOCOL.json",
        prior / "phase11/V3_MODEL_PROTOCOL.json",
    ]
    for metadata in read(runtime / "phase6/LATEST_RESEARCH.json")["models"].values():
        if not isinstance(metadata, dict) or not metadata.get("path"):
            continue
        path = Path(metadata["path"])
        if digest(path) != metadata["sha256"]:
            raise ValueError("Production model pin mismatch")
        config_files.append(path)
    xml = subprocess.check_output(["schtasks.exe", "/Query", "/TN", r"\TradeIntel - Daily Research", "/XML"])
    # schtasks can recode redirected XML to the console code page without
    # updating its declaration. Hash the original bytes and parse the text.
    if xml.startswith((b"\xff\xfe", b"\xfe\xff")):
        xml_text = xml.decode("utf-16")
    else:
        xml_text = xml.decode("utf-16-le" if b"\0" in xml[:16] else "oem")
    _, _, xml_body = xml_text.partition("?>")
    # Task Scheduler omits this optional setting when its value is the default true.
    settings = ElementTree.fromstring(xml_body or xml_text).find("{*}Settings")
    if settings is None:
        raise ValueError("Task Scheduler returned no settings")
    enabled = settings.findtext("{*}Enabled", default="true").strip().lower() in {"true", "1"}
    direction = forecasts(runtime / "phase6/shadow.sqlite3", "predictions", "created_at < '2026-12-09'")
    # Read stored forecast bodies only. Outcomes and reconciliation tables may change independently.
    with sqlite3.connect((runtime / "phase4/selective_forward.sqlite3").as_uri() + "?mode=ro", uri=True) as conn:
        schema = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    table = "predictions" if "predictions" in schema else "forecasts"
    profit = forecasts(runtime / "phase4/selective_forward.sqlite3", table, "created_at < '2026-12-09'")
    return dict(files={str(path): digest(path) for path in config_files if path.is_file()},
                scheduler_xml_sha256=sha256(xml).hexdigest(),
                scheduler_enabled=enabled,
                directions=direction, profit=profit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["before", "after"])
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    proof = sample(args.runtime, args.app, args.prior)
    baseline = args.out / "protected_before.json"
    if args.mode == "before":
        if baseline.exists():
            raise FileExistsError(baseline)
        write_json(baseline, proof)
        print("Pinned", len(proof["directions"]), "shadow and", len(proof["profit"]), "profit forecasts.")
        return
    before = read(baseline)
    result = {name: dict(existing=len(before[name]),
                         unchanged=sum(proof[name].get(i) == sha for i, sha in before[name].items()),
                         appended=len(set(proof[name]) - set(before[name])))
              for name in ("directions", "profit")}
    result["files_unchanged"] = before["files"] == proof["files"]
    result["files"] = before["files"]
    result["scheduler_xml_unchanged"] = before["scheduler_xml_sha256"] == proof["scheduler_xml_sha256"]
    result["scheduler_enabled"] = proof["scheduler_enabled"]
    write_json(args.out / "protected_verification.json", result)
    print(json.dumps(result, indent=2))
    assert result["files_unchanged"] and result["scheduler_xml_unchanged"] and result["scheduler_enabled"]
    assert all(result[name]["existing"] == result[name]["unchanged"] for name in ("directions", "profit"))


if __name__ == "__main__":
    main()

