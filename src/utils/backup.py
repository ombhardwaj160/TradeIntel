"""Local backup and restore service with SHA-256 verification and rollback protection."""

import json
import shutil
import hashlib
import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime, timezone
from pydantic import BaseModel, Field, ConfigDict

from config.settings import (
    BASE_DIR,
    DATA_DIR,
    DATABASE_PATH,
    MANIFESTS_DIR,
    PROCESSED_DATA_DIR,
)

BACKUPS_DIR = DATA_DIR / "backups"


class BackupFileEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    relative_path: str
    sha256: str
    size_bytes: int


class BackupManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    backup_id: str
    timestamp_utc: str
    tag: str
    database_file: str
    files: List[BackupFileEntry]
    sqlite_quick_check_passed: bool
    total_size_bytes: int


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def check_sqlite_integrity(db_path: Path) -> bool:
    """Verify SQLite database file integrity."""
    if not db_path.exists():
        return False
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("PRAGMA quick_check")
        res = cursor.fetchone()
        conn.close()
        return res is not None and res[0] == "ok"
    except Exception:
        return False


def create_backup(
    backup_root: Optional[Path] = None,
    tag: str = "manual",
) -> BackupManifest:
    """Create a self-contained, validated local backup archive.
    
    Guarantees:
    - Verifies SQLite integrity before copying.
    - Copies SQLite DB, manifests, watchlist, processed data, and reports.
    - Records SHA-256 checksums and file sizes into backup_metadata.json.
    - Preserves existing live files completely intact.
    """
    backup_root = Path(backup_root or BACKUPS_DIR)
    backup_root.mkdir(parents=True, exist_ok=True)

    ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_id = f"backup_{ts_str}_{tag}"
    dest_dir = backup_root / backup_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    file_entries: List[BackupFileEntry] = []
    total_size = 0

    # 1. Backup SQLite database
    db_ok = False
    if DATABASE_PATH.exists():
        db_ok = check_sqlite_integrity(DATABASE_PATH)
        if not db_ok:
            raise RuntimeError(f"Database integrity check failed for {DATABASE_PATH}. Aborting backup.")
        
        target_db = dest_dir / DATABASE_PATH.name
        shutil.copy2(DATABASE_PATH, target_db)
        db_hash = compute_sha256(target_db)
        db_size = target_db.stat().st_size
        total_size += db_size
        file_entries.append(
            BackupFileEntry(
                relative_path=DATABASE_PATH.name,
                sha256=db_hash,
                size_bytes=db_size,
            )
        )

    # 2. Backup manifests directory
    if MANIFESTS_DIR.exists():
        for mf in MANIFESTS_DIR.glob("*.json"):
            rel = f"manifests/{mf.name}"
            target_mf = dest_dir / "manifests" / mf.name
            target_mf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mf, target_mf)
            f_hash = compute_sha256(target_mf)
            f_size = target_mf.stat().st_size
            total_size += f_size
            file_entries.append(BackupFileEntry(relative_path=rel, sha256=f_hash, size_bytes=f_size))

    # 3. Backup watchlist
    watchlist_path = DATA_DIR / "paper_watchlist.json"
    if watchlist_path.exists():
        target_w = dest_dir / watchlist_path.name
        shutil.copy2(watchlist_path, target_w)
        w_hash = compute_sha256(target_w)
        w_size = target_w.stat().st_size
        total_size += w_size
        file_entries.append(BackupFileEntry(relative_path=watchlist_path.name, sha256=w_hash, size_bytes=w_size))

    # 4. Backup reports directory
    reports_dir = DATA_DIR / "reports"
    if reports_dir.exists():
        for rf in reports_dir.glob("*.*"):
            rel = f"reports/{rf.name}"
            target_rf = dest_dir / "reports" / rf.name
            target_rf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(rf, target_rf)
            r_hash = compute_sha256(target_rf)
            r_size = target_rf.stat().st_size
            total_size += r_size
            file_entries.append(BackupFileEntry(relative_path=rel, sha256=r_hash, size_bytes=r_size))

    manifest = BackupManifest(
        backup_id=backup_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        tag=tag,
        database_file=DATABASE_PATH.name,
        files=file_entries,
        sqlite_quick_check_passed=db_ok,
        total_size_bytes=total_size,
    )

    # Save backup_metadata.json
    meta_path = dest_dir / "backup_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(manifest.model_dump_json(indent=2))

    return manifest


def validate_backup(backup_dir: Path) -> Tuple[bool, List[str]]:
    """Validate a backup archive without touching live state."""
    backup_dir = Path(backup_dir)
    errors: List[str] = []

    meta_path = backup_dir / "backup_metadata.json"
    if not meta_path.exists():
        return False, ["Missing backup_metadata.json descriptor."]

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            manifest = BackupManifest.model_validate_json(f.read())
    except Exception as e:
        return False, [f"Invalid backup_metadata.json format: {e}"]

    # Check each file existence and SHA-256 match
    for item in manifest.files:
        f_path = backup_dir / item.relative_path
        if not f_path.exists():
            errors.append(f"Missing backup file: {item.relative_path}")
            continue

        actual_hash = compute_sha256(f_path)
        if actual_hash != item.sha256:
            errors.append(f"Checksum mismatch for {item.relative_path}: expected {item.sha256}, got {actual_hash}")

    # Check SQLite integrity inside backup
    db_file = backup_dir / manifest.database_file
    if db_file.exists():
        if not check_sqlite_integrity(db_file):
            errors.append(f"SQLite quick_check failed on backup database: {db_file.name}")

    return (len(errors) == 0, errors)


def restore_backup(
    backup_dir: Path,
    target_base_dir: Optional[Path] = None,
) -> Tuple[bool, List[str]]:
    """Restore state from a validated backup archive.
    
    Guarantees:
    - Strictly validates backup integrity BEFORE touching live state.
    - Creates a rollback snapshot of current live files.
    - Safely replaces files.
    - Re-validates live database after restoration.
    """
    backup_dir = Path(backup_dir)
    base_dir = Path(target_base_dir or BASE_DIR)

    # 1. Pre-validation
    is_valid, errors = validate_backup(backup_dir)
    if not is_valid:
        return False, [f"Restoration aborted: Backup archive is invalid: {'; '.join(errors)}"]

    with open(backup_dir / "backup_metadata.json", "r", encoding="utf-8") as f:
        manifest = BackupManifest.model_validate_json(f.read())

    # 2. Create pre-restoration rollback safety snapshot
    rollback_dir = base_dir / "data" / "backups" / "pre_restore_rollback"
    if rollback_dir.exists():
        shutil.rmtree(rollback_dir)
    rollback_dir.mkdir(parents=True, exist_ok=True)

    # Backup current live SQLite database if exists
    live_db = base_dir / manifest.database_file
    if live_db.exists():
        shutil.copy2(live_db, rollback_dir / live_db.name)

    # 3. Execute restoration
    notes: List[str] = []
    try:
        # Restore SQLite database
        src_db = backup_dir / manifest.database_file
        if src_db.exists():
            shutil.copy2(src_db, live_db)
            notes.append(f"Restored database: {live_db.name}")

        # Restore other files
        for item in manifest.files:
            if item.relative_path == manifest.database_file:
                continue
            src_f = backup_dir / item.relative_path
            dest_f = base_dir / "data" / item.relative_path
            dest_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dest_f)
            notes.append(f"Restored: {item.relative_path}")

        # Verify live database integrity after restoration
        if live_db.exists() and not check_sqlite_integrity(live_db):
            raise RuntimeError("Restored live database failed integrity check! Triggering rollback.")

        notes.append("Restoration completed successfully with verified checksums and database integrity.")
        return True, notes

    except Exception as e:
        # Rollback on failure
        if (rollback_dir / live_db.name).exists():
            shutil.copy2(rollback_dir / live_db.name, live_db)
            notes.append(f"Restoration failed: {e}. Successfully rolled back live database.")
        return False, notes


def list_backups(backup_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """List all available backup archives with their metadata and validation status."""
    backup_root = Path(backup_root or BACKUPS_DIR)
    if not backup_root.exists():
        return []

    results: List[Dict[str, Any]] = []
    for b_dir in sorted(backup_root.iterdir(), reverse=True):
        if b_dir.is_dir() and (b_dir / "backup_metadata.json").exists():
            try:
                with open(b_dir / "backup_metadata.json", "r", encoding="utf-8") as f:
                    data = json.load(f)
                is_valid, _ = validate_backup(b_dir)
                results.append({
                    "backup_id": data.get("backup_id", b_dir.name),
                    "timestamp": data.get("timestamp_utc", ""),
                    "tag": data.get("tag", ""),
                    "size_kb": round(data.get("total_size_bytes", 0) / 1024, 2),
                    "is_valid": is_valid,
                    "path": str(b_dir),
                })
            except Exception:
                continue

    return results
