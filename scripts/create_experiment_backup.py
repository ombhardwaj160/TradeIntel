"""
Create and verify pre-experiment baseline backup.
"""
import sys
import os
from pathlib import Path

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.backup import create_backup, validate_backup, BACKUPS_DIR

def main():
    print("Creating pre-experiment backup...")
    manifest = create_backup(tag="pre_experiment_baseline")
    backup_path = BACKUPS_DIR / manifest.backup_id
    is_valid, errors = validate_backup(backup_path)

    print(f"Backup ID: {manifest.backup_id}")
    print(f"Path: {backup_path}")
    print(f"Files archived: {len(manifest.files)}")
    print(f"Total size: {manifest.total_size_bytes} bytes")
    print(f"SQLite quick_check passed: {manifest.sqlite_quick_check_passed}")
    print(f"Verification valid: {is_valid}")
    if errors:
        print(f"Verification errors: {errors}")
        sys.exit(1)
    else:
        print("Pre-experiment baseline backup created and verified successfully.")

if __name__ == "__main__":
    main()
