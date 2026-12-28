"""Deterministic tests for local backup creation, SHA-256 verification, and rollback restoration."""

import pytest
import sqlite3
from pathlib import Path
from src.utils.backup import (
    create_backup,
    validate_backup,
    restore_backup,
    list_backups,
    compute_sha256,
)


@pytest.fixture
def mock_project_env(tmp_path: Path):
    """Setup an isolated mock project directory structure."""
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    data_dir = base_dir / "data"
    data_dir.mkdir()
    manifests_dir = data_dir / "manifests"
    manifests_dir.mkdir()
    reports_dir = data_dir / "reports"
    reports_dir.mkdir()
    backups_dir = data_dir / "backups"
    backups_dir.mkdir()

    # Create dummy valid SQLite database
    db_path = base_dir / "trading_journal.sqlite3"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE test_table (id INTEGER PRIMARY KEY, note TEXT)")
    conn.execute("INSERT INTO test_table (note) VALUES ('Initial state')")
    conn.commit()
    conn.close()

    # Create dummy manifest and watchlist
    (manifests_dir / "sample_manifest.json").write_text('{"manifest_id": "M1"}', encoding="utf-8")
    (data_dir / "paper_watchlist.json").write_text('[{"symbol": "RELIANCE"}]', encoding="utf-8")
    (reports_dir / "report_01.md").write_text("# Report 1", encoding="utf-8")

    return {
        "base_dir": base_dir,
        "db_path": db_path,
        "data_dir": data_dir,
        "backups_dir": backups_dir,
    }


def test_backup_creation_and_checksum_verification(mock_project_env, monkeypatch):
    """Verify backup creates valid archive with verified checksums."""
    env = mock_project_env
    monkeypatch.setattr("src.utils.backup.BASE_DIR", env["base_dir"])
    monkeypatch.setattr("src.utils.backup.DATA_DIR", env["data_dir"])
    monkeypatch.setattr("src.utils.backup.DATABASE_PATH", env["db_path"])
    monkeypatch.setattr("src.utils.backup.MANIFESTS_DIR", env["data_dir"] / "manifests")
    monkeypatch.setattr("src.utils.backup.BACKUPS_DIR", env["backups_dir"])

    manifest = create_backup(backup_root=env["backups_dir"], tag="unit_test")
    assert manifest.sqlite_quick_check_passed
    assert len(manifest.files) >= 3

    backup_dir = env["backups_dir"] / manifest.backup_id
    is_valid, errors = validate_backup(backup_dir)
    assert is_valid
    assert len(errors) == 0


def test_backup_validation_detects_corrupted_file(mock_project_env, monkeypatch):
    """Verify tampering with a backup file fails validation."""
    env = mock_project_env
    monkeypatch.setattr("src.utils.backup.BASE_DIR", env["base_dir"])
    monkeypatch.setattr("src.utils.backup.DATA_DIR", env["data_dir"])
    monkeypatch.setattr("src.utils.backup.DATABASE_PATH", env["db_path"])
    monkeypatch.setattr("src.utils.backup.MANIFESTS_DIR", env["data_dir"] / "manifests")
    monkeypatch.setattr("src.utils.backup.BACKUPS_DIR", env["backups_dir"])

    manifest = create_backup(backup_root=env["backups_dir"], tag="tamper_test")
    backup_dir = env["backups_dir"] / manifest.backup_id

    # Corrupt watchlist in backup
    w_file = backup_dir / "paper_watchlist.json"
    w_file.write_text("CORRUPTED_TAMPERED_DATA", encoding="utf-8")

    is_valid, errors = validate_backup(backup_dir)
    assert not is_valid
    assert any("checksum mismatch" in e.lower() for e in errors)


def test_backup_restore_and_rollback(mock_project_env, monkeypatch):
    """Verify state restoration restores previous state accurately."""
    env = mock_project_env
    monkeypatch.setattr("src.utils.backup.BASE_DIR", env["base_dir"])
    monkeypatch.setattr("src.utils.backup.DATA_DIR", env["data_dir"])
    monkeypatch.setattr("src.utils.backup.DATABASE_PATH", env["db_path"])
    monkeypatch.setattr("src.utils.backup.MANIFESTS_DIR", env["data_dir"] / "manifests")
    monkeypatch.setattr("src.utils.backup.BACKUPS_DIR", env["backups_dir"])

    manifest = create_backup(backup_root=env["backups_dir"], tag="restore_test")
    backup_dir = env["backups_dir"] / manifest.backup_id

    # Modify live state after backup
    conn = sqlite3.connect(str(env["db_path"]))
    conn.execute("INSERT INTO test_table (note) VALUES ('Modified after backup')")
    conn.commit()
    conn.close()

    # Execute restore
    success, notes = restore_backup(backup_dir=backup_dir, target_base_dir=env["base_dir"])
    assert success

    # Verify restored database only contains initial state
    conn = sqlite3.connect(str(env["db_path"]))
    rows = conn.execute("SELECT note FROM test_table").fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0][0] == "Initial state"
