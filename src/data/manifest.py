"""
Dataset manifests and reproducibility tracking.
Records dataset lineage, SHA-256 checksums, validation summaries, and provenance.
"""

import json
import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field

import config.settings as _settings
from config.settings import DATA_SCHEMA_VERSION


class DatasetManifest(BaseModel):
    dataset_id: str
    instrument_id: str
    exchange: str
    symbol: str
    timeframe: str
    start_timestamp_utc: str
    end_timestamp_utc: str
    record_count: int
    source_provider: str = "CSV"
    source_filename: Optional[str] = None
    import_timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    schema_version: str = DATA_SCHEMA_VERSION
    file_path: str
    checksum_sha256: str
    validation_summary: Dict[str, Any] = Field(default_factory=dict)
    is_synthetic: bool = False
    known_limitations: List[str] = Field(default_factory=list)


def compute_file_sha256(file_path: Union[str, Path]) -> str:
    path = Path(file_path)
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class ManifestManager:
    def __init__(self, manifests_dir: Optional[Union[str, Path]] = None, db_path: Optional[Union[str, Path]] = None):
        self.manifests_dir = Path(manifests_dir) if manifests_dir is not None else Path(_settings.MANIFESTS_DIR)
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path is not None else Path(_settings.DATABASE_PATH)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_manifests (
                    dataset_id TEXT PRIMARY KEY,
                    instrument_id TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    start_timestamp_utc TEXT NOT NULL,
                    end_timestamp_utc TEXT NOT NULL,
                    record_count INTEGER NOT NULL,
                    source_provider TEXT NOT NULL,
                    source_filename TEXT,
                    import_timestamp TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    checksum_sha256 TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL DEFAULT 0,
                    manifest_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_man_inst ON dataset_manifests(instrument_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_man_tf ON dataset_manifests(timeframe)")
            conn.commit()

    def save_manifest(self, manifest: DatasetManifest) -> Path:
        # ':' creates an NTFS alternate data stream instead of a normal file.
        # Keep existing DB identifiers intact; only make the filename portable.
        from src.data.storage import sanitize_filename
        json_path = self.manifests_dir / f"manifest_{sanitize_filename(manifest.dataset_id)}.json"
        manifest_json_str = manifest.model_dump_json(indent=2)
        json_path.write_text(manifest_json_str, encoding="utf-8")

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO dataset_manifests (
                    dataset_id, instrument_id, exchange, symbol, timeframe,
                    start_timestamp_utc, end_timestamp_utc, record_count,
                    source_provider, source_filename, import_timestamp,
                    file_path, checksum_sha256, is_synthetic, manifest_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    record_count=excluded.record_count,
                    start_timestamp_utc=excluded.start_timestamp_utc,
                    end_timestamp_utc=excluded.end_timestamp_utc,
                    checksum_sha256=excluded.checksum_sha256,
                    import_timestamp=excluded.import_timestamp,
                    file_path=excluded.file_path,
                    source_filename=excluded.source_filename,
                    manifest_json=excluded.manifest_json
                """,
                (
                    manifest.dataset_id,
                    manifest.instrument_id,
                    manifest.exchange,
                    manifest.symbol,
                    manifest.timeframe,
                    manifest.start_timestamp_utc,
                    manifest.end_timestamp_utc,
                    manifest.record_count,
                    manifest.source_provider,
                    manifest.source_filename,
                    manifest.import_timestamp,
                    manifest.file_path,
                    manifest.checksum_sha256,
                    1 if manifest.is_synthetic else 0,
                    manifest_json_str,
                ),
            )
            conn.commit()
        return json_path

    def get_manifest(self, dataset_id: str) -> Optional[DatasetManifest]:
        with self._get_connection() as conn:
            row = conn.execute("SELECT manifest_json FROM dataset_manifests WHERE dataset_id = ?", (dataset_id,)).fetchone()
            if not row:
                return None
            return DatasetManifest.model_validate_json(row["manifest_json"])

    def list_manifests(
        self,
        instrument_id: Optional[str] = None,
        timeframe: Optional[str] = None,
    ) -> List[DatasetManifest]:
        query = "SELECT manifest_json FROM dataset_manifests WHERE 1=1"
        params = []
        if instrument_id:
            query += " AND instrument_id = ?"
            params.append(instrument_id)
        if timeframe:
            query += " AND timeframe = ?"
            params.append(timeframe)
        query += " ORDER BY import_timestamp DESC"

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [DatasetManifest.model_validate_json(r["manifest_json"]) for r in rows]
