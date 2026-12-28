"""Deterministic tests for local security, safe path validation, and environment isolation."""

import pytest
from pathlib import Path
from src.utils.security import (
    validate_safe_path,
    validate_uploaded_file,
    sanitize_error_message,
    audit_local_security_posture,
    SecurityViolationError,
)
from config.settings import BASE_DIR, DATA_DIR


def test_safe_path_validation_allows_valid_subpaths():
    """Verify that legitimate project subpaths pass validation."""
    valid_subpath = DATA_DIR / "samples" / "sample_nifty50_daily.csv"
    res = validate_safe_path(valid_subpath, allowed_base_dir=BASE_DIR)
    assert res == valid_subpath.resolve()


def test_safe_path_validation_blocks_directory_traversal():
    """Verify directory traversal attempts are blocked."""
    unsafe_path = BASE_DIR / ".." / ".." / "Windows" / "System32" / "cmd.exe"
    with pytest.raises(SecurityViolationError) as exc_info:
        validate_safe_path(unsafe_path, allowed_base_dir=BASE_DIR)
    assert "outside approved root" in str(exc_info.value).lower()


def test_uploaded_file_validation_rules():
    """Verify file upload size, extension, and naming checks."""
    # Valid CSV
    ok, msg = validate_uploaded_file("reliance_daily.csv", file_size_bytes=1024)
    assert ok

    # Invalid extension
    bad_ext, msg = validate_uploaded_file("malicious.exe", file_size_bytes=1024)
    assert not bad_ext
    assert "unsupported file extension" in msg.lower()

    # Oversized file (> 25MB)
    oversized, msg = validate_uploaded_file("huge.csv", file_size_bytes=30 * 1024 * 1024)
    assert not oversized
    assert "exceeds maximum allowed limit" in msg.lower()

    # Empty file
    empty_f, msg = validate_uploaded_file("empty.csv", file_size_bytes=0)
    assert not empty_f
    assert "empty" in msg.lower()

    # Filename with path traversal
    traversal_f, msg = validate_uploaded_file("../secret.csv", file_size_bytes=100)
    assert not traversal_f
    assert "illegal directory" in msg.lower()


def test_error_message_sanitization():
    """Verify error messages mask private user directory names."""
    sample_err = Exception(r"Error reading C:\Users\john_doe\AppData\secret.txt")
    sanitized = sanitize_error_message(sample_err)
    assert "john_doe" not in sanitized
    assert "<USER>" in sanitized


def test_audit_local_security_posture():
    """Verify runtime audit confirms 127.0.0.1 binding and zero live broker credentials."""
    audit = audit_local_security_posture()
    assert audit["is_secure"]
    assert any("127.0.0.1" in f for f in audit["findings"])
    assert any("zero broker api credentials" in f.lower() for f in audit["findings"])
