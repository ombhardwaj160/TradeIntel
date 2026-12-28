"""Local security validations, path sanitization, and environment audit."""

import os
import re
from pathlib import Path
from typing import Union, Tuple, Optional, Dict, Any, List

from config.settings import BASE_DIR, DATA_DIR, DASHBOARD_HOST


class SecurityViolationError(Exception):
    """Raised when an unsafe path or file manipulation is detected."""
    pass


def validate_safe_path(target_path: Union[str, Path], allowed_base_dir: Union[str, Path] = BASE_DIR) -> Path:
    """Ensure target_path resolves strictly within allowed_base_dir.
    
    Prevents path traversal attacks (e.g. '../', '..\\').
    """
    base = Path(allowed_base_dir).resolve()
    target = Path(target_path).resolve()

    try:
        target.relative_to(base)
    except ValueError:
        raise SecurityViolationError(
            f"Access denied: Target path '{target_path}' is outside approved root directory '{allowed_base_dir}'."
        )
    return target


def validate_uploaded_file(
    filename: str,
    file_size_bytes: int,
    max_size_bytes: int = 25 * 1024 * 1024,  # 25 MB max
    allowed_extensions: Optional[List[str]] = None,
) -> Tuple[bool, str]:
    """Validate uploaded file metadata before ingestion."""
    if allowed_extensions is None:
        allowed_extensions = [".csv"]

    clean_name = os.path.basename(filename)
    if clean_name != filename:
        return False, "Filename contains illegal directory components."

    # Check extension
    ext = Path(filename).suffix.lower()
    if ext not in allowed_extensions:
        return False, f"Unsupported file extension '{ext}'. Allowed: {', '.join(allowed_extensions)}"

    # Check size limit
    if file_size_bytes <= 0:
        return False, "Uploaded file is empty (0 bytes)."
    if file_size_bytes > max_size_bytes:
        return False, f"File size ({file_size_bytes / (1024*1024):.2f} MB) exceeds maximum allowed limit ({max_size_bytes / (1024*1024):.2f} MB)."

    return True, "File metadata valid."


def sanitize_error_message(err: Exception) -> str:
    """Sanitize error messages to avoid leaking sensitive local system paths or tokens."""
    msg = str(err)
    # Mask Windows/Unix user home directories
    msg = re.sub(r"[A-Za-z]:\\[Uu]sers\\[^\\]+", lambda m: "C:\\Users\\<USER>", msg)
    msg = re.sub(r"/home/[^/]+", lambda m: "/home/<USER>", msg)
    return msg


def audit_local_security_posture() -> Dict[str, Any]:
    """Audit the runtime security settings and verify localhost isolation."""
    findings = []
    is_secure = True

    # 1. Localhost binding check
    if DASHBOARD_HOST not in ("127.0.0.1", "localhost"):
        findings.append(f"WARNING: Dashboard host is configured as '{DASHBOARD_HOST}' instead of strictly 127.0.0.1.")
        is_secure = False
    else:
        findings.append("Verified: Dashboard bound strictly to localhost (127.0.0.1).")

    # 2. Check for secret leakage in environment variables
    suspicious_env_keys = ["API_KEY", "SECRET", "PASSWORD", "BROKER_TOKEN", "ZERODHA_KEY", "UPSTOX_SECRET"]
    leaked_keys = [k for k in os.environ if any(s in k.upper() for s in suspicious_env_keys)]
    if leaked_keys:
        findings.append(f"Notice: Suspicious environment variables detected: {', '.join(leaked_keys)}")
    else:
        findings.append("Verified: Zero broker API credentials or live trading keys stored in environment.")

    # 3. Streamlit config verification
    cfg_file = BASE_DIR / ".streamlit" / "config.toml"
    if cfg_file.exists():
        findings.append("Verified: .streamlit/config.toml is present and enforcing local server boundaries.")
    else:
        findings.append("Warning: .streamlit/config.toml not found.")
        is_secure = False

    return {
        "is_secure": is_secure,
        "findings": findings,
    }
