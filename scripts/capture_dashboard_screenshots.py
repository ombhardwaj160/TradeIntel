"""
Script to capture headless screenshots of all 9 pages in both Light and Dark themes.
"""

import sys
import os
import time
import subprocess
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SCREENSHOT_DIR = BASE_DIR / "PHASE12C_SCREENSHOTS"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

CHROME_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]
browser_exe = next((p for p in CHROME_PATHS if os.path.exists(p)), None)

if not browser_exe:
    print("Error: No Chromium-based browser (Chrome/Edge) found.")
    sys.exit(1)

PORT = 8511
BASE_URL = f"http://127.0.0.1:{PORT}"

PAGES = [
    ("01_home", "Home"),
    ("02_explore", "Explore"),
    ("03_watchlist", "Watchlist"),
    ("04_stocks", "Stocks&symbol=RELIANCE"),
    ("05_fno", "F%26O"),
    ("06_portfolio", "Portfolio"),
    ("07_ai_analysis", "AI+Analysis"),
    ("08_analytics", "Analytics"),
    ("09_settings", "Settings"),
    ("10_opportunities", "Opportunities"),
]

PAGES_TO_CAPTURE = []
for theme in ["light", "dark"]:
    for prefix, page_arg in PAGES:
        filename = f"{theme}_{prefix}.png"
        url = f"{BASE_URL}/?theme={theme}&page={page_arg}"
        PAGES_TO_CAPTURE.append((filename, url))

print(f"Starting Streamlit dashboard on port {PORT}...")
cmd = [
    str(BASE_DIR / ".venv" / "Scripts" / "python.exe"),
    "-m", "streamlit", "run",
    str(BASE_DIR / "src" / "dashboard" / "app.py"),
    "--server.port", str(PORT),
    "--server.address", "127.0.0.1",
    "--server.headless", "true",
]

proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(BASE_DIR))

try:
    connected = False
    for attempt in range(40):
        time.sleep(1)
        try:
            # Guarded: loopback 127.0.0.1 health probe
            with urllib.request.urlopen(f"{BASE_URL}/_stcore/health", timeout=2) as resp:  # nosec B310
                if resp.status == 200:
                    connected = True
                    break
        except Exception as e:
            if attempt % 5 == 0:
                print(f"Waiting for server... (attempt {attempt+1}/40)")

    if not connected:
        print("Failed to connect to Streamlit server.")
        out, err = proc.communicate(timeout=3)
        print("STDOUT:", out.decode("utf-8", errors="ignore")[:500])
        print("STDERR:", err.decode("utf-8", errors="ignore")[:500])
        sys.exit(1)

    print("Streamlit server is ready. Capturing screenshots across themes...")
    time.sleep(3)

    for filename, url in PAGES_TO_CAPTURE:
        out_path = SCREENSHOT_DIR / filename
        if out_path.exists():
            print(f"  [EXISTS] {filename} already present")
            continue
        shot_cmd = [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--screenshot={out_path}",
            "--window-size=1400,900",
            url,
        ]
        try:
            res = subprocess.run(shot_cmd, capture_output=True, timeout=12)
        except subprocess.TimeoutExpired:
            pass

        if out_path.exists():
            size_kb = out_path.stat().st_size / 1024
            print(f"  [OK] Captured {filename} ({size_kb:.1f} KB)")
        else:
            print(f"  [FAIL] Failed to capture {filename}")

finally:
    print("Terminating Streamlit server...")
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    print("Server stopped cleanly.")
