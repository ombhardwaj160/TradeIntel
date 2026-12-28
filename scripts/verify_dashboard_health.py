"""
Probe Streamlit dashboard health endpoint locally.
"""
import subprocess
import time
import urllib.request
import sys
import os

python_exe = os.path.join(os.getcwd(), ".venv", "Scripts", "python.exe")
streamlit_script = os.path.join(os.getcwd(), "src", "dashboard", "app.py")

cmd = [
    python_exe,
    "-m",
    "streamlit",
    "run",
    streamlit_script,
    "--server.headless=true",
    "--server.port=8501",
    "--server.address=127.0.0.1",
]

print("Starting Streamlit server on 127.0.0.1:8501...")
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

try:
    healthy = False
    for attempt in range(12):
        time.sleep(1)
        try:
            # Guarded: loopback 127.0.0.1 health probe
            with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=2) as resp:  # nosec B310
                if resp.status == 200:
                    text = resp.read().decode("utf-8").strip()
                    print(f"Health check succeeded! Response: {resp.status} {text}")
                    healthy = True
                    break
        except Exception:
            pass

    if not healthy:
        print("Health check failed or timed out.")
        sys.exit(1)
    else:
        print("Streamlit dashboard health probe PASSED.")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except Exception:
        proc.kill()
