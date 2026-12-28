"""Windows launcher for the shareable TradeIntel preview."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

VERSION = "0.5-shared-intelligence"


def resource_app():
    return Path(__file__).resolve().parent


def prepare_workspace(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(resource_app())
    sys.path.insert(0, str(resource_app()))
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"


def configure_log(data_dir, name):
    stream = (data_dir / name).open("a", encoding="utf-8", buffering=1)
    sys.stdout = stream
    sys.stderr = stream
    return stream


def available_port(preferred):
    for port in range(preferred, preferred + 30):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free local port is available. Close another TradeIntel window and retry.")


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=0.5) as response:
            return response.status == 200 and response.read().strip() == b"ok"
    except (OSError, ValueError):
        return False


def start_server(data_dir, port):
    command = [sys.executable]
    config = data_dir / 'config/quant_runtime.json'
    if not getattr(sys, 'frozen', False) and config.is_file():
        settings = json.loads(config.read_text(encoding='utf-8'))
        configured = Path(settings.get('dashboard_python', ''))
        if configured.is_file():
            command = [str(configured)]
    if not getattr(sys, "frozen", False):
        command.append(str(Path(__file__).resolve()))
    command.extend(["--serve", "--data-dir", str(data_dir), "--port", str(port)])
    env = os.environ.copy()
    if config.is_file():
        settings = json.loads(config.read_text(encoding='utf-8'))
        runtime = Path(settings['runtime'])
        if runtime.is_dir():
            env.update(TEMP=str(runtime/'tmp'),TMP=str(runtime/'tmp'),HF_HOME=str(runtime/'cache/huggingface'),
                       TORCH_HOME=str(runtime/'cache/torch'),PYTHONDONTWRITEBYTECODE='1')
            market_data = Path(settings.get('market_data_dir', str(data_dir/'data/processed')))
            if market_data.is_dir(): env['TRADEINTEL_MARKET_DATA'] = str(market_data)
    return subprocess.Popen(command, cwd=data_dir, env=env, creationflags=subprocess.CREATE_NO_WINDOW)


def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def open_app(url, data_dir):
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft/Edge/Application/msedge.exe",
    ]
    edge = shutil.which("msedge.exe") or next((str(path) for path in candidates if path.is_file()), None)
    if edge:
        return subprocess.Popen([
            edge, f"--app={url}", f"--user-data-dir={data_dir / 'browser-profile'}",
            "--no-first-run", "--disable-background-mode",
        ], creationflags=subprocess.CREATE_NO_WINDOW)
    webbrowser.open(url)
    return None


def serve(data_dir, port):
    os.environ["TRADEINTEL_PORT"] = str(port)
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(data_dir / "dashboard.py"),
                "--server.address", "127.0.0.1", "--server.port", str(port),
                "--server.headless", "true", "--server.enableCORS", "true",
                "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none"]
    cli.main()


def run_launcher(data_dir, preferred_port, self_test=False):
    port = available_port(preferred_port)
    url = f"http://127.0.0.1:{port}/intelligence"
    server = start_server(data_dir, port)
    (data_dir / "running.json").write_text(json.dumps({"port":port,"version":VERSION}), encoding="utf-8")
    if self_test:
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and server.poll() is None and not healthy(port):
                time.sleep(0.25)
            success = healthy(port)
            report = {"success":success, "port":port, "version":VERSION,
                      "python_bundled":(Path(sys.executable).parent / "python312._pth").is_file(),
                      "runtime_executable":str(sys.executable), "data_folder":str(data_dir)}
            (data_dir / "self-test.json").write_text(json.dumps(report,indent=2), encoding="utf-8")
            return 0 if success else 1
        finally:
            stop_process(server)

    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.title("TradeIntel Preview")
    icon = resource_app() / "TradeIntel.ico"
    if icon.is_file():
        root.iconbitmap(str(icon))
    root.geometry("400x225")
    root.resizable(False, False)
    root.configure(background="#fbfcfc")
    tk.Label(root, text="TradeIntel", font=("Segoe UI",22,"bold"), foreground="#087f70",
             background="#fbfcfc").pack(pady=(18,3))
    state = tk.StringVar(value="Starting your workspace…")
    tk.Label(root,textvariable=state,font=("Segoe UI",10),background="#fbfcfc",wraplength=360).pack(pady=8)
    buttons = ttk.Frame(root)
    buttons.pack(pady=10)
    browser_process = None
    ready = False
    opened_button = ttk.Button(buttons,text="Open app",state="disabled")
    opened_button.pack(side="left",padx=5)

    def show_app():
        nonlocal browser_process
        opened = open_app(url, data_dir)
        if browser_process is None or browser_process.poll() is not None:
            browser_process = opened

    def close_app():
        stop_process(server)
        stop_process(browser_process)
        root.destroy()

    opened_button.configure(command=show_app)
    ttk.Button(buttons,text="Quit",command=close_app).pack(side="left",padx=5)
    tk.Label(root,text="Close TradeIntel with Quit when you finish.",font=("Segoe UI",9),
             foreground="#687a82",background="#fbfcfc").pack()
    root.protocol("WM_DELETE_WINDOW", close_app)
    started = time.monotonic()

    def poll():
        nonlocal ready
        if healthy(port):
            if not ready:
                ready = True
                state.set("Your workspace is running.")
                opened_button.configure(state="normal")
                show_app()
                root.iconify()
        elif server.poll() is not None:
            state.set("The app could not start. Details are saved in server.log in your data folder.")
            return
        elif time.monotonic() - started > 90:
            state.set("Startup is taking longer than expected. You can quit and try again.")
        root.after(1000, poll)

    root.after(250,poll)
    try:
        root.mainloop()
    finally:
        stop_process(server)
    return 0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--serve",action="store_true")
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--port",type=int,default=8501)
    args=parser.parse_args()
    data_dir=(args.data_dir or resource_app()).resolve()
    prepare_workspace(data_dir)
    configure_log(data_dir,"server.log" if args.serve else "desktop.log")
    if args.serve:
        serve(data_dir,args.port)
        return 0

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p]
    kernel.CreateMutexW.restype=ctypes.c_void_p
    handle=kernel.CreateMutexW(None,False,"Local\\TradeIntelLocalDesktop")
    already_running=ctypes.get_last_error()==183
    if already_running and not args.self_test:
        try:
            state=json.loads((data_dir/"running.json").read_text(encoding="utf-8"))
            if healthy(state["port"]):
                open_app(f"http://127.0.0.1:{state['port']}/intelligence",data_dir)
                return 0
        except (OSError,ValueError,KeyError):
            pass
        ctypes.windll.user32.MessageBoxW(None,"TradeIntel is already starting. Please wait for its window.",
                                        "TradeIntel Preview",0)
        return 0
    try:
        return run_launcher(data_dir,args.port,args.self_test)
    finally:
        if handle:
            kernel.CloseHandle.argtypes=[ctypes.c_void_p]
            kernel.CloseHandle(handle)


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        ctypes.windll.user32.MessageBoxW(None,"TradeIntel could not start. Open desktop.log in "
                                        "%LOCALAPPDATA%\\TradeIntelPreview for details.",
                                        "TradeIntel Preview",0x10)
        raise SystemExit(1)
