"""Start the TRACE Intake dashboard from the VS Code Python terminal."""

import http.client
import logging
import os
import socket
import sys
import threading
import webbrowser
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8765
URL = f"http://{HOST}:{PORT}/"


def missing_dependencies():
    missing = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name = line.split("==", 1)[0].split("[", 1)[0]
            try:
                version(name)
            except PackageNotFoundError:
                missing.append(name)
    return missing


def dashboard_ready():
    connection = http.client.HTTPConnection(HOST, PORT, timeout=0.5)
    try:
        connection.request("GET", "/healthz")
        response = connection.getresponse()
        return response.status == 200 and response.read(64) == b"TRACE-pCR Intake"
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def open_dashboard():
    try:
        opened = webbrowser.open(URL)
    except (OSError, webbrowser.Error):
        opened = False
    if not opened:
        print(f"Open this address in your browser: {URL}", flush=True)


def open_when_ready(stop):
    for _ in range(80):
        if stop.is_set():
            return
        if dashboard_ready():
            print(f"TRACE Intake is ready at {URL} Opening your browser.", flush=True)
            open_dashboard()
            return
        if stop.wait(0.25):
            return
    print(f"Readiness check timed out. Check the server output before opening {URL}", flush=True)


def main():
    os.chdir(ROOT)
    if sys.version_info < (3, 11):
        print("Select Python 3.11 or later in VS Code.")
        return 1
    missing = missing_dependencies()
    if missing:
        print("Missing dependencies: " + ", ".join(missing))
        print("Install once in the selected VS Code terminal: python -m pip install -r requirements.txt")
        return 1

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            listener.bind((HOST, PORT))
        except OSError:
            if dashboard_ready():
                print("TRACE Intake is already running. Watch its original terminal for agent activity.", flush=True)
                open_dashboard()
                return 0
            print(f"Cannot bind {URL} Stop the other service using port {PORT}, then run this file again.")
            return 1

        from tracepcr.agent import set_session_groq_key
        from tracepcr.dashboard import serve

        key, model = local_groq_settings()
        os.environ.setdefault("TRACE_EMBEDDINGS_ENABLED", "true")
        set_session_groq_key(key, model)
        print("Live Groq configured." if key else "Groq unconfigured. Choose configured Gemini, Local Qwen or Simulation.", flush=True)

        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        logger = logging.getLogger("tracepcr")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        stop = threading.Event()
        threading.Thread(target=open_when_ready, args=(stop,), daemon=True).start()
        try:
            print("Starting TRACE Intake. Press Ctrl+C to shut down.", flush=True)
            serve(sockets=[listener])
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            set_session_groq_key(None)
            logger.removeHandler(handler)
    return 0


def local_groq_settings():
    from dotenv import dotenv_values

    path = ROOT / ".env"
    local = dotenv_values(path, interpolate=False, encoding="utf-8-sig") if path.is_file() else {}
    key = (os.getenv("GROQ_API_KEY") or local.get("GROQ_API_KEY") or "").strip()
    model = (os.getenv("GROQ_MODEL") or local.get("GROQ_MODEL") or "").strip()
    return ("" if key == "replace_me" else key), model


if __name__ == "__main__":
    raise SystemExit(main())

