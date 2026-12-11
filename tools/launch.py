"""Start the local catalog server and check readiness before opening a browser."""
import argparse
import importlib.util
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8511"


def healthy():
    try:
        with urlopen(URL + "/_stcore/health", timeout=2) as response:
            return response.read() == b"ok"
    except (URLError, OSError):
        return False


def launch(open_browser=False):
    if not healthy():
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", 8511)) == 0:
                raise RuntimeError("Port 8511 is occupied by another service.")
        missing = [name for name in ("streamlit", "pandas", "pyarrow")
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise RuntimeError("Install dependencies: python -m pip install -r requirements.txt")
        log_path = ROOT / "local" / "server.log"
        log_path.parent.mkdir(exist_ok=True)
        command = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
                   "--server.address=127.0.0.1", "--server.port=8511",
                   "--server.headless=true", "--browser.gatherUsageStats=false"]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        with log_path.open("a", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log,
                                       stdin=subprocess.DEVNULL, creationflags=flags,
                                       start_new_session=sys.platform != "win32")
        for _ in range(40):
            if healthy():
                break
            if process.poll() is not None:
                raise RuntimeError(f"Server exited. See {log_path}")
            time.sleep(0.5)
        else:
            process.terminate()
            raise RuntimeError(f"Server did not become ready. See {log_path}")
    print(URL)
    if open_browser:
        webbrowser.open(URL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true", help="Open the default browser")
    args = parser.parse_args()
    try:
        launch(args.open)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
