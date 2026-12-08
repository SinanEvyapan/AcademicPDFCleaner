"""Native macOS Cocoa Desktop Entrypoint for AcademicPDFCleaner (Zero Browser).

Starts the local FastAPI/Uvicorn server on an available localhost port (preferring
127.0.0.1:8765), ingests any PDF files passed on launch or dropped onto the app bundle,
opens a native macOS pywebview Cocoa window, and terminates the background server
cleanly as soon as the window closes.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parent.parent

# Guarantee Homebrew CLI binaries (/opt/homebrew/bin, /usr/local/bin) on PATH
_hb_paths = ["/opt/homebrew/bin", "/usr/local/bin"]
_cur_parts = [p for p in os.environ.get("PATH", "").split(":") if p]
for _hp in reversed(_hb_paths):
    if _hp not in _cur_parts:
        _cur_parts.insert(0, _hp)
os.environ["PATH"] = ":".join(_cur_parts)
os.chdir(str(BASE_DIR))

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

PREFERRED_PORT = 8765


def pick_available_port(preferred: int = PREFERRED_PORT) -> int:
    """Return 8765 if free on 127.0.0.1, otherwise bind an ephemeral free localhost port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def claim_server_socket(preferred: int = PREFERRED_PORT) -> socket.socket:
    """Bind AND listen on the port, keeping it, so two instances launched together cannot share one."""
    for port in (preferred, 0):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            sock.listen(128)
            return sock
        except OSError:
            sock.close()
            if port == 0:
                raise
    raise OSError("No free localhost port")  # unreachable


def wait_for_server_ready(url: str, timeout_sec: float = 8.0) -> bool:
    """Wait until FastAPI responds on /api/health."""
    deadline = time.monotonic() + timeout_sec
    health_url = f"{url}/api/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.12)
    return False


def configure_macos_app_identity() -> None:
    """Set native macOS Dock icon and process display name to AcademicPDFCleaner."""
    try:
        from AppKit import NSApplication, NSImage
        from Foundation import NSProcessInfo

        NSProcessInfo.processInfo().setProcessName_("AcademicPDFCleaner")
        bundle = Path(os.environ.get("APC_APP_BUNDLE") or BASE_DIR / "AcademicPDFCleaner.app")
        icns_path = bundle / "Contents" / "Resources" / "AppIcon.icns"
        if icns_path.exists():
            ns_app = NSApplication.sharedApplication()
            img = NSImage.alloc().initWithContentsOfFile_(str(icns_path))
            if img is not None:
                ns_app.setApplicationIconImage_(img)
    except Exception:
        pass


def extract_cli_pdf_paths(argv: List[str]) -> List[Path]:
    """Collect valid .pdf file paths passed by Finder / Dock open-document launch."""
    pdfs: List[Path] = []
    for arg in argv[1:]:
        if arg.startswith("-psn_"):
            continue
        p = Path(arg)
        if p.exists() and p.is_file() and p.suffix.lower() == ".pdf":
            pdfs.append(p.resolve())
    return pdfs


def kill_child_processes(root_pid: int) -> int:
    """Terminate every descendant (page workers, ocrmypdf, tesseract). Returns how many were signalled."""
    listing = subprocess.run(["/bin/ps", "-axo", "pid=,ppid="], capture_output=True, text=True, check=False)
    children: dict[int, List[int]] = {}
    for line in listing.stdout.splitlines():
        pid, ppid = (int(v) for v in line.split())
        children.setdefault(ppid, []).append(pid)
    found: List[int] = []
    stack = [root_pid]
    while stack:
        for pid in children.get(stack.pop(), []):
            found.append(pid)
            stack.append(pid)
    killed = 0
    for pid in found:
        try:
            os.kill(pid, signal.SIGKILL)
            killed += 1
        except OSError:
            pass  # already gone (including the 'ps' we just ran)
    return killed


def show_startup_error(message: str) -> None:
    """A Finder launch has no terminal, so failures must be visible on screen."""
    if os.environ.get("APC_NO_ALERTS"):
        return
    script = (
        'on run argv\ndisplay alert "AcademicPDFCleaner could not start" message (item 1 of argv) as critical\nend run'
    )
    subprocess.run(["/usr/bin/osascript", "-e", script, message], check=False)


def main() -> int:
    # Imported here, not at module scope: spawned page workers re-import this module and must stay light
    import uvicorn
    import webview

    from backend.app import app, ingest_local_pdf_sync

    if os.environ.get("APC_SELF_TEST"):  # launcher check used by the smoke tests: no server, no window
        print(f"APC_SELF_TEST ok {BASE_DIR}")
        return 0

    # Pre-ingest any PDFs dropped onto AcademicPDFCleaner.app at launch
    for pdf_path in extract_cli_pdf_paths(sys.argv):
        try:
            ingest_local_pdf_sync(pdf_path)
        except Exception:
            pass

    sock = claim_server_socket(PREFERRED_PORT)
    port = int(sock.getsockname()[1])
    server_url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(
        app=app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    # Prevent Uvicorn from hijacking SIGINT/SIGTERM away from the Cocoa main thread
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    server_thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, name="apc-uvicorn", daemon=True)
    server_thread.start()

    if not wait_for_server_ready(server_url, timeout_sec=30.0):
        server.should_exit = True
        server_thread.join(timeout=3.0)
        raise RuntimeError(f"Local AcademicPDFCleaner backend failed to start on {server_url}")

    configure_macos_app_identity()

    # Configure native download support so 'Download PDF' / 'Download .md' save smoothly
    webview.settings["ALLOW_DOWNLOADS"] = True

    window = webview.create_window(
        title="AcademicPDFCleaner",
        url=server_url,
        width=1380,
        height=880,
        min_size=(980, 640),
        text_select=True,
    )

    def _on_closed() -> None:
        server.should_exit = True

    window.events.closed += _on_closed

    try:
        webview.start(func=configure_macos_app_identity, private_mode=False)
    finally:
        server.should_exit = True
        server_thread.join(timeout=4.0)

    if any(t.name == "apc-job" for t in threading.enumerate()):
        # Quit during a job: stop its workers instead of letting them run on invisibly
        kill_child_processes(os.getpid())
        shutil.rmtree(BASE_DIR / "temp" / "jobs", ignore_errors=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        traceback.print_exc()
        show_startup_error(f"{exc}\n\nDetails: ~/Library/Logs/AcademicPDFCleaner.log")
        raise SystemExit(1)
