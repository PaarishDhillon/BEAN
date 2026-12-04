"""Standalone desktop launcher for Bean (used by Bean.exe and `python -m bean.desktop`)."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from bean import __version__
from bean.web.app import create_app


def _default_app_home() -> Path:
    if getattr(sys, "frozen", False):
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Bean"
        base.mkdir(parents=True, exist_ok=True)
        return base
    cwd = Path.cwd().resolve()
    if (cwd / "bean.config.json").exists() or (cwd / ".env").exists():
        return cwd
    base = Path.home() / "Bean"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _pick_free_port(preferred: int = 8000) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bean-desktop", description="Launch Bean Local Desktop Studio.")
    parser.add_argument("--version", action="store_true", help="Print Bean desktop version and exit.")
    parser.add_argument("--port", type=int, default=8000, help="Preferred localhost port.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically.")
    args = parser.parse_args(argv)

    if args.version:
        print(f"Bean Desktop v{__version__}")
        return 0

    app_home = _default_app_home()
    (app_home / "projects").mkdir(parents=True, exist_ok=True)
    port = _pick_free_port(args.port)
    url = f"http://127.0.0.1:{port}"

    print(f"Bean Multi-AI Studio v{__version__}")
    print(f"Workspace home : {app_home}")
    print(f"Dashboard URL  : {url}")
    print("Keep this window open while using Bean. Press Ctrl+C to quit.")

    if not args.no_browser:
        def _open() -> None:
            time.sleep(0.9)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    app = create_app(root_dir=app_home)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
