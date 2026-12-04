"""Build standalone Bean-win-x64.exe (PyInstaller) or Bean-Setup.exe launcher."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def build_standalone_exe() -> Path:
    """Build standalone Windows executable using PyInstaller (bundles Python + Bean)."""
    dist_dir = ROOT_DIR / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    web_static = f"{ROOT_DIR / 'bean' / 'web' / 'static'};bean/web/static"
    site_static = f"{ROOT_DIR / 'bean' / 'site' / 'static'};bean/site/static"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name",
        "Bean-win-x64",
        "--add-data",
        web_static,
        "--add-data",
        site_static,
        str(ROOT_DIR / "bean" / "desktop.py"),
    ]
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)
    out = dist_dir / "Bean-win-x64.exe"
    if not out.is_file():
        raise RuntimeError("PyInstaller finished without producing dist/Bean-win-x64.exe")
    return out


def build_native_launcher() -> Path:
    """Compile scripts/BeanLauncher.cs into bean/site/assets/Bean-Setup.exe via csc.exe."""
    candidates = sorted(Path(r"C:\Windows\Microsoft.NET\Framework64").glob("v4.0*/csc.exe"))
    if not candidates:
        raise RuntimeError("Windows C# compiler (csc.exe) not found.")
    csc = candidates[-1]
    out = ROOT_DIR / "bean" / "site" / "assets" / "Bean-Setup.exe"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(csc),
            "/nologo",
            "/optimize+",
            "/r:System.IO.Compression.FileSystem.dll",
            f"/out:{out}",
            str(ROOT_DIR / "scripts" / "BeanLauncher.cs"),
        ],
        cwd=str(ROOT_DIR),
        check=True,
    )
    return out


if __name__ == "__main__":
    if "--launcher" in sys.argv:
        print(f"Built native launcher: {build_native_launcher()}")
    else:
        if shutil.which("pyinstaller") is None:
            try:
                __import__("PyInstaller")
            except ImportError as exc:
                raise SystemExit("Install pyinstaller first: pip install pyinstaller") from exc
        print(f"Built standalone exe: {build_standalone_exe()}")
