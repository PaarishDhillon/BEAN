"""Safe source packager for public Bean downloads and built project exports."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

INCLUDED_TOP_LEVEL_FILES = {
    "pyproject.toml",
    "README.md",
    ".env.example",
    ".gitignore",
}
INCLUDED_TOP_LEVEL_DIRS = {
    "bean",
    "tests",
}
EXCLUDED_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".bean",
    "node_modules",
    "dist",
    "build",
    "projects",
}
EXCLUDED_FILE_NAMES = {
    ".env",
    "bean.config.json",
}
EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".tmp", ".log", ".egg-info", ".exe")


def list_safe_bean_files(root_dir: Path) -> list[Path]:
    """Return sorted relative file paths safe for public Bean distribution."""
    root = root_dir.resolve()
    files: list[Path] = []

    for fname in sorted(INCLUDED_TOP_LEVEL_FILES):
        candidate = root / fname
        if candidate.is_file():
            files.append(Path(fname))

    for dname in sorted(INCLUDED_TOP_LEVEL_DIRS):
        base = root / dname
        if not base.is_dir():
            continue
        for item in sorted(base.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(root)
            if any(part in EXCLUDED_DIR_NAMES or part.endswith(".egg-info") for part in rel.parts):
                continue
            if item.name in EXCLUDED_FILE_NAMES or item.name.endswith(EXCLUDED_SUFFIXES):
                continue
            files.append(rel)

    return files


def build_bean_zip_bytes(root_dir: Path) -> tuple[bytes, list[str]]:
    """Build a sanitized bean-orchestrator.zip archive in memory."""
    root = root_dir.resolve()
    rel_paths = list_safe_bean_files(root)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rel_paths:
            arcname = f"bean-orchestrator/{rel.as_posix()}"
            zf.write(root / rel, arcname=arcname)
    return buf.getvalue(), [p.as_posix() for p in rel_paths]


def build_workspace_zip_bytes(workspace_dir: Path, project_name: str = "bean-project") -> bytes:
    """Package generated online project files into a downloadable zip archive."""
    root = workspace_dir.resolve()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(root.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(root)
            if any(part in EXCLUDED_DIR_NAMES for part in rel.parts):
                continue
            zf.write(item, arcname=f"{project_name}/{rel.as_posix()}")
    return buf.getvalue()


def build_files_zip_bytes(
    files: dict[str, str],
    project_name: str = "bean-project",
) -> bytes:
    """Package persisted project text files into a downloadable zip archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path in sorted(files):
            parts = Path(rel_path).parts
            clean = Path(rel_path).as_posix().lstrip("/")
            if not clean or ".." in parts:
                continue
            if any(part in EXCLUDED_DIR_NAMES for part in parts):
                continue
            zf.writestr(f"{project_name}/{clean}", files[rel_path].encode("utf-8"))
    return buf.getvalue()
