"""Resolve portable files independently of the Windows working directory."""
from pathlib import Path
import sys


def app_folder():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    project = Path(__file__).resolve().parents[1]
    # The bundled source shares the executable's plans, captures and library.
    if project.name == "source" and (project.parent / "USRPStudio.exe").is_file():
        return project.parent
    return project


def portable_path(root, value):
    if not value:
        return ""
    path = (root / value).resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def runtime_path(root, value):
    return str((root / value).resolve()) if value else ""
