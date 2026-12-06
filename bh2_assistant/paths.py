import os
from pathlib import Path
import sys


APP_ROOT = Path(__file__).resolve().parent.parent


def _project_root() -> Path:
    if not getattr(sys, "frozen", False):
        return APP_ROOT

    executable_dir = Path(sys.executable).resolve().parent
    dist_dir = executable_dir.parent
    project_dir = dist_dir.parent
    if dist_dir.name == "dist" and (project_dir / "app.py").is_file():
        return project_dir
    return executable_dir


PROJECT_ROOT = _project_root()


def _resource_root(name: str) -> Path:
    bundled = APP_ROOT / name
    return bundled if bundled.is_dir() else PROJECT_ROOT / name


capture_override = os.environ.get("B2_CAPTURE_ROOT")
CAPTURE_ROOT = Path(capture_override).expanduser().resolve() if capture_override else _resource_root("gameCapture")
OCR_MODEL_ROOT = _resource_root("ocr_models")
