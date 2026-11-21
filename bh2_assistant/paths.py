import os
from pathlib import Path
import sys


APP_ROOT = Path(__file__).resolve().parent.parent


PROJECT_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else APP_ROOT
CAPTURE_ROOT = Path(os.environ.get("B2_CAPTURE_ROOT") or PROJECT_ROOT / "gameCapture").expanduser().resolve()
OCR_MODEL_ROOT = PROJECT_ROOT / "ocr_models"
