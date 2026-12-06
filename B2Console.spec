# -*- mode: python ; coding: utf-8 -*-
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files


project = Path(SPECPATH)
datas = collect_data_files("easyocr")
icon = Path(os.environ.get("B2_PACK_ICON") or project / "assets" / "B2Console.ico").expanduser()
if icon.is_file():
    datas.append((str(icon), "assets"))

capture_directory = os.environ.get("B2_PACK_CAPTURE_ROOT") or os.environ.get("B2_CAPTURE_ROOT")
if capture_directory:
    capture_root = Path(capture_directory).expanduser().resolve()
    references = ("001ref-game_launching&updating", "002ref-login", "003ref-after_login",
                  "004ref-to_lobby", "005", "classification")
    for folder in references:
        datas.extend(
            (str(asset), str(Path("gameCapture") / asset.parent.relative_to(capture_root)))
            for asset in (capture_root / folder).rglob("*")
            if asset.is_file() and asset.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )

    # Only the title and button crops used by the raid recogniser go in the bundle.
    raid_root = Path(os.environ.get("B2_PACK_RAID_ASSETS_ROOT") or project / "gameCapture").expanduser().resolve()
    for relative in (
        "extra-tuanben/spirit-bond-title.png",
        "extra-tuanben/equipment/clothes-title.png",
        "extra-tuanben/equipment/weapon-title.png",
        "extra-tuanben/equipment/badge-title.png",
        "extra-tuanben/equipment/badge2-lilac-title.png",
        "extra-tuanben/equipment/story-skip.png",
    ):
        asset = raid_root / relative
        datas.append((str(asset), str(Path("gameCapture") / Path(relative).parent)))

model_directory = os.environ.get("B2_PACK_OCR_MODEL_ROOT")
if model_directory or capture_directory:
    model_root = Path(model_directory).expanduser().resolve() if model_directory else Path(
        os.environ.get("EASYOCR_MODULE_PATH") or os.environ.get("MODULE_PATH") or "~/.EasyOCR"
    ).expanduser() / "model"
    datas.extend((str(model_root / filename), "ocr_models")
                 for filename in ("craft_mlt_25k.pth", "zh_sim_g2.pth"))

a = Analysis([str(project / "app.py")], datas=datas)
a.binaries = [entry for entry in a.binaries if not Path(entry[0]).name.lower().startswith("opencv_videoio_ffmpeg")]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="崩崩小助手", console=False,
          icon=str(icon) if icon.is_file() else "NONE", version=str(project / "assets" / "version_info.txt"))
bundle = COLLECT(exe, a.binaries, a.datas, name="B2Console")
