# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files


project = Path(SPECPATH)

# Game references and user settings live beside the executable at run time.
a = Analysis(
    [str(project / "app.py")],
    datas=collect_data_files("easyocr"),
)
a.binaries = [
    entry for entry in a.binaries
    if not Path(entry[0]).name.lower().startswith("opencv_videoio_ffmpeg")
]
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="崩崩小助手",
    console=False,
    icon="NONE",
    version=str(project / "assets" / "version_info.txt"),
)
bundle = COLLECT(exe, a.binaries, a.datas, name="B2Console")
