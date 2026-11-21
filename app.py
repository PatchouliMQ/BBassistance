import sys

from bh2_assistant.ui import AutomationConsole


def _verify_package():
    from importlib.resources import files
    from tkinter import Tcl

    import cv2
    import numpy as np

    Tcl().eval("info patchlevel")
    ocr_data = files("easyocr")
    if not (ocr_data / "character" / "ch_sim_char.txt").is_file():
        raise RuntimeError("打包自检未通过：缺少 EasyOCR 中文字符文件")
    sample = np.full((96, 320, 3), 255, dtype=np.uint8)
    cv2.putText(sample, "BONUS", (22, 67), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    encoded, png = cv2.imencode(".png", sample)
    if not encoded or not np.array_equal(cv2.imdecode(png, cv2.IMREAD_COLOR), sample):
        raise RuntimeError("打包自检未通过：图像编码检查失败")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-package"]:
        _verify_package()
    else:
        AutomationConsole().run()
