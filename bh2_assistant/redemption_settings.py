"""Local settings for the optional reward redemption step."""

from datetime import date
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


def redemption_enabled_by_default(today: date | None = None) -> bool:
    return (date.today() if today is None else today).weekday() == 5


def normalize_redemption_code(value: str) -> str:
    code = value.strip()
    if code and re.fullmatch(r"[A-Za-z0-9]+", code) is None:
        raise ValueError("兑换码只能包含英文字母和数字")
    return code


class RedemptionSettings:
    def __init__(self, path: Path):
        self.path = Path(path)

    def load_code(self) -> str:
        try:
            return normalize_redemption_code(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return ""

    def save_code(self, value: str) -> str:
        code = normalize_redemption_code(value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(code + "\n")
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return code
