"""Local wall-clock settings for starting daily account processing."""

from dataclasses import dataclass
from datetime import date, datetime
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .processing import ProcessingMode


SCHEDULED_MODES = (ProcessingMode.MULTI, ProcessingMode.CURRENT)


@dataclass(frozen=True)
class ScheduledStart:
    enabled: bool = False
    hour: int = 5
    minute: int = 0
    mode: ProcessingMode = ProcessingMode.MULTI

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("定时启动开关无效")
        if type(self.hour) is not int or type(self.minute) is not int or not (
            0 <= self.hour < 24 and 0 <= self.minute < 60
        ):
            raise ValueError("定时时间必须在 00:00 到 23:59 之间")
        if not isinstance(self.mode, ProcessingMode) or self.mode not in SCHEDULED_MODES:
            raise ValueError("定时启动只支持多账号处理和单账号 · 当前登录")

    def is_due(self, local_now: datetime) -> bool:
        return self.enabled and (local_now.hour, local_now.minute) == (self.hour, self.minute)


class ScheduledStartSettings:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> ScheduledStart:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return ScheduledStart()
        if not isinstance(payload, dict) or not {"enabled", "hour", "minute", "mode"} <= payload.keys():
            raise ValueError("定时启动设置格式无效")
        return ScheduledStart(payload["enabled"], payload["hour"], payload["minute"], ProcessingMode(payload["mode"]))

    def save(self, schedule: ScheduledStart) -> None:
        payload = {"enabled": schedule.enabled, "hour": schedule.hour,
                   "minute": schedule.minute, "mode": schedule.mode.value}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(payload, handle, ensure_ascii=False)
                handle.write("\n")
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def claim_day(self, local_day: date) -> bool:
        """Reserve the local date once, including across application restarts."""
        directory = self.path.with_suffix(".runs")
        directory.mkdir(parents=True, exist_ok=True)
        try:
            (directory / local_day.isoformat()).touch(exist_ok=False)
        except FileExistsError:
            return False
        return True
