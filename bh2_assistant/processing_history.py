"""Local, password-free outcomes for account-scoped daily processing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .accounts import normalize_email


GAME_TIME_ZONE = timezone(timedelta(hours=8), "China Standard Time")
GAME_RESET_OFFSET = timedelta(hours=4)


class ProcessingHistoryError(RuntimeError):
    """A history record could not be reliably read or written."""


def _local_time(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(GAME_TIME_ZONE)
    if now.utcoffset() is None:
        raise ValueError("处理记录时间必须包含时区")
    return now.astimezone(GAME_TIME_ZONE)


def game_day(now: datetime | None = None) -> date:
    """Return the date of the most recent 04:00 reset in China time."""
    return (_local_time(now) - GAME_RESET_OFFSET).date()


@dataclass(frozen=True)
class ProcessingRecord:
    account_id: str
    day: date
    last_attempt_at: datetime
    last_attempt_completed: bool
    successful_at: datetime | None

    @property
    def completed(self) -> bool:
        return self.successful_at is not None

    @property
    def detail(self) -> str:
        if self.completed and not self.last_attempt_completed:
            return "本日已完成，最近一次重跑未完成"
        return "本日已完成" if self.completed else "本日上次处理未完成"


class ProcessingHistory:
    """Keep the last success and failure independently for each account/day.

    A failed retry cannot erase a verified success, including when two
    application processes finish in a different order. Each individual
    record is replaced atomically. Caller diagnostics stay in runtime logs.
    """

    SCHEMA_VERSION = 1

    def __init__(self, path: Path):
        self.path = Path(path)

    def _record_path(self, account_id: str, day: date, completed: bool) -> Path:
        if type(day) is not date:
            raise TypeError("游戏日期必须为 date")
        key = sha256(account_id.encode("utf-8")).hexdigest()
        status = "completed" if completed else "incomplete"
        return self.path / day.isoformat() / f"{key}.{status}.json"

    def _read_time(self, account_id: str, day: date, completed: bool) -> datetime | None:
        path = self._record_path(account_id, day, completed)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or data.get("schema_version") != self.SCHEMA_VERSION
                or data.get("account_id") != account_id
                or data.get("game_day") != day.isoformat()
                or data.get("completed") is not completed
            ):
                raise ValueError("处理记录字段不匹配")
            return _local_time(datetime.fromisoformat(data["finished_at"]))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ProcessingHistoryError(f"无法读取每日处理记录：{path}") from exc

    def read(self, account_id: str, *, day: date | None = None) -> ProcessingRecord | None:
        identifier = normalize_email(account_id)
        active_day = game_day() if day is None else day
        success = self._read_time(identifier, active_day, True)
        failure = self._read_time(identifier, active_day, False)
        if success is not None and (failure is None or success >= failure):
            return ProcessingRecord(identifier, active_day, success, True, success)
        if failure is not None:
            return ProcessingRecord(identifier, active_day, failure, False, success)
        return None

    def succeeded(self, account_id: str, *, day: date | None = None) -> bool:
        identifier = normalize_email(account_id)
        active_day = game_day() if day is None else day
        return self._read_time(identifier, active_day, True) is not None

    def record(
        self,
        account_id: str,
        *,
        completed: bool,
        day: date | None = None,
        now: datetime | None = None,
    ) -> ProcessingRecord:
        if type(completed) is not bool:
            raise TypeError("处理结果必须为 bool")
        identifier = normalize_email(account_id)
        finished_at = _local_time(now)
        active_day = game_day(finished_at) if day is None else day
        destination = self._record_path(identifier, active_day, completed)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "account_id": identifier,
            "game_day": active_day.isoformat(),
            "completed": completed,
            "finished_at": finished_at.isoformat(),
        }
        temp_path = None
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=destination.parent,
                prefix=".history-", suffix=".tmp", delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, destination)
        except OSError as exc:
            raise ProcessingHistoryError(f"无法写入每日处理记录：{destination}") from exc
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

        result = self.read(identifier, day=active_day)
        if result is None:
            raise ProcessingHistoryError(f"每日处理记录写入后不可用：{destination}")
        return result
