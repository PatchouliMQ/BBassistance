from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bh2_assistant.processing_history import (
    ProcessingHistory, ProcessingHistoryError, game_day,
)


class ProcessingHistoryTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.history = ProcessingHistory(self.folder)
        self.day = date(2026, 11, 11)
        self.now = datetime(2026, 11, 11, 2, 30, tzinfo=timezone.utc)

    def test_game_day_uses_china_reset_even_on_a_utc_host(self):
        reset = datetime(2026, 11, 10, 20, tzinfo=timezone.utc)
        self.assertEqual(game_day(reset - timedelta(seconds=1)), date(2026, 11, 10))
        self.assertEqual(game_day(reset), self.day)
        with self.assertRaises(ValueError):
            game_day(reset.replace(tzinfo=None))

    def test_failure_is_recorded_without_causing_skip(self):
        failure = self.history.record("account", completed=False, now=self.now)
        self.assertFalse(failure.completed)
        self.assertFalse(self.history.succeeded("account", day=self.day))
        self.assertIsNone(self.history.read("another", day=self.day))
        self.assertEqual(failure.detail, "本日上次处理未完成")

    def test_named_account_success_is_day_scoped_and_survives_failed_retry(self):
        first = self.history.record(" Account@Example.com ", completed=True, now=self.now)
        second = self.history.record(
            "account@example.com", completed=False, now=self.now + timedelta(minutes=10),
        )
        self.assertTrue(self.history.succeeded("ACCOUNT@example.com", day=self.day))
        self.assertFalse(self.history.succeeded("account@example.com", day=self.day + timedelta(days=1)))
        self.assertTrue(second.completed)
        self.assertFalse(second.last_attempt_completed)
        self.assertEqual(second.successful_at, first.successful_at)
        self.assertEqual(second.last_attempt_at, self.now + timedelta(minutes=10))

    def test_record_schema_contains_no_unstructured_diagnostics(self):
        self.history.record("player/identifier", completed=True, day=self.day, now=self.now)
        path, = (self.folder / self.day.isoformat()).glob("*.json")
        self.assertNotIn("player", path.name)
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(record), {"schema_version", "account_id", "game_day", "completed", "finished_at"},
        )
        self.assertEqual(record["account_id"], "player/identifier")
        self.assertEqual(record["game_day"], self.day.isoformat())

    def test_interrupted_replacement_does_not_destroy_previous_record(self):
        previous = self.history.record("account", completed=True, now=self.now)
        with patch("bh2_assistant.processing_history.os.replace", side_effect=OSError("write failed")):
            with self.assertRaises(ProcessingHistoryError):
                self.history.record(
                    "account", completed=True, now=self.now + timedelta(minutes=5),
                )
        self.assertEqual(self.history.read("account", day=self.day), previous)
        self.assertEqual(list(self.folder.rglob("*.tmp")), [])
