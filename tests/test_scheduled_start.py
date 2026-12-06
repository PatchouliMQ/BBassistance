from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from bh2_assistant.processing import ProcessingMode
from bh2_assistant.scheduled_start import ScheduledStart, ScheduledStartSettings
from bh2_assistant.ui import AutomationConsole


class ScheduledStartTests(unittest.TestCase):
    def test_default_is_disabled_and_saved_mode_and_time_round_trip(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'scheduled_start.json'
            settings = ScheduledStartSettings(path)
            self.assertEqual(settings.load(), ScheduledStart(False, 5, 0, ProcessingMode.MULTI))
            configured = ScheduledStart(True, 23, 59, ProcessingMode.CURRENT)
            settings.save(configured)
            self.assertEqual(ScheduledStartSettings(path).load(), configured)
            disabled = ScheduledStart(False, 23, 59, ProcessingMode.CURRENT)
            settings.save(disabled)
            self.assertEqual(ScheduledStartSettings(path).load(), disabled)

    def test_only_configured_local_minute_is_due(self):
        schedule = ScheduledStart(True, 5, 0, ProcessingMode.MULTI)
        local = datetime(2026, 12, 6, 5, 0, 7, tzinfo=timezone(timedelta(hours=-8)))
        self.assertTrue(schedule.is_due(local))
        self.assertFalse(schedule.is_due(local.astimezone(timezone.utc)))
        self.assertFalse(schedule.is_due(local + timedelta(minutes=1)))
        self.assertFalse(ScheduledStart().is_due(local))

    def test_only_one_trigger_is_claimed_per_local_day_across_reopen(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'scheduled_start.json'
            first = ScheduledStartSettings(path)
            day = date(2026, 12, 6)
            self.assertTrue(first.claim_day(day))
            reopened = ScheduledStartSettings(path)
            self.assertFalse(reopened.claim_day(day))
            self.assertTrue(reopened.claim_day(day + timedelta(days=1)))

    def test_schedule_dispatch_uses_its_own_mode_and_leaves_busy_work_alone(self):
        with TemporaryDirectory() as directory:
            console = object.__new__(AutomationConsole)
            console.root = Mock()
            console._log = Mock()
            console._start_daily_processing = Mock()
            console.request_manual_stop = Mock()
            console.processing_mode_var = Mock()
            console._device_detection_inflight = False
            console._scheduled_checked_day = None
            console.scheduled_start_settings = ScheduledStartSettings(Path(directory) / 'scheduled_start.json')
            console.scheduled_start = ScheduledStart(True, 5, 0, ProcessingMode.CURRENT)
            with patch('bh2_assistant.ui.datetime') as clock:
                day = datetime(2026, 12, 6, 5, 0)
                clock.now.return_value = day
                console._busy = True
                console._check_scheduled_start()
                console._busy = False
                console._check_scheduled_start()
                console._start_daily_processing.assert_not_called()
                console.request_manual_stop.assert_not_called()
                clock.now.return_value = day + timedelta(days=1)
                console._check_scheduled_start()
                console._check_scheduled_start()
                console._start_daily_processing.assert_called_once_with(ProcessingMode.CURRENT, scheduled=True)
                console.processing_mode_var.get.assert_not_called()
