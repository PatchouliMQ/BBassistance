from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bh2_assistant.redemption_settings import RedemptionSettings, redemption_enabled_by_default


class RedemptionSettingsTests(TestCase):
    def test_defaults_to_enabled_on_saturday_only(self):
        enabled = [redemption_enabled_by_default(date(2026, 11, day)) for day in range(9, 16)]
        self.assertEqual(enabled, [False, False, False, False, False, True, False])

    def test_can_set_replace_and_clear_code(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "data" / "redemption_code.txt"
            settings = RedemptionSettings(path)
            self.assertEqual(settings.load_code(), "")
            self.assertEqual(settings.save_code(" ABC123 \n"), "ABC123")
            self.assertEqual(RedemptionSettings(path).load_code(), "ABC123")
            with self.assertRaises(ValueError):
                settings.save_code("BAD CODE")
            self.assertEqual(settings.load_code(), "ABC123")
            self.assertEqual(settings.save_code(""), "")
            self.assertEqual(settings.load_code(), "")
