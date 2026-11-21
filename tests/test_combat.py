import subprocess
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from bh2_assistant.adb import AdbCancelled, AdbClient
from bh2_assistant.combat import (
    CombatConfig,
    CombatController,
    CombatObservation,
    battle_hud_visible,
    combat_result_visible,
    observe_combat_frame,
    restart_dialog_visible,
)


class RecordingAdb(AdbClient):
    def __init__(self):
        super().__init__("adb")
        self.commands = []
        self.keys = []
        self.swipes = []

    def _run(self, args, text=False):
        self.commands.append(args)
        return subprocess.CompletedProcess(args, 0, b"", b"")

    def raw_key_event(self, serial, code, pressed, device="/dev/input/event4"):
        self.keys.append((serial, code, pressed, device))

    def swipe(self, serial, x1, y1, x2, y2, duration_ms=500):
        self.swipes.append((serial, x1, y1, x2, y2, duration_ms))


class AdbRawKeyTests(unittest.TestCase):
    def test_manual_cancel_blocks_new_taps_but_allows_key_release(self):
        adb = RecordingAdb()
        event = threading.Event()
        adb.set_cancel_event(event)
        event.set()
        with self.assertRaises(AdbCancelled):
            AdbClient.tap(adb, "device", 10, 20)
        AdbClient.raw_key_event(adb, "device", 32, False)
        self.assertEqual(adb.commands[-2][-3:], ["1", "32", "0"])

    def test_raw_key_emits_key_and_sync_events(self):
        adb = RecordingAdb()
        AdbClient.raw_key_event(adb, "device", 32, True)
        self.assertEqual(
            adb.commands,
            [
                ["-s", "device", "shell", "sendevent", "/dev/input/event4", "1", "32", "1"],
                ["-s", "device", "shell", "sendevent", "/dev/input/event4", "0", "0", "0"],
            ],
        )

    def test_raw_key_rejects_unexpected_device_path(self):
        with self.assertRaises(ValueError):
            AdbClient("adb").raw_key_event("device", 32, True, "/tmp/input")


class CombatVisionTests(unittest.TestCase):
    def test_hud_requires_both_hp_bar_and_pause_control(self):
        frame = np.zeros((600, 900, 3), dtype=np.uint8)
        hsv = np.zeros_like(frame)
        hsv[0:60, 0:450] = (165, 220, 240)
        hsv[0:55, 830:900] = (100, 220, 240)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertTrue(battle_hud_visible(frame))
        frame[:, 830:900] = 0
        self.assertFalse(battle_hud_visible(frame))

    def test_blank_frame_is_not_restart_dialog(self):
        self.assertFalse(restart_dialog_visible(np.zeros((600, 900, 3), dtype=np.uint8)))

    def test_result_overlay_is_classified_as_success(self):
        hsv = np.zeros((600, 900, 3), dtype=np.uint8)
        hsv[:, :, 2] = 30
        hsv[108:222, 432:675] = (100, 220, 240)
        hsv[108:252, 675:855] = (25, 220, 230)
        hsv[468:546, 495:684] = (0, 0, 230)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertTrue(combat_result_visible(frame))
        self.assertEqual(observe_combat_frame(frame), CombatObservation.SUCCESS)


class CombatControllerTests(unittest.TestCase):
    @patch("bh2_assistant.combat.time.sleep", return_value=None)
    def test_holds_d_uses_weapon_touch_pulses_s_and_always_releases(self, _sleep):
        adb = RecordingAdb()
        frame = np.zeros((100, 150, 3), dtype=np.uint8)
        controller = CombatController(
            adb,
            "device",
            CombatConfig(max_cycles=3, attack_window_seconds=2.8),
        )

        result = controller.run(frame, lambda _cycle: CombatObservation.STOP)

        self.assertEqual(result.observation, CombatObservation.STOP)
        self.assertEqual(result.cycles, 1)
        self.assertEqual(adb.swipes, [("device", 136, 88, 136, 88, 2800)])
        self.assertEqual(
            [(code, pressed) for _, code, pressed, _ in adb.keys],
            [(32, True), (31, True), (31, False), (32, False)],
        )


if __name__ == "__main__":
    unittest.main()
