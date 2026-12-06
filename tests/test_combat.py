import subprocess
import threading
import unittest
from unittest.mock import call, patch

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
    def __init__(self, frame=None):
        super().__init__("adb")
        self.frame = frame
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

    def screenshot(self, serial):
        return self.frame


def battle_frame():
    hsv = np.zeros((600, 900, 3), dtype=np.uint8)
    hsv[0:60, 0:450] = (165, 220, 240)
    hsv[0:55, 830:900] = (100, 220, 240)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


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
        frame = battle_frame()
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
    def test_adb_uses_only_the_right_joystick_then_pauses_before_observing(self, sleep):
        adb = RecordingAdb(battle_frame())
        controller = CombatController(adb, "device", CombatConfig(max_cycles=3))

        def observe(cycle):
            self.assertEqual(len(adb.swipes), cycle)
            self.assertEqual(sleep.call_count, cycle)
            return CombatObservation.CONTINUE if cycle == 1 else CombatObservation.STOP

        result = controller.run(observe)

        self.assertEqual(result.observation, CombatObservation.STOP)
        self.assertEqual(result.cycles, 2)
        self.assertEqual(adb.swipes, [("device", 119, 465, 184, 465, 2800)] * 2)
        self.assertEqual(adb.keys, [])
        self.assertEqual(sleep.call_args_list, [call(1.0)] * 2)

    def test_adb_does_not_touch_the_screen_without_a_battle_hud(self):
        adb = RecordingAdb(np.zeros((600, 900, 3), dtype=np.uint8))
        controller = CombatController(adb, "device")

        def observe(_cycle):
            self.fail("No cycle should run without a battle HUD")

        result = controller.run(observe)

        self.assertEqual((result.observation, result.cycles), (CombatObservation.STOP, 0))
        self.assertEqual(adb.swipes, [])
        self.assertEqual(adb.keys, [])

    @patch("bh2_assistant.combat.time.sleep", return_value=None)
    def test_adb_joystick_respects_the_movement_cycle_limit(self, _sleep):
        adb = RecordingAdb(battle_frame())
        controller = CombatController(adb, "device", CombatConfig(max_cycles=2))

        result = controller.run(lambda _cycle: CombatObservation.CONTINUE)

        self.assertEqual(result.cycles, 2)
        self.assertEqual(len(adb.swipes), 2)

    @patch("bh2_assistant.combat.time.sleep", return_value=None)
    def test_host_sends_only_d_and_releases_it(self, _sleep):
        controller = CombatController(AdbClient("adb"), "device")
        with (
            patch.object(controller, "_focus_mumu_window", return_value=True),
            patch.object(controller, "_host_key") as key,
        ):
            result = controller.run(lambda _cycle: CombatObservation.STOP)

        self.assertEqual(result.cycles, 1)
        self.assertEqual(key.call_args_list, [call(0x44, True), call(0x44, False)])

    @patch("bh2_assistant.combat.time.sleep", side_effect=AdbCancelled("stopped"))
    def test_movement_releases_d_when_a_burst_is_interrupted(self, _sleep):
        controller = CombatController(AdbClient("adb"), "device")
        with (
            patch.object(controller, "_focus_mumu_window", return_value=True),
            patch.object(controller, "_host_key") as key,
            self.assertRaises(AdbCancelled),
        ):
            controller.run(lambda _cycle: CombatObservation.STOP)

        self.assertEqual(key.call_args_list, [call(0x44, True), call(0x44, False)])


if __name__ == "__main__":
    unittest.main()
