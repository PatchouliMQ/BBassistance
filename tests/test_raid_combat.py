import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from bh2_assistant.combat import CombatController
from bh2_assistant.raid_combat import RaidCombatController, raid_exit_halo_visible


class RaidCombatInputTests(unittest.TestCase):
    def test_full_auto_uses_one_left_swipe_when_mumu_cannot_focus(self):
        hsv = np.full((540, 960, 3), (0, 0, 40), dtype=np.uint8)
        hsv[10:34, 9:48] = (168, 200, 240)
        hsv[2:46, 923:955] = (100, 210, 245)
        battle = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        settled = np.zeros_like(battle)

        for battle_still_visible in (True, False):
            with self.subTest(battle_still_visible=battle_still_visible):
                daily = Mock(serial="offline-test")
                battle_frames = [battle, battle] if battle_still_visible else []
                daily.adb.screenshot.side_effect = [*battle_frames, *([settled] * 4)]
                controller = RaidCombatController(daily, full_auto=True)
                controller.pause = Mock()
                controller.use_cup = Mock()

                with (
                    patch.object(CombatController, "_focus_mumu_window", return_value=False),
                    patch.object(CombatController, "_host_key") as key,
                ):
                    self.assertIs(controller.leave_tail(battle), settled)

                if battle_still_visible:
                    daily.adb.swipe.assert_called_once_with("offline-test", 127, 418, 72, 418, 150)
                else:
                    daily.adb.swipe.assert_not_called()
                key.assert_not_called()
                controller.use_cup.assert_not_called()


class RaidExitHaloTests(unittest.TestCase):
    def test_occluded_halo_requires_both_white_arcs_and_concentric_gold(self):
        ground = np.full((540, 960, 3), 50, dtype=np.uint8)
        center = (715, 362)
        white = (255, 255, 255)
        gold = (130, 215, 250)
        one_arc = cv2.ellipse(ground.copy(), center, (98, 44), 0, 239, 272, white, 4)
        two_arcs = cv2.ellipse(one_arc.copy(), center, (98, 44), 0, 315, 354, white, 4)

        def with_gold_markings(frame, gold_center):
            result = frame.copy()
            for start, end in ((239, 247), (251, 259), (262, 268)):
                cv2.ellipse(result, gold_center, (78, 35), 0, start, end, gold, 2)
            return result

        halo = with_gold_markings(two_arcs, center)
        single_arc = with_gold_markings(one_arc, center)
        off_center_gold = with_gold_markings(two_arcs, (715, 395))
        gold_flash = cv2.ellipse(two_arcs.copy(), center, (78, 35), 0, 0, 360, gold, -1)

        self.assertTrue(raid_exit_halo_visible(halo))
        for label, frame in (
            ("only white arcs", two_arcs),
            ("one white arc", single_arc),
            ("off-center gold", off_center_gold),
            ("solid gold flash", gold_flash),
        ):
            with self.subTest(label=label):
                self.assertFalse(raid_exit_halo_visible(frame))
