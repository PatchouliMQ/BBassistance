from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from bh2_assistant.daily import DailyAutomation, DailyPage, DailyReport, DailyTaskId, TaskStatus
from bh2_assistant.ui import AutomationConsole


class VoidQuickPolicyTests(TestCase):
    def setUp(self):
        self.frame = object()
        self.automation = object.__new__(DailyAutomation)
        self.automation.report = DailyReport()
        self.automation.logger = Mock()
        self.automation.recognize = Mock(return_value=[SimpleNamespace(state=DailyPage.VOID_READY)])
        self.automation._load_template = Mock()
        self.automation._quick_battle_template = Mock()
        self.automation._void_stage_progress = Mock()
        self.automation._locate_enabled_quick_battle = Mock(return_value=None)
        self.automation._void_damage_lock_visible = Mock(return_value=True)
        self.automation._tap_quick_feature = Mock()
        self.automation.capture = Mock()

    def test_damage_locked_full_allowance_is_skipped_without_a_battle_tap(self):
        self.automation._void_stage_progress.return_value = (0, 3, 6, 6)

        self.automation.complete_void_quick_battles(self.frame, Path("ready.png"))

        result = self.automation.report.results[DailyTaskId.VOID]
        self.assertIs(result.status, TaskStatus.SKIPPED)
        self.assertIn("20亿", result.detail)
        self.assertFalse(self.automation.report.void_challenge_confirmed)
        self.automation._tap_quick_feature.assert_not_called()

    def test_locked_later_stage_with_used_attempts_counts_as_completed(self):
        for free in (3, 4):
            with self.subTest(free=free):
                self.automation.report = DailyReport()
                self.automation._void_stage_progress.return_value = (0, 3, free, 6)

                self.automation.complete_void_quick_battles(self.frame, Path("ready.png"))

                self.assertIs(self.automation.report.results[DailyTaskId.VOID].status, TaskStatus.COMPLETED)
                self.assertTrue(self.automation.report.void_challenge_confirmed)
                self.automation._tap_quick_feature.assert_not_called()

    def test_verified_settlement_remains_completed_when_the_next_stage_locks(self):
        settlement = object()
        self.automation._void_stage_progress.side_effect = [(0, 3, 6, 6), (0, 3, 3, 6)]
        self.automation._locate_enabled_quick_battle.side_effect = [object(), None]
        self.automation._read_quick_battle_confirmation = Mock(return_value=(object(), object(), (100, 100, 3)))
        self.automation._finish_quick_battle = Mock(return_value=settlement)

        frame = self.automation.complete_void_quick_battles(self.frame, Path("ready.png"))

        self.assertIs(frame, settlement)
        self.assertIs(self.automation.report.results[DailyTaskId.VOID].status, TaskStatus.COMPLETED)
        self.assertEqual(self.automation._tap_quick_feature.call_count, 2)
        self.automation._finish_quick_battle.assert_called_once()

    def test_exhausted_preparation_can_be_recognized_in_stage_two(self):
        del self.automation._void_stage_progress
        cases = (
            ("进度:阶段二已参与次数:3/3", "消耗体力35", True, (3, 3, None, None)),
            ("进度:最终阶段已参与次数:2/2", "", True, (2, 2, None, None)),
            ("进度:阶段二已参与次数:3/3", "", True, None),
            ("进度:阶段二已参与次数:3/3", "消耗体力35", False, None),
            ("进度:阶段二已参与次数:2/3", "消耗体力35", True, None),
            ("进度:阶段二已参与次数:3/3", "今日免费3/6", False, (3, 3, 3, 6)),
        )
        for stage, allowance, exhausted_controls, expected in cases:
            with self.subTest(stage=stage, allowance=allowance, exhausted_controls=exhausted_controls):
                self.automation._quick_battle_text = Mock(side_effect=[stage, allowance])
                self.automation.void_exhausted_controls_visible = Mock(return_value=exhausted_controls)
                self.assertEqual(self.automation._void_stage_progress(self.frame), expected)

    def test_exhausted_preparation_after_settlement_completes_without_another_tap(self):
        preparation = object()
        self.automation._void_stage_progress.side_effect = [(0, 3, 3, 6), (3, 3, None, None)]
        self.automation._locate_enabled_quick_battle.return_value = object()
        self.automation._read_quick_battle_confirmation = Mock(return_value=(object(), object(), (100, 100, 3)))
        self.automation._finish_quick_battle = Mock(return_value=preparation)

        frame = self.automation.complete_void_quick_battles(self.frame, Path("ready.png"))

        self.assertIs(frame, preparation)
        self.assertIs(self.automation.report.results[DailyTaskId.VOID].status, TaskStatus.COMPLETED)
        self.assertEqual(self.automation._tap_quick_feature.call_count, 2)
        self.automation.capture.assert_called_once_with("void-quick-battles-exhausted")

    def test_damage_lock_requires_grey_button_and_unlock_copy(self):
        del self.automation._void_damage_lock_visible
        frame = np.full((600, 1000, 3), 210, dtype=np.uint8)
        self.automation._quick_battle_text = Mock(side_effect=["单关造成20亿伤害解锁", "快捷战斗"])
        self.assertTrue(self.automation._void_damage_lock_visible(frame))
        self.automation._quick_battle_text = Mock(return_value="")
        self.assertFalse(self.automation._void_damage_lock_visible(frame))
        frame[:] = (255, 140, 0)
        self.assertFalse(self.automation._void_damage_lock_visible(frame))

    def test_skipped_void_uses_the_red_circle(self):
        console = object.__new__(AutomationConsole)
        label = Mock()
        console._task_status_labels = {DailyTaskId.VOID: label}

        console._set_task_status(DailyTaskId.VOID, TaskStatus.SKIPPED)

        label.configure.assert_called_once_with(text="●", fg="#ff6574")
