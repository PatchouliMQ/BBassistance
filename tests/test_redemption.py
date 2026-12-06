import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from bh2_assistant.daily import AutomationBlocked, TaskStatus
from bh2_assistant.redemption import collect_weekly_reward_mail, redeem_reward, redemption_result


class RedemptionResultTests(unittest.TestCase):
    def test_distinguishes_completed_rejected_and_unknown(self):
        for message in ("兑换成功", "奖励已发送至邮箱", "该兑换码已使用", "该兑换码已被使用", "不可重复兑换"):
            with self.subTest(message=message):
                self.assertEqual(redemption_result(message)[0], TaskStatus.COMPLETED)
        for message in ("主人~你来晚了兑换码已经过期了", "兑换码无效", "兑换失败", "兑换码已失效"):
            with self.subTest(message=message):
                self.assertEqual(redemption_result(message)[0], TaskStatus.SKIPPED)
        self.assertIsNone(redemption_result("请输入兑换码"))


class RedemptionEntryTests(unittest.TestCase):
    def test_other_menu_retries_once_only_from_freshly_confirmed_lobby(self):
        for known_lobby, second_click_works in ((False, False), (True, False), (True, True)):
            with self.subTest(known_lobby=known_lobby, second_click_works=second_click_works):
                start, after_timeout, menu = object(), object(), object()
                automation = Mock()
                automation._quick_battle_text.return_value = ""
                automation.adb.screenshot.return_value = after_timeout
                automation.is_lobby.side_effect = lambda frame: frame is start or (
                    known_lobby and frame is after_timeout
                )
                stopped = AutomationBlocked("other menu not verified")
                entered = AutomationBlocked("reward page verification reached")
                automation.wait_for_state.side_effect = (
                    [stopped, menu, entered] if second_click_works else [stopped, stopped]
                )

                expected = entered if second_click_works else stopped
                with self.assertRaisesRegex(AutomationBlocked, str(expected)):
                    redeem_reward(automation, start, "AB123")

                automation.adb.screenshot.assert_called_once_with(automation.serial)
                self.assertEqual(automation.is_lobby.call_args_list, [call(start), call(after_timeout)])
                taps = [call(start, .95, .08)]
                if known_lobby:
                    taps.append(call(after_timeout, .95, .08))
                if second_click_works:
                    taps.append(call(menu, .77, .73))
                self.assertEqual(automation.tap_content.call_args_list, taps)
                automation.adb.input_alphanumeric.assert_not_called()

    def test_editor_ocr_recheck_gates_confirmation_and_single_submit(self):
        for recheck in ("AB667", "ABGG7"):
            with self.subTest(recheck=recheck):
                page, ready, result = object(), object(), object()
                editor = np.full((1080, 1920, 3), 255, dtype=np.uint8)
                automation = Mock()

                def read(frame, box):
                    if box == (.10, .22, .90, .35):
                        return "实物兑换兑换码兑换"
                    if frame is editor and box == (.92, .90, .99, .995):
                        return "确定"
                    if frame is result and box == (.55, .665, .90, .75):
                        return "兑换成功"
                    return ""

                frames = {
                    "兑换码编辑栏": editor, "已输入的兑换码": editor,
                    "兑换码编辑已确认": ready, "奖励兑换结果": result,
                }

                def wait(check, label, *, timeout):
                    frame = frames[label]
                    if check(frame):
                        return frame
                    raise AutomationBlocked(label)

                automation._quick_battle_text.side_effect = read
                automation.wait_for_state.side_effect = wait
                automation.return_home_via_top_nav.return_value = result
                ocr = Mock()
                ocr.readtext.side_effect = [["ABGG7"], [recheck]]
                with patch("bh2_assistant.redemption._get_ocr", return_value=ocr):
                    if recheck == "AB667":
                        self.assertIs(redeem_reward(automation, page, "AB667"), result)
                    else:
                        with self.assertRaisesRegex(AutomationBlocked, "已输入的兑换码"):
                            redeem_reward(automation, page, "AB667")

                taps = automation.tap_content.call_args_list
                self.assertEqual(taps[0], call(page, .67, .795))
                self.assertEqual(ocr.readtext.call_count, 2)
                if recheck == "AB667":
                    self.assertEqual(len(taps), 3)
                    self.assertIs(taps[1].args[0], editor)
                    self.assertEqual(taps[1].args[1:], (.95, .947))
                    self.assertEqual(taps[2], call(ready, .825, .791))
                else:
                    self.assertEqual(len(taps), 1)


class WeeklyRewardMailTests(unittest.TestCase):
    def setUp(self):
        self.automation = Mock()
        self.menu, self.inbox, self.detail = object(), object(), object()
        self.options = {
            "社交菜单中的我的消息": [self.menu],
            "我的消息列表": [self.inbox],
            "本周福利水晶兑换码邮件": [self.inbox],
            "兑换邮件奖励已领取": [self.detail],
        }
        self.text = {
            (self.menu, (.43, .42, .62, .54)): "我的消息",
            (self.inbox, (.48, .155, .985, .245)): "一键删除体力领取一键领取",
            (self.detail, (.15, .345, .46, .407)): "本周福利水晶兑换码",
            (self.detail, (.15, .605, .31, .665)): "成功领取奖励",
        }
        self.automation._quick_battle_text.side_effect = lambda frame, box: self.text.get((frame, box), "")
        self.automation.wait_for_state.side_effect = self._wait
        self.ocr = Mock()
        self.enterContext(patch("bh2_assistant.redemption._get_ocr", return_value=self.ocr))
        self.enterContext(patch("bh2_assistant.redemption.content_crop", return_value=np.zeros((1000, 1000, 3))))

    def _wait(self, check, label, *, timeout):
        for candidate in self.options[label]:
            if check(candidate):
                return candidate
        raise AutomationBlocked(label)

    def test_opens_latest_matching_mail_and_waits_for_verified_reward(self):
        sent = object()
        self.options["兑换邮件奖励已领取"] = [sent, self.detail, self.detail]
        self.text[(sent, (.15, .345, .46, .407))] = "本周福利水晶兑换码"
        self.ocr.readtext.side_effect = [
            [
                (((8, 10), (160, 10), (160, 40), (8, 40)), "恭喜团本通关", .98),
                (((8, 400), (200, 400), (200, 440), (8, 440)), "本周福利水晶兑换码", .96),
                (((8, 230), (200, 230), (200, 270), (8, 270)), "本周福利 水晶兑换码", .92),
            ],
            ["SomeoneElse"],
            ["miHoYo"],
        ]
        start = object()

        self.assertEqual(collect_weekly_reward_mail(self.automation, start), (self.detail, True))

        self.assertEqual(self.automation.tap_content.call_args_list, [
            call(start, .865, .08), call(self.menu, .51, .48), call(self.inbox, .344, .508),
        ])
        self.automation.capture.assert_called_once_with("redemption-mail-claimed", frame=self.detail)

    def test_missing_mail_is_tolerated_only_when_code_was_already_redeemed(self):
        self.ocr.readtext.return_value = []

        self.assertEqual(
            collect_weekly_reward_mail(self.automation, object(), already_redeemed=True), (self.inbox, False),
        )
        self.assertEqual(self.automation.tap_content.call_count, 2)
        self.automation.tap_content.reset_mock()

        with self.assertRaisesRegex(AutomationBlocked, "本周福利水晶兑换码邮件"):
            collect_weekly_reward_mail(self.automation, object())

        self.assertEqual(self.automation.tap_content.call_count, 2)
        self.automation.capture.assert_not_called()

    def test_reopening_claimed_mail_verifies_details_without_clicking_delete(self):
        del self.text[(self.detail, (.15, .605, .31, .665))]
        self.text[(self.detail, (.42, .86, .58, .925))] = "删除"
        row = (((8, 230), (200, 230), (200, 270), (8, 270)), "本周福利水晶兑换码", .96)
        self.ocr.readtext.side_effect = [[row], [row], ["SomeoneElse"], ["miHoYo"]]
        self.options["兑换邮件奖励已领取"] = [self.detail, self.detail]
        start = object()

        with self.assertRaisesRegex(AutomationBlocked, "兑换邮件奖励已领取"):
            collect_weekly_reward_mail(self.automation, start)
        self.automation.capture.assert_not_called()
        self.automation.tap_content.reset_mock()

        self.assertEqual(
            collect_weekly_reward_mail(self.automation, start, already_redeemed=True), (self.detail, True),
        )
        self.assertEqual(self.automation.tap_content.call_args_list, [
            call(start, .865, .08), call(self.menu, .51, .48), call(self.inbox, .344, .508),
        ])
        self.automation.capture.assert_called_once_with("redemption-mail-claimed", frame=self.detail)
