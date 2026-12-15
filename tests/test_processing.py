from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

from bh2_assistant.accounts import AccountError, AccountRecord, AccountSnapshot
from bh2_assistant.entry import LoginState
from bh2_assistant.processing import AccountDailyCoordinator, ProcessingMode
from bh2_assistant.processing_history import ProcessingHistory
from bh2_assistant.recovery import GAME_PACKAGE
from bh2_assistant.workflow import DailyRunOutcome


TODAY = date(2026, 11, 11)
YESTERDAY = date(2026, 11, 10)


class AccountDailyCoordinatorTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.history = ProcessingHistory(self.root / "history")
        self.adb = Mock()
        self.adb.current_activity.return_value = f"ActivityRecord{{a1b2c3 u0 {GAME_PACKAGE}/.MainActivity t20}}"
        self.store = Mock()
        self.run_account = Mock()
        self.login_factory = self.enterContext(patch("bh2_assistant.processing.LoginAccountAutomation"))
        self.login = self.login_factory.return_value
        self.login.switch_to.return_value = object()
        self.enterContext(patch("bh2_assistant.processing.game_day", return_value=TODAY))
        self.entry = self.enterContext(patch("bh2_assistant.processing.login_state", return_value=LoginState.READY))
        self.coordinator = AccountDailyCoordinator(
            self.adb, "offline-test", self.store, self.root / "run", self.run_account,
            history=self.history,
        )

    def test_raid_only_visits_active_accounts_independently_of_daily_history(self):
        self.store.load.return_value = AccountSnapshot((
            AccountRecord("a@example.com", True),
            AccountRecord("off@example.com", False),
            AccountRecord("b@example.com", True),
        ), True, 1)
        self.history.record("a@example.com", completed=True, day=TODAY)
        self.coordinator.history = None
        self.run_account.side_effect = [AccountError("未确认关卡"), DailyRunOutcome(True, "团本完成")]
        results = self.coordinator.run(ProcessingMode.MULTI)
        self.assertEqual(self.login.switch_to.call_args_list, [call("a@example.com"), call("b@example.com")])
        self.assertEqual([result.completed for result in results], [False, True])
        self.assertTrue(self.history.succeeded("a@example.com", day=TODAY))
        self.assertIsNone(self.history.read("b@example.com", day=TODAY))

    def test_all_prior_successes_skip_before_any_emulator_operation(self):
        self.store.load.return_value = AccountSnapshot((AccountRecord("a@example.com", True),), True, 1)
        self.history.record("a@example.com", completed=True, day=TODAY)

        results = self.coordinator.run(ProcessingMode.MULTI)

        self.assertTrue(results[0].skipped)
        self.assertEqual(self.adb.mock_calls, [])
        self.login_factory.assert_not_called()
        self.run_account.assert_not_called()

    def test_pending_accounts_keep_order_record_failures_and_skip_success_on_retry(self):
        self.store.load.return_value = AccountSnapshot((
            AccountRecord("a@example.com", True),
            AccountRecord("off@example.com", False),
            AccountRecord("b@example.com", True),
            AccountRecord("c@example.com", True),
        ), True, 1)
        self.history.record("a@example.com", completed=True, day=YESTERDAY)
        self.history.record("b@example.com", completed=False, day=TODAY)
        self.login.switch_to.side_effect = [object(), AccountError("会话已过期"), object(), object()]
        self.run_account.return_value = DailyRunOutcome(True, "已回读日常与奖励")

        first = self.coordinator.run(ProcessingMode.MULTI)
        second = self.coordinator.run(ProcessingMode.MULTI)

        self.assertEqual([item.completed for item in first], [True, False, True])
        self.assertEqual([item.skipped for item in second], [True, False, True])
        self.assertEqual(self.login.switch_to.call_args_list, [
            call("a@example.com"), call("b@example.com"), call("c@example.com"), call("b@example.com"),
        ])
        self.assertEqual(self.login.restart_to_login.call_count, 2)
        self.assertTrue(self.history.succeeded("b@example.com", day=TODAY))
        self.assertIsNone(self.history.read("off@example.com", day=TODAY))

    def test_specified_inactive_account_is_explicitly_rerun_even_after_success(self):
        account = AccountRecord("a@example.com", False)
        self.store.load.return_value = AccountSnapshot((account,), False, 1, account.email)
        self.history.record(account.email, completed=True, day=TODAY)
        self.run_account.return_value = DailyRunOutcome(False, "任务仍未完成")

        results = self.coordinator.run(ProcessingMode.SPECIFIED)

        self.assertFalse(results[0].completed)
        self.assertFalse(results[0].skipped)
        self.login.switch_to.assert_called_once_with(account.email)
        recorded = self.history.read(account.email, day=TODAY)
        self.assertTrue(recorded.completed)
        self.assertFalse(recorded.last_attempt_completed)

    def test_visible_credential_page_stays_untouched(self):
        account = AccountRecord("a@example.com", True)
        self.store.load.return_value = AccountSnapshot((account,), False, 1)
        self.entry.return_value = LoginState.PASSWORD

        with self.assertRaisesRegex(AccountError, "请在游戏中人工登录"):
            self.coordinator.run(ProcessingMode.MULTI)

        self.login_factory.assert_not_called()
        self.run_account.assert_not_called()
        self.assertIsNone(self.history.read(account.email, day=TODAY))

    def test_bilibili_session_is_excluded_from_registered_account_modes(self):
        account = AccountRecord("a@example.com", True)
        self.store.load.return_value = AccountSnapshot((account,), False, 1, account.email)
        self.adb.current_activity.return_value = (
            "ActivityRecord{a1b2c3 u0 com.miHoYo.HSoDv2BiliBiliRelease/.MainActivity t20}"
        )

        for mode in (ProcessingMode.MULTI, ProcessingMode.SPECIFIED):
            with self.subTest(mode=mode), self.assertRaisesRegex(AccountError, "B 服.*当前登录"):
                self.coordinator.run(mode)

        self.login_factory.assert_not_called()
        self.run_account.assert_not_called()
        self.adb.start_package.assert_not_called()
        self.adb.restart_package.assert_not_called()
        self.adb.tap.assert_not_called()
        self.assertIsNone(self.history.read(account.email, day=TODAY))

    def test_switch_only_title_can_start_an_explicit_account_run_without_restart(self):
        account = AccountRecord("a@example.com", True)
        self.store.load.return_value = AccountSnapshot((account,), False, 1)
        self.entry.return_value = LoginState.UNKNOWN
        self.run_account.return_value = DailyRunOutcome(True, "已回读日常与奖励")

        with patch("bh2_assistant.processing.login_switch_entry_visible", return_value=True):
            results = self.coordinator.run(ProcessingMode.MULTI)

        self.login.restart_to_login.assert_not_called()
        self.login.switch_to.assert_called_once_with(account.email)
        self.assertTrue(results[0].completed)

    def test_expanded_selector_can_start_an_explicit_account_run_without_restart(self):
        account = AccountRecord("a@example.com", True)
        self.store.load.return_value = AccountSnapshot((account,), False, 1)
        self.entry.return_value = LoginState.EXPANDED
        self.run_account.return_value = DailyRunOutcome(True, "已回读日常与奖励")

        results = self.coordinator.run(ProcessingMode.MULTI)

        self.login.restart_to_login.assert_not_called()
        self.login.switch_to.assert_called_once_with(account.email)
        self.assertTrue(results[0].completed)
