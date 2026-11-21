from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

from bh2_assistant.bonus import BonusRunResult
from bh2_assistant.daily import DailyPage, DailyReport, DailyTaskId, TaskStatus
from bh2_assistant.workflow import DAILY_TASKS, DailyWorkflow


class DailyWorkflowTests(TestCase):
    def setUp(self):
        self.automation = Mock()
        self.automation.resume_presence_rewards.side_effect = lambda frame: frame
        self.automation.is_lobby.return_value = True
        self.automation.presence_milestones_completed.return_value = True
        self.automation.recognize.return_value = [SimpleNamespace(state=DailyPage.PRESENCE)]
        self.workflow = DailyWorkflow(self.automation)

    @staticmethod
    def snapshot(pending=(), progress=None, claimable=()):
        return SimpleNamespace(
            frame=object(),
            statuses={
                task: TaskStatus.PENDING if task in pending else TaskStatus.COMPLETED
                for task in DAILY_TASKS
            },
            stamina_progress={} if progress is None else {300: progress},
            claimable_tasks=frozenset(claimable),
        )

    def test_tasks_execute_in_document_order_and_already_done_tasks_are_skipped(self):
        remaining = list(DAILY_TASKS[:-1])
        remaining.remove(DailyTaskId.FAMILIAR_LOVE)
        self.automation.read_presence_snapshot.side_effect = [
            *(self.snapshot(remaining[i:]) for i in range(len(remaining))),
            self.snapshot(),
            self.snapshot(),
        ]
        self.workflow._execute = Mock()

        outcome = self.workflow.run(object())

        self.assertTrue(outcome.completed)
        self.assertEqual(
            [call.args[0] for call in self.workflow._execute.call_args_list], remaining,
        )
        self.automation.claim_available_presence_tasks.assert_called_once()
        self.automation.complete_guild_reward.assert_called_once()

    @patch("bh2_assistant.workflow.redeem_reward")
    def test_redemption_runs_before_guild_and_presence(self, redeem):
        frame, lobby = object(), object()
        redeem.return_value = lobby
        self.automation.report = DailyReport()
        self.automation.report.mark(DailyTaskId.REDEMPTION, TaskStatus.COMPLETED, "已兑换")
        self.automation.read_presence_snapshot.return_value = self.snapshot()

        outcome = DailyWorkflow(self.automation, redemption_code="AB123").run(frame)

        redeem.assert_called_once_with(self.automation, frame, "AB123")
        self.automation.complete_guild_reward.assert_called_once_with(lobby)
        self.assertTrue(outcome.completed and outcome.redemption_completed)

    @patch("bh2_assistant.workflow.BonusAutomation")
    def test_stamina_keeps_prerequisites_and_three_bonus_clears_in_one_visit(self, bonus_factory):
        stamina = DailyTaskId.STAMINA_300
        bonus = bonus_factory.return_value
        bonus.run.return_value = BonusRunResult(
            successful_runs=3, stamina_spent=350, settled_stage="BONUS",
        )
        events = []

        def read(frame):
            events.append("读任务页")
            return next(snapshots)

        def fight(*_args, **_kwargs):
            events.append("连续挑战")
            return bonus.run.return_value

        snapshots = iter((self.snapshot([stamina], 30), self.snapshot(progress=300), self.snapshot(progress=300)))
        self.automation.read_presence_snapshot.side_effect = read
        bonus.run.side_effect = fight

        outcome = self.workflow.run(object())

        self.assertTrue(outcome.completed)
        bonus_factory.assert_called_once()
        bonus.enter_activity_from_home.assert_called_once()
        bonus.run.assert_called_once_with(bonus.enter_activity_from_home.return_value, target_runs=3)
        self.assertEqual(events, ["读任务页", "连续挑战", "读任务页", "读任务页"])
        self.automation.claim_available_presence_tasks.assert_called_once()

    @patch("bh2_assistant.workflow.BonusAutomation")
    def test_stamina_resumes_with_only_the_bonus_clears_still_needed(self, bonus_factory):
        stamina = DailyTaskId.STAMINA_300
        bonus = bonus_factory.return_value
        bonus.run.return_value = BonusRunResult(1, 100, settled_stage="BONUS")
        self.automation.read_presence_snapshot.side_effect = [
            self.snapshot([stamina], 205), self.snapshot(progress=300), self.snapshot(progress=300),
        ]

        outcome = self.workflow.run(object())

        self.assertTrue(outcome.completed)
        bonus.run.assert_called_once_with(bonus.enter_activity_from_home.return_value, target_runs=1)

    def test_report_does_not_call_unfinished_claims_a_success(self):
        final = self.snapshot(claimable=[DailyTaskId.FREE_GIFT])
        self.automation.read_presence_snapshot.side_effect = [self.snapshot(), final]
        outcome = self.workflow.run(object())
        self.assertFalse(outcome.completed)
        self.assertIn("可领取", outcome.detail)

    def test_running_expedition_does_not_block_later_tasks_or_the_final_outcome(self):
        expedition = DailyTaskId.EXPEDITION
        resonance = DailyTaskId.RESONANCE
        self.automation.report = DailyReport()
        remaining = self.snapshot([resonance])
        final = self.snapshot()
        for snapshot in (remaining, final):
            snapshot.statuses[expedition] = TaskStatus.SKIPPED
        self.automation.read_presence_snapshot.side_effect = [
            self.snapshot([expedition, resonance]), remaining, final, final,
        ]

        def execute(task, _frame):
            if task == expedition:
                self.automation.report.expedition_first_card_running = True
                self.automation.report.mark(expedition, TaskStatus.SKIPPED, "首条探险正在倒计时")

        self.workflow._execute = Mock(side_effect=execute)

        outcome = self.workflow.run(object())

        self.assertTrue(outcome.completed)
        self.assertEqual([call.args[0] for call in self.workflow._execute.call_args_list], [expedition, resonance])
        self.assertIs(self.automation.report.results[expedition].status, TaskStatus.SKIPPED)
        self.automation.presence_milestones_completed.assert_called_once()

    @patch("bh2_assistant.workflow.BonusAutomation")
    def test_stamina_claims_the_200_reward_after_an_insufficient_stamina_stop(self, bonus_factory):
        stamina = DailyTaskId.STAMINA_300
        reward = DailyTaskId.STAMINA_200
        bonus = bonus_factory.return_value
        events = []
        results = iter((BonusRunResult(2, 200, stopped_for_stamina=True, settled_stage="BONUS"),
                        BonusRunResult(1, 100, settled_stage="BONUS")))

        def fight(_activity, *, target_runs):
            events.append(f"挑战 {target_runs} 次")
            return next(results)

        def claim(frame):
            events.append("领奖")
            return frame

        bonus.run.side_effect = fight
        self.automation.claim_available_presence_tasks.side_effect = claim
        insufficient = self.snapshot([stamina], 200, claimable=[reward])
        completed = self.snapshot(progress=300)
        self.automation.read_presence_snapshot.side_effect = [
            self.snapshot([stamina], 0),
            insufficient,
            self.snapshot([stamina], 200),
            completed,
            self.snapshot(progress=300),
        ]

        outcome = self.workflow.run(object())

        self.assertTrue(outcome.completed)
        bonus_factory.assert_called_once()
        self.assertEqual(events, ["挑战 3 次", "领奖", "挑战 1 次", "领奖"])
        self.assertEqual(self.automation.claim_available_presence_tasks.call_args_list, [
            call(insufficient.frame), call(completed.frame),
        ])

    @patch("bh2_assistant.workflow.BonusAutomation")
    def test_stamina_prerequisites_do_not_count_and_unfunded_retry_stops(self, bonus_factory):
        stamina = DailyTaskId.STAMINA_300
        bonus = bonus_factory.return_value
        bonus.run.side_effect = [
            BonusRunResult(0, 50, stopped_for_stamina=True, settled_stage="1-2"),
            BonusRunResult(0, 0, stopped_for_stamina=True),
        ]
        self.automation.report = DailyReport()
        initial = self.snapshot([stamina], 0)
        pending = self.snapshot([stamina], 50)
        self.workflow._read_from_game = Mock(return_value=pending)
        self.automation.read_presence_snapshot.return_value = pending

        result = self.workflow._run_stamina(initial)

        self.assertEqual(result.stamina_progress[300], 50)
        self.assertEqual(bonus.run.call_args_list, [
            call(bonus.enter_activity_from_home.return_value, target_runs=3),
            call(bonus.enter_activity_from_home.return_value, target_runs=3),
        ])
        self.automation.claim_available_presence_tasks.assert_called_once_with(pending.frame)
        self.assertEqual(self.automation.report.results[stamina].status, TaskStatus.SKIPPED)

    def test_report_requires_verified_milestones_after_all_tasks(self):
        self.automation.presence_milestones_completed.return_value = False
        self.automation.read_presence_snapshot.return_value = self.snapshot()

        outcome = self.workflow.run(object())

        self.assertFalse(outcome.completed)
        self.assertIn("里程碑", outcome.detail)

    def test_partial_outcome_keeps_stamina_progress_and_business_reason(self):
        snapshot = self.snapshot(progress=130)
        snapshot.statuses[DailyTaskId.STAMINA_300] = TaskStatus.SKIPPED
        self.automation.report = DailyReport()
        self.automation.report.mark(DailyTaskId.STAMINA_300, TaskStatus.SKIPPED, "体力不足")
        self.automation.read_presence_snapshot.return_value = snapshot

        outcome = self.workflow.run(object())

        self.assertFalse(outcome.completed)
        self.assertIn("130/300", outcome.detail)
        self.assertIn("体力不足", outcome.detail)
