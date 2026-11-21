"""The account-scoped 005 daily workflow shared by both processing modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .bonus import BonusAutomation
from .daily import AutomationBlocked, DailyAutomation, DailyPage, DailyTaskId, TaskStatus, daily_asset
from .redemption import redeem_reward


DAILY_TASKS = (
    DailyTaskId.FREE_GIFT,
    DailyTaskId.VOID,
    DailyTaskId.FAMILIAR_LOVE,
    DailyTaskId.EXPEDITION,
    DailyTaskId.RESONANCE,
    DailyTaskId.STAMINA_300,
)


@dataclass(frozen=True)
class DailyRunOutcome:
    completed: bool
    detail: str
    redemption_completed: bool = False


class DailyWorkflow:
    def __init__(
        self,
        automation: DailyAutomation,
        on_status: Callable[[DailyAutomation], None] | None = None,
        *,
        redemption_code: str | None = None,
    ):
        self.automation = automation
        self.on_status = on_status or (lambda _automation: None)
        self.redemption_code = redemption_code

    def _read(self, frame):
        snapshot = self.automation.read_presence_snapshot(frame)
        self.on_status(self.automation)
        return snapshot

    def _read_from_game(self):
        automation = self.automation
        frame = automation.adb.screenshot(automation.serial)
        if not automation.is_presence_page(frame):
            home = automation.normalize_to_home(frame)
            frame = automation.open_presence_from_home(home)
        return self._read(frame)

    def _execute(self, task: DailyTaskId, frame):
        automation = self.automation
        reference = automation.reference_dir
        if task == DailyTaskId.FREE_GIFT:
            return automation.complete_free_gift(
                frame, daily_asset(reference, "presence"), daily_asset(reference, "free_gift"),
            )
        if task == DailyTaskId.VOID:
            target = automation.open_presence_task(
                frame, task, ("世界这么大", "虚轴之庭"), {DailyPage.VOID_HOME},
            )
            return automation.complete_void_quick_battles(target, daily_asset(reference, "void_ready"))
        if task == DailyTaskId.FAMILIAR_LOVE:
            target = automation.open_presence_task(
                frame, task, ("火线救援", "使魔的爱"), {DailyPage.FAMILIAR_LOVE},
            )
            return automation.complete_familiar_love(
                target, daily_asset(reference, "presence"), daily_asset(reference, "void_ready"),
            )
        if task == DailyTaskId.EXPEDITION:
            return automation.complete_expedition(
                frame, daily_asset(reference, "expedition_reward"),
                daily_asset(reference, "expedition_departed"),
            )
        home = automation.normalize_to_home(frame)
        return automation.complete_resonance_refresh(home)

    def _run_stamina(self, snapshot):
        automation = self.automation
        task = DailyTaskId.STAMINA_300
        before = snapshot.stamina_progress.get(300)
        if before is None:
            automation.capture("BUG-stamina-progress-unreadable")
            raise AutomationBlocked("无法正向读取精益求精的累计体力，已停止刷图")

        # A resumed run may already have some progress. Prerequisite clears
        # during this run do not reduce the planned number of BONUS clears.
        remaining_runs = min(3, (300 - before + 99) // 100)
        bonus = BonusAutomation(automation, logger=automation.logger)
        retried_after_claim = False
        while remaining_runs > 0:
            automation.logger(f"精益求精：{before}/300，本轮还计划连续完成 {remaining_runs} 场双倍 BONUS")
            home = automation.normalize_to_home(snapshot.frame)
            activity = bonus.enter_activity_from_home(home)
            result = bonus.run(activity, target_runs=remaining_runs)
            remaining_runs -= result.successful_runs
            if result.stopped_for_ticket or result.failed_in_combat:
                reason = "双倍券不足" if result.stopped_for_ticket else "同一关连续战斗失败"
                automation.report.mark(task, TaskStatus.SKIPPED, reason)
                return self._read_from_game()

            snapshot = self._read_from_game()
            if snapshot.statuses[task] == TaskStatus.COMPLETED:
                return snapshot
            after = snapshot.stamina_progress.get(300)
            if result.stamina_spent and (after is None or after <= before):
                snapshot = self._read(snapshot.frame)
                if snapshot.statuses[task] == TaskStatus.COMPLETED:
                    return snapshot
                after = snapshot.stamina_progress.get(300)
                if after is None or after <= before:
                    automation.capture("BUG-stamina-progress-did-not-advance")
                    raise AutomationBlocked("已结算，但无法验证精益求精的累计体力增加")

            if not result.stopped_for_stamina:
                break
            if retried_after_claim and not result.stamina_spent:
                automation.report.mark(task, TaskStatus.SKIPPED, "领取存在感奖励后仍然体力不足")
                return snapshot

            stamina_reward = DailyTaskId.STAMINA_200
            verify_stamina_reward = stamina_reward in snapshot.claimable_tasks
            automation.logger("体力不足，回到存在感领取可用奖励，再核对剩余关卡能否出战")
            snapshot = self._read(automation.claim_available_presence_tasks(snapshot.frame))
            if verify_stamina_reward and stamina_reward in snapshot.claimable_tasks:
                automation.capture("BUG-stamina-200-reward-not-verified")
                raise AutomationBlocked("未能确认 200 体力任务奖励已领取")
            if snapshot.statuses[task] == TaskStatus.COMPLETED:
                return snapshot
            before = snapshot.stamina_progress.get(300)
            if before is None:
                automation.capture("BUG-stamina-progress-unreadable")
                raise AutomationBlocked("领奖后无法正向读取精益求精的累计体力")
            retried_after_claim = True

        automation.capture("BUG-stamina-goal-not-verified")
        raise AutomationBlocked("已达到本轮计划场数，但任务页未确认累计消耗 300 体力")

    def run(self, frame) -> DailyRunOutcome:
        automation = self.automation
        frame = automation.resume_presence_rewards(frame)
        redemption_completed = False
        if self.redemption_code:
            try:
                frame = redeem_reward(automation, frame, self.redemption_code)
                redemption_completed = automation.report.results[DailyTaskId.REDEMPTION].status == TaskStatus.COMPLETED
            finally:
                self.on_status(automation)
        try:
            guild = automation.complete_guild_reward(frame)
            frame = guild if automation.is_lobby(guild) else automation.return_home_via_top_nav(
                guild, "社团奖励后返回大厅",
            )
        finally:
            self.on_status(automation)
        if automation.is_presence_page(frame):
            snapshot = self._read(frame)
        else:
            home = frame if automation.is_lobby(frame) else automation.normalize_to_home(frame)
            if not automation.is_lobby(home):
                automation.capture("BUG-daily-entry-lobby")
                raise AutomationBlocked("账号进入后未能确认大厅")
            snapshot = self._read(automation.open_presence_from_home(home))
        for task in DAILY_TASKS[:-1]:
            if snapshot.statuses[task] != TaskStatus.PENDING:
                automation.logger(f"{task.value}：{snapshot.statuses[task].value}")
                continue
            try:
                self._execute(task, snapshot.frame)
            except AutomationBlocked:
                if automation.report.results[task].status != TaskStatus.SKIPPED:
                    raise
            snapshot = self._read_from_game()
            if snapshot.statuses[task] == TaskStatus.PENDING:
                automation.capture("BUG-daily-task-not-verified")
                raise AutomationBlocked(f"{task.value}：执行后任务面板仍显示未完成")
        if snapshot.statuses[DailyTaskId.STAMINA_300] == TaskStatus.PENDING:
            snapshot = self._run_stamina(snapshot)

        presence = automation.claim_available_presence_tasks(snapshot.frame)
        final = self._read(presence)
        expedition_skipped = (
            automation.report.expedition_first_card_running
            and final.statuses[DailyTaskId.EXPEDITION] == TaskStatus.SKIPPED
        )
        pending = []
        for task in DAILY_TASKS:
            status = final.statuses[task]
            if status == TaskStatus.COMPLETED or (task == DailyTaskId.EXPEDITION and expedition_skipped):
                continue
            details = [status.value]
            if task == DailyTaskId.STAMINA_300 and 300 in final.stamina_progress:
                details.append(f"{final.stamina_progress[300]}/300")
            if status == TaskStatus.SKIPPED:
                details.append(automation.report.results[task].detail)
            pending.append(f"{task.value}（{'，'.join(details)}）")
        if final.claimable_tasks:
            pending.append("仍有可领取任务奖励")
        if not pending and not automation.presence_milestones_completed(final.frame):
            pending.append("未核实 150 存在感里程碑全部领取")
        automation.capture("daily-final-presence")
        home = automation.normalize_to_home(final.frame)
        if not automation.is_lobby(home):
            automation.capture("BUG-daily-exit-lobby")
            raise AutomationBlocked("日常任务收尾后未能确认返回大厅")
        if pending:
            return DailyRunOutcome(False, "已领取可领取奖励并返回大厅；未完成：" + "、".join(pending), redemption_completed)
        if expedition_skipped:
            return DailyRunOutcome(True, "已回读其他日常及可领取奖励并返回大厅；使魔探险首条正在倒计时，已跳过", redemption_completed)
        return DailyRunOutcome(True, "六项日常及可领取奖励已回读，已返回大厅", redemption_completed)
