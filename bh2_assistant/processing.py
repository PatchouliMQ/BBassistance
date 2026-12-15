from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np

from .accounts import (
    AccountError,
    AccountRecord,
    AccountSnapshot,
    AccountStore,
    LoginAccountAutomation,
)
from .adb import AdbCancelled, AdbClient, activity_package
from .entry import LoginState, login_state, login_switch_entry_visible
from .processing_history import ProcessingHistory, game_day
from .recovery import BILIBILI_GAME_PACKAGE
from .workflow import DailyRunOutcome


class ProcessingMode(str, Enum):
    CURRENT = "单账号 · 当前登录"
    MULTI = "多账号处理"
    SPECIFIED = "单账号 · 指定账号"


def resolve_processing_accounts(
    snapshot: AccountSnapshot,
    mode: ProcessingMode | str,
) -> tuple[AccountRecord, ...]:
    """Resolve batch members or the explicitly selected account."""

    selected_mode = ProcessingMode(mode)
    if selected_mode is ProcessingMode.CURRENT:
        raise AccountError("当前账号模式直接使用已登录会话")
    if selected_mode is ProcessingMode.MULTI:
        targets = snapshot.activated_accounts
        if not targets:
            raise AccountError("多账号处理没有可用的 activated 账号")
        return targets

    if not snapshot.selected_email:
        raise AccountError("指定账号处理尚未在账号管理页选择目标账号")
    target = next(
        (item for item in snapshot.accounts if item.email == snapshot.selected_email),
        None,
    )
    if target is None:
        raise AccountError("指定处理账号已经不在账号列表中")
    return (target,)


@dataclass(frozen=True)
class AccountRunResult:
    email: str
    completed: bool
    detail: str
    skipped: bool = False


class AccountDailyCoordinator:
    """Switch to every resolved account and run one isolated daily workflow."""

    def __init__(
        self,
        adb: AdbClient,
        serial: str,
        store: AccountStore,
        artifact_root: Path,
        run_account: Callable[[str, np.ndarray, Path], DailyRunOutcome],
        logger: Callable[[str], None] | None = None,
        *,
        history: ProcessingHistory | None,
        redemption_history: ProcessingHistory | None = None,
    ):
        self.adb = adb
        self.serial = serial
        self.store = store
        self.artifact_root = Path(artifact_root)
        self.run_account = run_account
        self.logger = logger or (lambda _message: None)
        self.history = history
        self.redemption_history = redemption_history

    def run(self, mode: ProcessingMode | str) -> tuple[AccountRunResult, ...]:
        """Check today's records before switching accounts in registry order."""

        snapshot = self.store.load()
        if not snapshot.accounts:
            raise AccountError("账号管理为空，请先登记账号")

        selected_mode = ProcessingMode(mode)
        targets = resolve_processing_accounts(snapshot, selected_mode)
        checked_day = game_day()
        def succeeded(account, day):
            return self.history is not None and self.history.succeeded(account.email, day=day) and (
                self.redemption_history is None or self.redemption_history.succeeded(account.email, day=day)
            )

        done_today = {
            account.email for account in targets
            if selected_mode is ProcessingMode.MULTI and succeeded(account, checked_day)
        }
        results: list[AccountRunResult] = []
        attempted = False
        for index, account in enumerate(targets, start=1):
            attempt_day = game_day()
            if selected_mode is ProcessingMode.MULTI:
                completed_today = account.email in done_today if attempt_day == checked_day else (
                    succeeded(account, attempt_day)
                )
                if completed_today:
                    detail = f"{attempt_day.isoformat()} 游戏日已处理成功"
                    self.logger(f"[{index}/{len(targets)}] 跳过账号：{account.masked_email}，{detail}")
                    results.append(AccountRunResult(account.email, True, detail, skipped=True))
                    continue

            self.adb.raise_if_cancelled()
            entry = LoginState.UNKNOWN
            if not attempted:
                if activity_package(self.adb.current_activity(self.serial)) == BILIBILI_GAME_PACKAGE:
                    raise AccountError("B 服仅支持单账号 · 当前登录。处理已登记的账号时，请先切换到官服")
                frame = self.adb.screenshot(self.serial)
                entry = login_state(frame)
                if entry is LoginState.UNKNOWN and login_switch_entry_visible(frame):
                    entry = LoginState.SWITCH_ONLY
            if entry in (LoginState.PHONE, LoginState.PASSWORD, LoginState.EXPIRED):
                raise AccountError(f"{entry.value}，请在游戏中人工登录")
            login = LoginAccountAutomation(
                self.adb,
                self.serial,
                self.store,
                self.artifact_root / f"account-{index:02d}-login",
                logger=self.logger,
            )
            try:
                if entry not in (
                    LoginState.READY, LoginState.SWITCH_ONLY, LoginState.SINGLE,
                    LoginState.MULTIPLE, LoginState.EXPANDED,
                ):
                    login.restart_to_login()
                self.logger(f"[{index}/{len(targets)}] 切换账号：{account.masked_email}")
                home = login.switch_to(account.email)
                account_dir = self.artifact_root / f"account-{index:02d}"
                outcome = self.run_account(account.email, home, account_dir)
            except AdbCancelled:
                raise
            except Exception as exc:
                outcome = DailyRunOutcome(False, str(exc))
            attempted = True
            if self.history is not None:
                self.history.record(account.email, completed=outcome.completed, day=attempt_day)
            if self.redemption_history is not None and outcome.redemption_completed:
                self.redemption_history.record(account.email, completed=True, day=attempt_day)
            results.append(AccountRunResult(account.email, outcome.completed, outcome.detail))
            marker = "成功" if outcome.completed else "未完成"
            if self.history is None:
                self.logger(f"团本{marker}：{account.masked_email}，{outcome.detail}")
            else:
                self.logger(f"账号处理{marker}：{account.masked_email}，已记录 {attempt_day.isoformat()} 游戏日。{outcome.detail}")
        return tuple(results)
