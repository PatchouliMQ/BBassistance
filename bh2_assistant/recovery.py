from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

import cv2
import numpy as np

from .adb import AdbClient, AdbError
from .screen import content_bounds, content_crop


GAME_PACKAGE = "com.miHoYo.HSoDv2Original"
BILIBILI_GAME_PACKAGE = "com.miHoYo.HSoDv2BiliBiliRelease"


@dataclass(frozen=True)
class RecoveryResult:
    package: str
    activity: str
    elapsed_seconds: float
    resumed_to_ui: bool


def game_ui_visible(frame: np.ndarray) -> bool:
    """Recognize the profile/top-navigation area after login completes."""

    # The title/login surface also contains a dark top-right account control
    # and may contain a cyan X in the account-information dialog.  It must be
    # excluded before the broader post-login/navigation heuristics; otherwise
    # the login page can be handed to the lobby popup closer.
    if login_account_switch_visible(frame):
        return False

    content = content_crop(frame)
    height, width = content.shape[:2]
    navigation = content[
        0 : round(height * 0.16),
        round(width * 0.43) : round(width * 0.98),
    ]
    hsv = cv2.cvtColor(navigation, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 180)).mean()
    edges = cv2.Canny(navigation, 80, 160).mean() / 255.0
    # A partially rendered title page can have plenty of white text and edges
    # in this broad band, but only in the account-switch control at the far
    # right. A real in-game page exposes several of the six navigation slots.
    visible_slots = 0
    for slot in np.array_split(navigation, 6, axis=1):
        slot_hsv = cv2.cvtColor(slot, cv2.COLOR_BGR2HSV)
        slot_white = ((slot_hsv[:, :, 1] <= 60) & (slot_hsv[:, :, 2] >= 180)).mean()
        slot_edges = cv2.Canny(slot, 80, 160).mean() / 255.0
        if slot_white >= 0.045 and slot_edges >= 0.035:
            visible_slots += 1
    return bool(white >= 0.075 and edges >= 0.055 and visible_slots >= 4)


def post_login_announcement_visible(frame: np.ndarray) -> bool:
    """Detect the large cyan close control on the post-login announcement."""

    # Login is a hard no-click state. Its account control occupies nearly the
    # same upper-right area as an announcement close control.
    if login_account_switch_visible(frame):
        return False

    content = content_crop(frame)
    height, width = content.shape[:2]
    region = content[
        round(height * 0.03) : round(height * 0.22),
        round(width * 0.84) : round(width * 0.99),
    ]
    if region.size == 0:
        return False
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 80)
        & (hsv[:, :, 0] <= 115)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 100)
    ).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        _x, _y, w, h = cv2.boundingRect(contour)
        if (
            w >= round(width * 0.075)
            and h >= round(height * 0.065)
            and 1.2 <= w / max(h, 1) <= 2.8
            and cv2.contourArea(contour) >= w * h * 0.55
        ):
            return True
    return False


def login_account_switch_visible(frame: np.ndarray) -> bool:
    """Detect the title/login surface by its compact top-right account control."""

    content = content_crop(frame)
    height, width = content.shape[:2]
    region = content[0 : round(height * 0.17), round(width * 0.68) : round(width * 0.98)]
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    dark = (hsv[:, :, 2] <= 80).mean()
    white = ((hsv[:, :, 1] <= 65) & (hsv[:, :, 2] >= 175)).mean()
    edges = cv2.Canny(region, 70, 150).mean() / 255.0
    # Edge density decreases as the same UI is rendered at higher native
    # resolutions (notably MuMu 1920x1080), hence the deliberately low floor.
    return bool(dark >= 0.18 and white >= 0.025 and 0.025 <= edges <= 0.105)


def startup_loading_visible(frame: np.ndarray) -> bool:
    """Detect the explicit white miHoYo startup/resource-loading screens.

    A merely unchanged frame is intentionally *not* a loading or stuck signal.
    """

    content = content_crop(frame)
    hsv = cv2.cvtColor(content, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] <= 45) & (hsv[:, :, 2] >= 205)).mean()
    height, width = hsv.shape[:2]
    centre = hsv[
        round(height * 0.25) : round(height * 0.75),
        round(width * 0.25) : round(width * 0.75),
    ]
    cyan_logo = (
        (centre[:, :, 0] >= 75)
        & (centre[:, :, 0] <= 115)
        & (centre[:, :, 1] >= 80)
        & (centre[:, :, 2] >= 100)
    ).mean()
    return bool(white >= 0.90 and cyan_logo >= 0.015)


class GameRecovery:
    """Bounded game restart used after a confirmed no-response condition."""

    def __init__(
        self,
        adb: AdbClient,
        serial: str,
        package: str = GAME_PACKAGE,
        logger: Callable[[str], None] | None = None,
    ):
        self.adb = adb
        self.serial = serial
        self.package = package
        self.logger = logger or (lambda _message: None)

    def restart(
        self,
        timeout_seconds: float = 90.0,
        resume_login: bool = True,
        reason: str = "确认游戏无响应",
    ) -> RecoveryResult:
        started = time.monotonic()
        self.logger(f"{reason}，开始关闭并重新启动游戏")
        self.adb.restart_package(self.serial, self.package)

        deadline = time.monotonic() + timeout_seconds
        last_activity = ""
        loading_since: float | None = None
        while time.monotonic() < deadline:
            time.sleep(1.0)
            try:
                last_activity = self.adb.current_activity(self.serial)
                if self.package in last_activity:
                    frame = self.adb.screenshot(self.serial)
                    if resume_login:
                        frame = self._resume_login(frame, deadline)
                    elif not login_account_switch_visible(frame):
                        if startup_loading_visible(frame):
                            loading_since = loading_since or time.monotonic()
                            if time.monotonic() - loading_since > 10.0:
                                raise AdbError("游戏启动加载已连续超过 10 秒，疑似网络异常，请检查网络后重试")
                        else:
                            loading_since = None
                        # The Android activity becomes current several seconds
                        # before the game title surface replaces the launcher.
                        # Do not report recovery until account selection is
                        # actually visible and safe to operate.
                        continue
                    elapsed = time.monotonic() - started
                    self.logger(f"游戏已重新启动并恢复到可交互界面，用时 {elapsed:.1f} 秒")
                    return RecoveryResult(self.package, last_activity, elapsed, game_ui_visible(frame))
            except AdbError as exc:
                # This is a semantic loading/network failure, not a transient
                # ADB transport failure.  Preserve the precise diagnosis and
                # stop instead of reconnecting until the generic 90 s timeout.
                if "启动加载已连续超过" in str(exc):
                    raise
                if ":" in self.serial:
                    self.adb.ensure_connected(self.serial, attempts=2, delay_seconds=1.0)

        raise AdbError(
            f"游戏重启后 {timeout_seconds:g} 秒内未恢复；最后 Activity: {last_activity or 'unknown'}"
        )

    def _resume_login(self, frame: np.ndarray, deadline: float) -> np.ndarray:
        next_tap = 0.0
        loading_since: float | None = None
        while time.monotonic() < deadline:
            if game_ui_visible(frame):
                return frame
            now = time.monotonic()
            if startup_loading_visible(frame):
                loading_since = loading_since or now
                if now - loading_since > 10.0:
                    raise AdbError("游戏启动加载已连续超过 10 秒，疑似网络异常，请检查网络后重试")
            else:
                loading_since = None
            if now >= next_tap and login_account_switch_visible(frame):
                point = content_bounds(frame).point(0.50, 0.93)
                self.adb.tap(self.serial, *point)
                self.logger("已点击启动页继续，等待账号界面恢复")
                next_tap = now + 4.0
            time.sleep(1.0)
            frame = self.adb.screenshot(self.serial)
        raise AdbError("游戏已启动，但登录界面在超时前没有恢复")
