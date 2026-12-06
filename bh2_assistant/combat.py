from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import ctypes
from ctypes import wintypes
import os
import time
from typing import Callable

import cv2
import numpy as np

from .adb import AdbClient
from .screen import content_bounds, content_crop


class CombatObservation(str, Enum):
    CONTINUE = "continue"
    SUCCESS = "success"
    FAILED = "failed"
    STOP = "stop"


@dataclass(frozen=True)
class CombatConfig:
    move_window_seconds: float = 2.8
    observation_buffer_seconds: float = 1.0
    max_cycles: int = 30
    max_attempts: int = 2


@dataclass(frozen=True)
class CombatRunResult:
    observation: CombatObservation
    cycles: int
    elapsed_seconds: float


def battle_hud_visible(frame: np.ndarray) -> bool:
    """Detect the pink HP bar and blue pause control used during live combat."""

    content = content_crop(frame)
    height, width = content.shape[:2]
    top = content[: round(height * 0.105)]
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    pink = (
        (hsv[:, :, 0] >= 155)
        & (hsv[:, :, 0] <= 179)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 140)
    ).mean()
    pause = content[
        0 : round(height * 0.095),
        round(width * 0.920) : width,
    ]
    pause_hsv = cv2.cvtColor(pause, cv2.COLOR_BGR2HSV)
    blue = (
        (pause_hsv[:, :, 0] >= 85)
        & (pause_hsv[:, :, 0] <= 115)
        & (pause_hsv[:, :, 1] >= 80)
        & (pause_hsv[:, :, 2] >= 140)
    ).mean()
    return bool(pink >= 0.035 and blue >= 0.08)


def restart_dialog_visible(frame: np.ndarray) -> bool:
    """Detect the centered white restart dialog without relying on OCR."""

    content = content_crop(frame)
    height, width = content.shape[:2]
    dialog = content[
        round(height * 0.195) : round(height * 0.705),
        round(width * 0.255) : round(width * 0.745),
    ]
    hsv = cv2.cvtColor(dialog, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] <= 45) & (hsv[:, :, 2] >= 205)).mean()
    orange = (
        (hsv[:, :, 0] >= 8)
        & (hsv[:, :, 0] <= 28)
        & (hsv[:, :, 1] >= 130)
        & (hsv[:, :, 2] >= 180)
    ).mean()
    blue = (
        (hsv[:, :, 0] >= 85)
        & (hsv[:, :, 0] <= 115)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 140)
    ).mean()
    return bool(white >= 0.35 and orange >= 0.008 and blue >= 0.035)


def combat_result_visible(frame: np.ndarray) -> bool:
    """Detect the dark battle-settlement overlay and its S-rank statistics."""

    content = content_crop(frame)
    height, width = content.shape[:2]
    hsv = cv2.cvtColor(content, cv2.COLOR_BGR2HSV)

    statistics = hsv[
        round(height * 0.18) : round(height * 0.37),
        round(width * 0.48) : round(width * 0.75),
    ]
    rank = hsv[
        round(height * 0.18) : round(height * 0.42),
        round(width * 0.75) : round(width * 0.95),
    ]
    overlay = hsv[
        round(height * 0.15) : round(height * 0.75),
        round(width * 0.42) : round(width * 0.92),
    ]
    confirm = hsv[
        round(height * 0.78) : round(height * 0.91),
        round(width * 0.55) : round(width * 0.76),
    ]

    cyan = (
        (statistics[:, :, 0] >= 85)
        & (statistics[:, :, 0] <= 115)
        & (statistics[:, :, 1] >= 80)
        & (statistics[:, :, 2] >= 140)
    ).mean()
    gold = (
        (rank[:, :, 0] >= 15)
        & (rank[:, :, 0] <= 38)
        & (rank[:, :, 1] >= 100)
        & (rank[:, :, 2] >= 120)
    ).mean()
    dark = (overlay[:, :, 2] <= 75).mean()
    white = ((confirm[:, :, 1] <= 50) & (confirm[:, :, 2] >= 180)).mean()
    return bool(dark >= 0.68 and cyan >= 0.010 and gold >= 0.035 and white >= 0.025)


def observe_combat_frame(frame: np.ndarray) -> CombatObservation:
    if restart_dialog_visible(frame):
        return CombatObservation.FAILED
    if combat_result_visible(frame):
        return CombatObservation.SUCCESS
    if battle_hud_visible(frame):
        return CombatObservation.CONTINUE
    return CombatObservation.STOP


class CombatController:
    """Move right in bursts, pausing between gestures to observe the game."""

    def __init__(
        self,
        adb: AdbClient,
        serial: str,
        config: CombatConfig | None = None,
        logger: Callable[[str], None] | None = None,
    ):
        self.adb = adb
        self.serial = serial
        self.config = config or CombatConfig()
        self.logger = logger or (lambda _message: None)

    def run(
        self,
        observe: Callable[[int], CombatObservation],
    ) -> CombatRunResult:
        started = time.monotonic()
        cycles = 0
        observation = CombatObservation.CONTINUE

        host_keyboard = type(self.adb) is AdbClient and self._focus_mumu_window()
        if not host_keyboard:
            self.adb.raise_if_cancelled()
            frame = self.adb.screenshot(self.serial)
            if not battle_hud_visible(frame):
                return CombatRunResult(CombatObservation.STOP, 0, time.monotonic() - started)
            bounds = content_bounds(frame)
            joystick_start = bounds.point(0.132, 0.775)
            joystick_right = bounds.point(0.205, 0.775)
            duration_ms = round(self.config.move_window_seconds * 1000)
            self.logger("战斗控制使用屏幕摇杆向右移动")

        for cycles in range(1, self.config.max_cycles + 1):
            self.adb.raise_if_cancelled()
            if host_keyboard:
                try:
                    self._host_key(0x44, True)  # D
                    time.sleep(self.config.move_window_seconds)
                finally:
                    self._host_key(0x44, False)
            else:
                self.adb.swipe(self.serial, *joystick_start, *joystick_right, duration_ms)

            # A held key can accidentally turn the activity page after a clear.
            time.sleep(self.config.observation_buffer_seconds)
            observation = observe(cycles)
            self.logger(f"战斗控制第 {cycles} 周期：{observation.value}")
            if observation is not CombatObservation.CONTINUE:
                break

        return CombatRunResult(observation, cycles, time.monotonic() - started)

    @staticmethod
    def _host_key(vk_code: int, pressed: bool) -> None:
        """Inject a physical-style scan-code event into the foreground MuMu.

        MuMu's keyboard-mapping layer ignored the legacy ``keybd_event``
        virtual-key injection even while its top-level window was foreground.
        ``SendInput`` with hardware scan codes follows the same path as normal
        keyboard input and preserves independent key-down/key-up control.
        """

        if os.name != "nt":
            return

        user32 = ctypes.windll.user32
        # D uses its Set-1 scan code; other callers use the Win32 mapping.
        scan_code = 0x20 if vk_code == 0x44 else int(user32.MapVirtualKeyW(vk_code, 0))
        if not scan_code:
            raise OSError(f"无法把虚拟键 0x{vk_code:02X} 转换为扫描码")

        # INPUT is a tagged union.  Even though we only submit KEYBDINPUT,
        # cbSize must describe the *full* Win32 INPUT structure; defining a
        # one-member union makes it 32 bytes on x64 instead of the required
        # 40 bytes and SendInput fails with ERROR_INVALID_PARAMETER (87).
        ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else wintypes.DWORD

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = (
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            )

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = (
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            )

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = (
                ("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD),
            )

        class INPUT_UNION(ctypes.Union):
            _fields_ = (
                ("mi", MOUSEINPUT),
                ("ki", KEYBDINPUT),
                ("hi", HARDWAREINPUT),
            )

        class INPUT(ctypes.Structure):
            _anonymous_ = ("value",)
            _fields_ = (("type", wintypes.DWORD), ("value", INPUT_UNION))

        KEYEVENTF_KEYUP = 0x0002
        KEYEVENTF_SCANCODE = 0x0008
        flags = KEYEVENTF_SCANCODE | (0 if pressed else KEYEVENTF_KEYUP)
        event = INPUT(type=1, value=INPUT_UNION(ki=KEYBDINPUT(0, scan_code, flags, 0, 0)))
        user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
        user32.SendInput.restype = wintypes.UINT
        sent = int(user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT)))
        if sent != 1:
            raise ctypes.WinError()

    @staticmethod
    def _focus_mumu_window() -> bool:
        """Focus MuMu so its keyboard mapping receives host keys."""

        if os.name != "nt":
            return False
        user32 = ctypes.windll.user32
        found: list[int] = []
        callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        @callback_type
        def callback(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            title = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title, length + 1)
            if "MuMu安卓设备" in title.value:
                found.append(int(hwnd))
            return True

        user32.EnumWindows(callback, 0)
        if len(found) != 1:
            return False
        user32.ShowWindow(found[0], 9)
        user32.SetForegroundWindow(found[0])
        time.sleep(0.25)
        user32.GetForegroundWindow.restype = wintypes.HWND
        return user32.GetForegroundWindow() == found[0]
