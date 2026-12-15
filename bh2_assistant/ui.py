from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from . import __version__
from .adb import AdbCancelled, AdbClient, AdbError
from .accounts import AccountError, AccountStore, LoginAccountAutomation, mask_email
from .bonus import BonusAutomation
from .daily import (
    AutomationBlocked,
    DailyAutomation,
    DailyPage,
    DailyTaskId,
    TaskStatus,
    daily_asset,
)
from .entry import EntryFrame, LoginState, NAV_REFERENCE, POPUP_DIR, login_state, login_switch_entry_visible
from .models import GameState, Recognition, SUGGESTED_ACTIONS
from .paths import APP_ROOT, CAPTURE_ROOT as REFERENCE_ROOT, PROJECT_ROOT as ROOT_DIR
from .processing import (
    AccountDailyCoordinator,
    AccountRunResult,
    ProcessingMode,
    resolve_processing_accounts,
)
from .processing_history import ProcessingHistory, ProcessingHistoryError, game_day
from .raid_combat import RAID_TAIL_WAIT_CHOICES, RAID_TAIL_WAIT_DEFAULT
from .recovery import GameRecovery
from .redemption_settings import RedemptionSettings, redemption_enabled_by_default
from .scheduled_start import SCHEDULED_MODES, ScheduledStart, ScheduledStartSettings
from .screen import content_bounds, content_crop
from .vision import ReferenceRecognizer
from .workflow import DAILY_TASKS, DailyRunOutcome, DailyWorkflow


AUTO_REFRESH_INTERVAL_MS = 3000
SCHEDULE_CHECK_INTERVAL_MS = 1000
APP_VERSION = f"v{__version__}"
REFERENCE_SETUP_MESSAGE = (
    f"请把识别模板放在 {REFERENCE_ROOT}，或设置 B2_CAPTURE_ROOT 后重新启动。"
)

TASK_HANDLERS = {
    DailyTaskId.FREE_GIFT: ("零时馈礼", "run_free_gift"),
    DailyTaskId.VOID: ("虚轴之庭", "run_void"),
    DailyTaskId.FAMILIAR_LOVE: ("使魔的爱", "run_familiar_love"),
    DailyTaskId.EXPEDITION: ("使魔探险", "run_expedition"),
    DailyTaskId.RESONANCE: ("共鸣屋刷新", "run_resonance"),
    DailyTaskId.GUILD_REWARD: ("领取社团每日贡献度奖励", "run_guild_reward"),
    DailyTaskId.STAMINA_180: ("累计消耗 180 体力（如有）", "run_stamina"),
    DailyTaskId.STAMINA_200: ("累计消耗 200 体力", "run_stamina"),
    DailyTaskId.STAMINA_300: ("精益求精 · 300 体力", "run_stamina"),
}

TASK_GLYPHS = {
    TaskStatus.PENDING: ("○", "#8299ad"),
    TaskStatus.IN_PROGRESS: ("◉", "#59d7ff"),
    TaskStatus.COMPLETED: ("●", "#55e6ad"),
    TaskStatus.SKIPPED: ("—", "#8299ad"),
    TaskStatus.BLOCKED: ("!", "#ffc867"),
}


class AutomationConsole:
    BG = "#07111f"
    PANEL = "#0d1b2d"
    PANEL_2 = "#12243a"
    CYAN = "#59d7ff"
    BLUE = "#3189ff"
    TEXT = "#ecf7ff"
    MUTED = "#8299ad"
    GREEN = "#55e6ad"
    WARN = "#ffc867"

    def __init__(self):
        self.root = tk.Tk()
        self.root.title(f"崩崩小助手 {APP_VERSION} · 每日好感度")
        icon = APP_ROOT / "assets" / "B2Console.ico"
        if icon.is_file():
            self.root.iconbitmap(default=str(icon))
        self.root.geometry("1280x820")
        self.root.minsize(1040, 700)
        self.root.configure(bg=self.BG)

        # MuMu captures are 16:9 while the game renders a 3:2 content area
        # between side bars.  Cropping both live and reference frames makes
        # account/character background changes largely irrelevant.
        self.recognizer = None
        try:
            if (
                all(daily_asset(REFERENCE_ROOT, key).is_file() for key in ("home", "presence", "presence_badge"))
                and any(path.is_file() for path in (REFERENCE_ROOT / POPUP_DIR).rglob(NAV_REFERENCE))
            ):
                self.recognizer = ReferenceRecognizer(REFERENCE_ROOT, crop_content=True)
        except (OSError, ValueError, cv2.error):
            pass
        self.adb = AdbClient()
        self._cancel_event = threading.Event()
        self.adb.set_cancel_event(self._cancel_event)
        self.account_store = AccountStore(ROOT_DIR / "data" / "accounts.json")
        self.processing_history = ProcessingHistory(ROOT_DIR / "data" / "processing_history")
        self.redemption_settings = RedemptionSettings(ROOT_DIR / "data" / "redemption_code.txt")
        self.scheduled_start_settings = ScheduledStartSettings(ROOT_DIR / "data" / "scheduled_start.json")
        try:
            self.scheduled_start = self.scheduled_start_settings.load()
        except (OSError, ValueError):
            self.scheduled_start = ScheduledStart()
            schedule_load_failed = True
        else:
            schedule_load_failed = False
        self.schedule_enabled_var = tk.BooleanVar(self.root, value=self.scheduled_start.enabled)
        self.schedule_hour_var = tk.StringVar(self.root, value=f"{self.scheduled_start.hour:02d}")
        self.schedule_minute_var = tk.StringVar(self.root, value=f"{self.scheduled_start.minute:02d}")
        self.schedule_mode_var = tk.StringVar(self.root, value=self.scheduled_start.mode.value)
        self._schedule_check_id: str | None = None
        self._scheduled_checked_day = None
        self._scheduled_processing_active = False
        self.raid_option_path = ROOT_DIR / "data" / "raid_after_daily.enabled"
        self.raid_after_daily = self.raid_option_path.is_file()
        self.raid_option_var = tk.BooleanVar(self.root, value=self.raid_after_daily)
        self.raid_tail_wait_path = ROOT_DIR / "data" / "raid_tail_wait_seconds.txt"
        try:
            tail_wait = int(self.raid_tail_wait_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tail_wait = RAID_TAIL_WAIT_DEFAULT
        self.raid_tail_wait_seconds = tail_wait if tail_wait in RAID_TAIL_WAIT_CHOICES else RAID_TAIL_WAIT_DEFAULT
        self.account_window = None
        self._processing_serial = ""
        self._account_email_cache = ""
        self.frame = None
        self.photo = None
        self.canvas_image_id = None
        self.display_box = (0, 0, 1, 1)
        self.selected_point: tuple[int, int] | None = None
        self.matches: list[Recognition] = []

        # The console preview always mirrors the selected ADB device. Reference
        # images remain internal recognition assets and are not a user-facing
        # screen source.
        self.source_var = tk.StringVar(value="ADB 设备")
        self.device_var = tk.StringVar()
        self.state_var = tk.StringVar(value="等待画面")
        self.score_var = tk.StringVar(value="—")
        self.coord_var = tk.StringVar(value="尚未选择坐标")
        self.runtime_status_var = tk.StringVar(value="就绪 · 等待操作")
        self.endpoint_var = tk.StringVar(value="127.0.0.1:16384")
        self.processing_mode_var = tk.StringVar(value=ProcessingMode.CURRENT.value)
        self.processing_target_var = tk.StringVar(value="指定账号：尚未选择")
        self.redemption_enabled = redemption_enabled_by_default()
        self.redemption_code = ""
        self._raid_running = False
        self._busy = False
        self._preview_capture_inflight = False
        self._last_preview_state = ""
        self._device_detection_inflight = False
        self._auto_refresh_id: str | None = None
        self._task_status_labels: dict[DailyTaskId, tk.Label] = {}
        self._task_buttons: dict[DailyTaskId, tk.Button] = {}
        self._bonus_progress_labels: dict[int, tk.Label] = {}
        self._stamina_main_status_label: tk.Label | None = None
        self._active_task_id: DailyTaskId | None = None
        self._active_full_run_button = None

        self._configure_styles()
        self._build_ui()
        if self.recognizer is None:
            self.state_var.set("等待识别模板")
            self._log(REFERENCE_SETUP_MESSAGE)
        if schedule_load_failed:
            self._log("ERROR  无法读取定时启动设置，请重新选择定时选项。")
        self._schedule_check_id = self.root.after(SCHEDULE_CHECK_INTERVAL_MS, self._check_scheduled_start)
        try:
            self.redemption_code = self.redemption_settings.load_code()
        except (OSError, ValueError):
            self._log("ERROR  无法读取保存的兑换码，请在「奖励兑换」中重新填写。")
        self._refresh_redemption_button()
        try:
            selected = self.account_store.load().selected_email or "尚未选择"
            self.processing_target_var.set(f"指定账号：{selected}")
        except AccountError:
            pass
        if self.adb.available:
            self.root.after(600, self.auto_detect_mumu)
        else:
            # No ADB/device means an intentionally empty (black) preview.
            self.root.after(100, self._draw_frame)

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        self._cancel_event.set()
        self._stop_auto_refresh()
        if self._schedule_check_id is not None:
            self.root.after_cancel(self._schedule_check_id)
        self.root.destroy()

    @property
    def _selected_account_email(self) -> str:
        """Return the currently selected account email, cached per-session."""
        if self._account_email_cache:
            return self._account_email_cache
        try:
            snapshot = self.account_store.load()
            self._account_email_cache = snapshot.selected_email or ""
        except AccountError:
            pass
        return self._account_email_cache

    def _make_automation(self, serial: str, session_tag: str) -> DailyAutomation:
        """Create a DailyAutomation with the current account email set."""
        examples = REFERENCE_ROOT
        return DailyAutomation(
            self.adb, serial, examples,
            ROOT_DIR / "runtime" / f"daily-{session_tag}",
            logger=lambda message: self.root.after(0, self._log, message),
            account_email=self._selected_account_email,
        )

    def _configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground=self.PANEL_2, background=self.PANEL_2, foreground=self.TEXT, arrowcolor=self.CYAN)
        style.map("TCombobox", fieldbackground=[("readonly", self.PANEL_2)], foreground=[("readonly", self.TEXT)])

    def _build_ui(self):
        header = tk.Frame(self.root, bg=self.BG, height=82)
        header.pack(fill="x", padx=26, pady=(18, 8))
        tk.Label(header, text="崩崩小助手", bg=self.BG, fg=self.CYAN, font=("Segoe UI", 21, "bold")).pack(side="left")
        tk.Label(header, text="  SCREEN RECOGNITION CONSOLE", bg=self.BG, fg=self.MUTED, font=("Segoe UI", 10)).pack(side="left", pady=(9, 0))
        badge = tk.Label(header, text=APP_VERSION, bg="#11364b", fg=self.GREEN, font=("Consolas", 10, "bold"), padx=14, pady=7)
        badge.pack(side="right", pady=3)
        self._button(header, "账号管理", self.open_account_manager, secondary=True).pack(side="right", padx=(0, 10), pady=3)
        self.redemption_button = self._button(header, "", self.open_redemption_settings, secondary=True)
        self.redemption_button.pack(side="right", padx=(0, 10), pady=3)

        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill="both", expand=True, padx=26)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        self._build_source_panel(body)
        self._build_preview_panel(body)
        self._build_daily_progress_panel(body)
        self._build_log_panel()

    def _panel(self, parent, width=None):
        return tk.Frame(parent, bg=self.PANEL, width=width, highlightthickness=1, highlightbackground="#19324b")

    def _heading(self, parent, index: str, text: str):
        row = tk.Frame(parent, bg=self.PANEL)
        row.pack(fill="x", padx=18, pady=(18, 12))
        tk.Label(row, text=index, bg=self.CYAN, fg=self.BG, font=("Consolas", 9, "bold"), padx=6, pady=2).pack(side="left")
        tk.Label(row, text=text, bg=self.PANEL, fg=self.TEXT, font=("Segoe UI", 12, "bold")).pack(side="left", padx=9)

    def _build_source_panel(self, body):
        panel = self._panel(body, 220)
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        panel.grid_propagate(False)
        self._heading(panel, "01", "模拟器画面")

        tk.Label(panel, text="设备序列号", bg=self.PANEL, fg=self.MUTED, anchor="w").pack(fill="x", padx=18, pady=(18, 5))
        self.device_combo = ttk.Combobox(panel, textvariable=self.device_var, state="readonly")
        self.device_combo.pack(fill="x", padx=18)

        tk.Label(panel, text="MuMu ADB 地址", bg=self.PANEL, fg=self.MUTED, anchor="w").pack(fill="x", padx=18, pady=(12, 5))
        self.endpoint_combo = ttk.Combobox(panel, textvariable=self.endpoint_var)
        self.endpoint_combo.pack(fill="x", padx=18, ipady=4)
        buttons = tk.Frame(panel, bg=self.PANEL)
        buttons.pack(fill="x", padx=18, pady=(8, 6))
        self._button(buttons, "自动检测", self.auto_detect_mumu, secondary=True).pack(side="left", fill="x", expand=True, padx=(0, 2))
        self._button(buttons, "连接", self.connect_mumu, secondary=True).pack(side="left", fill="x", expand=True, padx=2)
        self._button(buttons, "刷新", self.refresh_devices, secondary=True).pack(side="left", fill="x", expand=True, padx=(2, 0))
        adb_text = "ADB 已就绪" if self.adb.available else "未找到 ADB（离线模式可用）"
        self.adb_label = tk.Label(panel, text=adb_text, bg=self.PANEL, fg=self.GREEN if self.adb.available else self.WARN, wraplength=180, justify="left", font=("Segoe UI", 9))
        self.adb_label.pack(fill="x", padx=18, pady=8)

        tk.Frame(panel, bg="#19324b", height=1).pack(fill="x", padx=18, pady=(10, 12))
        tk.Label(panel, text="日常处理模式", bg=self.PANEL, fg=self.MUTED, anchor="w", font=("Segoe UI", 9, "bold")).pack(fill="x", padx=18)
        for mode in ProcessingMode:
            tk.Radiobutton(
                panel,
                text=mode.value,
                variable=self.processing_mode_var,
                value=mode.value,
                command=self._processing_mode_changed,
                bg=self.PANEL,
                fg=self.TEXT,
                activebackground=self.PANEL,
                activeforeground=self.CYAN,
                selectcolor=self.PANEL_2,
                font=("Segoe UI", 9),
                anchor="w",
            ).pack(fill="x", padx=18, pady=2)
        tk.Label(
            panel,
            textvariable=self.processing_target_var,
            bg=self.PANEL,
            fg=self.MUTED,
            anchor="w",
            wraplength=180,
            justify="left",
            font=("Segoe UI", 8),
        ).pack(fill="x", padx=18, pady=(3, 6))
        self.process_accounts_button = self._button(panel, "启动日常任务处理", self.start_account_processing)
        self.process_accounts_button.pack(fill="x", padx=18)
        tk.Frame(panel, bg="#19324b", height=1).pack(fill="x", padx=18, pady=(9, 5))
        self._build_scheduled_start_controls(panel)

    def _build_scheduled_start_controls(self, panel):
        tk.Checkbutton(
            panel, text="启用定时启动", variable=self.schedule_enabled_var, command=self._save_scheduled_start,
            bg=self.PANEL, fg=self.TEXT, activebackground=self.PANEL, activeforeground=self.CYAN,
            selectcolor=self.PANEL_2, font=("Segoe UI", 9), anchor="w",
        ).pack(fill="x", padx=18)

        time_row = tk.Frame(panel, bg=self.PANEL)
        time_row.pack(fill="x", padx=18, pady=(3, 4))
        tk.Label(time_row, text="本机时间", bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 8)).pack(side="left")
        hour = ttk.Combobox(time_row, textvariable=self.schedule_hour_var, state="readonly",
                            values=tuple(f"{number:02d}" for number in range(24)), width=3)
        hour.pack(side="left", padx=(6, 0))
        tk.Label(time_row, text=":", bg=self.PANEL, fg=self.TEXT).pack(side="left")
        minute = ttk.Combobox(time_row, textvariable=self.schedule_minute_var, state="readonly",
                              values=tuple(f"{number:02d}" for number in range(60)), width=3)
        minute.pack(side="left")
        mode = ttk.Combobox(panel, textvariable=self.schedule_mode_var, state="readonly",
                            values=tuple(choice.value for choice in SCHEDULED_MODES))
        mode.pack(fill="x", padx=18)
        for control in (hour, minute, mode):
            control.bind("<<ComboboxSelected>>", self._save_scheduled_start)

    def _save_scheduled_start(self, _event=None):
        try:
            schedule = ScheduledStart(
                self.schedule_enabled_var.get(), int(self.schedule_hour_var.get()),
                int(self.schedule_minute_var.get()), ProcessingMode(self.schedule_mode_var.get()),
            )
            self.scheduled_start_settings.save(schedule)
        except (ValueError, OSError) as exc:
            self.schedule_enabled_var.set(self.scheduled_start.enabled)
            self.schedule_hour_var.set(f"{self.scheduled_start.hour:02d}")
            self.schedule_minute_var.set(f"{self.scheduled_start.minute:02d}")
            self.schedule_mode_var.set(self.scheduled_start.mode.value)
            self._show_error(f"无法保存定时启动设置：{exc}")
            return
        self.scheduled_start = schedule

    def _check_scheduled_start(self):
        self._schedule_check_id = self.root.after(SCHEDULE_CHECK_INTERVAL_MS, self._check_scheduled_start)
        local_now = datetime.now()
        local_day = local_now.date()
        schedule = self.scheduled_start
        if not schedule.is_due(local_now) or self._scheduled_checked_day == local_day:
            return
        if not self._busy and self._device_detection_inflight and not self.device_var.get().strip():
            return
        self._scheduled_checked_day = local_day
        try:
            if not self.scheduled_start_settings.claim_day(local_day):
                return
        except OSError as exc:
            self._log(f"ERROR  无法记录本次定时启动：{exc}")
            return
        if self._busy:
            self._log(f"本机 {local_now:%H:%M} 已有任务在运行，跳过本次定时启动")
            return
        self._log(f"本机 {local_now:%H:%M} 定时启动 · {schedule.mode.value}")
        self._start_daily_processing(schedule.mode, scheduled=True)

    def _build_preview_panel(self, body):
        panel = self._panel(body)
        panel.grid(row=0, column=1, sticky="nsew", padx=0)
        panel.grid_rowconfigure(1, weight=1)
        panel.grid_columnconfigure(0, weight=1)

        status = tk.Frame(panel, bg=self.PANEL, height=64)
        status.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 8))
        left = tk.Frame(status, bg=self.PANEL)
        left.pack(side="left")
        tk.Label(left, text="识别状态", bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 9)).pack(anchor="w")
        tk.Label(left, textvariable=self.state_var, bg=self.PANEL, fg=self.TEXT, font=("Segoe UI", 18, "bold")).pack(anchor="w")
        right = tk.Frame(status, bg=self.PANEL)
        right.pack(side="right")
        tk.Label(right, text="MATCH", bg=self.PANEL, fg=self.MUTED, font=("Consolas", 9)).pack(anchor="e")
        tk.Label(right, textvariable=self.score_var, bg=self.PANEL, fg=self.CYAN, font=("Consolas", 17, "bold")).pack(anchor="e")

        canvas_wrap = tk.Frame(panel, bg="#030914", highlightthickness=1, highlightbackground="#24425e")
        canvas_wrap.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 10))
        canvas_wrap.grid_rowconfigure(0, weight=1)
        canvas_wrap.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(canvas_wrap, bg="#030914", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _event: self._draw_frame())

        footer = tk.Frame(panel, bg=self.PANEL)
        footer.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 15))
        tk.Label(
            footer,
            text="预览画面仅用于页面识别与运行状态核验",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Segoe UI", 9),
        ).pack(side="left")

    def _build_daily_progress_panel(self, body):
        panel = self._panel(body, 235)
        panel.grid(row=0, column=2, sticky="nsew", padx=(12, 0))
        panel.grid_propagate(False)
        self._heading(panel, "02", "每日任务及完成进度")

        task_inner = tk.Frame(panel, bg=self.PANEL)
        task_inner.pack(fill="x", padx=12)

        for task_id in (DailyTaskId.REDEMPTION, *DAILY_TASKS[:-1], DailyTaskId.GUILD_REWARD, DailyTaskId.STAMINA_180,
                        DailyTaskId.STAMINA_200, DAILY_TASKS[-1]):
            label_text, handler_name = (
                ("奖励兑换", None) if task_id is DailyTaskId.REDEMPTION else TASK_HANDLERS[task_id]
            )
            row = tk.Frame(task_inner, bg=self.PANEL)
            row.pack(fill="x", pady=1)
            glyph = tk.Label(
                row, text="○", bg=self.PANEL, fg=self.MUTED, width=2,
                font=("Segoe UI", 10, "bold"),
            )
            glyph.pack(side="left")
            self._task_status_labels[task_id] = glyph
            tk.Label(
                row, text=label_text, bg=self.PANEL, fg=self.TEXT,
                anchor="w", justify="left", wraplength=210, font=("Segoe UI", 9),
            ).pack(side="left", fill="x", expand=True)
            if handler_name is None:
                continue
            button = tk.Button(
                row,
                text="执行",
                command=lambda task=task_id, handler=handler_name: self._dispatch_task(task, handler),
                bg="#28584c",
                fg="#caffeb",
                activebackground="#1c3854",
                activeforeground="white",
                relief="flat",
                cursor="hand2",
                font=("Segoe UI", 8),
                padx=7,
                pady=2,
            )
            self._task_buttons[task_id] = button

            if task_id == DailyTaskId.STAMINA_180:
                self._stamina_main_status_label = glyph
                # BONUS progress is execution evidence, not an inference from
                # the Presence stamina rows: ordinary stages never increment
                # these three read-only indicators.
                for run_count in range(1, 4):
                    progress_row = tk.Frame(task_inner, bg=self.PANEL)
                    progress_glyph = tk.Label(
                        progress_row, text="○", bg=self.PANEL, fg=self.MUTED,
                        width=2, font=("Segoe UI", 9, "bold"),
                    )
                    progress_glyph.pack(side="left", padx=(14, 0))
                    self._bonus_progress_labels[run_count] = progress_glyph
                    tk.Label(
                        progress_row,
                        text=f"BONUS 关卡完成 {run_count} 次",
                        bg=self.PANEL,
                        fg=self.MUTED,
                        anchor="w",
                        font=("Segoe UI", 8),
                    ).pack(side="left", fill="x", expand=True)

        utility_row = tk.Frame(task_inner, bg=self.PANEL)
        self.daily_button = self._button(
            utility_row, "扫描任务", self.scan_daily_presence, secondary=True,
        )
        self.daily_button.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.claim_button = self._button(
            utility_row, "领取奖励", self.run_claim_presence, secondary=True,
        )
        self.claim_button.pack(side="left", fill="x", expand=True, padx=(3, 2))

        # Existing task workers update button labels directly. These aliases
        # keep that stable behavior while the visible controls live in rows.
        self.gift_button = self._task_buttons[DailyTaskId.FREE_GIFT]
        self.void_button = self._task_buttons[DailyTaskId.VOID]
        self.familiar_button = self._task_buttons[DailyTaskId.FAMILIAR_LOVE]
        self.expedition_button = self._task_buttons[DailyTaskId.EXPEDITION]
        self.resonance_button = self._task_buttons[DailyTaskId.RESONANCE]
        self.stamina_button = self._task_buttons[DailyTaskId.STAMINA_180]

        tk.Frame(panel, bg="#19324b", height=1).pack(fill="x", padx=14, pady=(8, 0))
        self._heading(panel, "03", "团本自动化")
        tk.Label(panel, text="处理当前开放关卡的个人贡献度", bg=self.PANEL,
                 fg=self.MUTED, anchor="w").pack(fill="x", padx=14)
        self.raid_option = tk.Checkbutton(
            panel, text="日常完成后处理团本", variable=self.raid_option_var,
            command=self._save_raid_option, bg=self.PANEL, fg=self.TEXT,
            selectcolor=self.BG, activebackground=self.PANEL, activeforeground=self.TEXT,
        )
        self.raid_option.pack(anchor="w", padx=12, pady=3)
        timing = tk.Frame(panel, bg=self.PANEL)
        timing.pack(fill="x", padx=14, pady=(0, 4))
        tk.Label(timing, text="末尾确认等待", bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 9)).pack(side="left")
        self.raid_tail_wait_combo = ttk.Combobox(timing, values=RAID_TAIL_WAIT_CHOICES, width=3, state="readonly")
        self.raid_tail_wait_combo.set(self.raid_tail_wait_seconds)
        self.raid_tail_wait_combo.pack(side="left", padx=(6, 4))
        self.raid_tail_wait_combo.bind("<<ComboboxSelected>>", self._save_raid_tail_wait)
        tk.Label(timing, text="秒", bg=self.PANEL, fg=self.MUTED).pack(side="left")
        self.raid_button = self._button(panel, "团本 · 当前账号", self.run_raid, secondary=True)
        self.raid_button.pack(fill="x", padx=14)

        tk.Frame(panel, bg="#19324b", height=1).pack(fill="x", padx=18, pady=(8, 8))
        tk.Label(panel, text="程序运行状态", bg=self.PANEL, fg=self.MUTED, anchor="w", font=("Segoe UI", 9, "bold")).pack(fill="x", padx=18)
        self.runtime_status_label = tk.Label(
            panel,
            textvariable=self.runtime_status_var,
            bg=self.PANEL_2,
            fg=self.GREEN,
            justify="left",
            anchor="nw",
            wraplength=210,
            padx=12,
            pady=10,
            font=("Segoe UI", 9),
        )
        self.runtime_status_label.pack(fill="x", padx=18, pady=(6, 0))


    def _dispatch_task(self, task_id: DailyTaskId, handler_name: str):
        if self._busy:
            if self._active_task_id == task_id:
                self.request_manual_stop()
                return
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        self._cancel_event.clear()
        self._active_task_id = task_id
        self._set_task_status(task_id, TaskStatus.IN_PROGRESS)
        self._set_runtime_status(f"正在执行：{TASK_HANDLERS[task_id][0]}", self.CYAN)
        getattr(self, handler_name)()
        self._arm_task_stop_button(task_id)

    def _arm_task_stop_button(self, task_id: DailyTaskId):
        button = self._task_buttons[task_id]
        button.configure(
            state="normal",
            text="手动停止",
            bg="#9d3344",
            fg="#ffffff",
            activebackground="#c74458",
        )

    def request_manual_stop(self):
        if not self._busy:
            return
        self._cancel_event.set()
        self._set_runtime_status("正在手动停止：等待当前 ADB 指令结束…", self.WARN)
        self._log("用户请求手动停止；已禁止发送新的点击、滑动和按键")

    def _reset_execution_buttons(self):
        for button in self._task_buttons.values():
            button.configure(
                state="normal",
                text="执行",
                bg="#28584c",
                fg="#caffeb",
                activebackground="#347261",
            )
        self.process_accounts_button.configure(
            state="normal",
            text="启动日常任务处理",
            bg=self.BLUE,
            fg="white",
            activebackground="#56a0ff",
        )
        self._active_full_run_button = None

    def _set_task_status(self, task_id: DailyTaskId, status: TaskStatus):
        label = self._task_status_labels.get(task_id)
        if label is None:
            return
        glyph, color = TASK_GLYPHS.get(status, ("?", self.MUTED))
        if task_id is DailyTaskId.VOID and status is TaskStatus.SKIPPED:
            glyph, color = "●", "#ff6574"
        label.configure(text=glyph, fg=color)

    def _reset_daily_statuses(self):
        for task_id in self._task_status_labels:
            self._set_task_status(task_id, TaskStatus.PENDING)
        if not (self.redemption_enabled and self.redemption_code):
            self._set_task_status(DailyTaskId.REDEMPTION, TaskStatus.SKIPPED)
        glyph, color = TASK_GLYPHS[TaskStatus.PENDING]
        for label in self._bonus_progress_labels.values():
            label.configure(text=glyph, fg=color)

    def _publish_report_statuses(self, automation: DailyAutomation):
        snapshot = tuple(
            (task_id, result.status)
            for task_id, result in automation.report.results.items()
        )

        def apply_snapshot():
            for task_id, status in snapshot:
                self._set_task_status(task_id, status)

        self.root.after(0, apply_snapshot)

    def _publish_bonus_progress(self, successful_runs: int, finished: bool = True):
        """Render only BONUS successes; prerequisite stages do not count."""

        successful_runs = max(0, min(3, int(successful_runs)))

        def apply_progress():
            for run_count, label in self._bonus_progress_labels.items():
                status = TaskStatus.COMPLETED if successful_runs >= run_count else TaskStatus.PENDING
                glyph, color = TASK_GLYPHS[status]
                label.configure(text=glyph, fg=color)
            if self._stamina_main_status_label is not None:
                main_status = (
                    TaskStatus.COMPLETED
                    if successful_runs >= 3
                    else TaskStatus.BLOCKED if finished else TaskStatus.IN_PROGRESS
                )
                glyph, color = TASK_GLYPHS[main_status]
                self._stamina_main_status_label.configure(text=glyph, fg=color)

        self.root.after(0, apply_progress)

    def _set_runtime_status(self, message: str, color: str | None = None):
        self.runtime_status_var.set(message)
        if hasattr(self, "runtime_status_label"):
            self.runtime_status_label.configure(fg=color or self.GREEN)

    def _build_log_panel(self):
        wrap = tk.Frame(self.root, bg=self.BG)
        wrap.pack(fill="x", padx=26, pady=(12, 20))
        tk.Label(wrap, text="EVENT LOG", bg=self.BG, fg=self.MUTED, font=("Consolas", 9, "bold")).pack(anchor="w", pady=(0, 5))
        self.log_text = tk.Text(wrap, height=5, bg="#050d18", fg="#a9bdd0", insertbackground=self.CYAN, relief="flat", padx=12, pady=9, font=("Consolas", 9), state="disabled")
        self.log_text.pack(fill="x")

    def _button(self, parent, text, command, secondary=False):
        bg = self.PANEL_2 if secondary else self.BLUE
        active = "#1c3854" if secondary else "#49a4ff"
        return tk.Button(parent, text=text, command=command, bg=bg, fg=self.TEXT, activebackground=active, activeforeground="white", relief="flat", cursor="hand2", font=("Segoe UI", 10, "bold"), pady=9)

    def _refresh_redemption_button(self):
        if self.redemption_enabled:
            state = "已开启" if self.redemption_code else "待填兑换码"
        else:
            state = "已关闭"
        self.redemption_button.configure(text=f"奖励兑换 · {state}")
        status = TaskStatus.PENDING if self.redemption_enabled and self.redemption_code else TaskStatus.SKIPPED
        self._set_task_status(DailyTaskId.REDEMPTION, status)

    def open_redemption_settings(self):
        window = tk.Toplevel(self.root)
        window.title("奖励兑换")
        window.configure(bg=self.PANEL)
        window.transient(self.root)
        window.resizable(False, False)

        enabled = tk.BooleanVar(window, value=self.redemption_enabled)
        code = tk.StringVar(window, value=self.redemption_code)
        tk.Checkbutton(
            window, text="本次打开应用期间启用奖励兑换", variable=enabled, bg=self.PANEL,
            fg=self.TEXT, activebackground=self.PANEL, activeforeground=self.CYAN,
            selectcolor=self.PANEL_2, font=("Segoe UI", 10), anchor="w",
        ).pack(fill="x", padx=18, pady=(15, 6))
        tk.Label(
            window, text="按本机日期，星期六默认开启。请自行填写每周兑换码。",
            bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 9),
        ).pack(anchor="w", padx=18, pady=(0, 12))
        tk.Label(window, text="兑换码", bg=self.PANEL, fg=self.TEXT).pack(anchor="w", padx=18)
        entry = tk.Entry(window, textvariable=code, width=34, bg=self.PANEL_2,
                         fg=self.TEXT, insertbackground=self.TEXT, font=("Consolas", 12))
        entry.pack(fill="x", ipady=5, padx=18, pady=(4, 10))

        def save():
            try:
                self.redemption_code = self.redemption_settings.save_code(code.get())
            except ValueError as exc:
                messagebox.showwarning("奖励兑换", str(exc), parent=window)
                return
            except OSError:
                messagebox.showwarning("奖励兑换", "无法保存兑换码，请检查应用目录是否可写。", parent=window)
                return
            self.redemption_enabled = enabled.get()
            self._refresh_redemption_button()
            window.destroy()

        self._button(window, "保存", save).pack(anchor="e", padx=18, pady=(0, 14))
        window.bind("<Return>", lambda _event: save())
        window.bind("<Escape>", lambda _event: window.destroy())
        window.wait_visibility()
        window.grab_set()
        entry.focus_set()

    def _requested_redemption_code(self) -> str | None:
        if not self.redemption_enabled:
            return None
        if not self.redemption_code:
            self._log("奖励兑换已开启，但尚未填写兑换码，本轮跳过。")
            return None
        return self.redemption_code

    def open_account_manager(self):
        if self.account_window is not None and self.account_window.winfo_exists():
            self.account_window.lift()
            self._refresh_account_view()
            return

        window = tk.Toplevel(self.root)
        self.account_window = window
        window.title("账号管理 · 不保存密码")
        window.geometry("900x540")
        window.minsize(760, 440)
        window.configure(bg=self.BG)
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self._close_account_manager)

        header = tk.Frame(window, bg=self.BG)
        header.pack(fill="x", padx=22, pady=(20, 10))
        tk.Label(header, text="ACCOUNT REGISTRY", bg=self.BG, fg=self.CYAN, font=("Segoe UI", 16, "bold")).pack(side="left")
        tk.Label(header, text="支持邮箱、手机号或用户名；不保存密码", bg=self.BG, fg=self.MUTED, font=("Segoe UI", 9)).pack(side="right", pady=(6, 0))

        content = tk.Frame(window, bg=self.PANEL, highlightthickness=1, highlightbackground="#19324b")
        content.pack(fill="both", expand=True, padx=22, pady=(0, 20))

        self.account_tree = ttk.Treeview(
            content, columns=("email", "mask", "status", "completion", "availability"),
            show="headings", selectmode="browse",
        )
        self.account_tree.heading("email", text="登记账号")
        self.account_tree.heading("mask", text="游戏遮罩")
        self.account_tree.heading("status", text="状态")
        self.account_tree.heading("completion", text="本日完成状态")
        self.account_tree.heading("availability", text="游戏列表（上次扫描）")
        self.account_tree.column("email", width=220, minwidth=145)
        self.account_tree.column("mask", width=170, minwidth=115)
        self.account_tree.column("status", width=115, minwidth=90, anchor="center")
        self.account_tree.column("completion", width=135, minwidth=100, anchor="center")
        self.account_tree.column("availability", width=145, minwidth=125, anchor="center")
        self.account_tree.tag_configure("activated", foreground="#17996a")
        self.account_tree.tag_configure("deactivated", foreground="#d74c5d")
        self.account_tree.pack(fill="both", expand=True, padx=16, pady=(16, 10))

        entry_row = tk.Frame(content, bg=self.PANEL)
        entry_row.pack(fill="x", padx=16, pady=(0, 8))
        self.account_entry_var = tk.StringVar()
        entry = tk.Entry(
            entry_row,
            textvariable=self.account_entry_var,
            bg=self.PANEL_2,
            fg=self.TEXT,
            insertbackground=self.CYAN,
            relief="flat",
            font=("Consolas", 10),
        )
        entry.pack(side="left", fill="x", expand=True, ipady=8)
        entry.bind("<Return>", lambda _event: self._add_account())
        self._button(entry_row, "添加", self._add_account).pack(side="left", padx=(8, 0))
        self._button(entry_row, "删除选中", self._remove_account, secondary=True).pack(side="left", padx=(8, 0))

        action_row = tk.Frame(content, bg=self.PANEL)
        action_row.pack(fill="x", padx=16, pady=(0, 6))
        self._button(action_row, "激活选中", lambda: self._set_account_activation(True)).pack(side="left")
        self._button(action_row, "停用选中", lambda: self._set_account_activation(False), secondary=True).pack(side="left", padx=(8, 0))
        self.account_scan_button = self._button(action_row, "扫描游戏登录账号", self._scan_login_accounts, secondary=True)
        self.account_scan_button.pack(side="left", padx=(8, 0))
        self.account_switch_button = self._button(action_row, "切换并进入选中账号", self._switch_selected_account, secondary=True)
        self.account_switch_button.pack(side="left", padx=(8, 0))
        self.account_target_button = self._button(action_row, "设为指定处理账号", self._set_selected_account, secondary=True)
        self.account_target_button.pack(side="left", padx=(8, 0))
        self.account_status_var = tk.StringVar()
        tk.Label(
            content,
            textvariable=self.account_status_var,
            bg=self.PANEL,
            fg=self.MUTED,
            anchor="w",
            font=("Segoe UI", 9),
        ).pack(fill="x", padx=16, pady=(0, 12))
        self._refresh_account_view()

    def _close_account_manager(self):
        if self.account_window is not None:
            self.account_window.destroy()
        self.account_window = None

    def _refresh_account_view(self):
        if self.account_window is None or not self.account_window.winfo_exists():
            return
        try:
            snapshot = self.account_store.load()
        except AccountError as exc:
            self._show_error(str(exc))
            return
        selected_rows = self.account_tree.selection()
        self.account_tree.delete(*self.account_tree.get_children())
        today = game_day()
        for account in snapshot.accounts:
            tag = "activated" if account.activated else "deactivated"
            status = "已激活" if account.activated else "未激活"
            if account.email == snapshot.selected_email:
                status += " · 指定"
            try:
                record = self.processing_history.read(account.email, day=today)
                completion = "未记录" if record is None else ("已完成" if record.completed else "未完成")
            except ProcessingHistoryError:
                completion = "读取失败"
            availability = {None: "未扫描", True: "唯一匹配", False: "未唯一匹配"}[account.available]
            self.account_tree.insert(
                "",
                "end",
                iid=account.email,
                values=(account.email, account.masked_email, status, completion, availability),
                tags=(tag,),
            )
        if selected_rows and self.account_tree.exists(selected_rows[0]):
            self.account_tree.selection_set(selected_rows[0])
        if not snapshot.accounts:
            message = "尚未登记账号"
        else:
            message = f"批量处理已激活 {len(snapshot.activated_accounts)} / {len(snapshot.accounts)} 个账号"
            if snapshot.activation_scan_required:
                message += " · 游戏列表待扫描"
        self.account_status_var.set(message)
        selected = snapshot.selected_email or "尚未选择"
        self.processing_target_var.set(f"指定账号：{selected}")

    def _processing_mode_changed(self):
        try:
            mode = ProcessingMode(self.processing_mode_var.get())
            if not self._raid_running:
                self._refresh_raid_label()
            snapshot = self.account_store.load()
            if mode is ProcessingMode.SPECIFIED and not snapshot.selected_email:
                self._log("指定账号处理：请在账号管理页选择一条账号并设为目标")
        except (ValueError, AccountError) as exc:
            self._show_error(str(exc))

    def _set_selected_account(self):
        if not self._can_edit_account_registry():
            return
        selected = self.account_tree.selection()
        if not selected:
            self._show_error("请先在账号列表中选择目标账号")
            return
        try:
            self.account_store.select_for_processing(selected[0])
            self._account_email_cache = ""
            self._refresh_account_view()
            self._log(f"已设为指定处理账号：{selected[0]}")
        except (ValueError, AccountError) as exc:
            self._show_error(str(exc))

    def _can_edit_account_registry(self) -> bool:
        if self._busy:
            self._show_error("已有任务正在执行，结束后可修改账号设置。")
            return False
        return True

    def _set_account_activation(self, activated: bool):
        if not self._can_edit_account_registry():
            return
        selected = self.account_tree.selection()
        if not selected:
            self._show_error("请先选择要激活或停用的账号条目")
            return
        try:
            self.account_store.set_activated(selected[0], activated)
            self._refresh_account_view()
            self._log("已将选中账号加入批量处理" if activated else "已将选中账号移出批量处理")
        except (ValueError, AccountError) as exc:
            self._show_error(str(exc))

    def _add_account(self):
        if not self._can_edit_account_registry():
            return
        try:
            self.account_store.add(self.account_entry_var.get())
            self.account_entry_var.set("")
            self._refresh_account_view()
        except (ValueError, AccountError) as exc:
            self._show_error(str(exc))

    def _remove_account(self):
        if not self._can_edit_account_registry():
            return
        selected = self.account_tree.selection()
        if not selected:
            self._show_error("请先选择要删除的账号条目")
            return
        try:
            self.account_store.remove(selected[0])
            self._account_email_cache = ""
            self._refresh_account_view()
        except (ValueError, AccountError) as exc:
            self._show_error(str(exc))

    def _scan_login_accounts(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        snapshot = self.account_store.load()
        if not snapshot.accounts:
            self._show_error("请先登记至少一个账号")
            return
        self._busy = True
        self._processing_serial = serial
        self.account_scan_button.configure(state="disabled", text="扫描中…")
        threading.Thread(target=self._scan_login_accounts_worker, args=(serial,), daemon=True).start()

    def _scan_login_accounts_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = LoginAccountAutomation(
                self.adb,
                serial,
                self.account_store,
                ROOT_DIR / "runtime" / f"account-scan-{session}",
                logger=lambda message: self.root.after(0, self._log, message),
            )
            self._prepare_account_manager_login(automation, serial)
            result = automation.scan_and_reconcile()
            self.root.after(0, self._scan_login_accounts_finished, result)
        except Exception as exc:
            self.root.after(0, self._scan_login_accounts_failed, str(exc))

    def _scan_login_accounts_finished(self, result):
        self._busy = False
        if self.account_window is not None and self.account_window.winfo_exists():
            self.account_scan_button.configure(state="normal", text="扫描游戏登录账号")
            self._refresh_account_view()
        self._log(f"游戏账号扫描完成：唯一匹配 {len(result.available)}，未唯一匹配 {len(result.unavailable)}")

    def _scan_login_accounts_failed(self, message: str):
        self._busy = False
        if self.account_window is not None and self.account_window.winfo_exists():
            self.account_scan_button.configure(state="normal", text="扫描游戏登录账号")
        self._show_error(f"账号扫描已停止：{message}")

    def _switch_selected_account(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        selected = self.account_tree.selection()
        if not selected:
            self._show_error("请先选择一个已登记账号")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self.account_scan_button.configure(state="disabled")
        self.account_switch_button.configure(state="disabled", text="切换中…")
        threading.Thread(
            target=self._switch_selected_account_worker,
            args=(serial, selected[0]),
            daemon=True,
        ).start()

    def _switch_selected_account_worker(self, serial: str, email: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = LoginAccountAutomation(
                self.adb,
                serial,
                self.account_store,
                ROOT_DIR / "runtime" / f"account-switch-{session}",
                logger=lambda message: self.root.after(0, self._log, message),
            )
            self._prepare_account_manager_login(automation, serial)
            automation.switch_to(email)
            self.root.after(0, self._switch_selected_account_finished, email)
        except Exception as exc:
            self.root.after(0, self._switch_selected_account_failed, str(exc))

    def _prepare_account_manager_login(self, automation: LoginAccountAutomation, serial: str):
        frame = self.adb.screenshot(serial)
        state = login_state(frame)
        if state not in (
            LoginState.READY, LoginState.SINGLE, LoginState.MULTIPLE, LoginState.EXPANDED,
            LoginState.PHONE, LoginState.PASSWORD, LoginState.EXPIRED,
        ) and not login_switch_entry_visible(frame):
            automation.restart_to_login()

    def _switch_selected_account_finished(self, email: str):
        self._busy = False
        if self.account_window is not None and self.account_window.winfo_exists():
            self.account_scan_button.configure(state="normal")
            self.account_switch_button.configure(state="normal", text="切换并进入选中账号")
        self._log(f"账号切换成功：{email}；可以开始该账号的每日任务")

    def _switch_selected_account_failed(self, message: str):
        self._busy = False
        if self.account_window is not None and self.account_window.winfo_exists():
            self.account_scan_button.configure(state="normal")
            self.account_switch_button.configure(state="normal", text="切换并进入选中账号")
        self._show_error(f"账号切换已停止：{message}")

    def start_account_processing(self):
        """Start or stop the manually selected daily processing mode."""

        if self._busy:
            self.request_manual_stop()
            return
        self._start_daily_processing(ProcessingMode(self.processing_mode_var.get()))

    def _start_daily_processing(self, mode: ProcessingMode, *, scheduled: bool = False):
        show_error = self._show_error
        if scheduled:
            show_error = lambda message: self._log(f"ERROR  定时启动未能开始：{message}")
        serial = self._require_device(on_error=show_error)
        if not serial:
            return
        if mode is not ProcessingMode.CURRENT:
            try:
                snapshot = self.account_store.load()
                if not snapshot.accounts:
                    raise AccountError("账号管理为空，请先登记账号")
                resolve_processing_accounts(snapshot, mode)
            except (ValueError, AccountError) as exc:
                show_error(str(exc))
                return

        self._cancel_event.clear()
        self._busy = True
        self._scheduled_processing_active = scheduled
        self._processing_serial = serial
        self._reset_daily_statuses()
        self._active_full_run_button = self.process_accounts_button
        self.process_accounts_button.configure(
            state="normal", text="手动停止", bg="#9d3344", fg="white",
            activebackground="#c74458",
        )
        self._set_daily_buttons_state("disabled")
        redemption_code = self._requested_redemption_code()
        if mode is ProcessingMode.CURRENT:
            self._log("启动当前游戏账号的日常任务处理")
            worker = self._current_account_processing_worker
            args = (serial, redemption_code)
        else:
            self._log(f"一键清理日常：启动{mode.value}全流程")
            worker = self._account_processing_worker
            args = (serial, mode.value, redemption_code)
        threading.Thread(target=worker, args=args, daemon=True).start()

    def _current_account_processing_worker(self, serial: str, redemption_code: str | None):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            artifact_dir = ROOT_DIR / "runtime" / f"current-account-daily-{session}"
            frame = self._prepare_current_account_frame(serial, artifact_dir)
            outcome = self._run_one_account_daily("当前账号", frame, artifact_dir, redemption_code)
            self.root.after(
                0,
                self._account_processing_finished,
                (AccountRunResult("当前账号", outcome.completed, outcome.detail),),
            )
        except Exception as exc:
            self.root.after(0, self._account_processing_failed, str(exc))

    def _prepare_current_account_frame(self, serial: str, artifact_dir: Path):
        log = self._workflow_logger(artifact_dir, "当前账号")
        automation = LoginAccountAutomation(
            self.adb,
            serial,
            self.account_store,
            artifact_dir / "current-login",
            logger=log,
        )
        try:
            return automation.prepare_current()
        except Exception as exc:
            log(f"启动流程停止：{exc}")
            raise

    def _account_processing_worker(self, serial: str, mode: str, redemption_code: str | None):
        log = None
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            root = ROOT_DIR / "runtime" / f"account-daily-{session}"
            log = self._workflow_logger(root)

            def run_account(email, frame, artifact_dir):
                self.root.after(0, self._reset_daily_statuses)
                return self._run_one_account_daily(email, frame, artifact_dir, redemption_code)

            coordinator = AccountDailyCoordinator(
                self.adb,
                serial,
                self.account_store,
                root,
                run_account,
                logger=log,
                history=self.processing_history,
                redemption_history=ProcessingHistory(
                    ROOT_DIR / "data" / "redemption_history" / sha256(redemption_code.encode()).hexdigest()
                ) if redemption_code else None,
            )
            results = coordinator.run(mode)
            self.root.after(0, self._account_processing_finished, results)
        except Exception as exc:
            if log is not None:
                log(f"流程停止：{exc}")
            self.root.after(0, self._account_processing_failed, str(exc))

    def _workflow_logger(self, artifact_dir: Path, account_label: str = ""):
        artifact_dir.mkdir(parents=True, exist_ok=True)
        log_path = artifact_dir / "workflow.log"

        def log(message: str) -> None:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"[{datetime.now():%H:%M:%S}] {message}\n")
            display = f"{account_label}｜{message}" if account_label else message
            print(display, flush=True)
            self.root.after(0, self._log, display)

        return log

    def _run_one_account_daily(
        self, email: str, home_frame, artifact_dir: Path, redemption_code: str | None,
    ) -> DailyRunOutcome:
        log = self._workflow_logger(artifact_dir, email if email == "当前账号" else mask_email(email))

        automation = DailyAutomation(
            self.adb,
            self._processing_serial,
            REFERENCE_ROOT,
            artifact_dir,
            logger=log,
            account_email="" if email == "当前账号" else email,
        )
        try:
            outcome = DailyWorkflow(
                automation, self._publish_report_statuses, redemption_code=redemption_code,
            ).run(home_frame)
        except Exception as exc:
            log(f"流程停止：{exc}")
            raise
        log(outcome.detail)
        if outcome.completed and self.raid_after_daily:
            from .raid import RaidAutomation
            self.adb.raise_if_cancelled()
            log("日常完成，开始处理本账号团本贡献")
            try:
                detail = RaidAutomation(automation).run(
                    automation.capture("raid-start"), tail_wait_seconds=self.raid_tail_wait_seconds,
                )
            except AdbCancelled:
                raise
            except Exception as exc:
                detail = f"团本未完成：{exc}"
            log(detail)
            outcome = DailyRunOutcome(outcome.completed, f"{outcome.detail}；{detail}", outcome.redemption_completed)
        return outcome

    def _set_daily_buttons_state(self, state: str):
        self.raid_option.configure(state=state)
        self.raid_tail_wait_combo.configure(state="disabled" if state == "disabled" else "readonly")
        self.raid_button.configure(state="normal" if self._raid_running else state)
        for task_id, button in self._task_buttons.items():
            keep_stop_enabled = state == "disabled" and task_id == self._active_task_id
            button.configure(state="normal" if keep_stop_enabled else state)
        self.daily_button.configure(state=state)
        self.claim_button.configure(state=state)
        self.redemption_button.configure(state=state)

    def _account_processing_finished(self, results):
        self._busy = False
        self._scheduled_processing_active = False
        self._set_daily_buttons_state("normal")
        self._reset_execution_buttons()
        self._refresh_account_view()
        if self._cancel_event.is_set():
            self._active_task_id = None
            self._set_runtime_status("已手动停止；不会继续发送游戏操作", self.WARN)
            self._log("账号日常处理已由用户手动停止")
            return
        skipped = sum(result.skipped for result in results)
        completed = sum(result.completed and not result.skipped for result in results)
        failed = len(results) - completed - skipped
        self._log(f"账号日常处理结束：成功 {completed}，未完成 {failed}，今日已完成跳过 {skipped}")
        for result in results:
            marker = "跳过" if result.skipped else "完成" if result.completed else "未完成"
            account = result.email if result.email == "当前账号" else mask_email(result.email)
            self._log(f"[{marker}] {account}：{result.detail}")

    def _account_processing_failed(self, message: str):
        self._busy = False
        scheduled = self._scheduled_processing_active
        self._scheduled_processing_active = False
        self._set_daily_buttons_state("normal")
        self._reset_execution_buttons()
        if self._cancel_event.is_set() or "手动停止" in message:
            self._active_task_id = None
            self._set_runtime_status("已手动停止；不会继续发送游戏操作", self.WARN)
            self._log("账号日常处理已由用户手动停止")
            return
        if scheduled:
            self._log(f"ERROR  定时账号日常处理失败：{message}")
        else:
            self._show_error(f"账号日常处理启动失败：{message}")

    def refresh_devices(self):
        try:
            devices = self.adb.devices()
            self.device_combo["values"] = devices
            if devices:
                self.device_var.set(devices[0])
                self.adb_label.configure(text=f"已连接 {len(devices)} 台设备", fg=self.GREEN)
                self.capture_and_recognize()
                self._start_auto_refresh()
            else:
                self.device_var.set("")
                self.adb_label.configure(text="ADB 可用，但没有在线设备", fg=self.WARN)
            self._log(f"设备刷新完成：{len(devices)} 台在线")
        except AdbError as exc:
            self._show_error(str(exc))

    def auto_detect_mumu(self):
        if not self.adb.available or self._device_detection_inflight:
            return
        self._device_detection_inflight = True
        self._set_runtime_status("正在检测 MuMu 实例…", self.CYAN)
        self._log("正在检测 MuMu TCP 端点与在线 ADB 设备")

        def worker():
            try:
                endpoints, devices = self.adb.discover_mumu()
                self.root.after(0, self._mumu_detect_finished, endpoints, devices)
            except Exception as exc:
                self.root.after(0, self._mumu_detect_failed, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _mumu_detect_finished(self, endpoints: list[str], devices: list[str]):
        self._device_detection_inflight = False
        self.endpoint_combo["values"] = endpoints
        self.device_combo["values"] = devices
        if endpoints:
            self.endpoint_var.set(endpoints[0])
        if devices:
            self.device_var.set(devices[0])
            self.adb_label.configure(
                text=f"检测到 {len(devices)} 台在线设备", fg=self.GREEN,
            )
            self.capture_and_recognize()
            self._start_auto_refresh()
        elif endpoints:
            self.adb_label.configure(
                text=f"检测到 {len(endpoints)} 个端点，等待连接", fg=self.CYAN,
            )
        else:
            self.adb_label.configure(
                text="未检测到 MuMu 实例，请确认模拟器与 ADB 已启动", fg=self.WARN,
            )
        summary = f"MuMu 检测完成：{len(endpoints)} 个端点，{len(devices)} 台在线设备"
        self._set_runtime_status(summary, self.GREEN if endpoints or devices else self.WARN)
        self._log(summary)

    def _mumu_detect_failed(self, message: str):
        self._device_detection_inflight = False
        self._set_runtime_status(f"MuMu 检测失败：{message}", self.WARN)
        self._log(f"ERROR  MuMu 检测失败：{message}")

    def connect_mumu(self):
        try:
            output = self.adb.connect(self.endpoint_var.get().strip())
            self._log(output)
            self.refresh_devices()
        except AdbError as exc:
            self._show_error(str(exc))

    def scan_daily_presence(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self.daily_button.configure(state="disabled", text="扫描中…")
        self.gift_button.configure(state="disabled")
        self.familiar_button.configure(state="disabled")
        self.void_button.configure(state="disabled")
        self.expedition_button.configure(state="disabled")
        self.resonance_button.configure(state="disabled")
        self.stamina_button.configure(state="disabled")
        self._log("开始每日任务阶段 1：读取存在感任务列表")
        threading.Thread(target=self._scan_daily_worker, args=(serial,), daemon=True).start()

    def _scan_daily_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = DailyAutomation(
                self.adb,
                serial,
                REFERENCE_ROOT,
                ROOT_DIR / "runtime" / f"daily-scan-{session}",
                logger=lambda message: self.root.after(0, self._log, message),
                account_email=self._selected_account_email,
            )
            frame = automation.capture("scan-start")
            # Always normalize to home first, then open presence
            frame = automation.normalize_to_home(frame)
            frame = automation.open_presence_from_home(frame)
            paths = automation.scan_presence(frame)
            automation.sync_presence_task_statuses(paths)
            self.root.after(0, self._publish_report_statuses, automation)
            completed_bonus = sum(
                automation.report.results[task].status == TaskStatus.COMPLETED
                for task in (
                    DailyTaskId.STAMINA_180,
                    DailyTaskId.STAMINA_200,
                    DailyTaskId.STAMINA_300,
                )
            )
            self.root.after(0, self._publish_bonus_progress, completed_bonus)
            self.root.after(0, self._daily_finished, f"扫描完成，共保存 {len(paths)} 页：{paths[0].parent}")
        except (AdbError, AutomationBlocked, Exception) as exc:
            self.root.after(0, self._daily_failed, str(exc))

    def _daily_finished(self, message: str, task_status: TaskStatus = TaskStatus.COMPLETED):
        self._busy = False
        self._set_daily_buttons_state("normal")
        self._reset_execution_buttons()
        self.daily_button.configure(text="扫描任务")
        self.claim_button.configure(text="领取奖励")
        if self._active_task_id is not None and not self._cancel_event.is_set():
            self._set_task_status(self._active_task_id, task_status)
        elif self._active_task_id is not None:
            self._set_task_status(self._active_task_id, TaskStatus.PENDING)
        self._active_task_id = None
        if self._cancel_event.is_set():
            self._set_runtime_status("已手动停止；不会继续发送游戏操作", self.WARN)
            self._log("任务已由用户手动停止")
            return
        self._set_runtime_status(message, self.GREEN)
        self._log(message)

    def _daily_failed(self, message: str, task_name: str = "每日任务"):
        self._busy = False
        self._set_daily_buttons_state("normal")
        self._reset_execution_buttons()
        self.daily_button.configure(text="扫描任务")
        self.claim_button.configure(text="领取奖励")
        if self._active_task_id is not None and not self._cancel_event.is_set():
            self._set_task_status(self._active_task_id, TaskStatus.BLOCKED)
        elif self._active_task_id is not None:
            self._set_task_status(self._active_task_id, TaskStatus.PENDING)
        self._active_task_id = None
        if self._cancel_event.is_set() or "手动停止" in message:
            self._set_runtime_status("已手动停止；不会继续发送游戏操作", self.WARN)
            self._log("任务已由用户手动停止")
            return
        self._set_runtime_status(f"任务暂停：{message}", self.WARN)
        self._show_error(f"{task_name}已暂停：{message}")

    def _return_to_lobby(self, automation: DailyAutomation, serial: str) -> None:
        """Best-effort return to lobby after a task completes."""
        try:
            frame = automation.adb.screenshot(serial)
            automation.normalize_to_home(frame)
        except AutomationBlocked:
            automation.logger("注意：任务完成后未能回到大厅")

    def run_free_gift(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self.daily_button.configure(state="disabled")
        self.gift_button.configure(state="disabled", text="礼包任务执行中…")
        self.familiar_button.configure(state="disabled")
        self.void_button.configure(state="disabled")
        self.expedition_button.configure(state="disabled")
        self.resonance_button.configure(state="disabled")
        self.stamina_button.configure(state="disabled")
        self._log("开始每日任务阶段 2：免费零时馈礼")
        threading.Thread(target=self._free_gift_worker, args=(serial,), daemon=True).start()

    def _free_gift_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = self._make_automation(serial, f"gift-{session}")
            examples = REFERENCE_ROOT
            frame = automation.capture("gift-start")
            # Step 1: ensure lobby
            frame = automation.normalize_to_home(frame)
            # Step 2: open presence and check task
            frame = automation.open_presence_from_home(frame)
            automation.complete_free_gift(
                frame,
                daily_asset(examples, "presence"),
                daily_asset(examples, "free_gift"),
            )
            # Step 3: return to lobby
            self._return_to_lobby(automation, serial)
            detail = automation.report.results[DailyTaskId.FREE_GIFT].detail
            self.root.after(0, self._daily_finished, f"免费礼包阶段完成：{detail}")
        except (AdbError, AutomationBlocked, Exception) as exc:
            self.root.after(0, self._daily_failed, str(exc))

    def run_familiar_love(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self.daily_button.configure(state="disabled")
        self.gift_button.configure(state="disabled")
        self.familiar_button.configure(state="disabled", text="使魔的爱执行中…")
        self.void_button.configure(state="disabled")
        self.expedition_button.configure(state="disabled")
        self.resonance_button.configure(state="disabled")
        self.stamina_button.configure(state="disabled")
        self._log("开始每日任务阶段 3：使魔的爱快捷战斗")
        threading.Thread(target=self._familiar_love_worker, args=(serial,), daemon=True).start()

    def _familiar_love_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = self._make_automation(serial, f"familiar-{session}")
            examples = REFERENCE_ROOT
            frame = automation.capture("familiar-start")
            # Step 1: ensure lobby
            frame = automation.normalize_to_home(frame)
            # Step 2: open presence — complete_familiar_love handles scroll/check internally
            frame = automation.open_presence_from_home(frame)
            automation.complete_familiar_love(
                frame,
                daily_asset(examples, "presence"),
                daily_asset(examples, "void_ready"),
            )
            # Step 3: return to lobby
            self._return_to_lobby(automation, serial)
            detail = automation.report.results[DailyTaskId.FAMILIAR_LOVE].detail
            self.root.after(0, self._daily_finished, f"使魔的爱阶段完成：{detail}")
        except (AdbError, AutomationBlocked, Exception) as exc:
            self.root.after(0, self._daily_failed, str(exc))

    # ── Void Court ──────────────────────────────────────────────────────

    def run_void(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self._set_daily_buttons_state("disabled")
        self.void_button.configure(text="虚轴之庭执行中…")
        self._log("开始：虚轴之庭快捷战斗")
        threading.Thread(target=self._void_worker, args=(serial,), daemon=True).start()

    def _void_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = self._make_automation(serial, f"void-{session}")
            frame = automation.capture("void-start")
            frame = automation.normalize_to_home(frame)
            snapshot = automation.read_presence_snapshot(automation.open_presence_from_home(frame))
            if snapshot.statuses[DailyTaskId.VOID] is TaskStatus.PENDING:
                target = automation.open_presence_task(
                    snapshot.frame, DailyTaskId.VOID, ("世界这么大", "虚轴之庭"), {DailyPage.VOID_HOME},
                )
                automation.complete_void_quick_battles(target, daily_asset(REFERENCE_ROOT, "void_ready"))
            result = automation.report.results[DailyTaskId.VOID]
            self._publish_report_statuses(automation)
            self._return_to_lobby(automation, serial)
            self.root.after(0, self._daily_finished, f"虚轴之庭：{result.detail}", result.status)
        except (AdbError, AutomationBlocked, Exception) as exc:
            self.root.after(0, self._daily_failed, str(exc))

    # ── Expedition ──────────────────────────────────────────────────────

    def run_expedition(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self._set_daily_buttons_state("disabled")
        self.expedition_button.configure(text="使魔探险执行中…")
        self._log("开始：使魔探险")
        threading.Thread(target=self._expedition_worker, args=(serial,), daemon=True).start()

    def _expedition_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = self._make_automation(serial, f"expedition-{session}")
            examples = REFERENCE_ROOT
            frame = automation.capture("expedition-start")
            # Step 1: ensure lobby
            frame = automation.normalize_to_home(frame)
            # Step 2: scan presence for status, then complete expedition via side tab
            frame = automation.open_presence_from_home(frame)
            automation.scan_presence(frame)
            # Expedition uses the left sidebar tab from any page, not the presence "前往" button
            frame = automation.adb.screenshot(serial)
            automation.complete_expedition(
                frame,
                daily_asset(examples, "expedition_reward"),
                daily_asset(examples, "expedition_departed"),
            )
            # Step 3: return to lobby
            self._return_to_lobby(automation, serial)
            detail = automation.report.results[DailyTaskId.EXPEDITION].detail
            self.root.after(0, self._daily_finished, f"使魔探险阶段完成：{detail}")
        except (AdbError, AutomationBlocked, Exception) as exc:
            self.root.after(0, self._daily_failed, str(exc))

    # ── Resonance ───────────────────────────────────────────────────────

    def run_resonance(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self._set_daily_buttons_state("disabled")
        self.resonance_button.configure(text="共鸣屋执行中…")
        self._log("开始：共鸣屋免费刷新")
        threading.Thread(target=self._resonance_worker, args=(serial,), daemon=True).start()

    def _resonance_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = self._make_automation(serial, f"resonance-{session}")
            frame = automation.capture("resonance-start")
            # Step 1: ensure lobby
            frame = automation.normalize_to_home(frame)
            # Step 2: scan presence for status, then complete resonance via shop route
            frame = automation.open_presence_from_home(frame)
            automation.scan_presence(frame)
            # Resonance uses the shop route: lobby → shop → broken house → resonance
            frame = automation.adb.screenshot(serial)
            automation.complete_resonance_refresh(frame)
            # Step 3: return to lobby
            self._return_to_lobby(automation, serial)
            detail = automation.report.results[DailyTaskId.RESONANCE].detail
            self.root.after(0, self._daily_finished, f"共鸣屋阶段完成：{detail}")
        except (AdbError, AutomationBlocked, Exception) as exc:
            self.root.after(0, self._daily_failed, str(exc))

    def _save_raid_option(self):
        enabled = self.raid_option_var.get()
        try:
            if enabled:
                self.raid_option_path.parent.mkdir(parents=True, exist_ok=True)
                self.raid_option_path.touch()
            else:
                self.raid_option_path.unlink(missing_ok=True)
        except OSError as exc:
            self.raid_option_var.set(self.raid_after_daily)
            self._show_error(f"无法保存团本设置：{exc}")
            return
        self.raid_after_daily = enabled

    def _save_raid_tail_wait(self, _event):
        seconds = int(self.raid_tail_wait_combo.get())
        try:
            self.raid_tail_wait_path.parent.mkdir(parents=True, exist_ok=True)
            self.raid_tail_wait_path.write_text(f"{seconds}\n", encoding="utf-8")
        except OSError as exc:
            self.raid_tail_wait_combo.set(self.raid_tail_wait_seconds)
            self._show_error(f"无法保存团本末尾等待时间：{exc}")
            return
        self.raid_tail_wait_seconds = seconds

    def _refresh_raid_label(self):
        labels = {
            ProcessingMode.CURRENT: "团本 · 当前账号",
            ProcessingMode.MULTI: "团本 · 多账号",
            ProcessingMode.SPECIFIED: "团本 · 指定账号",
        }
        self.raid_button.configure(text=labels[ProcessingMode(self.processing_mode_var.get())])

    def run_raid(self):
        if self._raid_running:
            self.request_manual_stop()
            return
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._cancel_event.clear()
        self._busy = self._raid_running = True
        self._processing_serial = serial
        self._set_daily_buttons_state("disabled")
        self.raid_button.configure(text="停止团本")
        mode = ProcessingMode(self.processing_mode_var.get())
        threading.Thread(target=self._raid_worker, args=(serial, mode), daemon=True).start()

    def _raid_worker(self, serial, mode):
        from .raid import RaidAutomation
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            root = ROOT_DIR / "runtime" / f"raid-{session}"
            log = self._workflow_logger(root)

            def run_account(email, frame, artifact_dir):
                automation = DailyAutomation(
                    self.adb, serial, REFERENCE_ROOT, artifact_dir,
                    logger=self._workflow_logger(artifact_dir, mask_email(email) if email else "当前账号"),
                    account_email=email,
                )
                detail = RaidAutomation(automation).run(
                    automation.capture("raid-start", frame=frame), tail_wait_seconds=self.raid_tail_wait_seconds,
                )
                return DailyRunOutcome(True, detail)

            if mode is ProcessingMode.CURRENT:
                outcome = run_account("", self.adb.screenshot(serial), root)
                self.root.after(0, self._raid_finished, outcome.detail, False)
                return
            coordinator = AccountDailyCoordinator(
                self.adb, serial, self.account_store, root, run_account, logger=log, history=None,
            )
            results = coordinator.run(mode)
            completed = sum(result.completed for result in results)
            detail = f"完成 {completed}/{len(results)} 个账号"
            if len(results) == 1:
                detail = results[0].detail
            self.root.after(0, self._raid_finished, detail, completed != len(results))
        except Exception as exc:
            self.root.after(0, self._raid_finished, str(exc), True)

    def _raid_finished(self, detail, failed):
        self._raid_running = False
        self._refresh_raid_label()
        if failed:
            self._daily_failed(detail, "团本")
        else:
            self._daily_finished("团本：" + detail)

    # ── Guild daily contribution reward ────────────────────────────────

    def run_guild_reward(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self._set_daily_buttons_state("disabled")
        self._task_buttons[DailyTaskId.GUILD_REWARD].configure(text="社团奖励检查中…")
        self._log("开始：检查社团每日贡献奖励")
        threading.Thread(target=self._guild_reward_worker, args=(serial,), daemon=True).start()

    def _guild_reward_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = self._make_automation(serial, f"guild-{session}")
            frame = automation.capture("guild-start")
            result = automation.complete_guild_reward(frame)
            self._return_to_lobby(automation, serial)
            detail = automation.report.results[DailyTaskId.GUILD_REWARD].detail
            self.root.after(0, self._daily_finished, f"社团奖励阶段完成：{detail}")
        except (AdbError, AutomationBlocked, Exception) as exc:
            self.root.after(0, self._daily_failed, str(exc))

    # ── Stamina (180 / 200 / 300) ───────────────────────────────────────

    def run_stamina(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self._set_daily_buttons_state("disabled")
        self.stamina_button.configure(text="体力消耗执行中…")
        self._log("开始：消耗体力（BONUS 关卡）")
        threading.Thread(target=self._stamina_worker, args=(serial,), daemon=True).start()

    def _stamina_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = self._make_automation(serial, f"stamina-{session}")
            frame = automation.capture("stamina-start")
            # Step 1: ensure lobby
            frame = automation.normalize_to_home(frame)
            # Stamina rows have no dedicated ``前往`` control.  The old
            # generic blue-button scan could select an unrelated ``领取`` or
            # another task's action.  Reuse the full-flow authoritative route:
            # lobby -> Battle -> Activity -> difficulty-B event.
            bonus = BonusAutomation(automation, logger=automation.logger)
            self._log("体力消耗：从大厅进入战斗→活动→难度指数B")
            activity = bonus.enter_activity_from_home(frame)
            result = bonus.run(activity)

            for task, threshold in (
                (DailyTaskId.STAMINA_180, 180),
                (DailyTaskId.STAMINA_200, 200),
                (DailyTaskId.STAMINA_300, 300),
            ):
                automation.report.mark(
                    task,
                    TaskStatus.COMPLETED if result.stamina_spent >= threshold else TaskStatus.BLOCKED,
                    f"本轮成功 {result.successful_runs} 次，消耗 {result.stamina_spent} 体力",
                )
            self._publish_report_statuses(automation)
            self._publish_bonus_progress(result.successful_runs)

            if result.failed_in_combat:
                message = "BONUS 关连续失败2次。请检查当前自动套能否在仅向右移动时自动清怪。"
            elif result.stopped_for_stamina:
                message = (
                    f"BONUS 因体力不足提前停止：成功 {result.successful_runs} 次，"
                    f"已消耗 {result.stamina_spent} 体力；未进行任何体力补充。"
                )
            else:
                message = (
                    f"BONUS 已完成 {result.successful_runs} 次100体力挑战，"
                    "达到每日任务300体力上限并停止。"
                )
            self.root.after(0, self._daily_finished, message)
        except (AdbError, AutomationBlocked, Exception) as exc:
            self.root.after(0, self._daily_failed, str(exc))

    def run_claim_presence(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        for button in (self.daily_button, self.gift_button, self.familiar_button, self.claim_button,
                       self.void_button, self.expedition_button, self.resonance_button, self.stamina_button):
            button.configure(state="disabled")
        self.claim_button.configure(text="存在感奖励领取中…")
        self._log("开始最终阶段：一键领取并验证 150 存在感里程碑")
        threading.Thread(target=self._claim_presence_worker, args=(serial,), daemon=True).start()

    def _claim_presence_worker(self, serial: str):
        try:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
            automation = DailyAutomation(
                self.adb,
                serial,
                REFERENCE_ROOT,
                ROOT_DIR / "runtime" / f"daily-claim-{session}",
                logger=lambda message: self.root.after(0, self._log, message),
                account_email=self._selected_account_email,
            )
            frame = automation.capture("claim-start")
            # Always normalize to home first
            frame = automation.normalize_to_home(frame)
            automation.claim_presence_rewards(frame)
            self.root.after(0, self._daily_finished, "每日存在感奖励已全部领取，150 里程碑验证通过")
        except (AdbError, AutomationBlocked, Exception) as exc:
            self.root.after(0, self._daily_failed, str(exc))

    def capture_and_recognize(self):
        serial = self._require_device(require_templates=False)
        if not serial or self._preview_capture_inflight:
            return
        self._preview_capture_inflight = True

        def worker():
            try:
                frame = self.adb.screenshot(serial)
                self.root.after(0, self._preview_capture_finished, serial, frame)
            except AdbError as exc:
                self.root.after(0, self._preview_capture_failed, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _preview_capture_finished(self, serial: str, frame):
        self._preview_capture_inflight = False
        self.frame = frame
        self.selected_point = None
        # The task worker already performs recognition at every guarded action.
        # Running the complete preview recognizer concurrently duplicated the
        # expensive work and could saturate a CPU core (or more inside OpenCV).
        if self._busy:
            self.state_var.set("任务执行中")
            self.score_var.set("—")
        else:
            self._recognize_current()
        self._draw_frame()
        state = self.state_var.get()
        # Do not append an unbounded log line every three seconds.  State
        # transitions are useful; identical refresh notifications are not.
        if state != self._last_preview_state:
            self._last_preview_state = state
            self._log(f"模拟器画面状态：{serial} · {state}")

    def _preview_capture_failed(self, message: str):
        self._preview_capture_inflight = False
        self._set_runtime_status(f"画面刷新失败：{message}", self.WARN)
        self._log(f"ERROR  画面刷新失败：{message}")

    def _start_auto_refresh(self):
        self._stop_auto_refresh()

        def tick():
            if (
                not self._preview_capture_inflight
                and self.adb.available
                and self.device_var.get().strip()
            ):
                self.capture_and_recognize()
            self._auto_refresh_id = self.root.after(AUTO_REFRESH_INTERVAL_MS, tick)

        self._auto_refresh_id = self.root.after(AUTO_REFRESH_INTERVAL_MS, tick)

    def _stop_auto_refresh(self):
        if self._auto_refresh_id is not None:
            self.root.after_cancel(self._auto_refresh_id)
            self._auto_refresh_id = None

    def _recognize_current(self):
        if self.recognizer is None:
            self.matches = []
            self.state_var.set("等待识别模板")
            self.score_var.set("—")
            return
        if EntryFrame(self.frame).daily_sign_in_visible():
            self.matches = []
            self.state_var.set("每日签到")
            self.score_var.set("弹窗匹配")
            return
        self.matches = self.recognizer.recognize(self.frame, limit=3)
        best = self.matches[0]
        if self._preview_home_selected(self.frame) and DailyAutomation.lobby_left_sidebar_visible(self.frame):
            self.state_var.set(DailyPage.HOME.value)
            self.score_var.set("结构匹配")
            return
        self.state_var.set(best.state.value)
        self.score_var.set(f"{best.score * 100:05.1f}%")

    @staticmethod
    def _preview_home_selected(frame) -> bool:
        """Cheap selected-HOME check used only by the continuously refreshed UI."""

        content = content_crop(frame)
        height, width = content.shape[:2]
        centres = (
            (0.480, 0.580, 0.680, 0.780, 0.870, 0.960)
            if width / max(1, height) <= 1.55
            else (0.512, 0.603, 0.692, 0.781, 0.870, 0.958)
        )
        highlights = []
        for centre in centres:
            region = content[
                0 : round(height * 0.19),
                max(0, round(width * (centre - 0.052))) : min(width, round(width * (centre + 0.052))),
            ]
            if region.size == 0:
                return False
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            highlights.append(float((
                (hsv[:, :, 0] >= 80)
                & (hsv[:, :, 0] <= 110)
                & (hsv[:, :, 1] >= 70)
                & (hsv[:, :, 2] >= 150)
            ).mean()))
        return bool(
            highlights[0] >= 0.08
            and highlights[0] >= max(highlights[1:], default=0.0) + 0.045
        )

    def _draw_frame(self):
        if self.frame is None or not self.canvas.winfo_exists():
            return
        canvas_w = max(10, self.canvas.winfo_width())
        canvas_h = max(10, self.canvas.winfo_height())
        frame_h, frame_w = self.frame.shape[:2]
        scale = min(canvas_w / frame_w, canvas_h / frame_h)
        draw_w, draw_h = max(1, int(frame_w * scale)), max(1, int(frame_h * scale))
        x0, y0 = (canvas_w - draw_w) // 2, (canvas_h - draw_h) // 2
        rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb).resize((draw_w, draw_h), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(x0, y0, anchor="nw", image=self.photo)
        self.display_box = (x0, y0, draw_w, draw_h)
        if self.selected_point:
            px = x0 + self.selected_point[0] / frame_w * draw_w
            py = y0 + self.selected_point[1] / frame_h * draw_h
            self.canvas.create_oval(px - 8, py - 8, px + 8, py + 8, outline=self.CYAN, width=2)
            self.canvas.create_line(px - 15, py, px + 15, py, fill=self.CYAN, width=1)
            self.canvas.create_line(px, py - 15, px, py + 15, fill=self.CYAN, width=1)

    def _canvas_clicked(self, event):
        if self.frame is None:
            return
        x0, y0, draw_w, draw_h = self.display_box
        if not (x0 <= event.x <= x0 + draw_w and y0 <= event.y <= y0 + draw_h):
            return
        frame_h, frame_w = self.frame.shape[:2]
        x = min(frame_w - 1, max(0, round((event.x - x0) / draw_w * frame_w)))
        y = min(frame_h - 1, max(0, round((event.y - y0) / draw_h * frame_h)))
        self.selected_point = (x, y)
        self.coord_var.set(f"X {x:04d}  Y {y:04d}   ({x/frame_w:.3f}, {y/frame_h:.3f})")
        self._draw_frame()

    def tap_selected(self):
        if not self.selected_point:
            self._show_error("请先在预览画面中选择点击位置。")
            return
        self._send_tap(*self.selected_point, label="手动点击")

    def press_back(self):
        serial = self._require_adb_mode()
        if not serial:
            return
        try:
            self.adb.keyevent(serial, 4)
            self._log(f"已向 {serial} 发送返回键")
            self.root.after(900, self.capture_and_recognize)
        except AdbError as exc:
            self._show_error(str(exc))

    def restart_game(self):
        if self._busy:
            self._show_error("已有任务正在执行，请等待当前步骤结束。")
            return
        serial = self._require_device()
        if not serial:
            return
        self._busy = True
        self.restart_button.configure(state="disabled", text="正在重启…")
        self._log("开始游戏自恢复：关闭并重新启动崩坏学园2")
        threading.Thread(target=self._restart_game_worker, args=(serial,), daemon=True).start()

    def _restart_game_worker(self, serial: str):
        try:
            snapshot = self.account_store.load()
            scan_accounts = bool(snapshot.accounts and snapshot.activation_scan_required)
            recovery = GameRecovery(
                self.adb,
                serial,
                logger=lambda message: self.root.after(0, self._log, message),
            )
            result = recovery.restart(
                resume_login=not scan_accounts,
                reason="用户请求重启游戏",
            )
            if scan_accounts:
                session = datetime.now().strftime("%Y%m%d-%H%M%S")
                LoginAccountAutomation(
                    self.adb,
                    serial,
                    self.account_store,
                    ROOT_DIR / "runtime" / f"account-auto-scan-{session}",
                    logger=lambda message: self.root.after(0, self._log, message),
                ).scan_and_reconcile()
            self.root.after(0, self._restart_game_finished, result.elapsed_seconds, scan_accounts)
        except Exception as exc:
            self.root.after(0, self._restart_game_failed, str(exc))

    def _restart_game_finished(self, elapsed_seconds: float, account_scan: bool = False):
        self._busy = False
        self.restart_button.configure(state="normal", text="重启游戏")
        suffix = "，游戏账号扫描结果已更新" if account_scan else ""
        self._log(f"游戏重启成功（{elapsed_seconds:.1f} 秒）{suffix}，可继续任务")

    def _restart_game_failed(self, message: str):
        self._busy = False
        self.restart_button.configure(state="normal", text="重启游戏")
        self._show_error(f"自动重启失败：{message}\n请使用 MuMu 顶部游戏标签关闭并从桌面重新启动。")

    def execute_suggested(self):
        if not self.matches:
            return
        action = SUGGESTED_ACTIONS.get(self.matches[0].state)
        if not action or action.x_ratio is None or action.y_ratio is None or self.frame is None:
            return
        height, width = self.frame.shape[:2]
        self._send_tap(round(width * action.x_ratio), round(height * action.y_ratio), action.label)

    def _send_tap(self, x: int, y: int, label: str):
        serial = self._require_adb_mode()
        if not serial:
            return
        try:
            self.adb.tap(serial, x, y)
            self._log(f"{label}：{serial} @ ({x}, {y})")
            self.root.after(1200, self.capture_and_recognize)
        except AdbError as exc:
            self._show_error(str(exc))

    def _require_device(self, *, require_templates: bool = True, on_error=None) -> str | None:
        report_error = self._show_error if on_error is None else on_error
        if require_templates and self.recognizer is None:
            report_error(REFERENCE_SETUP_MESSAGE)
            return None
        serial = self.device_var.get().strip()
        if not self.adb.available:
            report_error("未找到 ADB。请安装 Android platform-tools，或设置 ADB_PATH 后重启应用。")
            return None
        if not serial:
            report_error("请先刷新并选择一台在线设备。")
            return None
        return serial

    def _require_adb_mode(self) -> str | None:
        return self._require_device(require_templates=False)

    def _log(self, message: str):
        if not message.startswith("ERROR"):
            self._set_runtime_status(message)
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{datetime.now():%H:%M:%S}] {message}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _show_error(self, message: str):
        self._log(f"ERROR  {message}")
        messagebox.showwarning("崩崩小助手", message, parent=self.root)
