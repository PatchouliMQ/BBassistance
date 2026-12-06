from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import re
import time
from typing import Callable

import cv2
import numpy as np

try:
    import easyocr
except ModuleNotFoundError:  # Report the project setup problem when OCR is first needed.
    easyocr = None

from .adb import AdbClient
from .entry import (
    SHOP_TOKEN_EXPIRY_CONFIRM,
    LoginState,
    PostLoginState,
    in_game_navigation_visible,
    login_state,
    post_login_state,
    shop_token_expiry_notice_visible,
)
from .paths import CAPTURE_ROOT, OCR_MODEL_ROOT
from .recovery import login_account_switch_visible, post_login_announcement_visible
from .screen import FeatureMatch, content_bounds, content_crop, locate_feature_template, visual_distance
from .vision import ReferenceRecognizer

# ── OCR singleton (lazy init, shared across all DailyAutomation instances) ──
_OCR_READER = None


def _get_ocr():
    global _OCR_READER
    if easyocr is None:
        raise RuntimeError(
            "缺少 EasyOCR。请使用当前项目解释器执行 "
            "\"python -m pip install -r requirements.txt\" 后重新启动应用。"
        )
    if _OCR_READER is None:
        model_options = {}
        if OCR_MODEL_ROOT.is_dir():
            model_options = {"model_storage_directory": str(OCR_MODEL_ROOT), "download_enabled": False}
        _OCR_READER = easyocr.Reader(["ch_sim"], gpu=False, verbose=False, **model_options)
    return _OCR_READER


# ── OCR keyword groups for page verification ──
# When image matching claims page X, OCR must find at least one keyword from
# the corresponding set.  Otherwise the image match is treated as a false hit.
_PAGE_OCR_KEYWORDS: dict[DailyPage, list[str]] = {}  # filled after DailyPage is defined


class DailyPage(str, Enum):
    HOME = "大厅"
    PRESENCE = "每日存在感"
    SHOP_ROOT = "商店入口"
    FREE_GIFT = "零时馈礼"
    VOID_HOME = "虚轴之庭"
    VOID_READY = "虚轴之庭准备"
    VOID_QUICK = "虚轴快捷战斗确认"
    VOID_DONE = "虚轴快捷战斗完成"
    FAMILIAR_LOVE = "使魔的爱"
    EXPEDITION = "使魔探险"
    EXPEDITION_REWARD = "使魔探险奖励"
    EXPEDITION_SELECT = "使魔选择"
    RESONANCE = "共鸣屋"
    RESONANCE_CONFIRM = "共鸣屋免费刷新确认"
    RESONANCE_SPENT = "共鸣屋免费刷新已用完"
    EVENT_BONUS = "活动 BONUS 关卡"
    REWARD_CLAIM = "好感度奖励领取"
    EQUIP_PAGE = "装备界面"
    SOCIAL_PAGE = "社交界面"
    GUILD_PAGE = "我的社团"
    CHAT_PAGE = "大厅聊天"
    OTHER_PAGE = "其他界面"
    WISH_EVENT = "祈愿活动弹窗"
    WISH_PAGE = "祈愿抽奖界面"
    WISH_BACK_PAGE = "祈愿返回商店界面"
    GIFT_EVENT = "付费礼包弹窗"
    GIFT_PAGE = "吼美礼包界面"
    UNKNOWN = "未知页面"

# ── Lobby sub-page keywords (from OCR of BasicInterface reference images) ──
# Used for OCR-assisted is_lobby() verification when image matching is ambiguous.
# Equipment page:  编辑装备, 装备仓库, 空想神话, 追想故事书, 储物箱
# Social page:     我的社团, 我的消息, 我的好友, 官方社区
# Other page:      游戏设置, 获得水晶, 崩坏图书馆, 装备图鉴, 用户中心, 奖励兑换

# Bottom nav "首页" tab position (leftmost of 4 tabs).  Content-relative ratio.
# The home icon position varies between accounts/versions.  Default x≈0.10 is based
# on real-device bottom-bar scanning; the adaptive ``_scan_home_tab()`` overrides
# this at runtime when the bottom bar is clearly visible.
_HOME_TAB_DEFAULT = (0.045, 0.980)  # home icon is always the leftmost bottom element
# Top-bar "首页" button (used when bottom nav is not visible).
_TOP_HOME = (0.480, 0.085)
# Top-right close/X button — the most reliable way to exit expedition sub-pages.
_TOP_RIGHT_CLOSE = (0.920, 0.085)
# Expedition-flow pages (no home button visible on these).
_EXPEDITION_PAGES = {
    DailyPage.EXPEDITION,
    DailyPage.EXPEDITION_REWARD,
    DailyPage.EXPEDITION_SELECT,
}


DAILY_ASSETS = {
    "home": "classification/basicStatus/基础大厅状态.png",
    "presence": "classification/basicDailyTasks/存在感任务界面.png",
    "presence_badge": "classification/basicDailyTasks/每日存在感特征示意图.png",
    "shop_root": "classification/basicStatus/商店系列页面/商店总览页面.png",
    "free_gift": "classification/basicDailyTasks/战力补强/我们要买的每日礼包.png",
    "void_home": "classification/basicDailyTasks/虚轴之庭/虚轴之庭任务目标界面示意图.png",
    "void_ready": "classification/basicDailyTasks/虚轴之庭/虚轴之庭战斗准备示意图.png",
    "void_quick": "classification/basicDailyTasks/虚轴之庭/虚轴之庭快捷战斗示意图.png",
    "void_done": "classification/basicDailyTasks/虚轴之庭/虚轴之庭快捷战斗全部完成示意图.png",
    "familiar_love": "classification/basicDailyTasks/火线救援/使魔的爱任务目标界面示意图.png",
    "expedition": "classification/basicDailyTasks/星辰的彼方/使魔派遣任务界面示意图.png",
    "expedition_reward": "classification/basicDailyTasks/星辰的彼方/使魔探险奖励领取成功示意图.png",
    "expedition_departed": "classification/basicDailyTasks/星辰的彼方/使魔探险出发示意图.png",
    "expedition_select": "classification/basicDailyTasks/星辰的彼方/使魔选择示意图.png",
    "resonance": "classification/basicStatus/商店系列页面/崩坏屋相关页面/共鸣屋页面.png",
    "resonance_confirm": "classification/basicDailyTasks/共鸣之力/免费刷新提示窗口.png",
    "resonance_spent": "classification/basicDailyTasks/共鸣之力/免费刷新用完了示意图.png",
    "event_bonus": "classification/basicStatus/战斗选择页面/限时活动关的第二页的bonus关卡.png",
    "reward_claim": "classification/basicDailyTasks/好感度任务奖励领取示意图.png",
    "equip": "classification/basicStatus/装备总览页面.png",
    "social": "classification/basicStatus/社交系列页面/社交总览页面.png",
    "social_no_guild": "classification/basicStatus/社交系列页面/没有社团的界面参考图.png",
    "guild": "classification/basicStatus/社交系列页面/我的社团参考页面.png",
    "chat": "classification/basicStatus/lobbyChat/聊天参考界面.png",
    "other": "classification/basicDailyTasks/其他选项对应的界面.png",
    "wish_event": "classification/basicStatus/登入后弹窗及其跳转可能/登入时的祈愿活动自动弹窗.png",
    "wish_page": "classification/basicStatus/登入后弹窗及其跳转可能/祈愿活动弹窗会跳转至祈愿界面.png",
    "wish_back": "classification/basicStatus/登入后弹窗及其跳转可能/在祈愿界面返回会抵达的游戏界面.png",
    "gift_event": "classification/basicStatus/登入后弹窗及其跳转可能/登入时付费礼包自动弹窗.png",
    "gift_page": "classification/basicStatus/登入后弹窗及其跳转可能/付费礼包弹窗会跳转至商店-吼美礼包界面.png",
}

DAILY_REFERENCE_STATES = {
    DAILY_ASSETS["home"]: DailyPage.HOME,
    DAILY_ASSETS["presence"]: DailyPage.PRESENCE,
    DAILY_ASSETS["shop_root"]: DailyPage.SHOP_ROOT,
    DAILY_ASSETS["free_gift"]: DailyPage.FREE_GIFT,
    DAILY_ASSETS["void_home"]: DailyPage.VOID_HOME,
    DAILY_ASSETS["void_ready"]: DailyPage.VOID_READY,
    DAILY_ASSETS["void_quick"]: DailyPage.VOID_QUICK,
    DAILY_ASSETS["void_done"]: DailyPage.VOID_DONE,
    DAILY_ASSETS["familiar_love"]: DailyPage.FAMILIAR_LOVE,
    DAILY_ASSETS["expedition"]: DailyPage.EXPEDITION,
    DAILY_ASSETS["expedition_reward"]: DailyPage.EXPEDITION_REWARD,
    DAILY_ASSETS["expedition_departed"]: DailyPage.EXPEDITION,
    DAILY_ASSETS["expedition_select"]: DailyPage.EXPEDITION_SELECT,
    DAILY_ASSETS["resonance"]: DailyPage.RESONANCE,
    DAILY_ASSETS["resonance_confirm"]: DailyPage.RESONANCE_CONFIRM,
    DAILY_ASSETS["resonance_spent"]: DailyPage.RESONANCE_SPENT,
    DAILY_ASSETS["event_bonus"]: DailyPage.EVENT_BONUS,
    DAILY_ASSETS["reward_claim"]: DailyPage.REWARD_CLAIM,
    DAILY_ASSETS["equip"]: DailyPage.EQUIP_PAGE,
    DAILY_ASSETS["social"]: DailyPage.SOCIAL_PAGE,
    DAILY_ASSETS["social_no_guild"]: DailyPage.SOCIAL_PAGE,
    DAILY_ASSETS["guild"]: DailyPage.GUILD_PAGE,
    DAILY_ASSETS["chat"]: DailyPage.CHAT_PAGE,
    DAILY_ASSETS["other"]: DailyPage.OTHER_PAGE,
    DAILY_ASSETS["wish_event"]: DailyPage.WISH_EVENT,
    DAILY_ASSETS["wish_page"]: DailyPage.WISH_PAGE,
    DAILY_ASSETS["wish_back"]: DailyPage.WISH_BACK_PAGE,
    DAILY_ASSETS["gift_event"]: DailyPage.GIFT_EVENT,
    DAILY_ASSETS["gift_page"]: DailyPage.GIFT_PAGE,
}


def daily_asset(reference_root: Path, name: str) -> Path:
    """Resolve a logical daily asset against the classification root."""

    return Path(reference_root) / DAILY_ASSETS[name]

# Account-specific lobby directory.  Each account gets a sub-directory under
# ``gameCapture/accounts/<email>/`` where the saved lobby screenshot lives.
_ACCOUNT_LOBBIES_ROOT = CAPTURE_ROOT / "accounts"

# OCR keyword hints for page detection.  When image matching is ambiguous these
# keywords (detected via HSV colour-mask region analysis) help disambiguate.
# Keys are Chinese characters/substrings; values are human-readable page hints.
_PAGE_HINT_KEYWORDS: dict[str, str] = {
    "祈愿": "WISH_PAGE",
    "使魔探险": "EXPEDITION_PAGE",
    "共鸣屋": "RESONANCE_PAGE",
    "虚轴之庭": "VOID_PAGE",
    "崩坏屋": "BROKEN_HOUSE",
    "商店": "SHOP_PAGE",
    "装备": "EQUIP_PAGE",
    "社交": "SOCIAL_PAGE",
    "游戏设置": "OTHER_PAGE",
    "用户中心": "OTHER_PAGE",
    "获得水晶": "OTHER_PAGE",
    "每日存在感": "PRESENCE_PAGE",
}

# Wish-page safe zone: only the top-left back button is allowed.
_WISH_BACK_BUTTON = (0.055, 0.085)

# Non-lobby sub-pages: when the recogniser returns one of these the bottom nav
# ``首页`` tab is visible and should be clicked to return to the lobby.
_NAV_SUB_PAGES = {
    DailyPage.EQUIP_PAGE,
    DailyPage.SOCIAL_PAGE,
    DailyPage.GUILD_PAGE,
    DailyPage.OTHER_PAGE,
}

# ── OCR keyword groups for page verification ──
# Image matching alone is unreliable during game events.  OCR cross-check:
# if the image match says PAGE_X but OCR extracts zero keywords from its set,
# the match is treated as a false hit and the page is reclassified as UNKNOWN.
_PAGE_OCR_KEYWORDS = {
    DailyPage.HOME: ["首页", "任务", "使魔", "装备", "祈愿"],
    DailyPage.PRESENCE: ["每日存在感", "存在感", "战力补强"],
    DailyPage.SHOP_ROOT: ["商店", "吼美", "礼包"],
    DailyPage.VOID_HOME: ["虚轴之庭", "虚轴"],
    DailyPage.VOID_READY: ["虚轴之庭", "战斗准备"],
    DailyPage.VOID_QUICK: ["快捷战斗", "虚轴"],
    DailyPage.VOID_DONE: ["快捷战斗", "完成", "虚轴"],
    DailyPage.FAMILIAR_LOVE: ["使魔的爱"],
    DailyPage.EXPEDITION: ["使魔探险", "探险"],
    DailyPage.EXPEDITION_REWARD: ["使魔探险", "奖励", "获得"],
    DailyPage.EXPEDITION_SELECT: ["使魔", "选择", "派遣"],
    DailyPage.RESONANCE: ["共鸣屋", "共鸣"],
    DailyPage.RESONANCE_CONFIRM: ["免费刷新", "共鸣"],
    DailyPage.RESONANCE_SPENT: ["零时之种", "共鸣"],
    DailyPage.EVENT_BONUS: ["活动", "BONUS", "关卡"],
    DailyPage.EQUIP_PAGE: ["编辑装备", "装备仓库", "空想神话", "储物箱"],
    DailyPage.SOCIAL_PAGE: ["社团", "好友", "消息"],
    DailyPage.GUILD_PAGE: ["社团名", "成员数", "活跃度"],
    DailyPage.CHAT_PAGE: ["聊天", "综合聊天", "发起新聊天"],
    DailyPage.OTHER_PAGE: ["游戏设置", "崩坏图书馆", "装备图鉴", "用户中心", "奖励兑换"],
    DailyPage.WISH_EVENT: ["祈愿", "活动"],
    DailyPage.WISH_PAGE: ["祈愿", "抽奖", "补给"],
    DailyPage.WISH_BACK_PAGE: ["商店", "礼包", "吼美"],
    DailyPage.GIFT_EVENT: ["礼包", "购买", "限时"],
    DailyPage.GIFT_PAGE: ["吼美礼包", "礼包", "零时赠礼"],
}


class DailyTaskId(str, Enum):
    STAMINA_300 = "消耗300体力"
    FREE_GIFT = "购买礼包商店商品"
    STAMINA_200 = "累计消耗200体力"
    VOID = "挑战虚轴之庭"
    FAMILIAR_LOVE = "通过使魔的爱"
    EXPEDITION = "派遣或收回使魔探险"
    RESONANCE = "刷新共鸣屋"
    REDEMPTION = "奖励兑换"
    GUILD_REWARD = "领取社团每日奖励"
    STAMINA_180 = "累计消耗180体力"


class TaskStatus(str, Enum):
    PENDING = "待检查"
    UNKNOWN = "未核实"
    IN_PROGRESS = "执行中"
    COMPLETED = "已完成"
    SKIPPED = "已跳过"
    BLOCKED = "需要介入"


EXECUTION_ORDER = [
    DailyTaskId.REDEMPTION,
    DailyTaskId.GUILD_REWARD,
    DailyTaskId.FREE_GIFT,
    DailyTaskId.VOID,
    DailyTaskId.FAMILIAR_LOVE,
    DailyTaskId.EXPEDITION,
    DailyTaskId.RESONANCE,
    DailyTaskId.STAMINA_180,
    DailyTaskId.STAMINA_200,
    DailyTaskId.STAMINA_300,
]

PRESENCE_ALIASES = {
    DailyTaskId.FREE_GIFT: ("战力补强", "礼包商店", "购买一件礼包"),
    DailyTaskId.VOID: ("世界这么大", "虚轴之庭"),
    DailyTaskId.FAMILIAR_LOVE: ("火线救援", "使魔的爱"),
    DailyTaskId.EXPEDITION: ("星辰的彼方", "派遣或收回"),
    DailyTaskId.RESONANCE: ("共鸣之力", "共鸣屋"),
    DailyTaskId.STAMINA_300: ("精益求精", "消耗300"),
    DailyTaskId.STAMINA_200: ("千锤百炼", "消耗200"),
    DailyTaskId.STAMINA_180: ("消耗180",),
}

_STAMINA_TASKS = {
    180: DailyTaskId.STAMINA_180,
    200: DailyTaskId.STAMINA_200,
    300: DailyTaskId.STAMINA_300,
}


@dataclass(frozen=True)
class PresenceSnapshot:
    frame: np.ndarray
    statuses: dict[DailyTaskId, TaskStatus]
    stamina_progress: dict[int, int]
    empty: bool
    reached_bottom: bool
    claimable_tasks: frozenset[DailyTaskId]


@dataclass
class DailyTaskResult:
    task: DailyTaskId
    status: TaskStatus = TaskStatus.PENDING
    detail: str = ""


@dataclass
class DailyReport:
    started_at: float = field(default_factory=time.time)
    void_challenge_confirmed: bool = False
    expedition_first_card_running: bool = False
    results: dict[DailyTaskId, DailyTaskResult] = field(
        default_factory=lambda: {task: DailyTaskResult(task) for task in EXECUTION_ORDER}
    )
    screenshots: list[Path] = field(default_factory=list)
    blocker: str = ""

    def mark(self, task: DailyTaskId, status: TaskStatus, detail: str = "") -> None:
        self.results[task] = DailyTaskResult(task, status, detail)


@dataclass(frozen=True)
class BonusRunStep:
    """One independently configured BONUS attempt.

    The game clears the double-ticket checkbox after every settlement. Keeping
    the choice on each step prevents a repeat attempt from silently falling
    back from 100 stamina to 50 stamina.
    """

    use_double_ticket: bool
    stamina_cost: int


@dataclass(frozen=True)
class BonusRunPlan:
    steps: tuple[BonusRunStep, ...]
    projected_progress: int
    remaining_stamina: int
    target_reached: bool


def plan_bonus_stamina_runs(
    current_progress: int,
    available_stamina: int,
    double_tickets: int,
    *,
    target: int = 300,
    base_cost: int = 50,
) -> BonusRunPlan:
    """Build a bounded plan without ever buying or exchanging stamina."""

    if min(current_progress, available_stamina, double_tickets, target, base_cost) < 0:
        raise ValueError("BONUS planning values must be non-negative")
    if base_cost == 0:
        raise ValueError("base_cost must be positive")

    progress = current_progress
    stamina = available_stamina
    tickets = double_tickets
    steps: list[BonusRunStep] = []
    while progress < target:
        remaining = target - progress
        use_double = tickets > 0 and stamina >= base_cost * 2 and remaining > base_cost
        cost = base_cost * 2 if use_double else base_cost
        if stamina < cost:
            break
        steps.append(BonusRunStep(use_double, cost))
        progress += cost
        stamina -= cost
        if use_double:
            tickets -= 1

    return BonusRunPlan(tuple(steps), progress, stamina, progress >= target)


class AutomationBlocked(RuntimeError):
    pass


class DailyAutomation:
    """Guarded building blocks for the daily task state machine.

    Every state-changing operation is followed by a bounded visual check.  A
    timeout saves a screenshot and raises AutomationBlocked; callers must never
    keep clicking after that exception.
    """

    def __init__(
        self,
        adb: AdbClient,
        serial: str,
        reference_dir: Path,
        artifact_dir: Path,
        timeout_seconds: float = 20.0,
        logger: Callable[[str], None] | None = None,
        account_email: str = "",
    ):
        self.adb = adb
        self.serial = serial
        self.timeout_seconds = timeout_seconds
        self.reference_dir = Path(reference_dir)
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or (lambda _message: None)
        self.account_email = account_email
        self.recognizer = ReferenceRecognizer(
            reference_dir,
            unknown_threshold=0.38,
            state_mapping=DAILY_REFERENCE_STATES,
            crop_content=True,
        )
        self.report = DailyReport()
        # Current values read from cumulative Presence rows, keyed by their
        # thresholds (180/200/300).  Task visibility alone cannot tell how
        # many 100-stamina BONUS runs are still required.
        self.presence_stamina_progress: dict[int, int] = {}
        self._presence_claimable: frozenset[DailyTaskId] = frozenset()
        self._presence_empty = False
        self._presence_reached_top = False
        self._presence_reached_bottom = False
        self._presence_full_scan: tuple[Path, ...] = ()
        self._presence_scan_frame: np.ndarray | None = None
        self._top_icon_templates = self._load_top_icon_templates()
        existing = [int(path.name.split("-", 1)[0]) for path in self.artifact_dir.glob("[0-9][0-9][0-9]-*.png")]
        self._sequence = max(existing, default=0)

    def _load_top_icon_templates(self) -> dict[str, np.ndarray]:
        icon_dir = self.reference_dir / "classification" / "top_icon"
        templates: dict[str, np.ndarray] = {}
        for path in icon_dir.glob("*.png"):
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                templates[path.stem] = image
        return templates

    @staticmethod
    def _scaled_template_score(region: np.ndarray, template: np.ndarray) -> float:
        """Return the best edge-template score over the supported UI scales."""

        region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        region_edge = cv2.Canny(region_gray, 55, 145)
        best = 0.0
        for scale in np.linspace(0.75, 2.05, 14):
            width = round(template.shape[1] * float(scale))
            height = round(template.shape[0] * float(scale))
            if width < 12 or height < 12 or width > region.shape[1] or height > region.shape[0]:
                continue
            resized = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA)
            edge = cv2.Canny(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), 55, 145)
            score = float(cv2.matchTemplate(region_edge, edge, cv2.TM_CCOEFF_NORMED).max())
            best = max(best, score)
        return best

    @staticmethod
    def _locate_scaled_colour_template(
        frame: np.ndarray,
        template: np.ndarray,
        search_box: tuple[float, float, float, float],
        scales: tuple[float, float] = (0.55, 2.20),
    ) -> tuple[float, float, float] | None:
        """Return normalized content coordinates and score for a small UI asset."""

        content = content_crop(frame)
        height, width = content.shape[:2]
        left, top, right, bottom = search_box
        x0, y0 = round(width * left), round(height * top)
        x1, y1 = round(width * right), round(height * bottom)
        region = content[y0:y1, x0:x1]
        if region.size == 0:
            return None
        best_score = -1.0
        best_center = None
        scale_values = scales[:1] if scales[0] == scales[1] else np.linspace(scales[0], scales[1], 20)
        for scale in scale_values:
            target_width = round(template.shape[1] * float(scale))
            target_height = round(template.shape[0] * float(scale))
            if (
                target_width < 12
                or target_height < 10
                or target_width > region.shape[1]
                or target_height > region.shape[0]
            ):
                continue
            resized = cv2.resize(
                template,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
            response = cv2.matchTemplate(region, resized, cv2.TM_CCOEFF_NORMED)
            _minimum, maximum, _minimum_point, maximum_point = cv2.minMaxLoc(response)
            if maximum > best_score:
                best_score = float(maximum)
                best_center = (
                    (x0 + maximum_point[0] + target_width / 2) / width,
                    (y0 + maximum_point[1] + target_height / 2) / height,
                )
        if best_center is None:
            return None
        return best_center[0], best_center[1], best_score

    def top_navigation_home_selected(self, frame: np.ndarray) -> tuple[bool, dict[str, float]]:
        """Verify the six-icon top bar and that HOME is the selected icon."""

        content = content_crop(frame)
        height, width = content.shape[:2]
        names = ("首页", "战斗", "装备", "商店", "社交", "其他")
        if width / max(1, height) <= 1.55:
            centres = (0.480, 0.580, 0.680, 0.780, 0.870, 0.960)
        else:
            centres = (0.512, 0.603, 0.692, 0.781, 0.870, 0.958)
        scores: dict[str, float] = {}
        recognised = 0
        for index, (name, centre_x) in enumerate(zip(names, centres)):
            x0 = max(0, round(width * (centre_x - 0.058)))
            x1 = min(width, round(width * (centre_x + 0.058)))
            y0, y1 = 0, min(height, round(height * 0.19))
            region = content[y0:y1, x0:x1]
            selected = self._top_icon_templates.get(f"{name}_选中ing")
            unselected = self._top_icon_templates.get(f"{name}_未选中")
            if selected is None or unselected is None or region.size == 0:
                return False, scores
            selected_score = self._scaled_template_score(region, selected)
            unselected_score = self._scaled_template_score(region, unselected)
            scores[f"{name}_选中"] = selected_score
            scores[f"{name}_未选中"] = unselected_score
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            scores[f"{name}_青色高亮"] = float((
                (hsv[:, :, 0] >= 80)
                & (hsv[:, :, 0] <= 110)
                & (hsv[:, :, 1] >= 70)
                & (hsv[:, :, 2] >= 150)
            ).mean())
            expected = selected_score if index == 0 else unselected_score
            if expected >= 0.34:
                recognised += 1

        other_highlights = [scores[f"{name}_青色高亮"] for name in names[1:]]
        # Selection is primarily encoded by the cyan illuminated backing.
        # Template scores establish icon identity/structure; cyan establishes
        # which one of the six is selected.
        home_selected = (
            scores["首页_选中"] >= 0.34
            and scores["首页_青色高亮"] >= 0.08
            and scores["首页_青色高亮"] >= max(other_highlights, default=0.0) + 0.045
        )
        # Translucent unselected buttons can pick up an animated lobby's
        # background. Their inner navigation symbols have a separate matcher.
        return bool(home_selected and (recognised >= 5 or in_game_navigation_visible(frame))), scores

    @staticmethod
    def lobby_left_sidebar_visible(frame: np.ndarray) -> bool:
        """Verify that all five persistent left-side lobby controls are present."""

        content = content_crop(frame)
        height, width = content.shape[:2]
        hits = 0
        for centre_y in (0.23, 0.36, 0.49, 0.62, 0.75):
            region = content[
                max(0, round(height * (centre_y - 0.065))) : round(height * (centre_y + 0.065)),
                0 : round(width * 0.095),
            ]
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            white = float((gray >= 175).mean())
            edge = float((cv2.Canny(gray, 55, 145) > 0).mean())
            if white >= 0.035 and edge >= 0.045:
                hits += 1
        return hits == 5

    def capture(self, label: str, *, frame: np.ndarray | None = None) -> np.ndarray:
        if frame is None:
            frame = self.adb.screenshot(self.serial)
        self._sequence += 1
        safe_label = "".join("-" if char in '<>:"/\\|?*' else char for char in label)
        path = self.artifact_dir / f"{self._sequence:03d}-{safe_label}.png"
        cv2.imencode(".png", frame)[1].tofile(path)
        self.report.screenshots.append(path)
        return frame

    def recognize(self, frame: np.ndarray | None = None):
        frame = frame if frame is not None else self.adb.screenshot(self.serial)
        return self.recognizer.recognize(frame, limit=3)

    def tap_content(self, frame: np.ndarray, x_ratio: float, y_ratio: float) -> tuple[int, int]:
        point = content_bounds(frame).point(x_ratio, y_ratio)
        self.adb.tap(self.serial, *point)
        return point

    def tap_frame(self, frame: np.ndarray, x_ratio: float, y_ratio: float) -> tuple[int, int]:
        """Tap relative to the complete ADB frame, bypassing content-bound inference."""
        height, width = frame.shape[:2]
        point = (
            min(width - 1, max(0, round(width * x_ratio))),
            min(height - 1, max(0, round(height * y_ratio))),
        )
        self.adb.tap(self.serial, *point)
        return point

    def tap_top_home(self, frame: np.ndarray) -> tuple[int, int]:
        """Tap the persistent top HOME control using full-frame game geometry."""
        point = self.tap_frame(frame, 0.505, 0.085)
        self.logger(f"顶部首页：按完整模拟器画面点击，像素坐标={point}")
        return point

    def swipe_content(
        self,
        frame: np.ndarray,
        start: tuple[float, float],
        end: tuple[float, float],
        duration_ms: int = 650,
    ) -> None:
        bounds = content_bounds(frame)
        x1, y1 = bounds.point(*start)
        x2, y2 = bounds.point(*end)
        self.adb.swipe(self.serial, x1, y1, x2, y2, duration_ms)

    def wait_for_change(self, before: np.ndarray, label: str, threshold: float = 0.055) -> np.ndarray:
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            time.sleep(0.8)
            current = self.adb.screenshot(self.serial)
            if visual_distance(before, current) >= threshold:
                self.logger(f"{label}：画面已变化")
                return current
        frame = self.capture(f"BUG-{label}-timeout")
        self.report.blocker = f"{label} 后 {self.timeout_seconds:g} 秒内页面没有有效变化"
        raise AutomationBlocked(self.report.blocker)

    def wait_for_page(
        self,
        pages: set[DailyPage],
        label: str,
        timeout_seconds: float | None = None,
    ) -> np.ndarray:
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = time.monotonic() + timeout
        best = None
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            time.sleep(0.8)
            frame = self.adb.screenshot(self.serial)
            best = self.recognize(frame)[0]
            if best.state in pages:
                self.logger(f"{label}：识别为 {best.state.value} ({best.score:.0%})")
                return frame
        self.capture(f"BUG-{label}-unknown")
        detail = "无识别结果" if best is None else f"最接近 {best.reference_name} ({best.score:.0%})"
        self.report.blocker = f"等待 {label} 超时；{detail}"
        raise AutomationBlocked(self.report.blocker)

    def wait_for_state(
        self,
        check: Callable[[np.ndarray], bool],
        label: str,
        *,
        timeout: float = 5.0,
        recheck_at_timeout: bool = False,
    ) -> np.ndarray:
        """Wait for a specific positive postcondition after an input."""
        deadline = time.monotonic() + timeout
        while True:
            self.adb.raise_if_cancelled()
            current = self.adb.screenshot(self.serial)
            if check(current):
                return current
            if time.monotonic() >= deadline:
                evidence = self.adb.screenshot(self.serial)
                if recheck_at_timeout and check(evidence):
                    return evidence
                self.capture(f"BUG-{label}-unverified", frame=evidence)
                raise AutomationBlocked(f"未能确认{label}")
            time.sleep(0.5)

    def wait_for_stable(
        self,
        label: str,
        threshold: float = 0.012,
        stable_samples: int = 2,
    ) -> np.ndarray:
        """Wait for loading/transition animation to settle before locating controls."""

        deadline = time.monotonic() + self.timeout_seconds
        previous = self.adb.screenshot(self.serial)
        stable = 0
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            time.sleep(0.8)
            current = self.adb.screenshot(self.serial)
            if visual_distance(previous, current) < threshold:
                stable += 1
                if stable >= stable_samples:
                    self.logger(f"{label}：画面已稳定")
                    return current
            else:
                stable = 0
            previous = current
        self.capture(f"BUG-{label}-unstable")
        self.report.blocker = f"等待 {label} 稳定超时"
        raise AutomationBlocked(self.report.blocker)

    def wait_for_feature(
        self,
        template: np.ndarray,
        label: str,
        *,
        ratio_test: float = 0.70,
        min_inliers: int = 30,
        min_inlier_ratio: float = 0.70,
    ):
        """Wait for a control instead of requiring an animated page to settle."""

        deadline = time.monotonic() + self.timeout_seconds
        best = None
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            frame = self.adb.screenshot(self.serial)
            best = locate_feature_template(frame, template, ratio_test=ratio_test)
            if best is not None and best.inliers >= min_inliers and best.inlier_ratio >= min_inlier_ratio:
                self.logger(f"{label}：已定位 ({best.inliers} 内点 / {best.inlier_ratio:.0%})")
                return frame, best
            time.sleep(0.8)
        self.capture(f"BUG-{label}-not-found")
        detail = "未定位" if best is None else f"{best.inliers} 内点 / {best.inlier_ratio:.0%}"
        self.report.blocker = f"等待 {label} 超时；{detail}"
        raise AutomationBlocked(self.report.blocker)

    def open_presence_from_home(self, frame: np.ndarray) -> np.ndarray:
        """Open the task hub, then explicitly choose the Presence tab.

        The game remembers the last side tab, so entering the task hub is not a
        reliable guarantee that Presence is already selected.
        """

        # The top navigation returns a HOME-looking frame slightly before the
        # left sidebar accepts input.  Refresh after a short activation delay
        # instead of tapping the transitional frame and waiting for a timeout.
        time.sleep(1.5)
        ready = self.adb.screenshot(self.serial)
        if self.is_presence_page(ready):
            return ready
        if self.is_lobby(ready):
            self.tap_content(ready, 0.045, 0.23)
            self.wait_for_change(ready, "进入任务栏", threshold=0.04)
            time.sleep(1.5)
            hub = self.adb.screenshot(self.serial)
        else:
            hub = ready
        if self.is_presence_page(hub):
            return hub
        # Verify the side-tab text locally before clicking. The main quest
        # list and its transition are frequently classified as Presence.
        if not self._presence_tab_visible(hub):
            self.capture("BUG-presence-tab-not-found")
            raise AutomationBlocked("任务栏未确认存在感页签")
        self.tap_content(hub, 0.062, 0.427)
        try:
            presence = self.wait_for_state(self.is_presence_page, "每日存在感徽标", timeout=5.0)
        except AutomationBlocked:
            latest = self.adb.screenshot(self.serial)
            if self.is_presence_page(latest):
                return latest
            if not self._presence_tab_visible(latest):
                raise
            self.tap_content(latest, 0.062, 0.427)
            presence = self.wait_for_state(self.is_presence_page, "每日存在感徽标重试", timeout=5.0)
        self.logger("每日存在感页面：核心徽标验证通过")
        return presence

    @staticmethod
    def _presence_tab_visible(frame: np.ndarray) -> bool:
        content = content_crop(frame)
        height, width = content.shape[:2]
        sidebar = content[round(height * .36):round(height * .50), :round(width * .12)]
        words = "".join(_get_ocr().readtext(sidebar, detail=0))
        return "存在感" in words

    def is_presence_page(self, frame: np.ndarray) -> bool:
        badge = self.recognizer.load_reference(DAILY_ASSETS["presence_badge"])
        match = locate_feature_template(frame, badge, ratio_test=0.72)
        return match is not None and match.inliers >= 10

    def normalize_home_after_login(self, frame: np.ndarray, max_layers: int = 4) -> np.ndarray:
        """Close bounded, known lobby promotion/announcement overlays.

        Account login can report a rendered game UI before the promotion and
        announcement layers are dismissed.  Only the two tested upper-right X
        locations are attempted, and every tap must produce a visible change.
        """

        current = self.dismiss_expedition_stamina_overflow(frame)
        # Promotion cards place their X beside the card, whereas the full-width
        # announcement panel places it almost flush with the content edge.
        close_points = ((0.868, 0.263), (0.989, 0.102))
        for _ in range(max_layers + 1):
            if login_account_switch_visible(current):
                self.capture("BUG-login-page-routed-to-post-login-normalizer")
                raise AutomationBlocked(
                    "仍处于账号登录/切换页面，已禁止执行登录后弹窗关闭动作"
                )
            state = self.recognize(current)[0].state
            if state == DailyPage.HOME:
                return current
            if state in {DailyPage.WISH_EVENT, DailyPage.GIFT_EVENT}:
                current = self._enter_post_login_activity_popup(current)
                return self.normalize_to_home(current)
            if state == DailyPage.WISH_PAGE:
                return self.post_login_to_lobby()
            if state == DailyPage.GIFT_PAGE:
                return self.normalize_to_home(current)
            changed = False
            for point in close_points:
                self.tap_content(current, *point)
                time.sleep(0.8)
                after = self.adb.screenshot(self.serial)
                if visual_distance(current, after) >= 0.018:
                    current = after
                    changed = True
                    break
            if not changed:
                self.capture("BUG-login-overlay-not-closable")
                raise AutomationBlocked("登录后页面不是大厅，且已知推广/公告关闭按钮均无响应")
        self.capture("BUG-login-overlays-too-many")
        raise AutomationBlocked("登录后连续弹层超过安全上限")

    def return_home_via_top_nav(self, frame: np.ndarray, label: str = "返回大厅") -> np.ndarray:
        """Use the persistent top ``首页`` button after finishing a task."""

        self.tap_top_home(frame)
        deadline = time.monotonic() + self.timeout_seconds
        latest = frame
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            latest = self.adb.screenshot(self.serial)
            if self.is_lobby(latest):
                self.logger(f"{label}：大厅结构匹配成功")
                return latest
            time.sleep(0.8)

        self.capture(f"BUG-{label}-lobby-not-found")
        nearest = self.recognize(latest)[0]
        self.report.blocker = (
            f"等待 {label} 超时；大厅结构未匹配；"
            f"整图分类器最近似 {nearest.reference_name} ({nearest.score:.0%})"
        )
        raise AutomationBlocked(self.report.blocker)

    # ── Lobby detection & navigation ────────────────────────────────────

    # ── Account-specific lobby persistence ────────────────────────────────

    def save_account_lobby(self, frame: np.ndarray) -> Path:
        """Save *frame* as the account-specific clean lobby reference.

        Each account gets its own sub-directory under
        ``gameCapture/accounts/<email>/``.  This per-account reference makes
        lobby detection reliable across different event banners, promotions and
        bottom-nav layouts that otherwise confuse the shared reference set.
        """
        if not self.account_email:
            raise AutomationBlocked("未设置账号邮箱，无法保存大厅截图")
        account_dir = _ACCOUNT_LOBBIES_ROOT / self.account_email
        account_dir.mkdir(parents=True, exist_ok=True)
        path = account_dir / "大厅.png"
        cv2.imencode(".png", frame)[1].tofile(path)
        self.logger(f"已保存账号大厅截图：{path}")
        return path

    def _load_account_lobby_template(self) -> np.ndarray | None:
        if not self.account_email:
            return None
        path = _ACCOUNT_LOBBIES_ROOT / self.account_email / "大厅.png"
        if not path.is_file():
            return None
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

    # ── OCR helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _ocr_text(frame: np.ndarray) -> str:
        """Extract Chinese text from the game content area via easyocr.

        Returns a single space-joined string of all detected text items.
        The reader singleton avoids reloading the model on every call.
        """
        content = content_crop(frame)
        reader = _get_ocr()
        results = reader.readtext(content, detail=0)
        return " ".join(results)

    @classmethod
    def _ocr_verify_page(cls, page: DailyPage, ocr_text: str, image_score: float) -> bool:
        """Return True when OCR text confirms the image-match claim.

        A page match is only valid when OCR finds at least one keyword from the
        page's expected keyword set OR the image score is very high (>= 0.55)
        which typically means an exact pixel-level match where OCR isn't needed.
        """
        if image_score >= 0.55:
            return True
        keywords = _PAGE_OCR_KEYWORDS.get(page, [])
        if not keywords:
            return True  # no OCR keywords defined → trust image match
        return any(kw in ocr_text for kw in keywords)

    def _identify_page(self, frame: np.ndarray) -> tuple[DailyPage, float, str, str]:
        """Reliably identify the current page with OCR cross-verification.

        Returns (page, image_score, ocr_text, top_ref_name).
        The OCR text is returned so callers can reuse it without re-OCRing.
        """
        best = self.recognize(frame)[0]
        ocr_text = self._ocr_text(frame)
        # The Void Court settlement and the boss-ready page share most of their
        # background, so a whole-screen image score alone cannot distinguish
        # them.  In particular, the old unconditional 30% acceptance repeatedly
        # treated the ready page as a settlement and kept tapping an inert point.
        compact_ocr = "".join(ocr_text.split())
        void_ready_markers = ("选择助战好友", "今日免费", "已参与次数", "最终阶段")
        if best.state == DailyPage.VOID_DONE:
            if "战斗结算" in compact_ocr:
                return best.state, best.score, ocr_text, best.reference_name
            if any(marker in compact_ocr for marker in void_ready_markers):
                self.logger("虚轴页面消歧：检测到准备页文字，不采用相似的结算整图")
                return DailyPage.VOID_READY, best.score, ocr_text, best.reference_name
            self.logger(
                f"虚轴页面消歧：结算整图相似度 {best.score:.0%}，"
                "但未检测到“战斗结算”，暂不按结算页处理"
            )
            return DailyPage.UNKNOWN, best.score, ocr_text, best.reference_name
        if best.state != DailyPage.UNKNOWN and self._ocr_verify_page(
            best.state, ocr_text, best.score
        ):
            return best.state, best.score, ocr_text, best.reference_name
        # Image match not verified by OCR → mark as UNKNOWN
        self.logger(
            f"OCR 未验证图像匹配：图像={best.reference_name}({best.score:.0%})，"
            f"OCR文本='{ocr_text[:120]}'"
        )
        return DailyPage.UNKNOWN, best.score, ocr_text, best.reference_name

    # ── Lobby detection ───────────────────────────────────────────────────

    def is_lobby(self, frame: np.ndarray | None = None) -> bool:
        """Confirm the selected home tab and the lobby's persistent controls."""
        current = frame if frame is not None else self.adb.screenshot(self.serial)
        best = self.recognize(current)[0]

        # Hard exclusions first — these are definitely NOT the lobby
        if best.state in {DailyPage.WISH_EVENT, DailyPage.WISH_PAGE, DailyPage.WISH_BACK_PAGE}:
            return False
        if best.state in {DailyPage.PRESENCE, DailyPage.REWARD_CLAIM}:
            return False
        if best.state in _NAV_SUB_PAGES:
            self.logger(f"当前在 {best.state.value}，不是大厅")
            return False

        # Primary structural evidence supplied specifically for this purpose:
        # the top navigation is present, HOME is selected, and the five
        # persistent lobby-side controls are simultaneously visible.  This is
        # independent of character, room background and dialogue text.
        top_home, _ = self.top_navigation_home_selected(current)
        if top_home and self.lobby_left_sidebar_visible(current):
            self.logger(
                "大厅结构匹配：首页已选中，顶部导航与左侧五图标已确认"
            )
            return True

        # Do not fall back to OCR or a whole-screen lobby snapshot here. Every
        # in-game sub-page retains words such as 首页/装备 and much of the same
        # background; those weak signals previously classified Familiar Love
        # as lobby. The dedicated navigation and sidebar structure above is
        # the authoritative lobby definition.
        return False

    # ── Navigation helpers ────────────────────────────────────────────────

    # Modal-dialog states that block home button clicks.
    _MODAL_DIALOGS = {
        DailyPage.RESONANCE_CONFIRM,
        DailyPage.RESONANCE_SPENT,
        DailyPage.VOID_QUICK,
        DailyPage.VOID_DONE,
        DailyPage.EXPEDITION_REWARD,
    }

    # Shop/merchant branch pages — back arrow unwinds one level at a time.
    _SHOP_BRANCH_PAGES = {
        DailyPage.RESONANCE,
        DailyPage.RESONANCE_CONFIRM,
        DailyPage.RESONANCE_SPENT,
    }

    # Dismiss positions — tried in order until one produces a visible change.
    _DISMISS_POINTS = (
        (0.920, 0.085),   # top-right close/X
        (0.610, 0.640),   # cancel button (right side)
        (0.392, 0.640),   # confirm button (left side)
        (0.860, 0.860),   # lower-right blank
        (0.989, 0.102),   # upper-right X
        (0.500, 0.620),   # screen centre
    )

    # Home-button positions — tried in priority order.
    # The adaptive bottom tab position is computed at runtime.
    _TOP_HOME_BTN = (0.480, 0.085)       # top-bar "首页"
    _TOP_BACK_BTN = (0.055, 0.085)       # top-left back arrow

    @staticmethod
    def _screen_dimmed(frame: np.ndarray) -> bool:
        """Return True when the screen is darkened by a modal overlay."""
        gray = cv2.cvtColor(content_crop(frame), cv2.COLOR_BGR2GRAY)
        return float(gray.mean()) < 100.0

    def _scan_home_tab(self, frame: np.ndarray) -> tuple[float, float]:
        """Adaptively locate the bottom-nav home tab.

        The home tab is the LEFTMOST icon on the bottom bar.  On many accounts it
        is a pure house icon without a text label, which makes brightness-only
        scanning unreliable.  We try two strategies:

        1. Edge-density scan: the home icon has sharp edges even when dark.
        2. Fixed-position fallback: try progressively wider x positions.
        """
        h, w = frame.shape[:2]
        bottom_strip = frame[int(h * 0.95):h, :, :]
        gray = cv2.cvtColor(bottom_strip, cv2.COLOR_BGR2GRAY)

        # Edge-density along the bottom strip — icons have edges even when dark
        edges = cv2.Canny(gray, 40, 120)
        col_edges = edges.mean(axis=0).astype(float)

        # Find the leftmost edge cluster (width >= 4px, edges >= threshold)
        threshold = max(col_edges.max() * 0.4, 3.0)
        clusters: list[tuple[float, int]] = []  # (x_ratio, width)
        in_cluster = False
        start = 0
        for i, val in enumerate(col_edges):
            if val >= threshold and not in_cluster:
                in_cluster = True
                start = i
            elif val < threshold and in_cluster:
                in_cluster = False
                width = i - start
                if width >= 4:
                    cx = (start + i) / 2 / w
                    clusters.append((cx, width))

        if clusters:
            self.logger(
                f"底部边缘检测: {len(clusters)} 个图标, "
                f"最左={clusters[0][0]:.3f} (宽{clusters[0][1]}px)"
            )
            return (clusters[0][0], 0.980)

        # Fallback: try a range of low x positions (home tab is always leftmost)
        self.logger("底部边缘扫描未检测到图标，使用固定偏移序列")
        return _HOME_TAB_DEFAULT

    def _dismiss_modal(self, frame: np.ndarray) -> np.ndarray | None:
        """Try every dismiss position.  Return new frame on success or None."""
        for point in self._DISMISS_POINTS:
            self.tap_content(frame, *point)
            time.sleep(0.6)
            after = self.adb.screenshot(self.serial)
            if visual_distance(frame, after) >= 0.015:
                self.logger("对话框已关闭")
                return after
        return None

    def _click_home_button(self, frame: np.ndarray) -> np.ndarray | None:
        """Try all known HOME-button positions.  Return new frame on success.

        Priority: top HOME button → adaptive bottom tab → wider scan.
        When the adaptive bottom tab fails, we try a range of x positions
        from 0.025 to 0.125 to find the unlabeled home icon.
        """
        home_tab = self._scan_home_tab(frame)
        positions = [
            ("顶部首页", self._TOP_HOME_BTN[0], self._TOP_HOME_BTN[1]),
            ("底部首页", home_tab[0], home_tab[1]),
        ]
        # Wide sweep: the home tab is always the leftmost bottom element.
        # Try progressively wider x positions.
        for x_ratio in (0.030, 0.050, 0.070, 0.090, 0.110, 0.130):
            positions.append((f"底部扫描{x_ratio:.3f}", x_ratio, 0.980))

        for label, x, y in positions:
            if label == "顶部首页":
                self.tap_top_home(frame)
            else:
                self.tap_content(frame, x, y)
            time.sleep(0.8)
            after = self.adb.screenshot(self.serial)
            if visual_distance(frame, after) >= 0.018:
                self.logger(f"{label}按钮生效 (dist={visual_distance(frame, after):.3f})")
                return after
        return None

    def _close_overlay_and_retry(self, frame: np.ndarray) -> np.ndarray | None:
        """Try to close any overlay/dialog blocking the home button."""
        # Check for expedition reward overlay (cyan center panel)
        if self.expedition_reward_overlay_visible(frame) and "获得奖励" in self._quick_battle_text(
            frame, (.36, .25, .64, .39),
        ):
            self.logger("检测到使魔探险奖励遮罩，关闭中")
            self.tap_content(frame, 0.82, 0.85)
            time.sleep(1.0)
            after = self.adb.screenshot(self.serial)
            if visual_distance(frame, after) >= 0.015:
                return after

        # Generic dimmed screen
        if self._screen_dimmed(frame):
            self.logger("画面偏暗，尝试关闭遮罩")
            # Start from a blank upper-right area. On result screens the old
            # centre-first tap could hit a reward icon and open its tooltip.
            for px, py in ((0.82, 0.45), (0.86, 0.86), (0.50, 0.75)):
                self.tap_content(frame, px, py)
                time.sleep(0.6)
                after = self.adb.screenshot(self.serial)
                if visual_distance(frame, after) >= 0.015:
                    return after

        # Modal dialog
        return self._dismiss_modal(frame)

    # ── Post-login: activity popup → wish → back → store → home ────────

    def _enter_post_login_activity_popup(self, frame: np.ndarray) -> np.ndarray:
        """Click either post-login activity popup first, then classify its destination.

        The two popup artworks do not need to be distinguished before clicking.
        The reliable decision point is the page reached afterwards.
        """

        self.logger("检测到登录后活动弹窗；不预判弹窗类型，统一点击弹窗主体")
        self.tap_content(frame, 0.50, 0.55)
        landed = self.wait_for_change(frame, "打开登录后活动弹窗", threshold=0.025)
        destination = self.recognize(landed)[0]
        if destination.state == DailyPage.GIFT_PAGE:
            self.logger("点击后落到吼美礼包界面，推断刚才是付费礼包弹窗")
        elif destination.state == DailyPage.WISH_PAGE:
            self.logger("点击后落到祈愿界面，推断刚才是祈愿活动弹窗")
        else:
            self.logger(
                f"点击后落地页暂未明确识别（当前最佳状态：{destination.state.value}），"
                "交由大厅归一化流程继续复核"
            )
        return landed

    def _dismiss_shop_token_expiry_notice(self, frame: np.ndarray) -> np.ndarray:
        self.logger("商店活动代币到期提示：点击确认")
        self.tap_content(frame, *SHOP_TOKEN_EXPIRY_CONFIRM)
        return self.wait_for_state(
            lambda image: post_login_state(image) is PostLoginState.SHOP,
            "关闭活动代币到期提示并返回商店总览",
        )

    def post_login_to_lobby(self) -> np.ndarray:
        """Navigate from a post-login activity popup/landing page to the lobby.

        Flow (per user instruction):
        1. Click either activity popup without trying to distinguish its artwork.
        2. Classify the resulting page.
        3a. Wish page → top-left back ONLY → store → HOME.
        3b. Houmei gift page → HOME directly.

        After arriving at the lobby, save it as the account-specific reference.
        """
        self.logger("开始登录后活动路线：先点击弹窗，再根据落地页选择返回路径")

        current = self.adb.screenshot(self.serial)
        best = self.recognize(current)[0]

        # Step 1: both popup types deliberately share the exact same action.
        if best.state in {DailyPage.WISH_EVENT, DailyPage.GIFT_EVENT}:
            current = self._enter_post_login_activity_popup(current)
            best = self.recognize(current)[0]

        # Step 2: decide solely from the page reached after the click.
        if best.state == DailyPage.WISH_PAGE:
            self.logger("祈愿界面：仅点击左上角返回按钮（严禁其他点击）")
            self.tap_content(current, *_WISH_BACK_BUTTON)
            time.sleep(2.0)
            current = self.adb.screenshot(self.serial)
        elif best.state == DailyPage.GIFT_PAGE:
            self.logger("吼美礼包界面：直接点击首页返回大厅")

        # Step 3: both landing routes now expose a safe HOME control.
        self.logger("点击首页按钮返回大厅")
        for i in range(5):
            if shop_token_expiry_notice_visible(current):
                current = self._dismiss_shop_token_expiry_notice(current)
            if self.is_lobby(current):
                self.logger("已通过祈愿路线到达大厅")
                self.save_account_lobby(current)
                return current
            after = self._click_home_button(current)
            if after is not None:
                current = after
            else:
                time.sleep(0.5)
                current = self.adb.screenshot(self.serial)

        if self.is_lobby(current):
            self.save_account_lobby(current)
            return current
        raise AutomationBlocked("祈愿路线未能到达大厅")

    # ── Main navigation: return to lobby ─────────────────────────────────

    def normalize_to_home(self, frame: np.ndarray, max_attempts: int = 12) -> np.ndarray:
        """Return to the lobby.

        Core principle: if a HOME button is visible, click it.
        Do NOT use the Android back key — it often loops between pages.

        Strategy per attempt:
        1. Already lobby? → return.
        2. Wish page? → safe wish route.
        3. Home button visible? → click it.
        4. Overlay/modal blocking? → close it.
        5. Known sub-page? → click home tab or top-left back.
        6. Fallback: left sidebar → Presence → top HOME.
        """
        current = frame

        for attempt in range(max_attempts):
            if self.is_presence_page(current):
                for exit_attempt in range(2):
                    self.tap_content(current, .049, .202)
                    try:
                        return self.wait_for_state(self.is_lobby, "退出任务面板并返回大厅")
                    except AutomationBlocked:
                        current = self.adb.screenshot(self.serial)
                        if self.is_lobby(current):
                            return current
                        if exit_attempt == 1 or not self.is_presence_page(current):
                            raise
                        self.logger("任务面板返回未响应，确认仍在原页后重试一次")
            # Safety boundary: none of the lobby recovery close points are
            # allowed on the title/login surface.  The upper-right account
            # switch control is close to the announcement X and a false tap
            # opens the account-information dialog.
            if login_account_switch_visible(current) and (
                login_state(current) != LoginState.UNKNOWN
                or not in_game_navigation_visible(current)
            ):
                self.capture("BUG-login-page-routed-to-home-normalizer")
                raise AutomationBlocked(
                    "仍处于账号登录/切换页面，已禁止执行公告或弹窗关闭动作"
                )
            if shop_token_expiry_notice_visible(current):
                current = self._dismiss_shop_token_expiry_notice(current)
                continue
            # Full announcement panels have a large cyan X in the upper-right
            # content corner. They are neither dimmed modals nor ordinary game
            # pages, so close this strong structure before OCR/fallback scans.
            if post_login_announcement_visible(current):
                # Require a stable announcement across multiple frames. The
                # layered title page can transiently resemble its cyan X.
                verified = current
                stable_announcement_frames = 1
                for _ in range(2):
                    time.sleep(1.0)
                    verified = self.adb.screenshot(self.serial)
                    if login_account_switch_visible(verified) and (
                        login_state(verified) != LoginState.UNKNOWN
                        or not in_game_navigation_visible(verified)
                    ):
                        self.capture("BUG-login-page-routed-to-home-normalizer")
                        raise AutomationBlocked(
                            "仍处于账号登录/切换页面，已禁止执行公告或弹窗关闭动作"
                        )
                    if not post_login_announcement_visible(verified):
                        stable_announcement_frames = 0
                        break
                    stable_announcement_frames += 1
                if stable_announcement_frames != 3:
                    current = verified
                    continue
                current = verified
                self.logger("检测到公告面板右上角关闭结构，关闭公告")
                self.tap_content(current, 0.900, 0.108)
                time.sleep(1.2)
                current = self.adb.screenshot(self.serial)
                continue

            # Claiming Presence while stamina is already over the cap opens a
            # white “信息提示” dialog. Its blue confirmation button is almost
            # identical to the login-reward claim control (97% false match in
            # the live run), so handle its explicit text first.
            overlay_text = "".join(
                "".join(str(item).split())
                for item in _get_ocr().readtext(content_crop(current), detail=0)
            )
            if "购买成功" in overlay_text and self.free_gift_shop_visible(current):
                current = self._dismiss_free_gift_result(current)
                continue
            if "信息提示" in overlay_text and (
                "体力已经达到上限" in overlay_text or "溢出部分" in overlay_text
            ):
                self.logger("存在感奖励导致体力溢出：确认提示并继续返回大厅")
                self.tap_content(current, 0.500, 0.635)
                time.sleep(1.0)
                current = self.adb.screenshot(self.serial)
                continue

            # Login reward chain is ordered before the normal lobby/activity
            # navigation: daily sign-in -> optional birthday claim -> activity
            # popup. These full-screen panels do not expose a usable HOME tab.
            login_asset_dir = (
                self.reference_dir
                / "classification/basicStatus/登入后弹窗及其跳转可能"
                if hasattr(self, "reference_dir")
                else None
            )
            reward_action = None
            reward_label = ""
            for filename, label, region in (() if login_asset_dir is None else (
                ("生日奖励领取按钮.png", "生日奖励", (0.28, 0.38, 0.78, 0.92)),
                ("领取按钮.png", "每日签到/生日奖励", (0.45, 0.42, 0.88, 0.90)),
            )):
                template = self._load_template(login_asset_dir / filename, label)
                match = self._locate_scaled_colour_template(current, template, region)
                # Genuine full-HD login reward controls matched at ~97% in the
                # live run.  A 55-58% score also occurs on unrelated blue/white
                # game pages (notably Void Court), so it is not safe enough to
                # authorize a click here.
                if match is not None and match[2] >= 0.80:
                    reward_action = match
                    reward_label = label
                    break
            if reward_action is not None and any(
                keyword in overlay_text for keyword in ("签到", "生日", "登录奖励")
            ):
                self.logger(f"登录奖励链：领取{reward_label}（匹配 {reward_action[2]:.0%}）")
                self.tap_content(current, reward_action[0], reward_action[1])
                time.sleep(1.2)
                current = self.adb.screenshot(self.serial)
                continue

            if self.is_lobby(current):
                self.logger("已在主界面")
                return current

            # OCR-augmented page identification
            page, score, ocr_text, ref_name = self._identify_page(current)
            compact_ocr = "".join(ocr_text.split())

            if hasattr(self, "reference_dir") and all(
                label in compact_ocr for label in ("快捷战斗", "确定", "取消")
            ):
                dialog = self._load_template(
                    daily_asset(self.reference_dir, "void_ready").parent / "快捷战斗提示窗口示意图.png",
                    "快捷战斗确认窗",
                )
                match = locate_feature_template(current, dialog, ratio_test=.72)
                if match is not None and match.inliers >= 100 and match.inlier_ratio >= .80:
                    self.logger("退出尚未提交的快捷战斗确认窗")
                    self._tap_quick_feature(current, match, dialog, .73, .87)
                    current = self.wait_for_change(current, "关闭快捷战斗确认窗", threshold=.020)
                    continue

            if hasattr(self, "reference_dir") and "角色等级" in compact_ocr:
                point = self._level_up_confirmation_point(current, compact_ocr)
                if point is not None:
                    self.logger("检测到角色升级结算，关闭已确认的结算层")
                    self.tap_content(current, *point)
                    current = self.wait_for_change(current, "关闭角色升级结算", threshold=.025)
                    continue

            # The rotating boss artwork and reward icons make the full-page
            # Void Court settlement template unstable. Its labels are stable.
            if "结算" in compact_ocr and hasattr(self, "reference_dir"):
                button = self._load_template(
                    daily_asset(self.reference_dir, "void_ready").parent / "关闭结算信息的底部确定按钮.png",
                    "快捷战斗结算确定",
                )
                point = self._quick_battle_settlement(current, button)
                if point is not None:
                    self.logger("检测到快捷战斗结算，关闭已确认的结算层")
                    current = self._close_quick_battle_result(current, button, point)
                    continue

            # Generic dim-screen recovery can accidentally open a reward item
            # tooltip. Close it first, then classify the underlying settlement.
            if (
                page == DailyPage.UNKNOWN
                and "持有数" in compact_ocr
                and any(label in compact_ocr for label in ("金币", "水晶", "经验"))
            ):
                self.logger("检测到结算奖励物品说明，先点击空白区域关闭")
                self.tap_content(current, 0.780, 0.600)
                current = self.wait_for_change(
                    current,
                    "关闭结算奖励物品说明",
                    threshold=0.015,
                )
                continue
            self.logger(
                f"导航至大厅 (尝试 {attempt + 1}/{max_attempts}): "
                f"图像={ref_name}({score:.0%}) 页面={page.value} OCR='{ocr_text[:80]}'"
            )

            if in_game_navigation_visible(current) and hasattr(self, "reference_dir"):
                if "参与次数" in compact_ocr and "阶段" in compact_ocr and self._void_stage_progress(current) is not None:
                    launch = self._load_template(
                        daily_asset(self.reference_dir, "void_ready").parent / "虚轴之庭出击按钮参考图.png",
                        "虚轴之庭出击",
                    )
                    self.logger("虚轴之庭备战页：先返回出击页，再回大厅")
                    self.tap_content(current, .045, .186)
                    current = self.wait_for_state(
                        lambda image: self._void_launch_point(image, launch) is not None,
                        "虚轴之庭出击页",
                    )
                    return self.return_home_via_top_nav(current, "从虚轴之庭返回大厅")
                if self._familiar_love_title_visible(current, (.44, .15, .65, .235)):
                    self.tap_top_home(current)
                    return self.wait_for_state(self.is_lobby, "使魔的爱备战页返回大厅")
                if (
                    "战况" in compact_ocr and "兑换" in compact_ocr
                    and re.search(r"[12][/／!|1]2", compact_ocr)
                ):
                    self.tap_top_home(current)
                    return self.wait_for_state(self.is_lobby, "限时活动地图返回大厅")
                if (page == DailyPage.EXPEDITION or "探险数" in compact_ocr) and self.expedition_page_visible(current):
                    self.tap_content(current, .049, .202)
                    return self.wait_for_state(self.is_lobby, "退出使魔探险并返回大厅")

            if (
                page == DailyPage.UNKNOWN
                and "选择助战" in compact_ocr
                and "最高得分" in compact_ocr
                and in_game_navigation_visible(current)
            ):
                return self.return_home_via_top_nav(current, "从活动备战页返回大厅")

            # ── Wish page → safe route ──
            if page in {DailyPage.WISH_EVENT, DailyPage.GIFT_EVENT}:
                current = self._enter_post_login_activity_popup(current)
                continue

            if page == DailyPage.WISH_PAGE:
                self.logger("祈愿落地页 → 安全返回路线")
                current = self.post_login_to_lobby()
                continue

            if page == DailyPage.GIFT_PAGE:
                self.logger("吼美礼包界面 → 点击首页返回大厅")
                after = self._click_home_button(current)
                if after is not None:
                    current = after
                    continue

            if page in {DailyPage.SHOP_ROOT, DailyPage.WISH_BACK_PAGE}:
                self.logger("商店总览界面 → 点击顶部首页返回大厅")
                self.tap_top_home(current)
                current = self.wait_for_change(
                    current,
                    "商店总览返回大厅",
                    threshold=0.025,
                )
                continue

            # The Void Court settlement covers the top navigation while still
            # rendering it underneath.  HOME is inert until its lower-centre
            # confirm button has closed the settlement.
            if page == DailyPage.VOID_DONE:
                self.logger("检测到虚轴快捷战斗结算，先点击下方确定关闭结算层")
                point = self.tap_frame(current, 1045 / 1920, 875 / 1080)
                self.logger(f"虚轴结算：按完整模拟器画面点击确定，像素坐标={point}")
                current = self.wait_for_change(
                    current,
                    "关闭虚轴快捷战斗结算层",
                    threshold=0.020,
                )
                continue

            # Full game pages can use dark artwork, so the generic dim-screen
            # heuristic must not run before their persistent top HOME control.
            # OCR may read 首页 as 肖页; page recognition is the stronger guard.
            if page in {
                DailyPage.VOID_HOME,
                DailyPage.VOID_READY,
                DailyPage.FAMILIAR_LOVE,
                DailyPage.EXPEDITION,
                DailyPage.EXPEDITION_REWARD,
                DailyPage.EXPEDITION_SELECT,
                DailyPage.RESONANCE,
                DailyPage.RESONANCE_SPENT,
                DailyPage.EVENT_BONUS,
            }:
                self.logger(f"当前在 {page.value}，点击顶部首页返回大厅")
                self.tap_top_home(current)
                current = self.wait_for_change(
                    current,
                    f"从{page.value}返回大厅",
                    threshold=0.020,
                )
                continue

            # Chat is never part of an automation route. Its dedicated X is
            # the only allowed action; never attempt sidebar/presence recovery
            # from this overlay because the sidebar coordinate can hit chat
            # again on 16:9 MuMu layouts.
            if page == DailyPage.CHAT_PAGE:
                self.logger("检测到大厅聊天界面，点击右上角关闭按钮")
                self.tap_content(current, 0.972, 0.050)
                current = self.wait_for_change(
                    current,
                    "关闭大厅聊天界面",
                    threshold=0.025,
                )
                continue

            # ── OCR detects "祈愿" → likely wish/activity popup → safe route ──
            if page == DailyPage.UNKNOWN and ("祈愿" in ocr_text or "补给" in ocr_text):
                self.logger("OCR 检测到祈愿关键词 → 安全路线")
                current = self.post_login_to_lobby()
                continue

            # ── Home button check: is there a visible 首页? Click it ──
            if "首页" in ocr_text:
                self.logger("OCR 检测到「首页」文字，点击首页按钮")
                after = self._click_home_button(current)
                if after is not None:
                    current = after
                    continue

            # ── Overlay/modal blocking? Close it ──
            if page in self._MODAL_DIALOGS or self._screen_dimmed(current):
                self.logger(f"检测到模态/遮罩 ({page.value})，先关闭")
                dismissed = self._close_overlay_and_retry(current)
                if dismissed is not None:
                    current = dismissed
                    continue

            # ── Known sub-page (equip/social/other)? ──
            # These pages appear when you click bottom-nav tabs from the lobby.
            # The 首页 (home) icon is an unlabeled icon at the extreme left.
            #
            # Strategy (reversed from previous approach — per user's instruction,
            # the presence route is more reliable than bottom nav on some accounts):
            # 1. Left sidebar → Presence page → top HOME button (most reliable)
            # 2. Bottom nav home icon (wide sweep)
            # IMPORTANT: Do NOT click the top HOME button from sub-pages —
            #   it navigates to event/dialogue pages, not the lobby.
            if page in _NAV_SUB_PAGES:
                self.logger(f"当前在 {page.value}，优先点击顶部首页返回大厅")
                self.tap_top_home(current)
                try:
                    current = self.wait_for_change(
                        current,
                        f"从{page.value}返回大厅",
                        threshold=0.025,
                    )
                    continue
                except AutomationBlocked:
                    self.logger("顶部首页未生效，尝试侧边栏→存在感路线")
                # Strategy 1: presence route
                try:
                    presence = self.open_presence_from_home(current)
                    pres_page = self.recognize(presence)[0]
                    if pres_page.state in {DailyPage.PRESENCE, DailyPage.REWARD_CLAIM}:
                        self.logger("到达存在感页，点击顶部首页")
                        self.tap_top_home(presence)
                        time.sleep(1.5)
                        current = self.adb.screenshot(self.serial)
                        if self.is_lobby(current):
                            return current
                        continue
                except AutomationBlocked:
                    pass

                # Strategy 2: bottom nav home icon sweep
                self.logger("侧边栏路线失败，尝试底部首页图标")
                for x_ratio in (0.030, 0.045, 0.060, 0.080, 0.100, 0.120):
                    self.tap_content(current, x_ratio, 0.980)
                    time.sleep(1.0)
                    after = self.adb.screenshot(self.serial)
                    if self.is_lobby(after):
                        self.logger(f"底部首页 x={x_ratio:.3f} → 到达大厅！")
                        return after
                    if visual_distance(current, after) >= 0.012:
                        self.logger(f"底部首页 x={x_ratio:.3f} → 画面变化")
                        current = after
                        break
                else:
                    self.logger("所有底部首页位置均无效")
                continue

            # ── Expedition flow? Top-right close to exit ──
            if page in _EXPEDITION_PAGES:
                self.logger(f"使魔探险流程 ({page.value})，右上关闭退出")
                self.tap_content(current, *_TOP_RIGHT_CLOSE)
                time.sleep(1.0)
                current = self.adb.screenshot(self.serial)
                continue

            # ── Shop branch? Navigate back through hierarchy ──
            if page in self._SHOP_BRANCH_PAGES:
                self.logger(f"商店分支 ({page.value})，点击顶部返回")
                self.tap_content(current, *self._TOP_BACK_BTN)
                time.sleep(1.0)
                current = self.adb.screenshot(self.serial)
                continue

            # ── General: try clicking home button ONLY if OCR finds "首页" ──
            if "首页" in ocr_text:
                self.logger("OCR 检测到「首页」→ 点击首页按钮")
                after = self._click_home_button(current)
                if after is not None:
                    current = after
                    continue

            # ── Home button not visible → try closing overlays ──
            self.logger("无首页按钮，尝试关闭弹窗")
            dismissed = self._close_overlay_and_retry(current)
            if dismissed is not None:
                current = dismissed
                continue

            # ── Fallback: left sidebar → Presence → top HOME ──
            try:
                self.logger("回退方案：侧边栏 → 存在感 → 顶部首页")
                presence = self.open_presence_from_home(current)
                if self.recognize(presence)[0].state in {
                    DailyPage.PRESENCE, DailyPage.REWARD_CLAIM,
                }:
                    self.tap_top_home(presence)
                    time.sleep(1.5)
                    current = self.adb.screenshot(self.serial)
                    continue
            except AutomationBlocked:
                pass

            # ── Last resort: tap common close areas ──
            for px, py in ((0.50, 0.62), (0.86, 0.86)):
                self.tap_content(current, px, py)
                time.sleep(0.5)
            current = self.adb.screenshot(self.serial)

        self.capture("BUG-normalize-to-home-failed")
        page, score, ocr_text, ref_name = self._identify_page(current)
        raise AutomationBlocked(
            f"尝试 {max_attempts} 次仍无法回到大厅；"
            f"最后识别={ref_name}({score:.0%}) OCR='{ocr_text[:100]}'"
        )

    @staticmethod
    def _presence_rows_image(frame: np.ndarray) -> np.ndarray:
        content = content_crop(frame)
        height, width = content.shape[:2]
        return content[round(height * 0.34):, round(width * 0.18):round(width * 0.94)]

    def scan_presence(self, frame: np.ndarray, max_pages: int = 6) -> list[Path]:
        """Capture overlapping Presence views from a verified top to a stable end."""
        self._presence_full_scan = ()
        self._presence_reached_top = False
        self._presence_reached_bottom = False
        if not self.is_presence_page(frame):
            raise AutomationBlocked("未能确认每日存在感列表，停止扫描")
        captured: list[Path] = []
        current = self.rewind_presence(frame, max_swipes=max_pages, stable_samples=2)
        deadline = time.monotonic() + 90.0
        for page_number in range(1, max_pages + 1):
            if not self.is_presence_page(current):
                raise AutomationBlocked("扫描期间离开了每日存在感列表")
            self._sequence += 1
            path = self.artifact_dir / f"{self._sequence:03d}-presence-page-{page_number}.png"
            cv2.imencode(".png", current)[1].tofile(path)
            self.report.screenshots.append(path)
            captured.append(path)
            if time.monotonic() >= deadline:
                break
            for _ in range(2):
                self.swipe_content(current, (0.50, 0.84), (0.50, 0.44), 850)
                time.sleep(1.2)
                next_frame = self.adb.screenshot(self.serial)
                if not self.is_presence_page(next_frame):
                    raise AutomationBlocked("滚动后未能确认每日存在感列表")
                if visual_distance(
                    self._presence_rows_image(current), self._presence_rows_image(next_frame)
                ) >= 0.015:
                    break
            else:
                self._presence_reached_bottom = True
                self.logger("存在感列表底部条目已稳定")
                current = next_frame
                break
            if page_number == max_pages:
                break
            current = next_frame
        self._presence_scan_frame = current
        if self._presence_reached_top and self._presence_reached_bottom:
            self._presence_full_scan = tuple(captured)
        return captured

    @staticmethod
    def _presence_card_bands(frame: np.ndarray) -> list[tuple[float, float]]:
        """Find fully visible daily-card ribbons independently of their text."""
        content = content_crop(frame)
        height, width = content.shape[:2]
        left, right = (.160, .165) if width / height <= 1.55 else (.212, .217)
        ribbon = content[:, round(width * left):round(width * right)].astype(np.int16)
        blue, green, red = np.moveaxis(ribbon, -1, 0)
        row_mask = ((green - blue >= 24) & (green - red >= 9) & (red - blue >= 5)).mean(axis=1) > .55
        row_mask[:round(height * .36)] = False
        # The ribbon's white characters break the green strip in a few places.
        joined = cv2.morphologyEx(
            row_mask.astype(np.uint8).reshape(-1, 1), cv2.MORPH_CLOSE,
            np.ones((max(1, round(height * .012)), 1), dtype=np.uint8),
        ).ravel()
        boundaries = np.flatnonzero(np.diff(np.r_[0, joined, 0])).reshape(-1, 2)
        return [(top / height, bottom / height) for top, bottom in boundaries
                if .12 <= (bottom - top) / height <= .19]

    @staticmethod
    def _presence_items(frame: np.ndarray, reader) -> list[tuple[str, float, float]]:
        content = content_crop(frame)
        height, width = content.shape[:2]
        return [
            (
                re.sub(r"[\s「」『』]", "", str(text)),
                sum(point[0] for point in box) / (len(box) * width),
                sum(point[1] for point in box) / (len(box) * height),
            )
            for box, text, confidence in reader.readtext(content, detail=1)
            if confidence >= 0.20 and len(box)
        ]

    @staticmethod
    def _presence_row_for_marker(
        anchors: dict[DailyTaskId, list[float]], marker_y: float
    ) -> DailyTaskId | None:
        # A right-side button sits below its title and roughly level with
        # the description. A nearby row below must never inherit that button.
        ranks = []
        for task, positions in anchors.items():
            distances = [
                abs(marker_y - y - 0.023)
                for y in positions
                if -0.045 <= marker_y - y <= 0.105
            ]
            if distances:
                ranks.append((min(distances), task))
        ranks.sort(key=lambda pair: pair[0])
        if not ranks or (len(ranks) > 1 and ranks[1][0] - ranks[0][0] < 0.016):
            return None
        return ranks[0][1]

    def sync_presence_task_statuses(self, screenshots: list[Path]) -> dict[DailyTaskId, TaskStatus]:
        """Synchronize positive row evidence and verified absence from a full scan."""
        reader = _get_ocr()
        observations: dict[DailyTaskId, set[str]] = {task: set() for task in PRESENCE_ALIASES}
        progress: dict[int, int] = {}
        empty = False
        full_scan = bool(screenshots) and tuple(screenshots) == self._presence_full_scan
        for page_index, path in enumerate(screenshots, start=1):
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise AutomationBlocked(f"存在感截图无法读取：{path}")
            items = self._presence_items(frame, reader)
            text = "".join(value for value, _x, _y in items)
            page_empty = "今天没有任务" in text and "明天再来" in text
            anchors: dict[DailyTaskId, list[float]] = {}
            for task, aliases in PRESENCE_ALIASES.items():
                positions = [
                    y for word, x, y in items
                    if 0.20 <= x <= 0.68 and any(alias in word for alias in aliases)
                ]
                if positions:
                    anchors[task] = positions
                    observations[task].add("present")

            for word, x, y in items:
                if x < 0.66:
                    continue
                stamina = re.search(r"(?<!\d)(\d{1,3})[/／](180|200|300)(?!\d)", word)
                if stamina:
                    current, target = map(int, stamina.groups())
                    if current <= target:
                        progress[target] = current
                        observations[_STAMINA_TASKS[target]].add(
                            "completed" if current >= target else "pending"
                        )
                        self.logger(f"存在感第 {page_index} 页：累计体力 {current}/{target}")
                    continue
                task = self._presence_row_for_marker(anchors, y)
                if task is None:
                    continue
                if "领取" in word and "一键" not in word and "已领取" not in word:
                    observations[task].add("claimable")
                elif "前往" in word or "0/1" in word or "0／1" in word or (
                    task == DailyTaskId.EXPEDITION
                    and re.fullmatch(r"0[/／7]1", word)
                    and .78 <= x <= .90
                    and any(abs(y - anchor_y) <= .025 for anchor_y in anchors[task])
                ):
                    observations[task].add("pending")
                elif "1/1" in word or "1／1" in word or "已领取" in word:
                    observations[task].add("completed")

            for task, _point in self._presence_claim_points(frame, items, anchors):
                observations[task].add("claimable")
            for task in anchors:
                if task in _STAMINA_TASKS.values() or not observations[task].isdisjoint(
                    {"pending", "completed", "claimable"}
                ):
                    continue
                if self._presence_forward_point(frame, items, anchors, task) is not None:
                    observations[task].add("pending")
            if not page_empty and not anchors and self.presence_milestones_completed(frame):
                first_line = self._quick_battle_text(frame, (.255, .535, .49, .61))
                second_line = self._quick_battle_text(frame, (.255, .612, .48, .687))
                page_empty = "今天没有任务" in first_line and "明天再来" in second_line
            if page_empty and not anchors and (full_scan or self.is_presence_page(frame)):
                empty = True
            if full_scan and not page_empty:
                bands = self._presence_card_bands(frame)
                full_scan = bool(bands) and all(
                    any(top <= y <= bottom for positions in anchors.values() for y in positions)
                    for top, bottom in bands
                )

        self.presence_stamina_progress = progress
        self._presence_empty = empty
        self._presence_claimable = frozenset(
            task for task, evidence in observations.items() if "claimable" in evidence
        )
        synchronized = {}
        for task, evidence in observations.items():
            previous = self.report.results[task]
            if "claimable" in evidence:
                status, detail = TaskStatus.COMPLETED, "存在感任务条件已完成，奖励待领"
            elif "completed" in evidence:
                status, detail = TaskStatus.COMPLETED, "存在感任务进度已达到目标"
            elif task == DailyTaskId.VOID and self.report.void_challenge_confirmed:
                status, detail = TaskStatus.COMPLETED, previous.detail
            elif task == DailyTaskId.EXPEDITION and self.report.expedition_first_card_running and "pending" in evidence:
                status, detail = TaskStatus.SKIPPED, "首条探险正在倒计时，按规则跳过仍待完成的存在感任务"
            elif "pending" in evidence and previous.status != TaskStatus.SKIPPED:
                status, detail = TaskStatus.PENDING, "存在感任务仍待完成"
            elif not evidence and (empty or full_scan):
                status = TaskStatus.COMPLETED
                detail = (
                    "已完整核对，今日无待处理的可选 180 体力任务"
                    if task == DailyTaskId.STAMINA_180
                    else "已完整核对存在感列表，任务奖励已领取"
                )
            elif previous.status == TaskStatus.SKIPPED:
                status, detail = previous.status, previous.detail
            elif previous.status == TaskStatus.COMPLETED:
                status, detail = previous.status, previous.detail
            else:
                status, detail = TaskStatus.UNKNOWN, "存在感任务条目缺失或证据不完整"
            self.report.mark(task, status, detail)
            synchronized[task] = status

        # The same cumulative counter applies to the lower thresholds, even
        # when their rows have already disappeared after being claimed.
        if progress:
            highest = max(progress.values())
            for target, task in _STAMINA_TASKS.items():
                if highest >= target:
                    self.report.mark(task, TaskStatus.COMPLETED, f"实测累计消耗已达到 {target}")
                    synchronized[task] = TaskStatus.COMPLETED
        return synchronized

    def read_presence_snapshot(self, frame: np.ndarray) -> PresenceSnapshot:
        paths = self.scan_presence(frame)
        statuses = self.sync_presence_task_statuses(paths)
        current = self._presence_scan_frame
        return PresenceSnapshot(
            frame if current is None else current,
            statuses,
            dict(self.presence_stamina_progress),
            self._presence_empty,
            self._presence_reached_bottom,
            self._presence_claimable,
        )

    def required_bonus_runs(self) -> tuple[int, int | None, int | None]:
        """Return required 100-stamina BONUS runs and the evidence used.

        The numeric progress on the highest pending cumulative stamina row is
        authoritative.  A disappeared lower-threshold row is not equivalent
        to one completed BONUS run: progress may have come from smaller stages.
        If OCR cannot read a pending row's numeric value, conservatively run
        the daily maximum of three instead of under-running.
        """

        task_thresholds = (
            (DailyTaskId.STAMINA_180, 180),
            (DailyTaskId.STAMINA_200, 200),
            (DailyTaskId.STAMINA_300, 300),
        )
        pending = [
            threshold
            for task, threshold in task_thresholds
            if self.report.results[task].status != TaskStatus.COMPLETED
        ]
        if not pending:
            return 0, None, None
        target = max(pending)
        current = self.presence_stamina_progress.get(target)
        if current is None:
            return 3, None, target
        runs = min(3, max(0, (target - current + 99) // 100))
        return runs, current, target

    def rewind_presence(self, frame: np.ndarray, max_swipes: int = 4, stable_samples: int = 1) -> np.ndarray:
        """Return the Presence list to its first card from any remembered offset."""

        current = frame
        self._presence_reached_top = False
        stable = 0
        for _ in range(max_swipes):
            self.swipe_content(current, (0.50, 0.55), (0.50, 0.90), 700)
            time.sleep(1.0)
            previous = current
            current = self.adb.screenshot(self.serial)
            if visual_distance(
                self._presence_rows_image(previous), self._presence_rows_image(current)
            ) < 0.008:
                stable += 1
                if stable >= stable_samples:
                    self._presence_reached_top = True
                    self.logger("存在感列表已回到顶部")
                    break
            else:
                stable = 0
        return current

    def open_presence_task(
        self,
        frame: np.ndarray,
        task: DailyTaskId,
        aliases: tuple[str, ...],
        expected_pages: set[DailyPage],
        *,
        max_pages: int = 6,
    ) -> np.ndarray:
        """Open a task using the verified row and its own Forward action."""
        current = self.rewind_presence(frame)
        time.sleep(1.2)
        current = self.adb.screenshot(self.serial)
        reader = _get_ocr()
        aliases = tuple(dict.fromkeys((*PRESENCE_ALIASES.get(task, ()), *aliases)))
        for page_index in range(max_pages):
            items = self._presence_items(current, reader)
            anchors = {
                candidate: [
                    y for text, x, y in items
                    if 0.20 <= x <= 0.68 and any(alias in text for alias in terms)
                ]
                for candidate, terms in {**PRESENCE_ALIASES, task: aliases}.items()
            }
            point = self._presence_forward_point(current, items, anchors, task)
            if point is not None:
                self.logger(f"存在感第 {page_index + 1} 页：已定位 {task.value} 同行前往")
                self.tap_content(current, *point)
                if task == DailyTaskId.FREE_GIFT:
                    return self.wait_for_state(self.free_gift_shop_visible, "进入吼美礼包")
                return self.wait_for_page(expected_pages, f"进入{task.value}")
            self.logger(
                f"存在感第 {page_index + 1} 页：{task.value} 行证据 "
                f"{len(anchors[task])} 处，同行前往未确认"
            )
            if page_index == 0:
                self.capture(f"presence-{task.name.lower()}-first-page")
            elif anchors[task]:
                self.capture(f"presence-{task.name.lower()}-unverified-page-{page_index + 1}")
            if page_index + 1 >= max_pages:
                break
            self.swipe_content(current, (0.50, 0.84), (0.50, 0.44), 850)
            time.sleep(1.2)
            next_frame = self.adb.screenshot(self.serial)
            if visual_distance(
                self._presence_rows_image(current), self._presence_rows_image(next_frame)
            ) < 0.012:
                break
            current = next_frame
        self.capture(f"BUG-presence-{task.name.lower()}-forward-not-found")
        raise AutomationBlocked(f"未定位到 {task.value} 同行“前往”按钮")

    def _presence_forward_point(self, frame, items, anchors, task):
        for text, x, y in items:
            if x >= .68 and "前往" in text and self._presence_row_for_marker(anchors, y) == task:
                return x, y
        for x, y in self.blue_action_button_centers(frame):
            if not .39 <= y <= .97 or self._presence_row_for_marker(anchors, y) != task:
                continue
            if self._presence_button_light_fraction(frame, x, y) < .52:
                continue
            pending_count = any(
                re.fullmatch(r"0[/／7]1", text) and ax >= .68 and .035 <= y - ay <= .12
                and self._presence_row_for_marker(anchors, ay) == task
                for text, ax, ay in items
            )
            if pending_count or "前往" in self._quick_battle_text(
                frame, (x - .036, y - .026, x + .036, y + .026),
            ):
                return x, y
        return None

    @staticmethod
    def _presence_button_light_fraction(frame, x, y):
        content = content_crop(frame)
        height, width = content.shape[:2]
        crop = content[
            round(height * (y - .020)):round(height * (y + .020)),
            round(width * (x - .038)):round(width * (x + .038)),
        ]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        return ((hsv[:, :, 1] < 75) & (hsv[:, :, 2] > 205)).mean()

    def _presence_claim_points(self, frame, items, anchors):
        for text, x, y in items:
            if x >= .68 and text == "领取":
                task = self._presence_row_for_marker(anchors, y)
                if task is not None:
                    yield task, (x, y)
        for x, y in self.blue_action_button_centers(frame):
            if not .39 <= y <= .97 or self._presence_button_light_fraction(frame, x, y) >= .25:
                continue
            task = self._presence_row_for_marker(anchors, y)
            if task is None:
                continue
            if any(
                ax >= .68 and .035 <= y - ay <= .115
                and self._presence_row_for_marker(anchors, ay) == task
                and re.fullmatch(r"(?:1[/／7]1|180[/／]180|200[/／]200|300[/／]300)", text)
                for text, ax, ay in items
            ):
                yield task, (x, y)

    def scroll_to_bottom(self, frame: np.ndarray, max_swipes: int = 6) -> np.ndarray:
        current = frame
        for _ in range(max_swipes):
            self.swipe_content(current, (0.72, 0.84), (0.72, 0.32), 850)
            time.sleep(1.2)
            next_frame = self.adb.screenshot(self.serial)
            if visual_distance(current, next_frame) < 0.012:
                self.logger("商品列表已到达底部")
                return next_frame
            current = next_frame
        return current

    def scroll_presence_to_bottom(self, frame: np.ndarray, max_swipes: int = 4) -> np.ndarray:
        current = frame
        for _ in range(max_swipes):
            self.swipe_content(current, (0.50, 0.82), (0.50, 0.38), 850)
            time.sleep(1.0)
            next_frame = self.adb.screenshot(self.serial)
            if visual_distance(current, next_frame) < 0.015:
                self.logger("存在感列表已到达底部")
                return next_frame
            current = next_frame
        return current

    def locate_free_gift(self, frame: np.ndarray, template_path: Path):
        template = self._load_template(template_path, "零时馈礼")
        match = locate_feature_template(frame, template)
        if match is None or match.inliers < 30 or match.inlier_ratio < 0.55:
            self.capture("BUG-free-gift-not-verified")
            detail = "未定位" if match is None else f"{match.inliers} 内点 / {match.inlier_ratio:.0%}"
            raise AutomationBlocked(f"未能安全验证零时馈礼的名称、零价格和限购状态：{detail}")
        height, width = template.shape[:2]
        card = cv2.warpPerspective(
            content_crop(frame), match.homography, (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        for label, (left, top, right, bottom) in {
            "零时馈礼名称": (0.33, 0.05, 0.69, 0.12),
            "零价格": (0.46, 0.68, 0.62, 0.77),
            "每日限购 1/1": (0.56, 0.87, 0.68, 0.94),
        }.items():
            ys = slice(round(top * height), round(bottom * height))
            xs = slice(round(left * width), round(right * width))
            # The homography has already put both crops at the same scale.
            score = float(cv2.matchTemplate(card[ys, xs], template[ys, xs], cv2.TM_CCOEFF_NORMED)[0, 0])
            if score < 0.92:
                self.capture("BUG-free-gift-card-evidence")
                raise AutomationBlocked(f"未验证到同一礼包卡上的{label}（{score:.2f}）")
        return template, match

    @staticmethod
    def _load_template(path: Path, label: str) -> np.ndarray:
        template = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if template is None:
            raise AutomationBlocked(f"无法读取{label}模板：{path}")
        return template

    def inspect_free_gift_task(self, frame: np.ndarray, presence_reference: Path) -> tuple[bool, bool]:
        """Return (task row present, pending Forward button present).

        The row crop contains the unique gift-task icon and description.  The
        smaller crop contains the word ``前往``; it intentionally stops matching
        after the game replaces that button with ``领取``.
        """

        reference = content_crop(self._load_template(presence_reference, "存在感任务"))
        height, width = reference.shape[:2]

        def crop(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
            return reference[round(height * y1) : round(height * y2), round(width * x1) : round(width * x2)]

        # Match the gift task's unique title/description, not the complete row.
        # Row borders, paw rewards and progress bars are shared by every task
        # and previously allowed a completed (therefore absent) gift task to be
        # confused with the Void Court row below it.
        row_template = crop(0.250, 0.535, 0.600, 0.680)
        row = locate_feature_template(frame, row_template, ratio_test=0.70)
        row_present = row is not None and row.inliers >= 80 and row.inlier_ratio >= 0.70
        if not row_present:
            return False, False

        forward_template = crop(0.820, 0.632, 0.989, 0.739)
        forward = locate_feature_template(frame, forward_template, ratio_test=0.65)
        forward_present = forward is not None and forward.inliers >= 20 and forward.inlier_ratio >= 0.75
        return True, forward_present

    def open_free_gift_from_presence(self, frame: np.ndarray, presence_reference: Path) -> np.ndarray:
        return self.open_presence_task(
            frame, DailyTaskId.FREE_GIFT, PRESENCE_ALIASES[DailyTaskId.FREE_GIFT],
            {DailyPage.GIFT_PAGE},
        )

    def free_gift_shop_visible(self, frame: np.ndarray) -> bool:
        reference = content_crop(self._load_template(
            self.reference_dir / "classification/basicDailyTasks/战力补强/商店_吼美礼包界面.png",
            "吼美礼包选中标签",
        ))
        height, width = reference.shape[:2]
        tab = reference[round(height * 0.378):round(height * 0.449), :round(width * 0.116)]
        match = self._locate_scaled_colour_template(frame, tab, (0, 0.21, 0.20, 0.60))
        return match is not None and match[2] >= 0.70

    def _free_gift_dialog_point(
        self, frame: np.ndarray, template: np.ndarray, *, success: bool,
    ) -> tuple[int, int] | None:
        match = locate_feature_template(frame, template, ratio_test=0.68)
        if match is None or match.inliers < 25 or match.inlier_ratio < 0.65:
            return None
        if success:
            x_ratio, y_ratio = 0.50, 0.81
            left, top, right, bottom = 0.075, 0.275, 0.295, 0.385
        else:
            x_ratio, y_ratio = 0.33, 0.88
            left, top, right, bottom = 0.345, 0.655, 0.650, 0.775
        # The two dialogs share borders and blue buttons. Verify the specific
        # message after aligning the dialog before treating either as actionable.
        height, width = template.shape[:2]
        rows = slice(round(top * height), round(bottom * height))
        columns = slice(round(left * width), round(right * width))
        aligned = cv2.warpPerspective(
            content_crop(frame), match.homography, (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        score = cv2.matchTemplate(
            aligned[rows, columns], template[rows, columns], cv2.TM_CCOEFF_NORMED,
        )[0, 0]
        if score < 0.88:
            return None
        x, y = match.template_point(x_ratio, y_ratio, template.shape)
        bounds = content_bounds(frame)
        if not (0.25 <= x / bounds.width <= 0.75 and 0.48 <= y / bounds.height <= 0.79):
            return None
        return bounds.x + x, bounds.y + y

    def purchase_free_gift_from_shop(self, frame: np.ndarray, gift_reference: Path) -> np.ndarray:
        """Buy the verified zero-price daily gift and close the success dialog."""

        self.scroll_to_bottom(frame)
        time.sleep(1.2)
        bottom = self.adb.screenshot(self.serial)
        template, match = self.locate_free_gift(bottom, gift_reference)
        x, y = match.template_point(0.5, 0.87, template.shape)
        bounds = content_bounds(bottom)
        self.adb.tap(self.serial, bounds.x + x, bounds.y + y)
        confirm_template = self._load_template(
            self.reference_dir / "004ref-to_lobby/5/5_core.png", "零时馈礼购买确认窗"
        )
        confirm_point = lambda image: self._free_gift_dialog_point(image, confirm_template, success=False)
        self.wait_for_state(lambda image: confirm_point(image) is not None, "零时馈礼购买确认")
        time.sleep(1.0)
        confirmation = self.capture("free-gift-confirmation")

        purchase = confirm_point(confirmation)
        if purchase is None:
            raise AutomationBlocked("零时馈礼确认窗的购买按钮无法重新定位")
        self.adb.tap(self.serial, *purchase)
        result_template = self._load_template(
            self.reference_dir / "004ref-to_lobby/6/6_core.png", "礼包购买成功窗"
        )
        result_point = lambda image: self._free_gift_dialog_point(image, result_template, success=True)
        result = self.wait_for_state(lambda image: result_point(image) is not None, "零时馈礼购买成功")
        self.capture("free-gift-purchase-result")
        return self._dismiss_free_gift_result(result, result_template)

    def _dismiss_free_gift_result(self, frame: np.ndarray, template: np.ndarray | None = None) -> np.ndarray:
        if template is None:
            template = self._load_template(
                self.reference_dir / "004ref-to_lobby/6/6_core.png", "礼包购买成功窗"
            )
        current = frame
        for attempt in range(3):
            point = self._free_gift_dialog_point(current, template, success=True)
            if point is None:
                if self.free_gift_shop_visible(current):
                    return current
                break
            # The task completion banner can still intercept the first click.
            if attempt == 2:
                break
            time.sleep(3.0)
            current = self.adb.screenshot(self.serial)
            point = self._free_gift_dialog_point(current, template, success=True)
            if point is not None:
                self.adb.tap(self.serial, *point)
                time.sleep(1.0)
                current = self.adb.screenshot(self.serial)
        self.capture("BUG-free-gift-result-not-dismissed")
        raise AutomationBlocked("未能确认关闭购买成功提示")

    def return_to_presence_after_gift(self, frame: np.ndarray) -> np.ndarray:
        """Return directly through the persistent Home button, then Presence."""

        home = self.return_home_via_top_nav(frame, "礼包任务完成后返回大厅")
        presence = self.open_presence_from_home(home)
        return self.rewind_presence(presence)

    def complete_free_gift(
        self,
        frame: np.ndarray,
        presence_reference: Path,
        gift_reference: Path,
    ) -> np.ndarray:
        """Complete daily task 2 with guarded recognition at both ends."""

        status = self.report.results[DailyTaskId.FREE_GIFT].status
        if status == TaskStatus.COMPLETED:
            return frame
        shop = self.open_free_gift_from_presence(frame, presence_reference)
        after_purchase = self.purchase_free_gift_from_shop(shop, gift_reference)
        presence = self.return_to_presence_after_gift(after_purchase)
        snapshot = self.read_presence_snapshot(presence)
        if snapshot.statuses[DailyTaskId.FREE_GIFT] != TaskStatus.COMPLETED:
            self.capture("BUG-free-gift-task-not-completed")
            raise AutomationBlocked("购买后未能验证礼包任务已完成")
        self.report.mark(DailyTaskId.FREE_GIFT, TaskStatus.COMPLETED, "零时馈礼购买成功，任务已变为可领取")
        self.capture("free-gift-task-completed")
        return snapshot.frame

    def _presence_forward_template(self, presence_reference: Path) -> np.ndarray:
        reference = content_crop(self._load_template(presence_reference, "存在感任务"))
        height, width = reference.shape[:2]
        return reference[
            round(height * 0.632) : round(height * 0.739),
            round(width * 0.820) : round(width * 0.989),
        ]

    @staticmethod
    def blue_action_button_centers(frame: np.ndarray) -> list[tuple[float, float]]:
        """Locate visible right-column ``前往`` buttons by color bands.

        Feature matching a generic button is ambiguous when several task rows
        are visible.  Grouping the cyan border/text pixels by Y position gives
        all candidates in display order, so the scheduled task can choose the
        first actionable row after normalizing the list scroll.
        """

        content = content_crop(frame)
        height, width = content.shape[:2]
        # On 1920x1080 the button begins around x=0.75; the previous 0.78
        # crop cut off enough of its rounded border that no component met the
        # width guard.
        x1, x2 = round(width * 0.70), round(width * 0.99)
        hsv = cv2.cvtColor(content[:, x1:x2], cv2.COLOR_BGR2HSV)
        blue = (
            (hsv[:, :, 0] >= 85)
            & (hsv[:, :, 0] <= 115)
            & (hsv[:, :, 1] >= 70)
            & (hsv[:, :, 2] >= 120)
        )
        # A progress line can sit less than 25 px above a ``前往`` button.  A
        # row-band grouping therefore pulls the apparent centre towards the
        # top edge and occasionally taps outside the active button surface.
        # Connected components let us use the rounded button border itself.
        mask = blue.astype(np.uint8) * 255
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates: list[tuple[int, int, int, int]] = []
        roi_width = x2 - x1
        for index in range(1, count):
            left, top, component_width, component_height, area = stats[index]
            if top < round(height * 0.38):
                continue
            if component_width < round(roi_width * 0.35):
                continue
            if component_height < round(height * 0.050):
                continue
            center_x = x1 + left + component_width // 2
            candidates.append((top + component_height // 2, center_x, int(area), component_height))

        # The border and its antialiased inner edge can be separate components.
        # Keep the strongest component per visible button row.
        centers: list[tuple[float, float]] = []
        for center_y, center_x, _, _ in sorted(candidates, key=lambda item: (item[0], -item[2])):
            if centers and abs(center_y / height - centers[-1][1]) < 0.035:
                continue
            centers.append((center_x / width, center_y / height))
        return centers

    def _quick_battle_template(self, ready_reference: Path) -> np.ndarray:
        reference = content_crop(self._load_template(ready_reference, "快捷战斗按钮"))
        height, width = reference.shape[:2]
        return reference[
            round(height * 0.855) : round(height * 0.965),
            round(width * 0.705) : round(width * 0.965),
        ]

    @staticmethod
    def void_exhausted_controls_visible(frame: np.ndarray) -> bool:
        """Check the exhausted layout for a grey assist and no quick-battle button."""

        content = content_crop(frame)
        height, width = content.shape[:2]
        assist = content[
            round(height * 0.835) : round(height * 0.970),
            round(width * 0.405) : round(width * 0.690),
        ]
        quick = content[
            round(height * 0.835) : round(height * 0.970),
            round(width * 0.705) : round(width * 0.970),
        ]
        assist_hsv = cv2.cvtColor(assist, cv2.COLOR_BGR2HSV)
        quick_hsv = cv2.cvtColor(quick, cv2.COLOR_BGR2HSV)

        def blue_fraction(hsv: np.ndarray) -> float:
            return float(
                (
                    (hsv[:, :, 0] >= 85)
                    & (hsv[:, :, 0] <= 115)
                    & (hsv[:, :, 1] >= 70)
                    & (hsv[:, :, 2] >= 120)
                ).mean()
            )

        assist_white = float(((assist_hsv[:, :, 1] <= 65) & (assist_hsv[:, :, 2] >= 170)).mean())
        quick_bright = float((quick_hsv[:, :, 2] >= 170).mean())
        return bool(
            assist_white >= 0.12
            and blue_fraction(assist_hsv) < 0.035
            and blue_fraction(quick_hsv) < 0.025
            and quick_bright < 0.16
        )

    def _locate_enabled_quick_battle(self, frame: np.ndarray, template: np.ndarray):
        match = locate_feature_template(frame, template, ratio_test=0.70)
        if match is None or match.inliers < 45 or match.inlier_ratio < 0.70:
            return None
        return match if self._blue_white_button_enabled(frame, match) else None

    @staticmethod
    def _quick_battle_text(frame: np.ndarray, box: tuple[float, float, float, float]) -> str:
        content = content_crop(frame)
        height, width = content.shape[:2]
        left, top, right, bottom = box
        crop = content[round(top * height):round(bottom * height), round(left * width):round(right * width)]
        return "".join("".join(_get_ocr().readtext(crop, detail=0)).split())

    def _quick_dialog_values(self, frame: np.ndarray, template: np.ndarray, match) -> tuple[int, int, int] | None:
        height, width = template.shape[:2]
        dialog = cv2.warpPerspective(content_crop(frame), np.linalg.inv(match.homography), (width, height))
        cells = ((123, 80, 184, 112), (283, 80, 351, 112), (137, 142, 171, 175))
        values = []
        for left, top, right, bottom in cells:
            gray = cv2.cvtColor(dialog[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            readings = _get_ocr().recognize(gray, allowlist="0123456789", detail=1)
            _box, value, confidence = readings[0] if len(readings) == 1 else (None, "", 0.0)
            if not value.isascii() or not value.isdigit() or confidence < 0.45:
                return None
            values.append(int(value))
        return values[0], values[1], values[2]

    def _read_quick_battle_confirmation(self, template: np.ndarray, label: str):
        self.wait_for_feature(template, label, min_inliers=100, min_inlier_ratio=.80)
        for _ in range(3):
            time.sleep(.7)
            frame = self.adb.screenshot(self.serial)
            match = locate_feature_template(frame, template, ratio_test=.72)
            if match is not None and match.inliers >= 100 and match.inlier_ratio >= .80:
                values = self._quick_dialog_values(frame, template, match)
                if values is not None:
                    return frame, match, values
        self.capture("BUG-quick-battle-dialog-values")
        raise AutomationBlocked("未能确认快捷战斗的体力和次数")

    def _tap_quick_feature(self, frame: np.ndarray, match, template: np.ndarray, x: float, y: float) -> None:
        point_x, point_y = match.template_point(x, y, template.shape)
        bounds = content_bounds(frame)
        self.adb.tap(self.serial, bounds.x + point_x, bounds.y + point_y)

    def _quick_battle_settlement(self, frame: np.ndarray, button: np.ndarray, *, love: bool = False):
        point = self._locate_scaled_colour_template(frame, button, (0.47, 0.76, 0.77, 0.93))
        if point is None or point[2] < 0.83:
            return None
        words = self._quick_battle_text(frame, (0.43, 0.16, 0.72, 0.29))
        # OCR sometimes reads the first 战斗结算 as 战平结算, or 快捷 as 炔捷.
        if "结算" not in words:
            return None
        if love:
            if not re.search(r"第1次.{1,3}战斗结果", words):
                return None
            if not self._familiar_love_title_visible(frame, (.82, .092, .95, .153)):
                return None
        else:
            result_row = r"[1-9]\d*次.{1,3}战斗结果"
            if not re.search(result_row, words):
                # A wrapped reward row can push the first battle above the
                # visible list. Verify an indexed result farther down instead.
                rows = self._quick_battle_text(frame, (0.43, 0.20, 0.62, 0.50))
                if not re.search(result_row, rows):
                    return None
        return point[:2]

    def _finish_quick_battle(
        self, button: np.ndarray, label: str, *, love: bool = False,
        void_launch_button: np.ndarray | None = None,
    ) -> np.ndarray:
        point = None

        def result_visible(frame: np.ndarray) -> bool:
            nonlocal point
            point = self._quick_battle_settlement(frame, button, love=love)
            return point is not None

        result = self.wait_for_state(result_visible, "快捷战斗结算", timeout=self.timeout_seconds)
        self.capture(label)
        current = self._close_quick_battle_result(result, button, point)
        deadline = time.monotonic() + self.timeout_seconds
        confirmed_upgrade = False
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            upgrade = self._quick_battle_level_up_confirmation_point(current)
            if upgrade is not None:
                self.capture(f"{label}-level-up")
                self.tap_content(current, *upgrade)
                confirmed_upgrade = True
                time.sleep(3.0)
            elif love:
                words = self._quick_battle_text(current, (.43, .16, .72, .29))
                if "结算" not in words and self._familiar_love_title_visible(current, (.44, .15, .65, .235)):
                    return current
            elif self._void_stage_progress(current) is not None:
                return current
            elif (
                confirmed_upgrade and void_launch_button is not None
                and self.recognize(current)[0].state == DailyPage.VOID_HOME
                and self._void_launch_point(current, void_launch_button) is not None
            ):
                return current
            time.sleep(.7)
            current = self.adb.screenshot(self.serial)
        self.capture(f"BUG-{label}-preparation-not-restored")
        raise AutomationBlocked("快捷战斗结算后未确认回到准备页")

    def _quick_battle_level_up_confirmation_point(self, frame: np.ndarray):
        """Void/Love post-settlement upgrade overlay; no retry/cap requirement."""
        words = self._quick_battle_text(frame, (.46, .19, .75, .64))
        if not any(label in words for label in ("角色等级", "基础生命", "等级提升", "等级增加", "生命提升", "生命增加", "增加等级", "增加生命")):
            return None
        button = self._load_template(
            self.reference_dir / "classification/basicDailyTasks/体力消耗关卡/确定按钮.png",
            "快捷战斗升级确定按钮",
        )
        point = self._locate_scaled_colour_template(frame, button, (.55, .76, .92, .94))
        return point[:2] if point is not None and point[2] >= .70 else None

    def _level_up_confirmation_point(self, frame: np.ndarray, text: str | None = None):
        words = text if text is not None else self._quick_battle_text(frame, (.46, .19, .75, .64))
        if not all(label in words for label in ("角色等级", "基础生命")):
            return None
        if "上限" not in words and "再次挑战" not in words:
            return None
        button = self._load_template(
            self.reference_dir / "classification/basicDailyTasks/体力消耗关卡/确定按钮.png",
            "升级结算确定按钮",
        )
        point = self._locate_scaled_colour_template(frame, button, (.55, .76, .92, .94))
        return point[:2] if point is not None and point[2] >= .70 else None

    def _close_quick_battle_result(self, result, button, point):
        self.tap_content(result, *point)

        def result_closed(frame: np.ndarray) -> bool:
            match = self._locate_scaled_colour_template(frame, button, (0.47, 0.76, 0.77, 0.93))
            return match is None or match[2] < 0.83

        return self.wait_for_state(result_closed, "关闭快捷战斗结算")

    def _familiar_love_title_visible(self, frame, box):
        reference = content_crop(self._load_template(
            self.reference_dir / "classification/basicDailyTasks/火线救援/使魔的爱关卡预进入示意图.png",
            "使魔的爱标题",
        ))
        height, width = reference.shape[:2]
        title = reference[round(height * .171):round(height * .219),
                          round(width * .47):round(width * .59)]
        match = self._locate_scaled_colour_template(frame, title, box)
        return match is not None and match[2] >= .82

    def _void_stage_progress(self, frame: np.ndarray) -> tuple[int, int, int | None, int | None] | None:
        stage = self._quick_battle_text(frame, (0.43, 0.23, 0.70, 0.34))
        attempts = re.search(r"参与次数[:：]?(\d+)/(\d+)", stage)
        if attempts is None:
            return None
        free = self._quick_battle_text(frame, (0.43, 0.80, 0.73, 0.87))
        allowance = re.search(r"免费[:：]?(\d+)/(\d+)", free)
        played, total = map(int, attempts.groups())
        if allowance is None:
            stamina_cost = re.search(r"消耗体力[:：]?[1-9]\d*", free)
            if (
                "阶段" in stage and 0 < played == total
                and (stamina_cost is not None or "最终阶段" in stage)
                and self.void_exhausted_controls_visible(frame)
            ):
                return played, total, None, None
            return None
        remaining, limit = map(int, allowance.groups())
        return (played, total, remaining, limit) if 0 <= played <= total and 0 <= remaining <= limit and limit > 0 else None

    def _void_damage_lock_visible(self, frame: np.ndarray) -> bool:
        content = content_crop(frame)
        height, width = content.shape[:2]
        button = content[round(.873 * height):round(.930 * height), round(.70 * width):round(.86 * width)]
        hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
        blue = ((hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 115) & (hsv[:, :, 1] >= 70)).mean()
        light = ((hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 175)).mean()
        if blue >= .03 or light < .55:
            return False
        condition = self._quick_battle_text(frame, (.675, .805, .893, .872))
        if "单关造成20亿伤害解锁" not in condition:
            return False
        return "快捷战斗" in self._quick_battle_text(frame, (.69, .87, .87, .935))

    def _mark_void_completed(self, detail: str) -> None:
        self.report.void_challenge_confirmed = True
        self.report.mark(DailyTaskId.VOID, TaskStatus.COMPLETED, detail)
        self.logger(f"虚轴之庭：{detail}")

    def _void_launch_point(self, frame: np.ndarray, template: np.ndarray):
        height, width = template.shape[:2]
        # Keep the two glyphs and blue triangle interior. The surrounding
        # character artwork changes independently of the launch control.
        core = template[round(height * .26):round(height * .91),
                        round(width * .25):round(width * .66)]
        match = self._locate_scaled_colour_template(frame, core, (.35, .54, .70, .86))
        return match[:2] if match is not None and match[2] >= .82 else None

    def complete_void_quick_battles(
        self,
        frame: np.ndarray,
        quick_ready_reference: Path,
        *,
        max_batches: int = 12,
    ) -> np.ndarray:
        """Verify daily completion independently of the remaining free attempts."""

        current = frame
        quick_template = self._quick_battle_template(quick_ready_reference)
        void_assets = quick_ready_reference.parent
        dialog = self._load_template(void_assets / "快捷战斗提示窗口示意图.png", "快捷战斗确认窗")
        result_button = self._load_template(void_assets / "关闭结算信息的底部确定按钮.png", "快捷战斗结算确定")
        launch_button = self._load_template(void_assets / "虚轴之庭出击按钮参考图.png", "虚轴之庭出击")
        previous_free = None
        for batch in range(max_batches + 1):
            if self.recognize(current)[0].state == DailyPage.VOID_HOME:
                current = self.wait_for_state(
                    lambda image: self._void_launch_point(image, launch_button) is not None,
                    "虚轴之庭出击按钮",
                )
                launch = self._void_launch_point(current, launch_button)
                self.tap_content(current, *launch)
            progress = None

            def stage_visible(candidate: np.ndarray) -> bool:
                nonlocal progress
                progress = self._void_stage_progress(candidate)
                return progress is not None

            if not stage_visible(current):
                current = self.wait_for_state(stage_visible, "虚轴之庭阶段及次数")
            played, total, free, free_limit = progress
            if free is None or free == 0:
                self._mark_void_completed(f"完成 {batch} 组，已确认免费次数用完")
                self.capture("void-quick-battles-exhausted")
                return current
            quick = self._locate_enabled_quick_battle(current, quick_template)
            if quick is None or played >= total:
                if self._void_damage_lock_visible(current):
                    if batch or (free is not None and free_limit is not None and free < free_limit):
                        self._mark_void_completed(f"今日免费 {free}/{free_limit}，已完成每日挑战，当前阶段快捷战斗尚未解锁")
                    else:
                        detail = f"今日免费 {free}/{free_limit}，快捷战斗未解锁（单关需造成20亿伤害）"
                        self.report.mark(DailyTaskId.VOID, TaskStatus.SKIPPED, detail)
                        self.logger(f"虚轴之庭：{detail}，跳过")
                    self.capture("void-quick-damage-locked")
                elif batch:
                    self._mark_void_completed(f"已结算 {batch} 组，当前阶段快捷战斗不可用")
                else:
                    self.report.mark(DailyTaskId.VOID, TaskStatus.SKIPPED, "当前阶段快捷战斗不可用")
                    self.capture("void-quick-unavailable")
                return current
            if free is None or (previous_free is not None and free >= previous_free):
                if batch:
                    self._mark_void_completed(f"已结算 {batch} 组，免费余量推进待核实")
                    self.capture("void-quick-allowance-unverified")
                    return current
                self.capture("BUG-void-free-attempts-not-advanced")
                raise AutomationBlocked("未能确认虚轴之庭免费次数推进")
            if batch == max_batches:
                break

            self._tap_quick_feature(current, quick, quick_template, 0.5, 0.5)
            confirmation, match, (before, after, quantity) = self._read_quick_battle_confirmation(
                dialog, "快捷战斗确认窗",
            )
            if before != after or not 1 <= quantity <= min(free, total - played):
                self.capture("BUG-void-quick-not-free")
                raise AutomationBlocked(f"虚轴快捷战斗未验证为免费（{before}→{after}，次数 {quantity}）")
            self._tap_quick_feature(confirmation, match, dialog, 0.27, 0.87)
            current = self._finish_quick_battle(
                result_button, f"void-quick-batch-{batch + 1}-result", void_launch_button=launch_button,
            )
            self._mark_void_completed(f"已结算 {batch + 1} 组快捷战斗")
            previous_free = free

        if self.report.void_challenge_confirmed:
            self._mark_void_completed(f"已结算 {max_batches} 组，达到本轮免费快捷战斗检查上限")
            return current
        self.capture("BUG-void-free-attempts-not-exhausted")
        raise AutomationBlocked("虚轴之庭达到快捷战斗批次上限，免费次数仍未用尽")

    @staticmethod
    def _blue_white_button_enabled(frame: np.ndarray, match) -> bool:
        content = content_crop(frame)
        xs = match.corners[:, 0]
        ys = match.corners[:, 1]
        x1, x2 = max(0, int(xs.min())), min(content.shape[1], int(xs.max()) + 1)
        y1, y2 = max(0, int(ys.min())), min(content.shape[0], int(ys.max()) + 1)
        if x2 <= x1 or y2 <= y1:
            return False
        hsv = cv2.cvtColor(content[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        blue = ((hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 115) & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 120)).mean()
        white = ((hsv[:, :, 1] <= 65) & (hsv[:, :, 2] >= 180)).mean()
        return bool(blue >= 0.05 and white >= 0.20)

    @staticmethod
    def task_completion_banner_visible(frame: np.ndarray) -> bool:
        """Detect the cyan/yellow ``任务已完成`` battle-result banner."""

        content = content_crop(frame)
        height, width = content.shape[:2]
        roi = content[
            round(height * 0.015) : round(height * 0.180),
            round(width * 0.270) : round(width * 0.820),
        ]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        cyan = ((hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 110) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 120)).mean()
        bright = (hsv[:, :, 2] >= 210).mean()
        yellow = ((hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 180)).mean()
        return bool(cyan >= 0.35 and bright >= 0.50 and yellow >= 0.02)

    def complete_familiar_love(
        self,
        frame: np.ndarray,
        presence_reference: Path,
        quick_ready_reference: Path,
    ) -> np.ndarray:
        """Complete one ``使魔的爱`` quick battle with guarded page checks."""

        if self.recognize(frame)[0].state == DailyPage.FAMILIAR_LOVE:
            target = frame
        else:
            target = self.open_presence_task(
                frame, DailyTaskId.FAMILIAR_LOVE, ("火线救援", "使魔的爱"), {DailyPage.FAMILIAR_LOVE},
            )
        self.tap_content(target, 0.503, 0.690)
        quick_template = self._quick_battle_template(quick_ready_reference)
        detail = self.wait_for_state(
            lambda image: self._familiar_love_title_visible(image, (.44, .15, .65, .235)),
            "使魔的爱准备页",
        )
        prep = self._quick_battle_text(detail, (.48, .72, .61, .79))
        cost = re.search(r"消耗体力[:：]?(\d+)", prep)
        if cost is None:
            self.capture("BUG-familiar-quick-preparation")
            raise AutomationBlocked("未能确认使魔的爱准备页和体力消耗")
        quick = self._locate_enabled_quick_battle(detail, quick_template)
        if quick is None:
            remaining = self._quick_battle_text(detail, (0.43, 0.81, 0.90, 0.87))
            if not re.search(r"剩余(?:次数)?[:：]?0/1", remaining):
                self.capture("BUG-familiar-quick-unverified")
                raise AutomationBlocked("未能确认使魔的爱快捷入口或剩余次数")
            self.report.mark(DailyTaskId.FAMILIAR_LOVE, TaskStatus.SKIPPED, "快捷战斗次数已用完")
            return detail

        void_assets = quick_ready_reference.parent
        dialog = self._load_template(void_assets / "快捷战斗提示窗口示意图.png", "快捷战斗确认窗")
        result_button = self._load_template(void_assets / "关闭结算信息的底部确定按钮.png", "快捷战斗结算确定")
        self._tap_quick_feature(detail, quick, quick_template, 0.5, 0.5)
        confirmation, match, (before, after, quantity) = self._read_quick_battle_confirmation(
            dialog, "使魔的爱快捷战斗确认窗",
        )
        if quantity != 1 or before - after != int(cost[1]):
            self.capture("BUG-familiar-quick-cost")
            raise AutomationBlocked(f"使魔的爱未验证为单次关卡体力（{before}→{after}，次数 {quantity}）")
        self._tap_quick_feature(confirmation, match, dialog, 0.27, 0.87)
        detail = self._finish_quick_battle(result_button, "familiar-love-battle-result", love=True)
        home = self.return_home_via_top_nav(detail, "使魔的爱完成后返回大厅")
        presence = self.open_presence_from_home(home)
        self.report.mark(DailyTaskId.FAMILIAR_LOVE, TaskStatus.COMPLETED, "快捷战斗 1 次，任务已完成")
        self.capture("familiar-love-task-completed")
        return presence

    @staticmethod
    def expedition_selected_familiars(frame: np.ndarray) -> int:
        """Count portraits in the four team slots above the candidate list."""
        content = content_crop(frame)
        height, width = content.shape[:2]
        # The game uses different header layouts in letterboxed and wide mode.
        centres = (.508, .580, .650, .720) if width / height >= 1.65 else (.460, .535, .610, .685)
        selected = 0
        for centre in centres:
            slot = content[
                round(.225 * height):round(.300 * height),
                round((centre - .025) * width):round((centre + .025) * width),
            ]
            hsv = cv2.cvtColor(slot, cv2.COLOR_BGR2HSV)
            colour = ((hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 45)).mean()
            dark = (hsv[:, :, 2] < 135).mean()
            if colour >= .12 or dark >= .12:
                selected += 1
        return selected

    @staticmethod
    def expedition_reward_overlay_visible(frame: np.ndarray) -> bool:
        """Detect the large cyan ``获得奖励`` celebration overlay.

        Page recognition cannot be used for this guard because the dimmed
        expedition list remains visible behind the translucent overlay and can
        still win template matching.  The overlay itself fills most of the
        centre with a highly saturated cyan panel.
        """

        content = content_crop(frame)
        height, width = content.shape[:2]
        centre = content[
            round(height * 0.25) : round(height * 0.70),
            round(width * 0.25) : round(width * 0.75),
        ]
        hsv = cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)
        cyan = (
            (hsv[:, :, 0] >= 85)
            & (hsv[:, :, 0] <= 115)
            & (hsv[:, :, 1] >= 70)
            & (hsv[:, :, 2] >= 100)
        ).mean()
        return bool(cyan >= 0.30)

    def _expedition_reward_template(self, reward_reference: Path) -> np.ndarray:
        reference = content_crop(self._load_template(reward_reference, "使魔探险领奖"))
        height, width = reference.shape[:2]
        return reference[
            round(height * 0.25) : round(height * 0.53),
            round(width * 0.68) : round(width * 0.98),
        ]

    def _expedition_select_template(self, dispatch_reference: Path) -> np.ndarray:
        reference = content_crop(self._load_template(dispatch_reference, "使魔探险选择"))
        height, width = reference.shape[:2]
        return reference[
            round(height * 0.15) : round(height * 0.43),
            round(width * 0.68) : round(width * 0.98),
        ]

    def rewind_expedition(self, frame: np.ndarray) -> np.ndarray:
        self.swipe_content(frame, (0.70, 0.34), (0.70, 0.92), 270)
        return self._settle_expedition_top()

    def leave_expedition_selection(self, frame: np.ndarray, reason: str) -> np.ndarray:
        """Return from the familiar-selection page using its large arrow.

        This page's arrow sits lower than the small top-left controls used by
        most other game pages.  Keeping the coordinate here prevents a failed
        dispatch from tapping the empty area above the arrow and timing out.
        """

        self.tap_content(frame, 0.055, 0.22)
        return self.wait_for_state(self.expedition_page_visible, reason)

    def _best_expedition_asset(
        self,
        frame: np.ndarray,
        names: tuple[str, ...],
        search_box: tuple[float, float, float, float],
    ) -> tuple[float, float, float] | None:
        asset_dir = self.reference_dir / "classification/basicDailyTasks/星辰的彼方"
        matches = []
        for name in names:
            template = self._load_template(asset_dir / name, name)
            match = self._locate_scaled_colour_template(frame, template, search_box)
            if match is not None:
                matches.append(match)
        return max(matches, key=lambda item: item[2], default=None)

    def expedition_page_visible(self, frame: np.ndarray) -> bool:
        """Verify the selected side tab and page title instead of whole-page class."""

        tab = self._best_expedition_asset(
            frame, ("使魔探险按钮_选中状态.png",), (0.00, 0.48, 0.18, 0.78)
        )
        title = self._best_expedition_asset(
            frame, ("使魔探险界面文字特征.png",), (0.45, 0.10, 0.96, 0.36)
        )
        return bool(
            tab is not None
            and title is not None
            and tab[2] >= 0.50
            and title[2] >= 0.50
        )

    def expedition_reward_action(self, frame: np.ndarray) -> tuple[float, float, float] | None:
        """Locate the first card's claim action and its completion mark."""

        reward = self._best_expedition_asset(
            frame,
            ("点击领取奖励1.png", "点击领取奖励2.png", "点击领取奖励3.png", "点击领取奖励按钮.png"),
            (0.58, 0.33, 0.99, 0.56),
        )
        if reward is None or reward[2] < 0.50 or not 0.38 <= reward[1] <= 0.525:
            return None
        completion = self._best_expedition_asset(
            frame,
            ("探索完成提示1.png", "探索完成提示2.png"),
            (0.12, max(0.29, reward[1] - 0.17), 0.62, min(0.56, reward[1] + 0.17)),
        )
        if completion is None or completion[2] < 0.48:
            return None
        return reward

    def expedition_select_action(
        self, frame: np.ndarray, top: float = .375, bottom: float = .97,
    ) -> tuple[float, float, float] | None:
        # The centre of a running card contains a similar-looking timer.
        # Search only the right side where the idle action actually appears.
        match = self._best_expedition_asset(
            frame,
            (
                "点击选择使魔1.png",
                "点击选择使魔2.png",
                "点击选择使魔3.png",
                "点击选择使魔4.png",
                "点击选择使魔按钮.png",
            ),
            (.68, top, .98, bottom),
        )
        return match if match is not None and .76 <= match[0] <= .91 and match[2] >= .80 else None

    def dismiss_expedition_stamina_overflow(
        self, frame: np.ndarray, *, verified: bool = False
    ) -> np.ndarray:
        """Confirm a recognized overflow notice and leave other screens alone."""
        if not verified and not self._presence_stamina_overflow_visible(frame):
            return frame
        bounds = content_bounds(frame)
        ox, oy = bounds.point(0.30, 0.42)
        ex, ey = bounds.point(0.70, 0.82)
        crop = frame[oy:ey, ox:ex]
        width, height = crop.shape[1], crop.shape[0]
        channel_0, green, channel_2 = cv2.split(crop)
        blue_in_bgr = (channel_0 >= 145) & (green >= 100) & (channel_2 <= 145)
        blue_in_rgb = (channel_2 >= 145) & (green >= 100) & (channel_0 <= 145)
        mask = (blue_in_bgr | blue_in_rgb).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = [
            (x, y, w, h)
            for x, y, w, h in map(cv2.boundingRect, contours)
            if w >= width * 0.10 and h >= height * 0.055 and 1.8 <= w / max(h, 1) <= 8.0
        ]
        if not candidates:
            return frame
        x, y, w, h = max(candidates, key=lambda item: item[2] * item[3])
        self.logger("检测到体力溢出提示，确认并继续")
        self.tap_content(frame, (ox + x + w / 2 - bounds.x) / bounds.width,
                         (oy + y + h / 2 - bounds.y) / bounds.height)
        time.sleep(3.0)
        return self.adb.screenshot(self.serial)

    @staticmethod
    def _expedition_clock_seconds(text: str) -> int | None:
        match = re.search(r"(?<!\d)(\d{1,2})[:：.．]([0-5]\d)[:：.．]([0-5]\d)(?!\d)", text)
        if match is None:
            return None
        hours, minutes, seconds = map(int, match.groups())
        return hours * 3600 + minutes * 60 + seconds

    def _expedition_first_card_running(self, frame: np.ndarray) -> bool:
        text = self._quick_battle_text(frame, (.414, .395, .67, .53))
        return "剩余时间" in text and self._expedition_clock_seconds(text) is not None

    def expedition_selection_visible(self, frame: np.ndarray) -> bool:
        """The two bottom buttons also identify the page when the roster is empty."""
        auto = self._best_expedition_asset(frame, ("一键派遣按钮.png",), (.50, .79, .75, .96))
        if auto is None or auto[2] < .70:
            return False
        depart = self._best_expedition_asset(frame, ("出发按钮.png",), (.70, .79, .96, .96))
        return depart is not None and depart[2] >= .70

    def expedition_recall_visible(self, frame: np.ndarray) -> bool:
        text = self._quick_battle_text(frame, (.50, .79, .96, .96))
        return '召回' in text and '出发' not in text and '一键派遣' not in text

    @staticmethod
    def _expedition_top_header_visible(frame: np.ndarray) -> bool:
        content = content_crop(frame)
        height, width = content.shape[:2]
        strip = content[round(height * .30):round(height * .376), round(width * .43):round(width * .50)]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        colored = (hsv[:, :, 1] >= 24) & (hsv[:, :, 2] <= 237)
        return bool(np.count_nonzero(colored.mean(axis=1) >= .75) >= round(height * .042))

    def _settle_expedition_top(self) -> np.ndarray:
        """Wait for the first card to settle in place, without scrolling."""
        previous = None

        def first_card(frame: np.ndarray) -> np.ndarray:
            content = content_crop(frame)
            height, width = content.shape[:2]
            return content[round(height * .29):round(height * .55), round(width * .17):round(width * .92)]

        def stable(frame: np.ndarray) -> bool:
            nonlocal previous
            if (
                not self.expedition_page_visible(frame) or self.expedition_reward_overlay_visible(frame)
                or not self._expedition_top_header_visible(frame)
            ):
                previous = None
                return False
            card = first_card(frame)
            unchanged = previous is not None and visual_distance(previous, card) < .006
            previous = card
            return unchanged

        time.sleep(1.2)
        return self.wait_for_state(stable, "使魔探险首条稳定", timeout=12.0)

    def _claim_first_expedition_reward(
        self, frame: np.ndarray, reward: tuple[float, float, float], number: int,
    ) -> np.ndarray:
        self.logger(f"使魔探险：领取首条奖励，匹配={reward[2]:.2f}")
        self.tap_content(frame, reward[0], reward[1])
        current = self.wait_for_state(
            lambda image: self.expedition_reward_overlay_visible(image)
            or self._presence_stamina_overflow_visible(image),
            "使魔探险领奖结果",
            timeout=12.0,
            recheck_at_timeout=True,
        )
        self.capture(f"expedition-reward-{number}", frame=current)
        for _ in range(2):
            if not self.expedition_reward_overlay_visible(current):
                break
            self.tap_content(current, reward[0], reward[1])
            time.sleep(1.0)
            current = self.adb.screenshot(self.serial)
        if self.expedition_reward_overlay_visible(current):
            self.capture("BUG-expedition-reward-overlay-stuck")
            raise AutomationBlocked("使魔探险奖励遮罩连续关闭两次后仍然存在")
        self.dismiss_expedition_stamina_overflow(current)
        # The reward overlay above already proves this claim succeeded. Two
        # consecutive missions can have identical artwork/rewards; requiring
        # a visual difference would reject the next valid first card.
        return self._settle_expedition_top()

    def complete_expedition(
        self,
        frame: np.ndarray,
        reward_reference: Path,
        dispatch_reference: Path,
        *,
        max_dispatches: int = 10,
    ) -> np.ndarray:
        """Process the first expedition card until it has no available action."""

        current = self.dismiss_expedition_stamina_overflow(frame)
        if not self.expedition_page_visible(current):
            entered = False
            for attempt in range(3):
                # A reward/overflow celebration can still be fading after its
                # confirm button changes the frame. Reacquire and retry the
                # idempotent sidebar tab rather than trusting one early tap.
                current = self.adb.screenshot(self.serial)
                self.tap_content(current, 0.062, 0.625)
                time.sleep(1.0)
                current = self.adb.screenshot(self.serial)
                if self.expedition_page_visible(current):
                    self.logger(
                        f"进入使魔探险：第 {attempt + 1} 次点击后，侧边按钮选中且页面文字特征匹配"
                    )
                    entered = True
                    break
            if not entered:
                self.capture("BUG-expedition-page-not-verified")
                raise AutomationBlocked("进入使魔探险后未验证到选中侧栏与页面文字特征")

        current = self.rewind_expedition(current)
        claimed = 0
        dispatched = 0
        dispatch_stop = "达到本轮使魔探险处理上限"

        for _ in range(10 + max_dispatches):
            reward = self.expedition_reward_action(current)
            if reward is not None:
                if claimed == 10:
                    break
                current = self._claim_first_expedition_reward(current, reward, claimed + 1)
                claimed += 1
                continue

            if self._expedition_first_card_running(current):
                self.report.expedition_first_card_running = True
                dispatch_stop = "首条正在倒计时，结束使魔探险"
                self.capture("expedition-first-card-running")
                break
            selected_match = self.expedition_select_action(current, .34, .56)
            if selected_match is None or not .385 <= selected_match[1] <= .525:
                self.capture("BUG-expedition-first-card-unreadable")
                raise AutomationBlocked("未能识别使魔探险首条状态")
            if dispatched == max_dispatches:
                break
            self.logger(f"使魔探险：选择首条待派遣任务，匹配={selected_match[2]:.2f}")
            self.tap_content(current, selected_match[0], selected_match[1])
            selection = self.wait_for_state(
                lambda image: self.expedition_selection_visible(image) or self.expedition_recall_visible(image),
                "打开使魔选择或正在派遣详情",
            )
            if self.expedition_recall_visible(selection):
                self.report.expedition_first_card_running = True
                dispatch_stop = "首条仅可召回，结束使魔探险"
                current = self.leave_expedition_selection(selection, "正在派遣详情返回")
                break
            auto = self._best_expedition_asset(selection, ("一键派遣按钮.png",), (.50, .79, .75, .96))
            if auto is None or auto[2] < .70:
                self.capture("BUG-expedition-auto-select-not-verified")
                raise AutomationBlocked("使魔选择页未确认一键派遣按钮可用")
            # One-key dispatch only fills the team. A single candidate can
            # fill a slot even when the rest of the list looks empty.
            self.tap_content(selection, auto[0], auto[1])
            for _ in range(6):
                time.sleep(.5)
                selected = self.adb.screenshot(self.serial)
                team_size = self.expedition_selected_familiars(selected)
                if team_size:
                    break
            else:
                if not self.expedition_selection_visible(selected):
                    self.capture("BUG-expedition-selection-lost-after-auto")
                    raise AutomationBlocked("一键派遣后未能确认使魔选择页")
                dispatch_stop = "首条一键派遣后无空闲使魔可用"
                self.capture("expedition-selection-empty-after-auto")
                current = self.leave_expedition_selection(selected, "队伍为空后返回")
                break

            depart = self._best_expedition_asset(selected, ("出发按钮.png",), (.70, .79, .96, .96))
            if depart is None or depart[2] < .70:
                self.capture("BUG-expedition-depart-not-verified")
                raise AutomationBlocked("使魔队伍变化后未确认出发按钮可用")
            self.logger(f"使魔探险：首条一键派遣已选中 {team_size} 个使魔，准备出发")
            self.tap_content(selected, depart[0], depart[1])
            current = self._settle_expedition_top()
            dispatched += 1
            self.capture(f"expedition-dispatched-{dispatched}")

        self.logger(f"使魔探险：{dispatch_stop}")
        if claimed or dispatched:
            detail = f"领取 {claimed} 个奖励，成功派遣 {dispatched} 次；{dispatch_stop}"
            self.report.mark(DailyTaskId.EXPEDITION, TaskStatus.COMPLETED, detail)
        else:
            detail = f"没有待领奖探险；{dispatch_stop}"
            self.report.mark(DailyTaskId.EXPEDITION, TaskStatus.SKIPPED, detail)
        return current

    def complete_resonance_refresh(self, frame: np.ndarray) -> np.ndarray:
        """Use exactly one verified free Resonance House refresh.

        The method never clicks refresh when the page is classified as
        ``RESONANCE_SPENT`` because that state charges one Zero-Hour Seed.
        """

        current = frame
        state = self.recognize(current)[0].state
        if state not in {DailyPage.RESONANCE, DailyPage.RESONANCE_SPENT}:
            # The persistent Shop button is reachable from task and lobby pages.
            # Lobby dialogue/Live2D transitions can briefly swallow the first
            # tap. Reacquire and retry the centre of the 16:9 shop icon.
            shop = current
            for attempt in range(3):
                before = self.adb.screenshot(self.serial)
                if shop_token_expiry_notice_visible(before):
                    shop = before
                    break
                self.tap_content(before, 0.742, 0.085)
                time.sleep(1.2)
                after = self.adb.screenshot(self.serial)
                if visual_distance(before, after) >= 0.025:
                    shop = after
                    self.logger(f"进入商店：第 {attempt + 1} 次点击后画面变化")
                    break
                self.logger(f"进入商店：第 {attempt + 1} 次点击未响应，准备重试")
            else:
                self.capture("BUG-open-shop-no-response")
                raise AutomationBlocked("连续 3 次点击商店均无响应")
            broken_house = self._enter_broken_house(shop)

            # 崩坏屋会持久化上次浏览的子页面（崩坏屋/共鸣屋/回收屋/
            # 万神屋）。无论当前落在哪一页，下一步都相同：直接点击
            # 左侧“共鸣屋”，再用它的选中态按钮验证落地结果。
            self.tap_content(broken_house, 0.062, 0.425)
            deadline = time.monotonic() + self.timeout_seconds
            current = broken_house
            while time.monotonic() < deadline:
                self.adb.raise_if_cancelled()
                current = self.adb.screenshot(self.serial)
                if self.resonance_tab_selected(current):
                    self.logger("进入共鸣屋：共鸣屋按钮已选中")
                    break
                time.sleep(0.8)
            else:
                self.capture("BUG-resonance-tab-not-selected")
                raise AutomationBlocked("点击共鸣屋后未验证到共鸣屋按钮选中状态")
            state = self.recognize(current)[0].state

        # Do not let the legacy full-page ``RESONANCE_SPENT`` reference decide
        # this branch.  Item cards occupy most of the image and can make a
        # live page with “剩余次数 1次” look more similar to the spent fixture.
        # The small, task-specific 2/1/0 counter assets are authoritative.
        before_count = self.resonance_free_refresh_count(current)
        if before_count == 0:
            if self.report.results[DailyTaskId.RESONANCE].status != TaskStatus.COMPLETED:
                self.report.mark(
                    DailyTaskId.RESONANCE,
                    TaskStatus.SKIPPED,
                    "免费次数已用完，任务结果待存在感回读",
                )
            self.capture("resonance-seed-cost-guard")
            return current
        if before_count is None:
            self.capture("BUG-resonance-free-count-unknown")
            raise AutomationBlocked(
                "共鸣屋已选中，但未能可靠读取剩余免费次数；为避免消耗零时之种，本次停止"
            )

        # Locate the supplied circular refresh-button asset.  Its X coordinate
        # differs substantially between legacy 3:2 captures and full 16:9 MuMu,
        # so a hard-coded point is not safe.
        refresh_template = self._load_template(
            self.reference_dir
            / "classification/basicDailyTasks/共鸣之力/刷新按钮.png",
            "共鸣屋刷新按钮",
        )
        refresh_match = self._locate_scaled_colour_template(
            current, refresh_template, (0.70, 0.08, 0.98, 0.32)
        )
        if refresh_match is None or refresh_match[2] < 0.52:
            self.capture("BUG-resonance-refresh-button-not-found")
            raise AutomationBlocked("共鸣屋已选中，但未定位到刷新按钮")
        self.logger(f"共鸣屋刷新按钮匹配：{refresh_match[2]:.2f}")
        self.tap_content(current, refresh_match[0], refresh_match[1])
        changed = self.wait_for_change(current, "打开免费刷新确认", threshold=0.025)
        confirmation = changed
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            if self.resonance_confirmation_visible(confirmation):
                break
            time.sleep(0.8)
            confirmation = self.adb.screenshot(self.serial)
        else:
            self.capture("BUG-resonance-confirmation-not-verified")
            raise AutomationBlocked("点击刷新后未验证到免费刷新确认框")

        confirm_template = self._load_template(
            self.reference_dir
            / "classification/basicDailyTasks/共鸣之力/确定按钮.png",
            "免费刷新确定按钮",
        )
        confirm_match = self._locate_scaled_colour_template(
            confirmation, confirm_template, (0.18, 0.42, 0.62, 0.82)
        )
        if confirm_match is None or confirm_match[2] < 0.52:
            self.capture("BUG-resonance-confirm-button-not-found")
            raise AutomationBlocked("免费刷新确认框已出现，但未定位到确定按钮")
        self.logger(f"免费刷新确定按钮匹配：{confirm_match[2]:.2f}")
        self.tap_content(confirmation, confirm_match[0], confirm_match[1])
        expected_count = before_count - 1
        time.sleep(3.0)
        settled = self.wait_for_state(
            lambda image: (
                self.resonance_tab_selected(image)
                and not self.resonance_confirmation_visible(image)
                and self.resonance_free_refresh_count(image) == expected_count
            ),
            f"共鸣屋免费次数从 {before_count} 变为 {expected_count}",
            timeout=10.0,
        )
        self.capture("resonance-free-refresh-result")
        self.report.mark(
            DailyTaskId.RESONANCE,
            TaskStatus.COMPLETED,
            f"已免费刷新1次（刷新前={before_count}，刷新后={expected_count}），未消耗零时之种",
        )
        return settled

    def _enter_broken_house(self, shop: np.ndarray) -> np.ndarray:
        shop_reference = content_crop(
            self._load_template(daily_asset(self.reference_dir, "shop_root"), "商店总页")
        )
        ref_height, ref_width = shop_reference.shape[:2]
        card = shop_reference[
            round(ref_height * 0.18) : round(ref_height * 0.44),
            round(ref_width * 0.72) : round(ref_width * 0.96),
        ]
        current = shop
        for attempt in range(2):
            if shop_token_expiry_notice_visible(current):
                current = self._dismiss_shop_token_expiry_notice(current)
            match = locate_feature_template(current, card, ratio_test=0.72)
            if match is None or match.inliers < 100 or match.inlier_ratio < 0.75:
                if attempt == 0:
                    self.capture("BUG-shop-broken-house-card-missing", frame=current)
                    raise AutomationBlocked("商店总页未可靠定位到崩坏屋入口")
                break
            bounds = content_bounds(current)
            x, y = match.template_point(0.5, 0.5, card.shape)
            if not (0.70 <= x / bounds.width <= 0.94 and 0.18 <= y / bounds.height <= 0.46):
                break
            if attempt:
                self.logger("进入崩坏屋：确认仍显示商店总览入口，重试一次")
            self.adb.tap(self.serial, bounds.x + x, bounds.y + y)

            # A loading frame can differ greatly from the shop while still
            # having no sidebar button to click.
            deadline = time.monotonic() + self.timeout_seconds
            while True:
                self.adb.raise_if_cancelled()
                current = self.adb.screenshot(self.serial)
                if self._resonance_tab_state(current) is not None:
                    self.logger("进入崩坏屋：已验证共鸣屋侧栏入口")
                    return current
                if shop_token_expiry_notice_visible(current) or time.monotonic() >= deadline:
                    break
                time.sleep(0.8)

        self.capture("BUG-open-broken-house-unverified", frame=current)
        raise AutomationBlocked("点击崩坏屋后未确认出现共鸣屋侧栏入口")

    def resonance_confirmation_visible(self, frame: np.ndarray) -> bool:
        """Verify the refresh modal without full-page classification.

        The item grid behind the modal changes every refresh and dominates a
        whole-screen comparison.  Match the supplied modal crop locally and
        require its distinctive OCR wording before authorising ``确定``.
        """

        template = self._load_template(
            self.reference_dir
            / "classification/basicDailyTasks/共鸣之力/免费刷新提示窗口.png",
            "免费刷新提示窗口",
        )
        match = self._locate_scaled_colour_template(
            frame, template, (0.20, 0.20, 0.80, 0.80)
        )
        if match is None or match[2] < 0.65:
            return False
        text = "".join(self._ocr_text(frame).split())
        return "免费刷新" in text and "确定" in text and "取消" in text

    def resonance_free_refresh_count(self, frame: np.ndarray) -> int | None:
        """Read 2/1/0 free attempts from the supplied task-specific assets."""

        content = content_crop(frame)
        height, width = content.shape[:2]
        region = content[0 : round(height * 0.30), round(width * 0.62) : width]
        asset_dir = (
            self.reference_dir / "classification/basicDailyTasks/共鸣之力"
        )
        candidates = {
            2: "剩余2次免费刷新次数.png",
            1: "剩余1次免费刷新次数.png",
            0: "无免费刷新次数.png",
        }
        def colour_score(template: np.ndarray) -> float:
            best = 0.0
            for scale in np.linspace(0.45, 2.10, 18):
                template_width = round(template.shape[1] * float(scale))
                template_height = round(template.shape[0] * float(scale))
                if (
                    template_width < 12
                    or template_height < 10
                    or template_width > region.shape[1]
                    or template_height > region.shape[0]
                ):
                    continue
                resized = cv2.resize(
                    template,
                    (template_width, template_height),
                    interpolation=cv2.INTER_AREA,
                )
                score = float(
                    cv2.matchTemplate(region, resized, cv2.TM_CCOEFF_NORMED).max()
                )
                best = max(best, score)
            return best

        scores = {}
        for count, name in candidates.items():
            template = self._load_template(asset_dir / name, name)
            # “剩余次数” is identical in the 1/2 assets and otherwise
            # overwhelms the small digit.  Compare their distinct trailing
            # “1次”/“2次” portions; retain the whole zero-cost phrase for 0.
            if count in {1, 2}:
                template = template[:, round(template.shape[1] * 0.62) :]
            scores[count] = colour_score(template)
        count, score = max(scores.items(), key=lambda item: item[1])
        self.logger(
            "共鸣屋免费次数素材匹配："
            + "，".join(f"{key}次={value:.2f}" for key, value in scores.items())
        )
        return count if score >= 0.45 else None

    @staticmethod
    def _locate_resonance_tab(frame: np.ndarray, template: np.ndarray) -> FeatureMatch | None:
        match = locate_feature_template(frame, template, ratio_test=0.72)
        if match is None or match.inliers < 18 or match.inlier_ratio < 0.58:
            return None
        bounds = content_bounds(frame)
        x, y = match.template_point(0.5, 0.5, template.shape)
        if 0.03 <= x / bounds.width <= 0.10 and 0.39 <= y / bounds.height <= 0.49:
            return match
        return None

    def _resonance_tab_state(self, frame: np.ndarray) -> bool | None:
        """Read the second sidebar button as selected, unselected or unconfirmed."""

        sidebar = daily_asset(self.reference_dir, "resonance").parent
        selected = self._load_template(sidebar / "共鸣屋_按钮选定状态.png", "共鸣屋按钮选中状态")
        unselected = self._load_template(sidebar / "共鸣屋_按钮未选定状态.png", "共鸣屋按钮未选中状态")
        search_box = (.012, .365, .120, .497)
        scale = content_bounds(frame).height / 810
        scales = (.78 * scale, 1.26 * scale)
        selected_match = self._locate_scaled_colour_template(frame, selected, search_box, scales=scales)
        unselected_match = self._locate_scaled_colour_template(frame, unselected, search_box, scales=scales)
        selected_score = selected_match[2] if selected_match is not None else 0.0
        unselected_score = unselected_match[2] if unselected_match is not None else 0.0
        if max(selected_score, unselected_score) >= .80 and abs(selected_score - unselected_score) >= .07:
            return selected_score > unselected_score

        # Older 3:2 captures are reliably localized by their keypoints. Keep
        # the existing alignment and colour comparison for those layouts.
        match = self._locate_resonance_tab(frame, selected)
        if match is None:
            return None

        height, width = selected.shape[:2]
        rectified = cv2.warpPerspective(
            content_crop(frame),
            np.linalg.inv(match.homography),
            (width, height),
        )
        unselected = cv2.resize(unselected, (width, height), interpolation=cv2.INTER_AREA)
        selected_lab = cv2.cvtColor(selected, cv2.COLOR_BGR2LAB).astype(np.float32)
        unselected_lab = cv2.cvtColor(unselected, cv2.COLOR_BGR2LAB).astype(np.float32)
        rectified_lab = cv2.cvtColor(rectified, cv2.COLOR_BGR2LAB).astype(np.float32)
        selected_distance = float(np.mean(np.abs(rectified_lab - selected_lab)))
        unselected_distance = float(np.mean(np.abs(rectified_lab - unselected_lab)))
        return selected_distance < unselected_distance

    def resonance_tab_selected(self, frame: np.ndarray) -> bool:
        """Verify selection before looking for the free-refresh control."""
        return self._resonance_tab_state(frame) is True

    def guild_reward_claimable(self, frame: np.ndarray) -> bool:
        return self._guild_reward_state(frame) is True

    def _guild_reward_state(self, frame: np.ndarray) -> bool | None:
        """Compare the supplied ``可领``/``不可领`` button-state assets."""

        content = content_crop(frame)
        height, width = content.shape[:2]
        # The guild content is horizontally reflowed on full 16:9 MuMu.  Use
        # an aspect-aware search band, then locate the state asset within it.
        x0, x1 = ((0.66, 0.88) if width / max(1, height) > 1.55 else (0.72, 0.92))
        region = content[
            round(height * 0.52) : round(height * 0.74),
            round(width * x0) : round(width * x1),
        ]
        if region.size == 0:
            return None

        asset_dir = self.reference_dir / "classification/basicStatus/社交系列页面"

        def state_score(name: str) -> float:
            template = self._load_template(asset_dir / name, name)
            best = 0.0
            for scale in np.linspace(0.65, 1.80, 15):
                target_width = round(template.shape[1] * float(scale))
                target_height = round(template.shape[0] * float(scale))
                if (
                    target_width > region.shape[1]
                    or target_height > region.shape[0]
                    or target_width < 12
                    or target_height < 10
                ):
                    continue
                resized = cv2.resize(
                    template,
                    (target_width, target_height),
                    interpolation=cv2.INTER_AREA,
                )
                best = max(
                    best,
                    float(cv2.matchTemplate(region, resized, cv2.TM_CCOEFF_NORMED).max()),
                )
            return best

        claimable = state_score("社团每日奖励可领取状态.png")
        unavailable = state_score("社团每日奖励不可领取状态.png")
        self.logger(
            f"社团奖励按钮素材匹配：可领={claimable:.2f}，不可领={unavailable:.2f}"
        )
        if claimable >= 0.55 and claimable >= unavailable + 0.05:
            return True
        if unavailable >= 0.55 and unavailable >= claimable + 0.05:
            return False
        return None

    def _guild_view(self, frame: np.ndarray) -> str | None:
        text = self._quick_battle_text(frame, (.37, .26, .925, .555))
        if "社团名" in text and ("成员数" in text or "社团的等级" in text):
            return "guild"
        if "我的社团" in text:
            return "entry"
        if any(label in text for label in ("加入社团", "创建社团", "申请社团")):
            return "unjoined"
        if self.recognize(frame)[0].state == DailyPage.GUILD_PAGE:
            return "guild"
        return None

    def complete_guild_reward(self, frame: np.ndarray) -> np.ndarray:
        """Claim yesterday's guild contribution reward when it is available."""

        self.report.mark(DailyTaskId.GUILD_REWARD, TaskStatus.IN_PROGRESS, "正在检查社团奖励")
        current = frame
        if not self.is_lobby(current):
            current = self.normalize_to_home(current)

        self.logger("社团奖励：进入社交页面")
        self.tap_content(current, 0.850, 0.085)
        social = self.wait_for_state(
            lambda image: self._guild_view(image) in {"entry", "unjoined"},
            "社交总览的社团入口", timeout=15,
        )
        guild = social
        if self._guild_view(social) == "entry":
            self.tap_content(social, 0.505, 0.320)
            guild = self.wait_for_state(
                lambda image: self._guild_view(image) in {"guild", "unjoined"},
                "社团信息或未加入社团页面", timeout=15,
            )
        if self._guild_view(guild) == "unjoined":
            self.capture("guild-not-joined", frame=guild)
            self.report.mark(
                DailyTaskId.GUILD_REWARD,
                TaskStatus.SKIPPED,
                "已确认账号未加入社团",
            )
            self.logger("社团奖励：已确认加入或创建社团入口，跳过每日奖励")
            return self.return_home_via_top_nav(guild, "社团不可访问后返回大厅")

        self.capture("guild-page", frame=guild)
        state = self._guild_reward_state(guild)
        if state is None:
            self.capture("BUG-guild-reward-state-unknown")
            raise AutomationBlocked("未确认社团奖励按钮为可领或不可领")
        if state is False:
            self.report.mark(
                DailyTaskId.GUILD_REWARD,
                TaskStatus.SKIPPED,
                "今日不可领取或已经领取",
            )
            self.logger("社团奖励：当前为不可领取状态")
            return guild

        self.logger("社团奖励：检测到可领，打开昨日贡献奖励")
        guild_content = content_crop(guild)
        guild_aspect = guild_content.shape[1] / max(1, guild_content.shape[0])
        self.tap_content(guild, 0.775 if guild_aspect > 1.55 else 0.825, 0.625)
        reward_dialog = self.wait_for_state(
            # Personal ranking rewards add a second row, moving the title up
            # and the claim button down. Reward icons are not state evidence.
            lambda image: "社团贡献奖励" in self._quick_battle_text(image, (.37, .18, .67, .37)),
            "昨日社团贡献奖励窗口", timeout=12,
        )
        claim_x, claim_y = self._locate_guild_reward_button(
            reward_dialog,
            "奖励领取按钮.png",
            "社团奖励领取按钮",
            expected_box=(0.28, 0.52, 0.55, 0.82),
        )
        self.tap_content(reward_dialog, claim_x, claim_y)
        success = self.wait_for_state(
            lambda image: "奖励领取成功" in self._quick_battle_text(image, (.26, .28, .69, .57)),
            "社团奖励领取成功", timeout=12,
        )
        self.capture("guild-reward-result")

        confirm_x, confirm_y = self._locate_guild_reward_button(
            success,
            "确定按钮.png",
            "社团奖励结果确定按钮",
            expected_box=(0.36, 0.52, 0.64, 0.82),
        )
        self.tap_content(success, confirm_x, confirm_y)
        settled = self.wait_for_state(
            lambda image: self._guild_view(image) == "guild"
            and self._guild_reward_state(image) is False
            and "奖励领取成功" not in self._quick_battle_text(image, (.26, .28, .69, .57)),
            "社团奖励结算关闭且不可领", timeout=12,
        )

        self.report.mark(DailyTaskId.GUILD_REWARD, TaskStatus.COMPLETED, "社团每日奖励领取成功")
        self.logger("社团奖励：领取成功")
        return settled

    def _locate_guild_reward_button(
        self,
        frame: np.ndarray,
        filename: str,
        label: str,
        *,
        expected_box: tuple[float, float, float, float],
    ) -> tuple[float, float]:
        """Locate a guild-dialog button from its reference asset.

        These dialogs moved vertically after the emulator changed to
        1920x1080.  A fixed normalized point is therefore not accepted as
        evidence that the intended button is being pressed.
        """

        asset_dir = (
            self.reference_dir
            / "classification"
            / "basicStatus"
            / "社交系列页面"
        )
        template = self._load_template(asset_dir / filename, label)
        content = content_crop(frame)
        height, width = content.shape[:2]
        left, top, right, bottom = expected_box
        x0, y0 = round(width * left), round(height * top)
        x1, y1 = round(width * right), round(height * bottom)
        search_region = content[y0:y1, x0:x1]
        match = locate_feature_template(search_region, template, ratio_test=0.72)
        if match is None or match.inliers < 10:
            colour = self._locate_scaled_colour_template(frame, template, expected_box)
            if colour is not None and colour[2] >= .85:
                return colour[:2]
            self.capture(f"BUG-{label}-not-found")
            detail = "未匹配" if match is None else f"仅 {match.inliers} 个几何内点"
            raise AutomationBlocked(f"{label}未通过素材定位：{detail}；拒绝使用固定坐标点击")

        x = (x0 + float(match.corners[:, 0].mean())) / max(width, 1)
        y = (y0 + float(match.corners[:, 1].mean())) / max(height, 1)
        if not (left <= x <= right and top <= y <= bottom):
            self.capture(f"BUG-{label}-outside-dialog")
            raise AutomationBlocked(
                f"{label}素材匹配位置异常：x={x:.3f}, y={y:.3f}；拒绝点击"
            )
        self.logger(
            f"{label}：素材定位通过（{match.inliers} 个几何内点），点击 x={x:.3f}, y={y:.3f}"
        )
        return x, y

    @staticmethod
    def presence_milestones_completed(frame: np.ndarray) -> bool:
        """Detect the six gold milestone stars on a fully claimed daily page."""

        content = content_crop(frame)
        height, width = content.shape[:2]
        milestone_strip = content[
            round(height * 0.11) : round(height * 0.31),
            round(width * 0.20) : round(width * 0.72),
        ]
        hsv = cv2.cvtColor(milestone_strip, cv2.COLOR_BGR2HSV)
        gold = (
            (hsv[:, :, 0] >= 12)
            & (hsv[:, :, 0] <= 38)
            & (hsv[:, :, 1] >= 100)
            & (hsv[:, :, 2] >= 150)
        )
        # Pixel area is not monotonic enough: at 60/150 the three filled stars
        # plus the gold connecting line already reach the former 6.5% cutoff.
        # Count the large, roughly square star bodies instead.  Thin connector
        # segments and milestone numerals form much smaller/shorter components.
        count, _, stats, _ = cv2.connectedComponentsWithStats(gold.astype(np.uint8), connectivity=8)
        filled_stars = 0
        for index in range(1, count):
            _, _, component_width, component_height, area = stats[index]
            if area >= 1200 and component_width >= 45 and component_height >= 45:
                filled_stars += 1
        return filled_stars >= 6

    def claim_presence_rewards(self, frame: np.ndarray) -> np.ndarray:
        """Claim verified rewards, including a partially completed daily."""
        if self.is_lobby(frame):
            frame = self.open_presence_from_home(frame)
        return self.claim_available_presence_tasks(frame)

    @staticmethod
    def _presence_header(frame: np.ndarray) -> np.ndarray:
        content = content_crop(frame)
        height, width = content.shape[:2]
        return content[round(height * 0.19):round(height * 0.40),
                       round(width * 0.67):round(width * 0.96)]

    def _presence_claim_button(self, frame: np.ndarray) -> tuple[float, float] | None:
        content = content_crop(frame)
        height, width = content.shape[:2]
        x0, y0 = round(width * 0.67), round(height * 0.19)
        for box, text, confidence in _get_ocr().readtext(self._presence_header(frame), detail=1):
            if confidence < 0.20 or "键领取" not in "".join(str(text).split()):
                continue
            x = (x0 + sum(point[0] for point in box) / len(box)) / width
            y = (y0 + sum(point[1] for point in box) / len(box)) / height
            return x, y
        return None

    def _presence_stamina_overflow_visible(self, frame: np.ndarray) -> bool:
        content = content_crop(frame)
        height, width = content.shape[:2]
        centre = content[round(height * 0.25):round(height * 0.77),
                         round(width * 0.18):round(width * 0.82)]
        text = "".join(_get_ocr().readtext(centre, detail=0))
        return (
            ("信息提示" in text and ("体力已经达到上限" in text or "溢出部分" in text))
            or ("体力值即将溢出" in text and "不能领取体力邮件" in text)
        ) and "确定" in text

    @staticmethod
    def presence_claim_summary_visible(frame: np.ndarray) -> bool:
        content = content_crop(frame)
        height, width = content.shape[:2]
        gray = cv2.cvtColor(content, cv2.COLOR_BGR2GRAY)
        side = gray[round(height * .15):round(height * .70), round(width * .02):round(width * .14)]
        if side.mean() >= 95:
            return False
        # The window is shorter and centered lower when there are fewer rewards.
        for top, bottom, footer_top, footer_bottom in ((.032, .113, .75, .84), (.168, .246, .629, .704)):
            header = gray[round(height * top):round(height * bottom), round(width * .36):round(width * .67)]
            if (header > 210).mean() < .55:
                continue
            title = DailyAutomation._quick_battle_text(frame, (.36, top, .67, bottom))
            if "已领取以下奖励" in title:
                footer = DailyAutomation._quick_battle_text(frame, (.36, footer_top, .69, footer_bottom))
                if "点击空" in footer and "处关闭" in footer:
                    return True
        return False

    def _presence_reward_overlay_visible(self, frame: np.ndarray) -> bool:
        if self.presence_claim_summary_visible(frame):
            return True
        if not self._screen_dimmed(frame):
            return False
        content = content_crop(frame)
        height, width = content.shape[:2]
        centre = content[round(height * 0.23):round(height * 0.68),
                         round(width * 0.28):round(width * 0.72)]
        text = "".join(_get_ocr().readtext(centre, detail=0))
        return any(word in text for word in ("获得奖励", "获得物品", "领取成功", "恭喜获得"))

    def resume_presence_rewards(self, frame: np.ndarray) -> np.ndarray:
        if self.presence_claim_summary_visible(frame):
            return self._settle_presence_claim_overlays(frame)
        return frame

    def _settle_presence_claim_overlays(self, frame: np.ndarray) -> np.ndarray:
        """Dismiss only a recognized reward summary or overflow notice."""
        current = frame
        valid_pages = {DailyPage.PRESENCE, DailyPage.REWARD_CLAIM}
        observations = 0
        for _ in range(8):
            if self._presence_stamina_overflow_visible(current):
                next_frame = self.dismiss_expedition_stamina_overflow(current, verified=True)
                if next_frame is current:
                    raise AutomationBlocked("存在感体力溢出提示没有可定位的确定按钮")
                current = next_frame
                continue
            if self._presence_reward_overlay_visible(current):
                self.tap_content(current, 0.86, 0.86)
                time.sleep(3.0)
                current = self.adb.screenshot(self.serial)
                continue
            if (hasattr(self, "recognizer") and self.is_presence_page(current)) or self.recognize(current)[0].state in valid_pages:
                return current
            observations += 1
            if observations >= 3:
                break
            time.sleep(0.8)
            current = self.adb.screenshot(self.serial)
        self.capture("BUG-presence-reward-overlay-unverified")
        raise AutomationBlocked("一键领取后未能回到可验证的存在感页面")

    def claim_available_presence_tasks(self, frame: np.ndarray) -> np.ndarray:
        """Claim available tasks and reached milestones on the verified list."""
        current = self.rewind_presence(frame)
        button = self._presence_claim_button(current)
        if button is None:
            self.capture("BUG-presence-one-key-claim-unverified")
            raise AutomationBlocked("未能定位存在感页的一键领取按钮")
        self.tap_content(current, *button)
        time.sleep(3.0)
        current = self._settle_presence_claim_overlays(self.adb.screenshot(self.serial))
        snapshot = self.read_presence_snapshot(current)

        # The current game usually claims both rows and milestones together.
        # Some variants keep an individual row actionable after the top claim.
        for task in snapshot.claimable_tasks:
            current = self.rewind_presence(snapshot.frame)
            current = self._claim_presence_task_row(current, task)
            snapshot = self.read_presence_snapshot(current)
            if task in snapshot.claimable_tasks:
                raise AutomationBlocked(f"领取后 {task.value} 仍显示待领取")
        self.capture("presence-rewards-verified")
        return self.rewind_presence(snapshot.frame)

    def _claim_presence_task_row(self, frame: np.ndarray, task: DailyTaskId) -> np.ndarray:
        current = frame
        reader = _get_ocr()
        for _ in range(6):
            items = self._presence_items(current, reader)
            anchors = {
                candidate: [
                    y for text, x, y in items
                    if 0.20 <= x <= 0.68 and any(alias in text for alias in aliases)
                ]
                for candidate, aliases in PRESENCE_ALIASES.items()
            }
            for candidate, point in self._presence_claim_points(current, items, anchors):
                if candidate == task:
                    self.tap_content(current, *point)
                    time.sleep(3.0)
                    return self._settle_presence_claim_overlays(self.adb.screenshot(self.serial))
            self.swipe_content(current, (0.50, 0.84), (0.50, 0.44), 850)
            time.sleep(1.2)
            next_frame = self.adb.screenshot(self.serial)
            if visual_distance(
                self._presence_rows_image(current), self._presence_rows_image(next_frame)
            ) < 0.012:
                break
            current = next_frame
        self.capture(f"BUG-presence-{task.name.lower()}-claim-not-found")
        raise AutomationBlocked(f"未定位到 {task.value} 同行领取")
