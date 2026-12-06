from __future__ import annotations

from enum import Enum
from functools import lru_cache
import re
import time
from typing import Callable

import cv2
import numpy as np

from .adb import AdbClient
from .paths import CAPTURE_ROOT
from .recovery import GAME_PACKAGE, game_ui_visible
from .screen import content_bounds, content_crop, visual_distance


LOGIN_DIR = "002ref-login"
UPDATE_DIR = "001ref-game_launching&updating"
POPUP_DIR = "003ref-after_login"
LOBBY_DIR = "004ref-to_lobby"
NAV_REFERENCE = "AFTER_LOGIN_DAILY_SIGN_IN_POPUP_full.png"
SHOP_TOKEN_EXPIRY_CONFIRM = (.50, .699)


class LoginState(str, Enum):
    READY = "LOGIN_TAP_TO_ENTER_READY"
    SWITCH_ONLY = "LOGIN_TITLE_SWITCH_ONLY"
    PHONE = "LOGIN_CREDENTIAL_PHONE_CODE"
    PASSWORD = "LOGIN_CREDENTIAL_ACCOUNT_PASSWORD"
    INFO = "LOGIN_CURRENT_ACCOUNT_INFO"
    SINGLE = "LOGIN_ACCOUNT_SELECTOR_SINGLE_ONLY"
    MULTIPLE = "LOGIN_ACCOUNT_SELECTOR_MULTIPLE"
    EXPANDED = "LOGIN_ACCOUNT_SELECTOR_EXPANDED"
    SUCCESS = "LOGIN_SUCCESS_CONFIRM"
    EXPIRED = "LOGIN_ACCOUNT_SESSION_EXPIRED"
    UNKNOWN = "LOGIN_UNKNOWN"


class EntryError(RuntimeError):
    pass


@lru_cache(maxsize=64)
def _reference(section: str, name: str) -> np.ndarray:
    root = CAPTURE_ROOT / section
    direct = root / name
    path = direct if direct.is_file() else next(root.rglob(name), None)
    if path is None:
        raise EntryError(f"找不到识别素材 {section}/{name}")
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise EntryError(f"无法读取识别素材 {name}")
    return cv2.resize(content_crop(frame), (960, 540), interpolation=cv2.INTER_AREA)


def _slice(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = frame.shape[:2]
    return frame[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)]


class EntryFrame:
    """Visual evidence sampled in game-content coordinates."""

    def __init__(self, frame: np.ndarray):
        self.raw = frame
        self.image = cv2.resize(content_crop(frame), (960, 540), interpolation=cv2.INTER_AREA)

    def match(
        self,
        section: str,
        name: str,
        box: tuple[float, float, float, float],
        *,
        threshold: float = 0.83,
        search: tuple[float, float, float, float] | None = None,
        scales: tuple[float | tuple[float, float], ...] = (1.0,),
    ) -> bool:
        template = _slice(_reference(section, name), box)
        if search is None:
            x0, y0, x1, y1 = box
            search = (max(0.0, x0 - .02), max(0.0, y0 - .025),
                      min(1.0, x1 + .02), min(1.0, y1 + .025))
        region = _slice(self.image, search)
        for scale in scales:
            scale_x, scale_y = scale if isinstance(scale, tuple) else (scale, scale)
            item = template if (scale_x, scale_y) == (1.0, 1.0) else cv2.resize(
                template, None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_AREA,
            )
            if all(a >= b for a, b in zip(region.shape[:2], item.shape[:2])):
                if cv2.matchTemplate(region, item, cv2.TM_CCOEFF_NORMED).max() >= threshold:
                    return True
        return False

    def words(self, box: tuple[float, float, float, float]) -> str:
        from .daily import _get_ocr

        region = _slice(content_crop(self.raw), box)
        return "".join("".join(_get_ocr().readtext(region, detail=0)).split())

    def daily_sign_in_visible(self) -> bool:
        return self.match(POPUP_DIR, NAV_REFERENCE, (.454, .293, .547, .343)) and self.match(
            POPUP_DIR, NAV_REFERENCE, (.709, .676, .762, .714),
        )


READY_REF = "LOGIN_TAP_TO_ENTER_READY_full.png"
SELECT_REF = "LOGIN_ACCOUNT_SELECTOR_MULTIPLE_full.png"
SINGLE_REF = "LOGIN_ACCOUNT_SELECTOR_SINGLE_ONLY_full.png"
EXPANDED_REF = "LOGIN_ACCOUNT_SELECTOR_EXPANDED_full_04.png"
SUCCESS_REF = "LOGIN_SUCCESS_CONFIRM_full.png"
INFO_REF = "LOGIN_CURRENT_ACCOUNT_INFO_full.png"


def login_state(frame: np.ndarray) -> LoginState:
    sample = EntryFrame(frame)
    def matches(name, box, threshold=.83):
        return sample.match(LOGIN_DIR, name, box, threshold=threshold)

    if matches(SUCCESS_REF, (.445, .326, .555, .376)) and matches(
        SUCCESS_REF, (.46, .602, .54, .664)
    ):
        return LoginState.SUCCESS
    if matches(INFO_REF, (.45, .333, .55, .392)) and matches(
        INFO_REF, (.466, .597, .536, .654)
    ):
        return LoginState.INFO
    if matches(EXPANDED_REF, (.664, .394, .684, .426)) and matches(
        EXPANDED_REF, (.425, .178, .575, .276)
    ):
        return LoginState.EXPANDED
    if matches(SELECT_REF, (.45, .587, .55, .635)) and matches(
        SELECT_REF, (.43, .709, .57, .756)
    ):
        if matches(SINGLE_REF, (.663, .389, .687, .429)):
            return LoginState.SINGLE
        if matches(SELECT_REF, (.663, .394, .684, .426)):
            return LoginState.MULTIPLE
    if matches("LOGIN_CREDENTIAL_ACCOUNT_PASSWORD_WINDOW_full.png", (.626, .817, .715, .864), .86):
        return LoginState.PASSWORD
    if matches("LOGIN_CREDENTIAL_PHONE_CODE_full.png", (.302, .446, .433, .512), .86):
        return LoginState.PHONE
    if matches("LOGIN_ACCOUNT_SESSION_EXPIRED_full.png", (.36, .41, .64, .52), .88):
        return LoginState.EXPIRED
    if matches(READY_REF, (.815, .031, .925, .085), .72) and matches(
        READY_REF, (.433, .908, .618, .964), .70
    ):
        return LoginState.READY
    return LoginState.UNKNOWN


def login_switch_entry_visible(frame: np.ndarray) -> bool:
    """A bare title permits opening the account menu, not entering the game."""

    if login_state(frame) is not LoginState.UNKNOWN:
        return False
    sample = EntryFrame(frame)
    button = (.815, .031, .925, .085)
    if not sample.match(LOGIN_DIR, READY_REF, button, threshold=.82):
        return False
    if not sample.match(LOGIN_DIR, READY_REF, (.047, .706, .240, .893), threshold=.70):
        return False
    button_hsv = cv2.cvtColor(_slice(sample.image, button), cv2.COLOR_BGR2HSV)
    center_hsv = cv2.cvtColor(_slice(sample.image, (.31, .30, .69, .70)), cv2.COLOR_BGR2HSV)
    bright_text = ((button_hsv[:, :, 1] <= 65) & (button_hsv[:, :, 2] >= 218)).mean()
    white_window = ((center_hsv[:, :, 1] <= 48) & (center_hsv[:, :, 2] >= 210)).mean()
    return bool(bright_text >= .20 and white_window < .58)


def login_list_bottom_visible(frame: np.ndarray) -> bool:
    return EntryFrame(frame).match(
        LOGIN_DIR, EXPANDED_REF, (.432, .872, .568, .919),
        search=(.39, .68, .61, .97),
    )


def in_game_navigation_visible(frame: np.ndarray) -> bool:
    """Recognize several persistent top icons even on dark game subpages."""
    sample = EntryFrame(frame)
    reference = "0-mainlobby/0_full.png"
    matched = 0
    for x in (.512, .603, .692, .781, .870, .958):
        box = (x - .029, .025, x + .029, .125)
        if sample.match(POPUP_DIR, NAV_REFERENCE, box, threshold=.72) or sample.match(
            LOBBY_DIR, reference, box, threshold=.72,
        ):
            matched += 1
    return matched >= 4


def _update_prompt(sample: EntryFrame) -> bool:
    name = "RESOURCE_UPDATING_NOTICE_full_1.png"
    return all(sample.match(UPDATE_DIR, name, box) for box in (
        (.472, .327, .528, .381),
        (.359, .602, .477, .657),
        (.522, .602, .644, .657),
    ))


def _progress(sample: EntryFrame) -> tuple[bool, str | None]:
    # The bar and its frame remain fixed while the artwork carousel rotates.
    bar = sample.match(
        UPDATE_DIR, "RESOURCE_UPDATING_CONFIRM_full_1.png", (.737, .901, .767, .943),
        threshold=.73,
    )
    if not bar:
        return False, None
    words = sample.words((.20, .93, .85, 1.0))
    reading = re.search(r"剩余[：:]?\d+个|\d+(?:[.．]\d+)?[KMGT](?=/)|\d+(?:[.．]\d+)?[%％]", words)
    if reading:
        return True, reading.group(0) + (":extract" if "解压" in words else "")
    if "解压" in words or "资源包" in words:
        return True, None
    # Numeric OCR can miss a small-font frame. Require an orange fill in
    # the track or the download character before adopting the update timer.
    hsv = cv2.cvtColor(_slice(sample.image, (.234, .911, .762, .935)), cv2.COLOR_BGR2HSV)
    fill = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 105)
    columns = np.flatnonzero(fill.mean(axis=0) >= .5)
    if columns.size and columns[0] < 8:
        return True, f"bar:{int(columns[-1])}"
    character = sample.match(
        UPDATE_DIR, "RESOURCE_UPDATING_CONFIRM_full_1.png", (.195, .741, .261, .886),
        search=(.175, .69, .82, .92), threshold=.70,
    )
    return character, None


def _major_update_prompt(sample: EntryFrame) -> bool:
    # A pale modal around the centre gates OCR. There is no visual fixture
    # for mandatory package updates yet.
    center = _slice(sample.image, (.32, .36, .68, .65))
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    if float(((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 205)).mean()) < .52:
        return False
    words = sample.words((.30, .30, .71, .71))
    return (
        any(word in words for word in ("版本过旧", "最新版本", "新客户端", "安装包"))
        and any(word in words for word in ("下载", "更新", "安装"))
    )


class StartupFlow:
    """001 startup and small resource update monitoring."""

    def __init__(self, adb: AdbClient, serial: str, save: Callable, logger: Callable):
        self.adb, self.serial, self.save, self.logger = adb, serial, save, logger

    def wait(
        self, timeout: float = 60.0, *, accept_in_game: bool = False, accept_switch_only: bool = False,
    ) -> tuple[np.ndarray, LoginState]:
        deadline = time.monotonic() + timeout
        previous = None
        last_change = time.monotonic()
        last_reading = None
        downloaded = False
        warned = False
        download_button_tries = restart_count = 0
        prompt_deadline = next_progress_read = None
        switch_only_observations = 0
        while True:
            self.adb.raise_if_cancelled()
            frame = self.adb.screenshot(self.serial)
            state = login_state(frame)
            if state is not LoginState.UNKNOWN:
                return frame, state
            if accept_switch_only:
                switch_only_observations = switch_only_observations + 1 if login_switch_entry_visible(frame) else 0
                if switch_only_observations >= 2:
                    self.logger("001 确认标题页账号切换按钮，交给 002 核对账号")
                    return frame, LoginState.SWITCH_ONLY
            if accept_in_game and in_game_navigation_visible(frame):
                return frame, state
            sample = EntryFrame(frame)
            now = time.monotonic()
            if _update_prompt(sample):
                if download_button_tries == 0 or (
                    download_button_tries == 1 and prompt_deadline is not None and now >= prompt_deadline
                ):
                    self.adb.tap(self.serial, *content_bounds(frame).point(.417, .631))
                    self.logger("001 小更新：已确认资源窗口，点击快给我下")
                    download_button_tries += 1
                    prompt_deadline = now + 30
                elif prompt_deadline is not None and now >= prompt_deadline:
                    self.save("UPDATE_PROMPT_ACTION_FAILED", frame)
                    raise EntryError("小更新提示未能进入资源下载")
            else:
                if next_progress_read is None or now >= next_progress_read:
                    downloading, reading = _progress(sample)
                    if downloading:
                        if not downloaded:
                            downloaded = True
                            last_change = now
                        if reading is not None:
                            if reading != last_reading:
                                last_change = now
                            last_reading = reading
                        self.logger(f"001 资源下载或解压：{reading or '进度未读清'}")
                        next_progress_read = now + 300
                        prompt_deadline = None
                        if now - last_change >= 900:
                            self.save("RESOURCE_UPDATE_STALLED", frame)
                            if reading is None or restart_count >= 1:
                                raise EntryError("资源更新进度停滞或无法确认，请检查游戏")
                            restart_count += 1
                            self.adb.restart_package(self.serial, GAME_PACKAGE)
                            deadline = time.monotonic() + timeout
                            next_progress_read = None
                            downloaded = False
                            download_button_tries = 0
                            last_reading = None
                            last_change = time.monotonic()
                            continue
                    elif downloaded:
                        next_progress_read = now + 10
                if downloaded and now - last_change >= 900 and (
                    next_progress_read is None or next_progress_read <= now + 10
                ):
                    self.save("RESOURCE_UPDATE_EXIT_UNKNOWN", frame)
                    raise EntryError("下载后未确认登录入口或更新进展")
                if prompt_deadline is not None and now >= prompt_deadline:
                    self.save("UPDATE_PROMPT_ACTION_FAILED", frame)
                    raise EntryError("小更新操作后未确认资源下载")
                if not downloaded and prompt_deadline is None:
                    if now >= deadline:
                        if _major_update_prompt(sample):
                            self.save("MAJOR_UPDATE_REQUIRED", frame)
                            raise EntryError("游戏要求人工下载或安装新客户端")
                        self.save("STARTUP_TIMEOUT", frame)
                        raise EntryError("启动超时，未确认可操作的登录或游戏界面")
                    if previous is None or visual_distance(previous, frame) >= .018:
                        last_change = now
                    if not warned and now - last_change >= 30:
                        warned = True
                        self.logger("001 STARTUP_STATE_STALLED_WARNING：启动画面 30 秒未见变化")
            previous = frame
            time.sleep(2.5)


class PostLoginState(str, Enum):
    MONTHLY_READY = "AFTER_LOGIN_MONTHLY_CARD_REWARD_READY"
    MONTHLY_RECEIVED = "AFTER_LOGIN_MONTHLY_CARD_REWARD_RECEIVED"
    DAILY = "AFTER_LOGIN_DAILY_SIGN_IN_POPUP"
    LIMITED = "AFTER_LOGIN_LIMITED_SIGN_IN_POPUP"
    BIRTHDAY = "AFTER_LOGIN_BIRTHDAY_CELEBRATION"
    BIRTHDAY_REWARD = "AFTER_LOGIN_BIRTHDAY_REWARD_CONFIRM"
    OVERFLOW = "ENERGY_OVERFLOW_NOTICE"
    WISH_PROMO = "AFTER_LOGIN_WISH_PROMOTION_POPUP"
    GIFT_PROMO = "AFTER_LOGIN_PAID_GIFT_PROMOTION_POPUP"
    ANNOUNCEMENT = "AFTER_LOGIN_ANNOUNCEMENT_POPUP"
    PRAY_NOTICE = "PRAY_NOTICE"
    PRAY_CHOOSE = "PRAY_CHOOSE"
    PRAY = "PRAY_MAIN"
    SHOP_GIFT = "SHOP_HOUMEI"
    SHOP_GIFT_NOTICE = "SHOP_HOUMEI_ACTIVITY_REWARD_NOTICE"
    SHOP_TOKEN_EXPIRY = "SHOP_TOKEN_EXPIRY_NOTICE"
    SHOP = "SHOP_MAIN"
    LOBBY = "MAIN_LOBBY"
    UNKNOWN = "AFTER_LOGIN_UNKNOWN"


def shop_token_expiry_notice_visible(frame: np.ndarray) -> bool:
    """Recognize the shop reminder from its heading and confirm button."""
    sample = EntryFrame(frame)
    heading_box = (.335, .247, .675, .332)
    button_box = (.453, .668, .547, .731)
    heading = cv2.cvtColor(_slice(sample.image, heading_box), cv2.COLOR_BGR2HSV)
    button = cv2.cvtColor(_slice(sample.image, button_box), cv2.COLOR_BGR2HSV)
    white = cv2.inRange(heading, (0, 0, 215), (179, 45, 255)).mean() / 255
    cyan = cv2.inRange(button, (85, 100, 150), (110, 255, 255)).mean() / 255
    if white < .65 or cyan < .55:
        return False
    title = sample.words(heading_box)
    return "活动代币" in title and "即将销毁" in title and sample.words(button_box) == "确认"


def post_login_state(frame: np.ndarray, *, use_ocr: bool = True) -> PostLoginState:
    from .daily import DailyAutomation

    s = EntryFrame(frame)
    def popup(name, box, threshold=.83):
        return s.match(POPUP_DIR, f"{name}_full.png", box, threshold=threshold)

    def lobby(path, box, threshold=.83):
        return s.match(LOBBY_DIR, path, box, threshold=threshold)

    monthly = "AFTER_LOGIN_MONTHLY_CARD_REWARD"
    if popup(f"{monthly}_READY", (.473, .34, .598, .493), .78):
        if popup(f"{monthly}_READY", (.425, .778, .575, .827)):
            return PostLoginState.MONTHLY_READY
        if popup(f"{monthly}_RECEIVED", (.455, .761, .546, .846)):
            return PostLoginState.MONTHLY_RECEIVED
    if s.daily_sign_in_visible():
        return PostLoginState.DAILY
    if popup("AFTER_LOGIN_LIMITED_SIGN_IN_POPUP", (.208, .668, .427, .715)):
        return PostLoginState.LIMITED
    if popup("AFTER_LOGIN_BIRTHDAY_CELEBRATION", (.681, .722, .808, .788), .76):
        if popup("AFTER_LOGIN_BIRTHDAY_REWARD_CONFIRM", (.419, .437, .594, .561), .80):
            return PostLoginState.BIRTHDAY_REWARD
        # A second white dialog on top of the birthday page is only actionable
        # with the exact overflow wording.
        center = _slice(s.image, (.32, .36, .68, .57))
        pale_center = (cv2.cvtColor(center, cv2.COLOR_BGR2GRAY) > 220).mean() >= .65
        if pale_center and use_ocr:
            overlay = s.words((.30, .30, .70, .61))
            if "体力值即将溢出" in overlay and "不能领取体力邮件" in overlay:
                return PostLoginState.OVERFLOW
        if pale_center:
            return PostLoginState.UNKNOWN
        return PostLoginState.BIRTHDAY
    announcement = "AFTER_LOGIN_ANNOUNCEMENT_POPUP"
    if all(popup(announcement, box) for box in (
        (.105, .085, .20, .139), (.312, .085, .407, .139), (.518, .085, .617, .139),
        (.90, .085, .929, .132),
    )):
        return PostLoginState.ANNOUNCEMENT
    gift = "AFTER_LOGIN_PAID_GIFT_PROMOTION_POPUP"
    if popup(gift, (.641, .891, .775, .933), .79) and popup(
        gift, (.795, .239, .825, .288), .71
    ):
        return PostLoginState.GIFT_PROMO
    if lobby("1-praynotice/1_full.png", (.33, .365, .67, .415)):
        if lobby("4-shophoumei/4_full.png", (.006, .358, .099, .511), .74):
            return PostLoginState.SHOP_GIFT_NOTICE
        return PostLoginState.PRAY_NOTICE
    if lobby("2-praychoose/2_full.png", (.445, .158, .555, .2)):
        return PostLoginState.PRAY_CHOOSE
    if lobby("3-praymain/3_full.png", (.101, .021, .219, .076)) and lobby(
        "3-praymain/3_full.png", (.266, .021, .398, .076), .76
    ):
        return PostLoginState.PRAY
    if lobby("4-shophoumei/4_full.png", (.006, .358, .099, .511), .74) and not any(
        lobby(path, (.42, .315, .59, .401), .86)
        for path in ("5/5_full.png", "6/6_full.png")
    ):
        return PostLoginState.SHOP_GIFT
    if lobby("0-mainlobby/0_full.png", (.48, .014, .54, .133), .65) and (
        DailyAutomation.lobby_left_sidebar_visible(frame)
    ):
        return PostLoginState.LOBBY
    if use_ocr and shop_token_expiry_notice_visible(frame):
        return PostLoginState.SHOP_TOKEN_EXPIRY
    shop = "basicStatus/商店系列页面/商店总览页面.png"
    # The reference is 3:2. On 16:9 the same controls occupy less of the
    # width while keeping their height in game-content coordinates.
    horizontal_scale = 1.5 / (16 / 9)
    shop_scales = (1.0, (horizontal_scale, 1.0), .92, .85, .76)
    if all(s.match("classification", shop, template, search=search, scales=shop_scales)
           for template, search in (
               ((.738, .034, .795, .137), (.715, .016, .823, .153)),  # selected shop tab
               ((.115, .391, .197, .426), (.09, .355, .29, .447)),
               ((.344, .391, .426, .426), (.30, .355, .48, .447)),
               ((.813, .391, .877, .426), (.75, .355, .93, .447)),
           )):
        return PostLoginState.SHOP
    if use_ocr and popup("AFTER_LOGIN_WISH_PROMOTION_POPUP", (.793, .234, .832, .286), .74):
        words = s.words((.21, .24, .79, .87))
        if not ("神器" in words and "祈愿" in words):
            # The stylised heading can lose a character in the full poster OCR.
            words = s.words((.37, .47, .505, .51))
        if "神器" in words and "祈愿" in words:
            return PostLoginState.WISH_PROMO
    return PostLoginState.UNKNOWN


class PostLoginFlow:
    """003/004 explicit clicks and positive handoffs."""

    _POINTS = {
        PostLoginState.MONTHLY_READY: (.50, .82),
        PostLoginState.MONTHLY_RECEIVED: (.50, .82),
        PostLoginState.DAILY: (.737, .696),
        PostLoginState.LIMITED: (.737, .696),
        PostLoginState.BIRTHDAY: (.74, .753),
        PostLoginState.BIRTHDAY_REWARD: (.50, .645),
        PostLoginState.OVERFLOW: (.50, .631),
        PostLoginState.WISH_PROMO: (.50, .55),
        PostLoginState.GIFT_PROMO: (.50, .55),
        PostLoginState.ANNOUNCEMENT: (.914, .106),
        PostLoginState.PRAY_NOTICE: (.50, .668),
        PostLoginState.PRAY_CHOOSE: (.07, .53),
        PostLoginState.PRAY: (.16, .048),
        PostLoginState.SHOP_GIFT: (.512, .075),
        PostLoginState.SHOP_GIFT_NOTICE: (.50, .668),
        PostLoginState.SHOP_TOKEN_EXPIRY: SHOP_TOKEN_EXPIRY_CONFIRM,
        PostLoginState.SHOP: (.512, .075),
    }

    _ORDER = (
        PostLoginState.MONTHLY_READY, PostLoginState.MONTHLY_RECEIVED,
        PostLoginState.DAILY, PostLoginState.LIMITED, PostLoginState.BIRTHDAY,
        PostLoginState.BIRTHDAY_REWARD, PostLoginState.OVERFLOW, PostLoginState.WISH_PROMO,
        PostLoginState.GIFT_PROMO, PostLoginState.ANNOUNCEMENT, PostLoginState.LOBBY,
    )

    def __init__(self, adb: AdbClient, serial: str, save: Callable, logger: Callable):
        self.adb, self.serial, self.save, self.logger = adb, serial, save, logger

    def _successors(self, state: PostLoginState) -> tuple[PostLoginState, ...]:
        kind = PostLoginState
        exact = {
            kind.MONTHLY_READY: (kind.MONTHLY_RECEIVED,),
            kind.BIRTHDAY: (kind.BIRTHDAY_REWARD,),
            kind.WISH_PROMO: (kind.PRAY_NOTICE, kind.PRAY_CHOOSE, kind.PRAY),
            kind.GIFT_PROMO: (kind.SHOP_GIFT, kind.SHOP_GIFT_NOTICE),
            kind.ANNOUNCEMENT: (kind.LOBBY,),
            kind.PRAY_NOTICE: (kind.PRAY,),
            kind.PRAY_CHOOSE: (kind.PRAY,),
            kind.PRAY: (kind.SHOP_TOKEN_EXPIRY, kind.SHOP, kind.LOBBY),
            kind.SHOP_GIFT: (kind.LOBBY,),
            kind.SHOP_GIFT_NOTICE: (kind.SHOP_GIFT,),
            kind.SHOP_TOKEN_EXPIRY: (kind.SHOP,),
            kind.SHOP: (kind.LOBBY,),
        }
        if state in exact:
            return exact[state]
        later = self._ORDER[self._ORDER.index(state) + 1:]
        ignored = {kind.BIRTHDAY_REWARD}
        if state is not kind.BIRTHDAY_REWARD:
            ignored.add(kind.OVERFLOW)
        return tuple(item for item in later if item not in ignored)

    def normalize(self, frame: np.ndarray) -> np.ndarray:
        current = frame
        state = post_login_state(current)
        for _ in range(13):
            if state is PostLoginState.LOBBY:
                self.logger("004 已确认 MAIN_LOBBY")
                return current
            if state not in self._POINTS:
                break
            allowed = self._successors(state)
            expected = ", ".join(item.value for item in allowed)
            for attempt in range(2):
                point = content_bounds(current).point(*self._POINTS[state])
                self.logger(f"003/004 {state.value} → {expected}，点击 {point}，第 {attempt + 1} 次")
                self.adb.tap(self.serial, *point)
                deadline = time.monotonic() + (
                    10 if state is PostLoginState.BIRTHDAY_REWARD else 5
                )
                time.sleep(3)
                observed = PostLoginState.UNKNOWN
                while time.monotonic() <= deadline:
                    self.adb.raise_if_cancelled()
                    current = self.adb.screenshot(self.serial)
                    observed = post_login_state(current)
                    if observed in allowed:
                        break
                    if observed not in (state, PostLoginState.UNKNOWN):
                        break
                    time.sleep(.5)
                if observed in allowed:
                    state = observed
                    break
                if observed is not state or attempt == 1:
                    self.save("POST_LOGIN_TRANSITION_FAILED", current)
                    raise EntryError(f"{state.value} 转移未完成，期望 {expected}，实际 {observed.value}")
        self.save("POST_LOGIN_UNKNOWN", current)
        raise EntryError(f"无法安全归一化登录后的界面：{state.value}")
