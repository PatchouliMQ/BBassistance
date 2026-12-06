from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
import time
from typing import Callable, NoReturn
from xml.etree import ElementTree

import cv2
import numpy as np

from .adb import AdbCancelled, AdbClient, activity_package
from .daily import DailyAutomation
from .entry import (
    EntryFrame, LoginState, PostLoginFlow, PostLoginState, StartupFlow, login_list_bottom_visible,
    login_switch_entry_visible,
    in_game_navigation_visible, login_state, post_login_state,
)
from .recovery import BILIBILI_GAME_PACKAGE, GAME_PACKAGE, game_ui_visible, login_account_switch_visible
from .screen import content_bounds, content_crop, visual_distance


MASKED_EMAIL_PATTERN = re.compile(
    r"(?<![\w@.*+-])([A-Za-z0-9._%+-]{2}\*{4}[A-Za-z0-9._%+-]@[A-Za-z0-9.-]+\.[A-Za-z]{2,})(?![\w.*-])"
)
MASKED_ACCOUNT_PATTERN = re.compile(
    r"(?<![\w@.*+-])([A-Za-z0-9@._%+-]{1,64}\*{2,}[A-Za-z0-9@._%+-]{1,64})(?![\w@.*-])"
)
SDK_EMAIL_OCR_MASK = re.compile(
    r"([A-Za-z0-9._%+-]{2})([*xX]{2,})([A-Za-z0-9._%+-])(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)
BOUNDS_PATTERN = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")
ACCOUNT_LIST_BODY = (.31, .495, .68, .95)
ACCOUNT_LIST_STABLE_DISTANCE = .004
ACCOUNT_LIST_MAX_SCROLLS = 20


class AccountError(RuntimeError):
    pass


def normalize_email(email: str) -> str:
    """Normalize a password-free game account identifier.

    The historic function name and JSON field are retained for compatibility;
    miHoYo accounts may be an email, phone number, or ordinary username.
    """

    if not isinstance(email, str):
        raise ValueError("账号标识必须是字符串")
    normalized = email.strip()
    if not normalized:
        raise ValueError("账号标识不能为空")
    if any(character in normalized for character in "\r\n\t"):
        raise ValueError("账号标识不能包含换行或制表符")
    if len(normalized) > 128:
        raise ValueError("账号标识不能超过 128 个字符")
    # Email domains and the SDK's displayed email rows are case-insensitive;
    # preserve ordinary usernames exactly because they need not be emails.
    return normalized.casefold() if "@" in normalized else normalized


def mask_email(email: str) -> str:
    """Convert a stored full email to the mask displayed by the game SDK."""

    normalized = normalize_email(email)
    if "@" in normalized:
        local, domain = normalized.rsplit("@", 1)
        if len(local) >= 3:
            return f"{local[:2]}****{local[-1]}@{domain}"
    if len(normalized) >= 3:
        return f"{normalized[:2]}****{normalized[-1]}"
    return normalized


def extract_masked_emails(text: str) -> tuple[str, ...]:
    found: list[str] = []
    matches = list(MASKED_EMAIL_PATTERN.finditer(text)) + list(MASKED_ACCOUNT_PATTERN.finditer(text))
    for match in sorted(matches, key=lambda item: item.start()):
        account = match.group(1).casefold()
        if account not in found:
            found.append(account)
    return tuple(found)


def account_matches_mask(account: str, displayed: str) -> bool:
    """Match an SDK account row without assuming how many stars it uses."""

    full = normalize_email(account).casefold()
    mask = displayed.strip().casefold()
    if "*" not in mask:
        return full == mask
    prefix, suffix = mask.split("*", 1)[0], mask.rsplit("*", 1)[-1]
    return bool(prefix and suffix and full.startswith(prefix) and full.endswith(suffix))


def normalize_ocr_account(text: str) -> str:
    """Repair EasyOCR's common substitution of a star run with lowercase x."""

    compact = re.sub(r"\s+", "", text).strip("|,;:")
    # The SDK's email row shows two leading characters and the final local
    # character. OCR can turn a star at either end of this mask into x too.
    email = SDK_EMAIL_OCR_MASK.fullmatch(compact)
    if email is not None and "*" in email[2] and "x" in email[2].casefold():
        return f"{email[1]}****{email[3]}{email[4]}"
    # Only repair x/X inside an existing mask, leaving visible prefix and
    # suffix characters intact. EasyOCR can split one star into an x and stars.
    compact = re.sub(r"\*[xX*]*\*", lambda match: "*" * len(match[0]), compact)
    return re.sub(r"(?<=[A-Za-z0-9@._%+-])x{2,}(?=[A-Za-z0-9@._%+-])", "****", compact)


def _sdk_lowercase_d(glyph: np.ndarray) -> bool:
    height, width = glyph.shape
    ascender = glyph[:height // 5]
    if ascender[:, :round(.60 * width)].any() or ascender[:, -1].mean() < .75:
        return False
    contours, hierarchy = cv2.findContours(glyph.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    for contour, link in zip(contours, hierarchy[0]):
        if link[3] >= 0:
            _, top, bowl_width, bowl_height = cv2.boundingRect(contour)
            if (top >= .30 * height and top + bowl_height >= .72 * height
                    and bowl_width >= .24 * width and bowl_height >= .28 * height):
                return True
    return False


def _repair_sdk_email_prefix(text: str, image: np.ndarray) -> str:
    """Resolve lookalike OCR prefix characters using their visible SDK glyphs."""

    email = SDK_EMAIL_OCR_MASK.fullmatch(text)
    if email is None or not any(char in "1iIl4" for char in email[1]) or not image.size:
        return text

    ink = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 128
    columns = np.pad(ink.any(axis=0).astype(np.int8), (1, 1))
    spans = np.flatnonzero(np.diff(columns)).reshape(-1, 2)
    if len(spans) < 3:
        return text

    prefix = list(email[1])
    for index, char in enumerate(prefix):
        if char not in "1iIl4":
            continue
        left, right = spans[index]
        glyph = ink[:, left:right]
        rows = np.flatnonzero(glyph.any(axis=1))
        glyph = glyph[rows[0]:rows[-1] + 1]
        height, width = glyph.shape
        if height < 10:
            continue
        if char == "4":
            if _sdk_lowercase_d(glyph):
                prefix[index] = "d"
        elif width <= .25 * height and glyph.mean() >= .90:
            # A straight glyph also resembles a capital I. The lowercase l
            # in the SDK font rises above the adjacent digit's cap height.
            other = 1 - index
            if prefix[other].isdigit():
                start, end = spans[other]
                neighbor = np.flatnonzero(ink[:, start:end].any(axis=1))
                if height > neighbor[-1] - neighbor[0] + 1:
                    prefix[index] = "l"
        elif width <= .25 * height:
            count, _, stats, _ = cv2.connectedComponentsWithStats(glyph.astype(np.uint8), connectivity=8)
            if count == 3:
                dot, stem = sorted(stats[1:], key=lambda component: component[cv2.CC_STAT_TOP])
                if (dot[cv2.CC_STAT_HEIGHT] <= .25 * height
                        and stem[cv2.CC_STAT_HEIGHT] >= .60 * height
                        and stem[cv2.CC_STAT_TOP] - dot[cv2.CC_STAT_HEIGHT] >= .08 * height
                        and abs(dot[cv2.CC_STAT_LEFT] - stem[cv2.CC_STAT_LEFT]) <= 1):
                    prefix[index] = "i"
        elif .25 * height < width <= .52 * height:
            # The digit's upper flag extends left of its straight vertical stem.
            upper = glyph[:max(1, height // 4), :width // 2]
            lower = glyph[height // 3:, :width // 2]
            if upper.any() and not lower.any() and glyph[height // 3:, -1].mean() >= .80:
                prefix[index] = "1"
    return "".join(prefix) + text[2:]


@dataclass(frozen=True)
class AccountRecord:
    email: str
    activated: bool = False
    available: bool | None = None

    @property
    def masked_email(self) -> str:
        return mask_email(self.email)


@dataclass(frozen=True)
class AccountSnapshot:
    accounts: tuple[AccountRecord, ...]
    activation_scan_required: bool
    revision: int
    selected_email: str | None = None

    @property
    def activated_accounts(self) -> tuple[AccountRecord, ...]:
        return tuple(account for account in self.accounts if account.activated)


@dataclass(frozen=True)
class ActivationResult:
    observed_masked_emails: tuple[str, ...]
    available: tuple[str, ...]
    unavailable: tuple[str, ...]
    ambiguous_masks: tuple[str, ...]


class AccountStore:
    """Password-free ordered account registry persisted as local JSON."""

    SCHEMA_VERSION = 2

    def __init__(self, path: Path):
        self.path = Path(path)
        self._write_lock = Lock()

    def load(self) -> AccountSnapshot:
        if not self.path.exists():
            return AccountSnapshot((), False, 0)
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("账号配置应为对象")
        except (OSError, ValueError) as exc:
            raise AccountError(f"无法读取账号配置：{self.path}") from exc
        version = payload.get("schema_version")
        if version not in (1, self.SCHEMA_VERSION):
            raise AccountError("账号配置版本不受支持")
        try:
            accounts = tuple(
                AccountRecord(
                    normalize_email(item["email"]),
                    bool(item.get("activated", False)),
                    item.get("available") if version == self.SCHEMA_VERSION else None,
                )
                for item in payload.get("accounts", [])
            )
            revision = int(payload.get("revision", 0))
        except (KeyError, TypeError, ValueError) as exc:
            raise AccountError("账号配置中的登记数据无效") from exc
        if any(item.available is not None and type(item.available) is not bool for item in accounts):
            raise AccountError("账号配置中的扫描状态无效")
        registered = {item.email for item in accounts}
        if len(registered) != len(accounts):
            raise AccountError("账号配置中存在重复账号")
        selected = payload.get("selected_email")
        return AccountSnapshot(
            accounts,
            bool(accounts and (version == 1 or payload.get("activation_scan_required", False))),
            revision,
            selected if isinstance(selected, str) and selected in registered else None,
        )

    def add(self, email: str) -> AccountSnapshot:
        normalized = normalize_email(email)
        with self._write_lock:
            current = self.load()
            if normalized in {item.email for item in current.accounts}:
                raise ValueError("该账号已经登记")
            snapshot = replace(
                current,
                accounts=(*current.accounts, AccountRecord(normalized)),
                activation_scan_required=True,
                revision=current.revision + 1,
            )
            self._save(snapshot)
            return snapshot

    def remove(self, email: str) -> AccountSnapshot:
        normalized = normalize_email(email)
        with self._write_lock:
            current = self.load()
            remaining = tuple(item for item in current.accounts if item.email != normalized)
            if len(remaining) == len(current.accounts):
                raise ValueError("未找到要删除的账号")
            selected = None if current.selected_email == normalized else current.selected_email
            snapshot = AccountSnapshot(remaining, bool(remaining), current.revision + 1, selected)
            self._save(snapshot)
            return snapshot

    def set_activated(self, email: str, activated: bool) -> AccountSnapshot:
        """Update multi-account membership without changing scan availability."""

        normalized = normalize_email(email)
        with self._write_lock:
            current = self.load()
            if normalized not in {item.email for item in current.accounts}:
                raise ValueError("该账号尚未登记")
            records = tuple(
                replace(item, activated=activated) if item.email == normalized else item
                for item in current.accounts
            )
            if records == current.accounts:
                return current
            snapshot = replace(current, accounts=records, revision=current.revision + 1)
            self._save(snapshot)
            return snapshot

    def select_for_processing(self, email: str | None) -> AccountSnapshot:
        """Persist the account chosen by the UI's specified-account mode."""

        selected = normalize_email(email) if email else None
        with self._write_lock:
            current = self.load()
            if selected is not None and selected not in {item.email for item in current.accounts}:
                raise ValueError("指定处理账号必须先在账号管理中登记")
            snapshot = replace(current, selected_email=selected, revision=current.revision + 1)
            self._save(snapshot)
            return snapshot

    def reconcile(
        self,
        observed_masked_emails: tuple[str, ...] | list[str],
        *,
        ambiguous_observed_masks: set[str] | None = None,
    ) -> ActivationResult:
        observed = tuple(dict.fromkeys(item.casefold() for item in observed_masked_emails))
        observed_duplicates = {item.casefold() for item in ambiguous_observed_masks or ()}
        with self._write_lock:
            current = self.load()
            matches = {
                displayed: [item.email for item in current.accounts if account_matches_mask(item.email, displayed)]
                for displayed in observed
            }
            ambiguous = tuple(sorted(
                displayed for displayed, accounts in matches.items()
                if len(accounts) > 1 or displayed in observed_duplicates
            ))
            matched_accounts = {
                accounts[0] for displayed, accounts in matches.items()
                if len(accounts) == 1 and displayed not in ambiguous
            }
            records = tuple(replace(item, available=item.email in matched_accounts) for item in current.accounts)
            self._save(replace(current, accounts=records, activation_scan_required=False))
        return ActivationResult(
            observed,
            tuple(item.email for item in records if item.available),
            tuple(item.email for item in records if not item.available),
            ambiguous,
        )

    def _save(self, snapshot: AccountSnapshot) -> None:
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "revision": snapshot.revision,
            "activation_scan_required": snapshot.activation_scan_required,
            "selected_email": snapshot.selected_email,
            "accounts": [
                {"email": item.email, "activated": item.activated, "available": item.available}
                for item in snapshot.accounts
            ],
        }
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=f".{self.path.stem}-", suffix=".tmp", delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            temporary.replace(self.path)
        except OSError as exc:
            raise AccountError(f"无法保存账号配置：{self.path}") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass


@dataclass(frozen=True)
class UiTextNode:
    text: str
    bounds: tuple[int, int, int, int]
    clickable: bool

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bounds
        return ((x1 + x2) // 2, (y1 + y2) // 2)


def parse_ui_text_nodes(hierarchy: str) -> tuple[UiTextNode, ...]:
    start = hierarchy.find("<?xml")
    if start < 0:
        return ()
    try:
        root = ElementTree.fromstring(hierarchy[start:])
    except ElementTree.ParseError:
        return ()
    nodes: list[UiTextNode] = []
    for element in root.iter("node"):
        text = " ".join(
            part for part in (element.attrib.get("text", ""), element.attrib.get("content-desc", ""))
            if part
        ).strip()
        match = BOUNDS_PATTERN.fullmatch(element.attrib.get("bounds", ""))
        if not text or match is None:
            continue
        nodes.append(
            UiTextNode(
                text,
                tuple(int(value) for value in match.groups()),
                element.attrib.get("clickable") == "true",
            )
        )
    return tuple(nodes)


def login_success_dialog_visible(frame: np.ndarray) -> bool:
    """Detect the compact post-switch `登录成功 / 确定` dialog."""

    content = content_crop(frame)
    height, width = content.shape[:2]
    dialog = content[
        round(height * 0.30) : round(height * 0.70),
        round(width * 0.26) : round(width * 0.74),
    ]
    upper_outside = content[
        round(height * 0.17) : round(height * 0.27),
        round(width * 0.30) : round(width * 0.70),
    ]
    button = content[
        round(height * 0.56) : round(height * 0.68),
        round(width * 0.39) : round(width * 0.61),
    ]
    dialog_hsv = cv2.cvtColor(dialog, cv2.COLOR_BGR2HSV)
    outside_hsv = cv2.cvtColor(upper_outside, cv2.COLOR_BGR2HSV)
    button_hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
    white_dialog = ((dialog_hsv[:, :, 1] <= 45) & (dialog_hsv[:, :, 2] >= 195)).mean()
    white_outside = ((outside_hsv[:, :, 1] <= 45) & (outside_hsv[:, :, 2] >= 195)).mean()
    blue_button = (
        (button_hsv[:, :, 0] >= 85)
        & (button_hsv[:, :, 0] <= 115)
        & (button_hsv[:, :, 1] >= 80)
        & (button_hsv[:, :, 2] >= 140)
    ).mean()
    return bool(white_dialog >= 0.54 and white_outside <= 0.18 and blue_button >= 0.25)


def sdk_login_submission_visible(frame: np.ndarray) -> bool:
    """Recognize the SDK's centered dark 登录中 panel over its white dialog."""

    content = content_crop(frame)
    height, width = content.shape[:2]
    strip = content[round(height * .465):round(height * .54)]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    panel = gray[:, round(width * .413):round(width * .587)]
    left = gray[:, round(width * .365):round(width * .394)]
    right = gray[:, round(width * .606):round(width * .635)]
    if (panel <= 125).mean() < .72 or (left >= 210).mean() < .80 or (right >= 210).mean() < .80:
        return False
    return "登录中" in EntryFrame(frame).words((.476, .474, .579, .532))


class LoginAccountAutomation:
    """Login-page account scanner/switcher, independent from daily tasks."""

    def __init__(
        self,
        adb: AdbClient,
        serial: str,
        store: AccountStore,
        artifact_dir: Path,
        logger: Callable[[str], None] | None = None,
    ):
        self.adb = adb
        self.serial = serial
        self.store = store
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or (lambda _message: None)
        self._sequence = 0
        self._hierarchy_unavailable_logged = False

    def _hierarchy(self) -> str:
        """Use accessibility when available; MuMu's game SDK often disables it."""

        if self._hierarchy_unavailable_logged:
            return ""
        try:
            return self.adb.ui_hierarchy(self.serial)
        except AdbCancelled:
            raise
        except Exception as exc:
            if not self._hierarchy_unavailable_logged:
                self.logger(f"登录 SDK 不提供 UI 层级，改用截图 OCR：{exc}")
                self._hierarchy_unavailable_logged = True
            return ""

    @staticmethod
    def _ocr_nodes(frame: np.ndarray) -> tuple[UiTextNode, ...]:
        from .daily import _get_ocr

        bounds = content_bounds(frame)
        x0, y0 = bounds.point(.30, .31)
        x1, y1 = bounds.point(.67, ACCOUNT_LIST_BODY[3])
        sdk_region = frame[y0:y1, x0:x1]
        results = _get_ocr().readtext(
            sdk_region,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789@._%+-*",
        )
        nodes: list[UiTextNode] = []
        for polygon, text, confidence in results:
            if confidence < 0.30:
                continue
            xs = [int(point[0]) + x0 for point in polygon]
            ys = [int(point[1]) + y0 for point in polygon]
            left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
            repaired = _repair_sdk_email_prefix(normalize_ocr_account(text), frame[top:bottom, left:right])
            if repaired:
                nodes.append(UiTextNode(repaired, (left, top, right, bottom), True))
        return tuple(nodes)

    def _visible_account_nodes(self, frame: np.ndarray | None = None) -> tuple[UiTextNode, ...]:
        hierarchy = self._hierarchy()
        nodes = parse_ui_text_nodes(hierarchy)
        if any(extract_masked_emails(node.text) for node in nodes):
            return nodes
        return self._ocr_nodes(frame if frame is not None else self.adb.screenshot(self.serial))

    def _startup(self) -> StartupFlow:
        return StartupFlow(self.adb, self.serial, self._capture, self.logger)

    def _post_login(self) -> PostLoginFlow:
        return PostLoginFlow(self.adb, self.serial, self._capture, self.logger)

    def _fail(self, label: str, message: str, frame: np.ndarray) -> NoReturn:
        self._capture(label, frame)
        raise AccountError(message)

    def _check_credentials(self, state: LoginState, frame: np.ndarray) -> None:
        if state in (LoginState.PHONE, LoginState.PASSWORD, LoginState.EXPIRED):
            self._fail("LOGIN_MANUAL_REQUIRED", f"{state.value}，请在游戏中人工登录", frame)

    def wait_for_login_page(self, timeout_seconds: float = 60.0) -> np.ndarray:
        frame, state = self._startup().wait(timeout_seconds, accept_switch_only=True)
        self._check_credentials(state, frame)
        if state is LoginState.SUCCESS:
            self.logger("002 接手登录成功弹窗，确认后仍须重新核对目标账号")
            frame = self._transition(frame, LoginState.SUCCESS, (.50, .631),
                                     (LoginState.READY,), 10, "接续登录成功确认")
            state = LoginState.READY
        if state not in (
            LoginState.READY, LoginState.SINGLE, LoginState.MULTIPLE,
            LoginState.EXPANDED, LoginState.SWITCH_ONLY,
        ):
            self._fail("LOGIN_ENTRY_UNKNOWN", f"登录入口缺少操作上下文：{state.value}", frame)
        return frame

    def restart_to_login(self, timeout_seconds: float = 60.0) -> np.ndarray:
        self.logger("001 重新启动游戏，等待可确认的登录入口")
        self.adb.restart_package(self.serial, GAME_PACKAGE)
        return self.wait_for_login_page(timeout_seconds)

    def _existing_game_session(self, frame: np.ndarray) -> np.ndarray | None:
        if login_state(frame) is not LoginState.UNKNOWN:
            return None
        if post_login_state(frame) is not PostLoginState.UNKNOWN:
            return self._post_login().normalize(frame)
        # A running game can already be in a daily subpage. Confirm the
        # persistent navigation in two frames before handing it back.
        if in_game_navigation_visible(frame) or game_ui_visible(frame):
            time.sleep(1)
            current = self.adb.screenshot(self.serial)
            if login_state(current) is LoginState.UNKNOWN and (
                in_game_navigation_visible(current) or game_ui_visible(current)
            ):
                if post_login_state(current) is not PostLoginState.UNKNOWN:
                    return self._post_login().normalize(current)
                self.logger("当前账号已在游戏内子页，交由日常导航回大厅")
                return current
        if DailyAutomation.presence_claim_summary_visible(frame):
            return frame
        return None

    def prepare_current(self, timeout_seconds: float = 60.0) -> np.ndarray:
        """Enter the existing session without changing its account."""
        frame = self.adb.screenshot(self.serial)
        package = activity_package(self.adb.current_activity(self.serial))
        if package in (GAME_PACKAGE, BILIBILI_GAME_PACKAGE):
            existing = self._existing_game_session(frame)
            if existing is not None:
                return existing
            if package == BILIBILI_GAME_PACKAGE:
                self._fail("BILIBILI_IN_GAME_REQUIRED", "请先在 B 服手动登录并进入游戏大厅", frame)
        else:
            self.logger("001 启动游戏，保留当前账号")
            self.adb.start_package(self.serial, GAME_PACKAGE)
        frame, state = self._startup().wait(timeout_seconds, accept_in_game=True)
        self._check_credentials(state, frame)
        if state is LoginState.READY:
            return self._enter_title(frame)
        if state in (LoginState.SINGLE, LoginState.MULTIPLE):
            self._tap_ratio(frame, .50, .61)
            return self.wait_for_game_after_login(account_label="当前登录账号")
        if state is LoginState.UNKNOWN:
            return self._post_login().normalize(frame)
        self._fail("CURRENT_SESSION_UNEXPECTED", f"当前账号入口不受支持：{state.value}", frame)

    def scan_and_reconcile(self, login_timeout_seconds: float = 60.0) -> ActivationResult:
        current = self.wait_for_login_page(login_timeout_seconds)
        state = login_state(current)
        if state is LoginState.READY or (state is LoginState.UNKNOWN and login_switch_entry_visible(current)):
            current = self._open_selector(self._open_info(current))
            state = login_state(current)
        ambiguous = set()
        if state is LoginState.SINGLE:
            observed = self._displayed_masks(current, .30, .54)
            if len(observed) != 1:
                self._fail("ACCOUNT_SCAN_SINGLE_UNREADABLE", "单账号行未能可靠读取", current)
        else:
            if state is LoginState.MULTIPLE:
                current = self._expand_selector(current)
            selected = self._displayed_masks(current, .33, .49)
            current, observed, ambiguous = self._scan_expanded(current)
            self._transition(current, LoginState.EXPANDED, (.676, .41),
                             (LoginState.MULTIPLE,), 3, "收起账号列表")
            # The pinned selection can also appear as a history row. Only
            # the independently scrollable rows participate in duplicate detection.
            if len(selected) == 1:
                observed = tuple(dict.fromkeys((*selected, *observed)))
        result = self.store.reconcile(observed, ambiguous_observed_masks=ambiguous)
        self.logger(
            f"002 已完整扫描 {len(observed)} 个账号遮罩，"
            f"{len(result.available)} 个唯一匹配，{len(result.unavailable)} 个未唯一匹配"
        )
        return result

    def _scroll_list(self, frame: np.ndarray, *, down: bool = True) -> np.ndarray:
        if login_state(frame) is not LoginState.EXPANDED:
            self._fail("ACCOUNT_LIST_LOST", "滚动前未确认仍在已展开账号列表", frame)
        bounds = content_bounds(frame)
        # The selected-account header ends around 49.5% of the frame. Both
        # endpoints must be inside the scrollable history rows, with overlap.
        lower, upper = bounds.point(.60, .87), bounds.point(.60, .62)
        first, last = (lower, upper) if down else (upper, lower)
        self.adb.swipe(self.serial, *first, *last, 650)
        time.sleep(1)
        current = self.adb.screenshot(self.serial)
        if login_state(current) is not LoginState.EXPANDED:
            self._fail("ACCOUNT_LIST_LOST", "滚动后未确认仍在已展开账号列表", current)
        return current

    def _mask_rows(
        self, frame: np.ndarray, y_min: float = ACCOUNT_LIST_BODY[1],
        y_max: float = ACCOUNT_LIST_BODY[3],
    ) -> tuple[tuple[str, UiTextNode], ...]:
        bounds = content_bounds(frame)
        rows = (
            (re.sub(r"\*{2,}", "****", candidate), node)
            for node in self._visible_account_nodes(frame)
            if bounds.y + bounds.height * y_min <= node.center[1] <= bounds.y + bounds.height * y_max
            and bounds.x + bounds.width * .38 <= node.center[0] <= bounds.x + bounds.width * .66
            for candidate in extract_masked_emails(node.text)
        )
        return tuple(sorted(rows, key=lambda row: row[1].center[1]))

    def _displayed_masks(self, frame: np.ndarray, y_min: float, y_max: float) -> tuple[str, ...]:
        return tuple(dict.fromkeys(mask for mask, _node in self._mask_rows(frame, y_min, y_max)))

    @staticmethod
    def _list_body_distance(before: np.ndarray, after: np.ndarray) -> float:
        views = []
        for frame in (before, after):
            bounds = content_bounds(frame)
            left, top = bounds.point(*ACCOUNT_LIST_BODY[:2])
            right, bottom = bounds.point(*ACCOUNT_LIST_BODY[2:])
            views.append(frame[top:bottom, left:right])
        return visual_distance(*views)

    def _rewind_expanded(self, frame: np.ndarray, deadline: float) -> np.ndarray:
        current = frame
        stable = 0
        for _ in range(ACCOUNT_LIST_MAX_SCROLLS):
            self.adb.raise_if_cancelled()
            if time.monotonic() >= deadline:
                break
            after = self._scroll_list(current, down=False)
            stable = stable + 1 if self._list_body_distance(current, after) < ACCOUNT_LIST_STABLE_DISTANCE else 0
            current = after
            if stable == 2:
                return current
        self._fail("ACCOUNT_SCAN_TOP_UNCONFIRMED", "未确认账号列表顶部，保留上次扫描结果", current)

    def _scan_expanded(self, frame: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], set[str]]:
        deadline = time.monotonic() + 120
        current = self._rewind_expanded(frame, deadline)
        observed: list[str] = []
        ambiguous: set[str] = set()
        last_positions: dict[str, int] = {}
        for _ in range(ACCOUNT_LIST_MAX_SCROLLS):
            self.adb.raise_if_cancelled()
            if time.monotonic() >= deadline:
                break
            rows = self._mask_rows(current)
            visible = tuple(mask for mask, _ in rows)
            positions: dict[str, int] = {}
            tolerance = current.shape[0] * .02
            for mask, node in rows:
                center_y = node.center[1]
                # When scrolling down, the same row can only move up. Keep
                # its last position through an occasional missed OCR frame.
                if mask in positions or (mask in last_positions and center_y > last_positions[mask] + tolerance):
                    ambiguous.add(mask)
                if mask not in observed:
                    observed.append(mask)
                positions[mask] = center_y
            last_positions.update(positions)
            if not visible:
                self._fail("ACCOUNT_LIST_OCR_EMPTY", "展开列表存在无法读取的账号页", current)
            at_bottom = login_list_bottom_visible(current)
            after = self._scroll_list(current)
            if at_bottom and login_list_bottom_visible(after):
                later = tuple(mask for mask, _ in self._mask_rows(after))
                if visible == later and self._list_body_distance(current, after) < ACCOUNT_LIST_STABLE_DISTANCE:
                    return after, tuple(observed), ambiguous
            current = after
        self._fail("ACCOUNT_SCAN_INCOMPLETE", "未确认账号列表末尾，保留上次扫描结果", current)

    def _unique_match(self, email: str, displayed: tuple[str, ...]) -> bool:
        if len(displayed) != 1:
            return False
        return tuple(
            record.email for record in self.store.load().accounts
            if account_matches_mask(record.email, displayed[0])
        ) == (email,)

    def switch_to(self, email: str, timeout_seconds: float = 60.0) -> np.ndarray:
        normalized = normalize_email(email)
        record = next((item for item in self.store.load().accounts if item.email == normalized), None)
        if record is None:
            raise AccountError("只能切换到已登记的账号")
        current = self.wait_for_login_page()
        state = login_state(current)
        from_bare_title = state is LoginState.UNKNOWN and login_switch_entry_visible(current)
        if state is LoginState.READY or from_bare_title:
            current = self._open_info(current)
            displayed = self._displayed_masks(current, .49, .59)
            if len(displayed) != 1:
                self._fail("ACCOUNT_INFO_UNREADABLE", "无法可靠读取当前账号信息", current)
            if self._unique_match(normalized, displayed):
                if from_bare_title:
                    current, ready = self._close_info_after_bare_title(current)
                    if not ready:
                        self.logger("002 已核对为目标账号，等待后仍未确认继续提示，改走明确的 SDK 登录流程")
                        current = self._open_info(current)
                        if not self._unique_match(normalized, self._displayed_masks(current, .49, .59)):
                            self._fail("ACCOUNT_INFO_RECHECK_FAILED", "重新打开账号信息后未确认仍为目标账号", current)
                else:
                    current = self._transition(current, LoginState.INFO, (.685, .366),
                                               (LoginState.READY,), 3, "关闭账号信息", retry=True)
                    ready = True
                if ready:
                    self.logger(f"002 当前已是目标账号 {record.masked_email}")
                    return self._enter_title(current)
            current = self._open_selector(current)
            state = login_state(current)

        if state is LoginState.EXPANDED or not self._unique_match(normalized, self._displayed_masks(current, .30, .54)):
            if state is LoginState.MULTIPLE:
                current = self._expand_selector(current)
            elif state is not LoginState.EXPANDED:
                self._fail("TARGET_ACCOUNT_MISSING", "唯一账号与目标不匹配", current)
            selected = self._displayed_masks(current, .33, .49)
            pinned_target = self._unique_match(normalized, selected)
            current, observed, ambiguous = self._scan_expanded(current)
            if pinned_target:
                observed = tuple(dict.fromkeys((*selected, *observed)))
            candidates = tuple(mask for mask in observed if account_matches_mask(normalized, mask))
            if not candidates:
                self.logger(f"002 当前选中遮罩：{', '.join(selected) or '未读取'}，历史遮罩：{', '.join(observed)}")
                self._fail("TARGET_ACCOUNT_MISSING", "完整扫描后未找到与目标匹配的遮罩", current)
            if (len(candidates) != 1 or candidates[0] in ambiguous
                    or not self._unique_match(normalized, candidates)):
                self._fail("TARGET_ACCOUNT_AMBIGUOUS", "目标账号遮罩不唯一", current)
            if pinned_target:
                current = self._transition(current, LoginState.EXPANDED, (.676, .41),
                                           (LoginState.MULTIPLE,), 3, "收起账号列表")
            else:
                current = self._select_scanned_row(current, candidates[0])
            if not self._unique_match(normalized, self._displayed_masks(current, .30, .54)):
                self._fail("TARGET_ACCOUNT_RECHECK_FAILED", "折叠后的账号未能确认是目标账号", current)

        self._tap_ratio(current, .50, .61)
        return self.wait_for_game_after_login(timeout_seconds, record.masked_email)

    def _select_scanned_row(self, current: np.ndarray, target_mask: str) -> np.ndarray:
        deadline = time.monotonic() + 60
        for _ in range(ACCOUNT_LIST_MAX_SCROLLS):
            self.adb.raise_if_cancelled()
            if time.monotonic() >= deadline:
                break
            matches = [node for mask, node in self._mask_rows(current) if mask == target_mask]
            if len(matches) > 1:
                self._fail("ACCOUNT_ROW_AMBIGUOUS", "目标遮罩对应多个可见账号条目", current)
            if len(matches) == 1:
                self.adb.tap(self.serial, *matches[0].center)
                return self._wait_login_state((LoginState.MULTIPLE,), 3, "点选目标账号")
            after = self._scroll_list(current, down=False)
            if self._list_body_distance(current, after) < ACCOUNT_LIST_STABLE_DISTANCE:
                break
            current = after
        self._fail("TARGET_ROW_MISSING", "扫描到的目标账号未能重新定位", current)

    def _open_info(self, current: np.ndarray) -> np.ndarray:
        if login_state(current) is LoginState.READY:
            return self._transition(current, LoginState.READY, (.86, .055),
                                    (LoginState.INFO,), 5, "打开账号信息", retry=True)
        if not login_switch_entry_visible(current):
            self._fail("ACCOUNT_INFO_SOURCE_UNKNOWN", "未确认标题页的账号切换按钮", current)
        self.logger("002 标题页尚无继续提示，仅点击已确认的账号切换按钮")
        self._tap_ratio(current, .86, .055)
        return self._wait_login_state((LoginState.INFO,), 5, "打开账号信息")

    def _close_info_after_bare_title(self, current: np.ndarray) -> tuple[np.ndarray, bool]:
        if login_state(current) is not LoginState.INFO:
            self._fail("ACCOUNT_INFO_SOURCE_UNKNOWN", "未确认账号信息窗口", current)
        self._tap_ratio(current, .685, .366)
        deadline = time.monotonic() + 6
        while True:
            time.sleep(.5)
            self.adb.raise_if_cancelled()
            current = self.adb.screenshot(self.serial)
            state = login_state(current)
            self._check_credentials(state, current)
            if state is LoginState.READY:
                return current, True
            if time.monotonic() >= deadline:
                if login_switch_entry_visible(current):
                    return current, False
                self._fail("ACCOUNT_INFO_CLOSE_FAILED", "关闭账号信息后未确认标题页", current)

    def _open_selector(self, current: np.ndarray) -> np.ndarray:
        state = login_state(current)
        if state in (LoginState.SINGLE, LoginState.MULTIPLE):
            return current
        if state is not LoginState.INFO:
            self._fail("ACCOUNT_SELECTOR_SOURCE_UNKNOWN", "无法确认账号选择窗入口", current)
        return self._transition(current, state, (.50, .63),
                                (LoginState.SINGLE, LoginState.MULTIPLE), 3, "切换账号", retry=True)

    def _expand_selector(self, current: np.ndarray) -> np.ndarray:
        return self._transition(current, LoginState.MULTIPLE, (.676, .41),
                                (LoginState.EXPANDED,), 3, "展开账号列表")

    def _wait_login_state(
        self, expected: tuple[LoginState, ...], timeout: float, label: str,
        *, submission_timeout: float | None = None,
    ) -> np.ndarray:
        started = time.monotonic()
        deadline = started + timeout
        submission_deadline = started + (submission_timeout if submission_timeout is not None else timeout)
        extended = False
        time.sleep(1)
        while True:
            self.adb.raise_if_cancelled()
            current = self.adb.screenshot(self.serial)
            observed = login_state(current)
            if observed in expected:
                return current
            self._check_credentials(observed, current)
            if (expected == (LoginState.SUCCESS,)
                    and (observed is LoginState.READY or game_ui_visible(current))):
                self._fail("LOGIN_SUCCESS_SKIPPED", "进入游戏后跳过了登录成功确认，已停止", current)
            now = time.monotonic()
            if now >= deadline:
                submitting = submission_timeout is not None and sdk_login_submission_visible(current)
                if submitting and now < submission_deadline:
                    if not extended:
                        self.logger(f"002 已确认 SDK 正在登录，继续等待至最多 {submission_timeout:g} 秒")
                        extended = True
                else:
                    actual = "SDK 登录中" if submitting else observed.value
                    self._fail("LOGIN_TRANSITION_TIMEOUT",
                               f"{label}：期望 {', '.join(item.value for item in expected)}，实际 {actual}",
                               current)
            time.sleep(.5)

    def _transition(
        self, current: np.ndarray, source: LoginState, point: tuple[float, float],
        expected: tuple[LoginState, ...], timeout: float, label: str, *, retry: bool = False,
    ) -> np.ndarray:
        if login_state(current) is not source:
            self._fail("LOGIN_SOURCE_UNKNOWN", f"{label}：未确认源状态 {source.value}", current)
        self._tap_ratio(current, *point)
        if retry:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                time.sleep(1)
                current = self.adb.screenshot(self.serial)
                observed = login_state(current)
                self._check_credentials(observed, current)
                if observed in expected:
                    return current
            if login_state(current) is source:
                self._tap_ratio(current, *point)
            else:
                self._fail("LOGIN_RETRY_SOURCE_UNKNOWN", f"{label}：未确认可重试状态", current)
        return self._wait_login_state(expected, timeout, label)

    def wait_for_game_after_login(
        self, timeout_seconds: float = 60.0, account_label: str = "当前账号",
    ) -> np.ndarray:
        """Require 6/7 → 9 → 1 before entering the game on an SDK login."""
        confirmed = self._wait_login_state(
            (LoginState.SUCCESS,), min(60.0, timeout_seconds), "登录成功确认",
        )
        self.logger(f"002 已确认登录成功：{account_label}")
        title = self._transition(confirmed, LoginState.SUCCESS, (.50, .631),
                                 (LoginState.READY,), 10, "确认登录成功")
        return self._enter_title(title)

    def _enter_title(self, current: np.ndarray) -> np.ndarray:
        allowed = {
            PostLoginState.MONTHLY_READY, PostLoginState.DAILY, PostLoginState.LIMITED,
            PostLoginState.BIRTHDAY, PostLoginState.WISH_PROMO, PostLoginState.GIFT_PROMO,
            PostLoginState.ANNOUNCEMENT, PostLoginState.LOBBY,
        }
        if login_state(current) is not LoginState.READY:
            self._fail("LOGIN_TO_003_SOURCE_UNKNOWN", "未确认可点击进入游戏的标题画面", current)
        self._tap_ratio(current, .50, .84)
        self.logger("002 已点击标题页，等待游戏内画面（最多 30 秒后判断是否需要重试）")
        deadline = time.monotonic() + 30
        retried = False
        while True:
            time.sleep(1)
            self.adb.raise_if_cancelled()
            current = self.adb.screenshot(self.serial)
            state = post_login_state(current)
            if state in allowed:
                self.logger(f"002 → 003 已确认 {state.value}")
                return self._post_login().normalize(current)
            title_state = login_state(current)
            self._check_credentials(title_state, current)
            now = time.monotonic()
            if now < deadline:
                continue
            if retried or now >= deadline + 3:
                break
            # The entry text blinks. A bare title frame may be a blink or a
            # slow transition, so wait for a positive state before any retry.
            if title_state is LoginState.READY:
                self._tap_ratio(current, .50, .84)
                self.logger("002 仍确认可进入的标题页，重试一次并等待游戏内画面")
                retried = True
                deadline = now + 10
        self._fail("LOGIN_TO_003_TIMEOUT", "未确认 003 的入口画面", current)

    @staticmethod
    def _sdk_dialog_visible(frame: np.ndarray) -> bool:
        content = content_crop(frame)
        height, width = content.shape[:2]
        center = content[round(height * .10):round(height * .84), round(width * .24):round(width * .76)]
        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] <= 40) & (hsv[:, :, 2] >= 210)).mean()
        return bool(white >= 0.28)

    @staticmethod
    def _account_login_dialog_visible(frame: np.ndarray) -> bool:
        hsv = cv2.cvtColor(content_crop(frame), cv2.COLOR_BGR2HSV)
        mask = (((hsv[:, :, 1] <= 40) & (hsv[:, :, 2] >= 210)).astype(np.uint8) * 255)
        count, _labels, stats, _centers = cv2.connectedComponentsWithStats(mask)
        if count <= 1:
            return False
        largest = max(stats[1:], key=lambda row: row[cv2.CC_STAT_AREA])
        height, width = mask.shape
        return bool(
            largest[cv2.CC_STAT_WIDTH] >= width * 0.45
            and largest[cv2.CC_STAT_HEIGHT] >= height * 0.58
        )

    def _tap_ratio(self, frame: np.ndarray, x_ratio: float, y_ratio: float) -> None:
        self.adb.tap(self.serial, *content_bounds(frame).point(x_ratio, y_ratio))

    def _capture(self, label: str, frame: np.ndarray | None = None) -> Path:
        self._sequence += 1
        path = self.artifact_dir / f"{self._sequence:03d}-{label}.png"
        if frame is None:
            frame = self.adb.screenshot(self.serial)
        cv2.imencode(".png", frame)[1].tofile(path)
        return path
