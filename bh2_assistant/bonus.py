from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cached_property, lru_cache
from string import ascii_letters, ascii_uppercase, digits
import time
from typing import Callable
import unicodedata

import cv2
import numpy as np
import re

from .combat import CombatController, CombatObservation, battle_hud_visible, combat_result_visible
from .daily import AutomationBlocked, DailyAutomation, _get_ocr
from .screen import content_bounds, content_crop, locate_feature_template, visual_distance
from .vision import ReferenceRecognizer


class BonusPage(str, Enum):
    ACTIVITY_FIRST = "activity-first"
    ACTIVITY_SECOND = "activity-second"
    ACTIVITY_SECOND_LOCKED = "activity-second-locked"
    ACTIVITY_INCOMPLETE = "activity-incomplete"
    STAGE_READY = "stage-ready"
    STAGE_READY_DOUBLE = "stage-ready-double"
    STAMINA_INSUFFICIENT = "stamina-insufficient"
    FRIEND_SELECT = "friend-select"
    ASSIST_CONFIRM = "assist-confirm"
    BATTLE = "battle"
    DEATH = "death"
    RESTART_CONFIRM = "restart-confirm"
    EXIT_CONFIRM = "exit-confirm"
    RESULT = "result"
    UNKNOWN = "unknown"


BONUS_REFERENCE_STATES = {
    "classification/basicDailyTasks/体力消耗关卡/限时体力消耗活动第一页参考图.png": BonusPage.ACTIVITY_FIRST,
    "classification/basicDailyTasks/体力消耗关卡/限时体力消耗活动第二页参考图.png": BonusPage.ACTIVITY_SECOND,
    "classification/basicDailyTasks/体力消耗关卡/bonus关未解锁状态参考图.png": BonusPage.ACTIVITY_SECOND_LOCKED,
    "classification/basicDailyTasks/体力消耗关卡/活动关卡没打完的参考图.png": BonusPage.ACTIVITY_INCOMPLETE,
    "classification/basicDailyTasks/体力消耗关卡/bonus关卡准备界面参考图.png": BonusPage.STAGE_READY,
    "classification/basicDailyTasks/体力消耗关卡/bonus关卡准备界面双倍券选中状态完整界面参考图.png": BonusPage.STAGE_READY_DOUBLE,
    "classification/basicDailyTasks/体力消耗关卡/好友选择参考界面.png": BonusPage.FRIEND_SELECT,
    "classification/basicDailyTasks/体力消耗关卡/选中“备用装备”后的确认状态.png": BonusPage.ASSIST_CONFIRM,
    "classification/basicDailyTasks/体力消耗关卡/正常战斗进行中的完整画面.png": BonusPage.BATTLE,
    "classification/basicDailyTasks/体力消耗关卡/关卡内死亡状态参考图.png": BonusPage.DEATH,
    "classification/basicDailyTasks/体力消耗关卡/点击重新开始后会弹出的重新开始弹窗提示.png": BonusPage.RESTART_CONFIRM,
    "classification/basicDailyTasks/体力消耗关卡/死亡状态下点击返回按钮会弹出的退出关卡弹窗提示.png": BonusPage.EXIT_CONFIRM,
    "classification/basicDailyTasks/体力消耗关卡/结算后再次挑战也可以选二倍券.png": BonusPage.RESULT,
}


@dataclass(frozen=True)
class BonusRunResult:
    successful_runs: int
    stamina_spent: int
    stopped_for_stamina: bool = False
    failed_in_combat: bool = False
    stopped_for_ticket: bool = False
    settled_stage: str | None = None


ACTIVITY_MAP_PAGES = {
    BonusPage.ACTIVITY_FIRST, BonusPage.ACTIVITY_INCOMPLETE,
    BonusPage.ACTIVITY_SECOND, BonusPage.ACTIVITY_SECOND_LOCKED,
}

ACTIVITY_MAP_REFERENCES = (
    "005/stamina-map-01-prerequisites.png",
    "005/stamina-map-02-bonus-unlocked.png",
)


@dataclass(frozen=True)
class LoadoutRow:
    number: int
    name: str
    x: float
    y: float
    group: str = "A"

    @property
    def slot(self) -> str:
        return f"{self.group}{self.number:02d}"


def inferred_loadout_slot(slots: list[LoadoutRow], number: int) -> LoadoutRow | None:
    """Locate an unreadable A label using numbered anchors in the fixed list."""
    anchors = sorted({s.number: s for s in slots if s.group == 'A'}.values(), key=lambda s: s.number)
    if not anchors or not 1 <= number <= 10:
        return None
    pitch = .0815  # Verified full-content list row spacing.
    if len(anchors) >= 2:
        pitches = [(b.y-a.y)/(b.number-a.number) for a,b in zip(anchors,anchors[1:])]
        pitch = float(np.median(pitches))
        if not .075 <= pitch <= .088:
            return None
    positions = [s.y + (number-s.number)*pitch for s in anchors]
    if max(positions)-min(positions) > .008:
        return None
    y = float(np.median(positions))
    # Reject clipped rows and group headers outside the readable viewport.
    if not .235 <= y <= .900:
        return None
    return LoadoutRow(number, '', .17, y)


def _compact(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", str(text)).split())


def _ocr_region(
    frame: np.ndarray, bounds: tuple[float, float, float, float], *, allowlist: str | None = None,
) -> list[tuple[str, float, float, float]]:
    """Read a bounded UI area and return text with content-relative centres."""
    content = content_crop(frame)
    height, width = content.shape[:2]
    x1, y1, x2, y2 = [round(ratio * length) for ratio, length in zip(bounds, (width, height, width, height))]
    crop = content[y1:y2, x1:x2]
    if not crop.size:
        return []
    scale = max(1.0, min(2.0, 800.0 / crop.shape[1]))
    if scale > 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return [
        (
            _compact(raw), float(confidence),
            (x1 + sum(point[0] for point in box) / len(box) / scale) / width,
            (y1 + sum(point[1] for point in box) / len(box) / scale) / height,
        )
        for box, raw, confidence in _get_ocr().readtext(crop, detail=1, allowlist=allowlist)
        if box
    ]


def _loadout_rows(
    items: list[tuple[str, float, float, float]], *, groups: str = "A", slot_only: bool = False,
) -> list[LoadoutRow]:
    rows = []
    for text, confidence, x, y in items:
        # The game uses A/B/C groups. In the verified slot regions, EasyOCR
        # can render the stylised A and B prefixes as 4 and 8.
        found = re.fullmatch(r"([ABC48])([0O][1-9]|[1IL][0O])[-–—_:]?(.*)", text, flags=re.IGNORECASE)
        if found is None or confidence < 0.27:
            continue
        prefix = found[1].upper()
        group = {"4": "A", "8": "B"}.get(prefix, prefix)
        if group not in groups:
            continue
        number = int(found[2].upper().translate(str.maketrans("OIL", "011")))
        name = found[3].strip("-–—_:")
        if slot_only:
            if not name:
                rows.append(LoadoutRow(number, "", x, y, group))
            continue
        if not name:
            name = "".join(
                word for word, score, other_x, other_y in sorted(items, key=lambda item: item[2])
                if score >= 0.30 and x < other_x and abs(y - other_y) < 0.015
            ).strip("-–—_:")
        if name and not re.fullmatch(r"[ABC48]?[0-9]+", name):
            rows.append(LoadoutRow(number, name, x, y, group))
    return rows


# Activity layouts change their artwork, but the stage anchors are fixed.
# Keep these coordinates independent from OCR/template recognition: page
# recognition proves which layout is active, then the fixed anchor opens it.
ACTIVITY_BONUS_ANCHOR = (0.185, 0.480)
DOUBLE_TICKET_CHECKBOX_ANCHOR = (0.860, 0.755)


def _gold_decoration_ratio(region: np.ndarray) -> float:
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    gold = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] >= 105)
        & (hsv[:, :, 2] >= 145)
    )
    return float(gold.mean())


def _first_page_stage_anchors(content: np.ndarray) -> tuple[float, float, float]:
    height, width = content.shape[:2]
    return (0.280, 0.500, 0.720) if width / height >= 1.65 else (0.235, 0.500, 0.770)


def stage_card_centers(frame: np.ndarray) -> list[tuple[float, float, bool]]:
    """Locate activity-stage cards and mark cards carrying gold clear decoration."""

    content = content_crop(frame)
    height, width = content.shape[:2]
    cards: list[tuple[float, float, bool]] = []
    # The activity artwork changes, but the three stage anchors do not. Detect
    # the neutral-white card frame at those anchors and use surrounding gold
    # density only as a clear-decoration hint.
    for x_ratio in _first_page_stage_anchors(content):
        x1 = round(width * (x_ratio - 0.09))
        x2 = round(width * (x_ratio + 0.09))
        y1 = round(height * 0.25)
        y2 = round(height * 0.62)
        region = content[y1:y2, x1:x2]
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        white_ratio = float(
            ((hsv[:, :, 1] <= 65) & (hsv[:, :, 2] >= 175)).mean()
        )
        if white_ratio < 0.025:
            continue
        decorated = _gold_decoration_ratio(region) >= 0.070
        cards.append((x_ratio, 0.440, decorated))
    return cards


class BonusAutomation:
    LOADOUT_KEYWORDS = ("自动", "割草")

    """Guarded three-run BONUS loop; never purchases or replenishes stamina."""

    def __init__(
        self,
        daily: DailyAutomation,
        *,
        max_successful_runs: int = 3,
        logger: Callable[[str], None] | None = None,
    ):
        self.daily = daily
        self.adb = daily.adb
        self.serial = daily.serial
        self.max_successful_runs = max_successful_runs
        self.logger = logger or daily.logger
        self._loadout_checked = False
        self._bonus_clear_seen = False
        self._event_title: str | None = None
        self.recognizer = ReferenceRecognizer(
            daily.reference_dir,
            unknown_threshold=0.34,
            state_mapping=BONUS_REFERENCE_STATES,
            crop_content=True,
        )

    @lru_cache(maxsize=20)
    def _reference_control(self, path: str, bounds: tuple[float, float, float, float]) -> np.ndarray:
        frame = content_crop(self.recognizer.load_reference(path))
        return self._control_crop(frame, bounds)

    @staticmethod
    def _control_crop(frame: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = [round(ratio * length) for ratio, length in zip(bounds, (width, height, width, height))]
        return cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

    def _control_visible(
        self, frame: np.ndarray, reference: str, bounds: tuple[float, float, float, float],
        *, threshold: float = 0.70,
    ) -> bool:
        template = self._reference_control(reference, bounds)
        x1, y1, x2, y2 = bounds
        target = self._control_crop(content_crop(frame), (
            max(0, x1 - 0.035), max(0, y1 - 0.035),
            min(1, x2 + 0.035), min(1, y2 + 0.035),
        ))
        content = content_crop(frame)
        height, width = content.shape[:2]
        shape = (max(1, round(width * (x2 - x1))), max(1, round(height * (y2 - y1))))
        template = cv2.resize(template, shape, interpolation=cv2.INTER_AREA)
        return float(cv2.matchTemplate(target, template, cv2.TM_CCOEFF_NORMED).max()) >= threshold

    def _ready_details(self, frame: np.ndarray) -> tuple[str, int, bool] | None:
        items = _ocr_region(frame, (0.44, 0.155, 0.90, 0.96))
        text = "".join(item[0] for item in sorted(items, key=lambda item: (round(item[3], 1), item[2])))
        cost = re.search(r"消耗体力[:：]?(\d{1,4})", text)
        if cost is None or not ("选择助战" in text or "助战好友" in text or "补充体力" in text):
            return None
        title = None
        for word, confidence, x, y in items:
            if x > 0.65 or y > 0.23:
                continue
            match = re.fullmatch(r"1[-–—_.]([123I])", word.upper())
            if match and confidence >= 0.20:
                title = f"1-{match[1].replace('I', '1')}"
                break
            if "BONUS" in word.upper():
                title = "BONUS"
                break
        if title is None and self._control_visible(
            frame, "005/stamina-bonus-prep-equipment-entry.png", (0.480, 0.175, 0.563, 0.210),
            threshold=0.64,
        ):
            title = "BONUS"
        if title is None and "最高得分" in text:
            title_crop = self._control_crop(content_crop(frame), (0.469, 0.162, 0.570, 0.219))
            readings = _get_ocr().recognize(title_crop, allowlist="123-", detail=1)
            for _box, word, confidence in readings:
                if confidence >= 0.60 and re.fullmatch(r"1-[123]", word):
                    title = word
                    break
        return (title, int(cost[1]), "补充体力" in text) if title else None

    def _await_evidence(self, check, label: str, timeout: float = 14.0, *, capture_timeout: bool = True):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._paced_pause(0.55)
            frame = self.adb.screenshot(self.serial)
            result = check(frame)
            if result:
                return frame, result
        if capture_timeout:
            self.daily.capture(f"BUG-bonus-{label}")
        raise AutomationBlocked(f"BONUS 等待「{label}」超时，缺少明确识别证据")

    def _read_loadout_rows(
        self, frame: np.ndarray, bounds: tuple[float, float, float, float], *, groups: str = "A",
    ) -> list[LoadoutRow]:
        items = _ocr_region(frame, bounds)
        rows = _loadout_rows(items, groups=groups)
        for text, confidence, x, y in items:
            if confidence >= .27:
                continue
            hints = _loadout_rows([(text, 1.0, x, y)], groups=groups)
            if not hints:
                continue
            hint = hints[0]
            keyword = next((word for word in self.LOADOUT_KEYWORDS if word in hint.name), None)
            if keyword is None or any(row.slot == hint.slot for row in rows):
                continue

            # Mixed Latin/Chinese names can produce very low whole-line OCR scores.
            # Confirm the hinted slot and keyword together in an isolated text row.
            left, top, right, bottom = bounds
            crop = self._control_crop(content_crop(frame), (left, max(top, y - .029), right, min(bottom, y + .029)))
            if not crop.size:
                continue
            readings = _get_ocr().recognize(crop, detail=1, allowlist=ascii_letters + digits + "-" + "".join(self.LOADOUT_KEYWORDS) + "自动割草团本打团全自动")
            confirmed = _loadout_rows([(word, score, x, y) for _, word, score in readings if score >= .45], groups=groups)
            rows.extend(row for row in confirmed if row.slot == hint.slot and keyword in row.name)
        return rows

    def _overview_slot(self, frame: np.ndarray) -> LoadoutRow | None:
        if not self._control_visible(
            frame, "005/stamina-loadout-overview.png", (0.900, 0.180, 0.979, 0.252),
            threshold=0.66,
        ):
            return None
        rows = self._read_loadout_rows(frame, (0.424, 0.178, 0.583, 0.260), groups="ABC")
        if not rows:
            rows = _loadout_rows(
                _ocr_region(frame, (0.420, 0.178, 0.468, 0.260)), groups="ABC", slot_only=True,
            )
        return rows[0] if len(rows) == 1 else None

    def _loadout_list_visible(self, frame: np.ndarray) -> bool:
        return self._control_visible(
            frame, "005/stamina-loadout-list-top.png", (0.770, 0.870, 0.903, 0.920),
            threshold=0.66,
        )

    def _read_loadout_list(self, frame: np.ndarray) -> list[LoadoutRow]:
        if not self._loadout_list_visible(frame):
            return []
        rows = self._read_loadout_rows(frame, (0.152, 0.205, 0.325, 0.930))
        # A02/A03 can locate A01 even when A01 itself is unreadable.
        anchors = list(rows)
        for number in range(1, 11):
            if not any(row.number == number for row in rows):
                slot = inferred_loadout_slot(anchors, number)
                if slot is not None:
                    row = self._read_loadout_name_at_slot(frame, slot)
                    if row is not None:
                        rows.append(row)
        return sorted(rows, key=lambda row: row.number)

    def _reread_loadout_list_row(self, frame: np.ndarray, number: int) -> LoadoutRow | None:
        slots = _loadout_rows(_ocr_region(frame, (.152, .205, .192, .930)), slot_only=True)
        matches = [slot for slot in slots if slot.number == number]
        if len(matches) == 1:
            slot = matches[0]
        else:
            slot = inferred_loadout_slot(slots, number)
            if slot is None:
                return None
            return self._read_loadout_name_at_slot(frame, slot)
        content = content_crop(frame)
        top, bottom = max(.205, slot.y - .027), min(.930, slot.y + .027)
        reader = _get_ocr()
        slot_crop = self._control_crop(content, (.152, top, .196, bottom))
        readings = reader.recognize(slot_crop, detail=1, allowlist="ABC0123456789-")
        if not any(
            confidence >= .70 and _compact(text).rstrip("-") == slot.slot
            for _, text, confidence in readings
        ):
            return None
        return self._read_loadout_name_at_slot(frame, slot)

    def _read_loadout_name_at_slot(self, frame: np.ndarray, slot: LoadoutRow) -> LoadoutRow | None:
        content = content_crop(frame)
        top, bottom = max(.205, slot.y-.027), min(.930, slot.y+.027)
        reader = _get_ocr()
        name_crop = self._control_crop(
            content, (.192, top, .298, bottom),
        )
        # Read the name independently of the slot. The Chinese model can
        # confuse short Latin names with unrelated glyphs on the full line.
        for allowlist in (None, ascii_letters + digits + "-" + "".join(self.LOADOUT_KEYWORDS) + "自动割草团本打团全自动"):
            readings = reader.recognize(name_crop, detail=1, allowlist=allowlist)
            if len(readings) != 1:
                continue
            _, text, confidence = readings[0]
            name = _compact(text).strip("-–—_:")
            if allowlist is None and .55 <= confidence < .80 and name:
                enlarged = reader.recognize(cv2.resize(name_crop, None, fx=2, fy=2), detail=1)
                if len(enlarged) == 1:
                    _, other, score = enlarged[0]
                    if score >= .65 and _compact(other).strip("-–—_:") == name:
                        confidence = .80
            if confidence >= .80 and name and not re.fullmatch(r"[ABC48]?[0-9]+", name):
                return LoadoutRow(slot.number, name, slot.x, slot.y, slot.group)
        return None

    def _settled_loadout_list(self) -> np.ndarray:
        previous = None

        def stationary(candidate: np.ndarray) -> bool:
            nonlocal previous
            region = self._control_crop(content_crop(candidate), (0.135, 0.205, 0.337, 0.930))
            stable = (
                previous is not None and previous.shape == region.shape
                and float(cv2.absdiff(previous, region).mean()) <= 1.3
            )
            previous = region
            return stable and self._loadout_list_visible(candidate)

        current, _ = self._await_evidence(stationary, "套装列表停止滚动", timeout=8.0)
        return current

    def _select_loadout_preview(self, frame: np.ndarray, chosen: LoadoutRow) -> np.ndarray:
        def preview_matches(candidate: np.ndarray) -> bool:
            if not self._loadout_list_visible(candidate):
                return False
            preview = self._read_loadout_rows(candidate, (0.374, 0.217, 0.64, 0.289))
            return len(preview) == 1 and preview[0].slot == chosen.slot

        if preview_matches(frame):
            return frame

        label = f"{chosen.slot} 套装预览"
        point = self.daily.tap_content(frame, 0.235, chosen.y)
        self.logger(f"BONUS：选择首个符合条件的套装 {chosen.slot}-{chosen.name}，点击 {point}")
        try:
            preview, _ = self._await_evidence(preview_matches, label, timeout=8.0)
        except AutomationBlocked:
            current = self._settled_loadout_list()
            if preview_matches(current):
                return current
            matches = [
                row for row in self._read_loadout_list(current)
                if row.slot == chosen.slot and row.name == chosen.name
            ]
            if len(matches) != 1:
                raise
            point = self.daily.tap_content(current, 0.235, matches[0].y)
            self.logger(f"BONUS：未确认 {chosen.slot} 预览，重新定位同一行后点击 {point}")
            preview, _ = self._await_evidence(preview_matches, label)
        return preview

    def _ensure_loadout(self, frame: np.ndarray, title: str) -> tuple[np.ndarray, tuple[str, int, bool]]:
        if self._loadout_checked:
            return self._await_current_prep(frame, title)
        if not self._control_visible(
            frame, "005/stamina-bonus-prep-equipment-entry.png", (0.878, 0.248, 0.908, 0.310),
            threshold=0.65,
        ):
            self.daily.capture("BUG-bonus-equipment-button-missing")
            raise AutomationBlocked(f"{title} 备战页未确认手枪装备设定按钮")
        self.daily.tap_content(frame, 0.894, 0.280)
        overview, original = self._await_evidence(self._overview_slot, "装备总览")
        overview = self.select_loadout_from_overview(overview, original)
        self.daily.tap_content(overview, 0.049, 0.202)
        prepared, details = self._await_current_prep(None, title)
        self._loadout_checked = True
        return prepared, details

    def select_loadout_from_overview(self, overview, original, *, required=False):
        self.daily.tap_content(overview, 0.945, 0.220)
        current = self._settled_loadout_list()

        rows = self._read_loadout_list(current)
        for _ in range(3):
            if any(row.number == 1 for row in rows):
                break
            self.daily.swipe_content(current, (0.240, 0.365), (0.240, 0.815))
            current = self._settled_loadout_list()
            rows = self._read_loadout_list(current)
        if not any(row.number == 1 for row in rows) and not rows:
            # Some saved layouts open with the A group collapsed.
            headers = _ocr_region(current, (0.110, 0.170, 0.335, 0.40))
            header = next((item for item in headers if re.match(r"[A4]", item[0]) and "自定义组" in item[0]), None)
            if self._loadout_list_visible(current) and header is not None:
                self.daily.tap_content(current, 0.15, header[3])
                current = self._settled_loadout_list()
                rows = self._read_loadout_list(current)
        if not any(row.number == 1 for row in rows):
            self.daily.capture("BUG-bonus-loadout-a01-not-found")
            raise AutomationBlocked("A 组套装列表无法定位起始编号 A01")

        next_number = 1
        chosen = None
        for _ in range(7):
            visible = {row.number: row for row in rows}
            while next_number <= 10:
                row = visible.get(next_number)
                if row is None:
                    row = self._reread_loadout_list_row(current, next_number)
                if row is None:
                    break
                if any(word in row.name for word in self.LOADOUT_KEYWORDS):
                    chosen = row
                    break
                next_number += 1
            if chosen is not None or next_number > 10:
                break
            self.daily.swipe_content(current, (0.235, 0.820), (0.235, 0.470))
            current = self._settled_loadout_list()
            rows = self._read_loadout_list(current)
        else:
            self.daily.capture("BUG-bonus-loadout-list-incomplete")
            raise AutomationBlocked(f"A 组套装列表未完整读取：首个缺失编号为 A{next_number:02d}")

        self._last_selected_loadout = chosen
        if chosen is None and required:
            raise AutomationBlocked("A01–A10 未找到团本或打团套装，停止团本")
        if chosen is None:
            current_label = f"{original.slot}-{original.name}" if original.name else original.slot
            if self.LOADOUT_KEYWORDS == ("全自动",):
                self.logger("团本：A01–A10 无全自动套，返回总览准备检查保底套")
            else:
                self.logger("WARNING [STAMINA_BONUS] A01–A10 无“自动”或“割草”套装，沿用当前套装 " + current_label)
            self.daily.tap_content(current, 0.049, 0.202)
            expected = original
        else:
            preview = self._select_loadout_preview(current, chosen)
            self.daily.tap_content(preview, 0.835, 0.895)
            expected = chosen

        def applied(candidate: np.ndarray) -> bool:
            slot = self._overview_slot(candidate)
            return slot is not None and slot.slot == expected.slot

        overview, _ = self._await_evidence(applied, "核对当前套装")
        current_label = f"{expected.slot}-{expected.name}" if expected.name else expected.slot
        self.logger(f"BONUS：本轮套装 {current_label}")
        return overview

    def _await_current_prep(
        self, frame: np.ndarray | None, title: str, *, capture_timeout: bool = True,
    ) -> tuple[np.ndarray, tuple[str, int, bool]]:
        def matched(candidate: np.ndarray):
            details = self._ready_details(candidate)
            return details if details is not None and details[0] == title else None

        if frame is not None and (details := matched(frame)) is not None:
            return frame, details
        return self._await_evidence(matched, f"{title} 备战页", capture_timeout=capture_timeout)

    def _apply_double_ticket(
        self, frame: np.ndarray, cost: int,
    ) -> tuple[np.ndarray, int, bool, bool]:
        def ticket_count(candidate: np.ndarray):
            items = _ocr_region(candidate, (0.660, 0.712, 0.903, 0.802))
            if not any("双倍券" in item[0] for item in items):
                return None
            for text, score, x, _ in items:
                if x >= 0.790 and score >= 0.15 and (match := re.search(r"(\d{1,3})$", text)):
                    return (int(match[1]),)
            return None

        count = ticket_count(frame)
        if count is None:
            frame, count = self._await_evidence(ticket_count, "双倍券库存")
        if count[0] <= 0:
            self.logger("BONUS：双倍券不足，停止体力任务")
            return self._leave_preparation(frame), cost, False, True
        if self._double_ticket_selected_visible(frame):
            # A reopened prep can remember the previous check. The selector
            # is a toggle and should not be clicked a second time.
            self.logger(f"BONUS：确认双倍券已勾选，显示消耗 {cost} 体力")
            return frame, cost, False, False

        unchecked = self._double_ticket_checkbox(frame, selected=False)
        if unchecked is None:
            frame, unchecked = self._await_evidence(
                lambda image: self._double_ticket_checkbox(image, selected=False), "未勾选的双倍券框",
            )
        self.daily.tap_content(frame, *unchecked)

        def confirmed(candidate: np.ndarray):
            if self._stamina_insufficient_visible(candidate):
                return (cost, True)
            details = self._ready_details(candidate)
            if details and details[0] == "BONUS" and details[1] == cost * 2:
                if details[2] or self._double_ticket_selected_visible(candidate):
                    return (details[1], details[2])
            return None

        doubled, (new_cost, insufficient) = self._await_evidence(confirmed, "双倍券选中和体力成本")
        if insufficient:
            doubled = self._return_without_replenishing(doubled)
        else:
            self.logger(f"BONUS：双倍券已勾选，显示消耗 {cost} → {new_cost} 体力")
        return doubled, new_cost, insufficient, False

    def recognize(self, frame: np.ndarray) -> BonusPage:
        # Live combat has a cheap and highly specific HP-bar + pause-control
        # signature.  Check it before any OCR-heavy page detector so a newly
        # entered battle is not missed while friend-list OCR consumes most of
        # a transition timeout.
        if battle_hud_visible(frame):
            return BonusPage.BATTLE
        # Stamina shortage belongs to the stage-ready page and is confirmed
        # from its dedicated red-cost/button features.  It must not be inferred
        # from colours on the later friend-selection page.
        if self._stamina_insufficient_visible(frame):
            return BonusPage.STAMINA_INSUFFICIENT
        if self._friend_select_evidence(frame)[0]:
            return BonusPage.FRIEND_SELECT
        # The settlement artwork and character portrait depend on the stage
        # and currently selected equipment, so the old complete-screen
        # reference is not dependable.  The title and the two bottom actions
        # are stable across those variants.
        if self._result_controls_visible(frame):
            return BonusPage.RESULT
        activity_page = self._activity_page_feature_state(frame)
        if activity_page is not None:
            return activity_page
        # The selected state changes the stamina cost from 50 to 100. This is
        # more robust than whole-screen similarity across resolutions and
        # changing character art; the checkbox feature remains corroboration.
        if self._double_ticket_selected_visible(frame):
            return BonusPage.STAGE_READY_DOUBLE
        matches = self.recognizer.recognize(frame, limit=3)
        for match in matches:
            if match.state == BonusPage.ACTIVITY_SECOND_LOCKED:
                if self._second_page_locked_feature_visible(frame):
                    return BonusPage.ACTIVITY_SECOND_LOCKED
                continue
            return match.state
        return BonusPage.UNKNOWN

    @staticmethod
    def _friend_select_evidence(frame: np.ndarray) -> tuple[bool, str, int]:
        """Return compound evidence for the helper selection page.

        Before the list is rewound, ``排序`` plus at least three assist-card
        reward rows is sufficient.  Stranger cards show ``友情点+5`` while
        real friends show ``好友 / 友情点+30``; both are valid evidence.
        After rewinding, the caller additionally verifies the fixed top entry.
        """

        texts = [
            "".join(str(item).replace("＋", "+").split())
            for item in _get_ocr().readtext(content_crop(frame), detail=0)
        ]
        compact = "|".join(texts)
        ocr_assist_rows = sum(
            1
            for text in texts
            if ("友情点" in text or "友情总" in text)
            and (
                "+5" in text
                or "＋5" in text
                or "+30" in text
                or "＋30" in text
                or text.endswith("5")
                or text.endswith("30")
            )
        )
        # EasyOCR often reads the outlined “排序” as “排席”, and may lose
        # characters from friendship labels. Count both the orange +5 labels
        # and the pink +30 labels as independent visual evidence.
        content = content_crop(frame)
        height, width = content.shape[:2]
        roi = content[
            round(height * 0.25) : round(height * 0.96),
            round(width * 0.38) : round(width * 0.96),
        ]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        orange = (
            (hsv[:, :, 0] >= 4)
            & (hsv[:, :, 0] <= 34)
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 150)
        )
        pink = (
            (hsv[:, :, 0] >= 145)
            & (hsv[:, :, 0] <= 179)
            & (hsv[:, :, 1] >= 80)
            & (hsv[:, :, 2] >= 150)
        )
        reward_colour = orange | pink
        active_rows = np.count_nonzero(reward_colour, axis=1) >= max(
            15, round(roi.shape[1] * 0.012)
        )
        visual_assist_rows = 0
        in_band = False
        for active in active_rows:
            if active and not in_band:
                visual_assist_rows += 1
            in_band = bool(active)
        assist_rows = max(ocr_assist_rows, visual_assist_rows)
        sort_visible = "排序" in compact or "排席" in compact
        visible = sort_visible and assist_rows >= 3
        return visible, compact, assist_rows

    @staticmethod
    def _result_controls_visible(frame: np.ndarray) -> bool:
        if combat_result_visible(frame):
            return True
        text = "".join(item[0] for item in _ocr_region(frame, (0.35, 0.12, 0.95, 0.97)))
        if all(label in text for label in ("角色等级", "基础生命", "确定")) and (
            "上限" in text or "再次挑战" in text
        ):
            return True
        return (
            ("战斗结算" in text or "战斗统计" in text or "消耗时间" in text)
            and ("确定" in text or "确认" in text)
            and ("再次挑战" in text or "挑战时间" in text or "最大连击" in text)
        )

    def _double_ticket_selected_visible(self, frame: np.ndarray) -> bool:
        return self._double_ticket_checkbox(frame, selected=True) is not None

    def _double_ticket_checkbox(self, frame: np.ndarray, *, selected: bool):
        path = (
            "classification/basicDailyTasks/体力消耗关卡/双倍券选中状态1920x1080实测完整图.png"
            if selected else "005/stamina-bonus-prep-equipment-entry.png"
        )
        reference = content_crop(self.recognizer.load_reference(path))
        height, width = reference.shape[:2]
        template = reference[round(height * .735):round(height * .774),
                             round(width * .849):round(width * .872)]
        point = self.daily._locate_scaled_colour_template(frame, template, (.82, .715, .97, .80), (.68, 1.55))
        return point[:2] if point is not None and point[2] >= .82 else None

    def _feature_visible(self, frame: np.ndarray, relative_path: str, *, minimum_inliers: int = 10) -> bool:
        template = self.recognizer.load_reference(relative_path)
        match = locate_feature_template(frame, template, ratio_test=0.72)
        return bool(match is not None and match.inliers >= minimum_inliers)

    @staticmethod
    def _activity_page_digits_mask(content: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
        height, width = content.shape[:2]
        left, top, right, bottom = [round(ratio * length) for ratio, length in zip(bounds, (width, height, width, height))]
        region = content[top:bottom, left:right]
        if not region.size:
            return np.empty(region.shape[:2], dtype=np.uint8)
        return cv2.inRange(cv2.cvtColor(region, cv2.COLOR_BGR2HSV), (80, 135, 145), (110, 255, 255))

    @cached_property
    def _activity_page_digit_templates(self) -> tuple[np.ndarray, ...]:
        return tuple(
            self._activity_page_digits_mask(
                content_crop(self.recognizer.load_reference(reference)), (.469, .901, .529, .946),
            )
            for reference in ACTIVITY_MAP_REFERENCES
        )

    def _activity_page_number(self, frame: np.ndarray) -> int | None:
        """Compare both page numbers using only the blue digits and slash."""
        content = content_crop(frame)
        target = self._activity_page_digits_mask(content, (.445, .883, .555, .963))
        scale = content.shape[0] / 1080
        scores = []
        for template in self._activity_page_digit_templates:
            width, height = (round(length * scale) for length in template.shape[::-1])
            if not (1 <= height <= target.shape[0] and 1 <= width <= target.shape[1]):
                return None
            resized = cv2.resize(template, (width, height), interpolation=cv2.INTER_NEAREST)
            scores.append(float(cv2.matchTemplate(target, resized, cv2.TM_CCOEFF_NORMED).max()))
        first, second = scores
        if max(first, second) < .85 or abs(first - second) < .08:
            return None

        # The map's footer controls distinguish this pager from other screens.
        reference = ACTIVITY_MAP_REFERENCES[0]
        if not all(self._control_visible(frame, reference, box, threshold=.74) for box in (
            (.802, .885, .877, .951), (.905, .885, .982, .951),
        )):
            return None
        return 1 if first > second else 2

    def _activity_page_feature_state(self, frame: np.ndarray) -> BonusPage | None:
        """Recognize event pagination independently of changing event artwork."""

        root = "classification/basicDailyTasks/体力消耗关卡"
        content = content_crop(frame)
        height, width = content.shape[:2]

        page_number = self._activity_page_number(frame)
        if page_number == 1:
            return BonusPage.ACTIVITY_FIRST
        footer_text = "" if page_number else "".join(item[0] for item in _ocr_region(frame, (.45, .875, .55, .967)))
        locked_marker = page_number is None and self._second_page_locked_feature_visible(frame)
        second_marker = page_number == 2 or any(label in footer_text for label in ("2/2", "212", "2』2")) or locked_marker
        if second_marker:
            body = content[
                round(height * 0.22) : round(height * 0.82),
                round(width * 0.08) : round(width * 0.92),
            ]
            value = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)[:, :, 2]
            if (value < 70).mean() >= .70:
                title = _ocr_region(frame, (.34, .49, .68, .64))
                if title or locked_marker or self._second_page_locked_feature_visible(frame):
                    return BonusPage.ACTIVITY_SECOND_LOCKED
                return None
            if page_number == 2:
                return BonusPage.ACTIVITY_SECOND

        bonus_label = self._control_visible(
            frame, ACTIVITY_MAP_REFERENCES[1], (.138, .341, .229, .389), threshold=.62,
        )
        if second_marker:
            if bonus_label or self._bonus_map_label(frame) is not None:
                return BonusPage.ACTIVITY_SECOND
            card_center = self._bonus_card_frame_center(frame)
            return BonusPage.ACTIVITY_SECOND if card_center is not None and card_center[0] < .205 else None
        if bonus_label and self._control_visible(
            frame, ACTIVITY_MAP_REFERENCES[1], (.473, .899, .527, .949),
        ):
            return BonusPage.ACTIVITY_SECOND
        if "1/2" in footer_text or "112" in footer_text or self._control_visible(
            frame, ACTIVITY_MAP_REFERENCES[0], (.473, .899, .527, .949),
        ):
            return BonusPage.ACTIVITY_FIRST

        if self._feature_visible(
            frame,
            f"{root}/限时体力消耗活动关卡第一页特征标识.png",
        ):
            return BonusPage.ACTIVITY_FIRST
        return None

    @staticmethod
    def _bonus_map_label(frame: np.ndarray) -> tuple[float, float] | None:
        # Event artwork changes behind this fixed label, so read the Latin text
        # directly when the older grayscale template does not match.
        items = _ocr_region(frame, (.125, .325, .245, .405), allowlist=ascii_uppercase)
        return next(((x, y) for word, score, x, y in items if word == "BONUS" and score >= .50), None)

    def _second_page_locked_feature_visible(self, frame: np.ndarray) -> bool:
        """Confirm the dark locked page with its local ``2/2`` page marker.

        The full-page reference supplies the large dark-mask/no-stage-card
        context.  This second, local feature prevents another dark activity
        transition from being mistaken for the locked BONUS page.
        """

        return self._feature_visible(
            frame,
            "classification/basicDailyTasks/体力消耗关卡/bonus关卡对应界面页数特征.png",
            minimum_inliers=12,
        )

    @staticmethod
    def _bonus_card_frame_center(frame: np.ndarray) -> tuple[float, float] | None:
        """Find the stable white BONUS card frame on unlocked page 2."""
        content = content_crop(frame)
        height, width = content.shape[:2]
        hsv = cv2.cvtColor(content, cv2.COLOR_BGR2HSV)
        white = (
            (hsv[:, :, 1] <= 70) & (hsv[:, :, 2] >= 170)
        ).astype(np.uint8) * 255
        roi_y1, roi_y2 = round(height * 0.30), round(height * 0.68)
        roi_x2 = round(width * 0.40)
        contours, _ = cv2.findContours(
            white[roi_y1:roi_y2, :roi_x2],
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        card_matches: list[tuple[float, tuple[float, float]]] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            x_ratio, y_ratio = x / width, (y + roi_y1) / height
            w_ratio, h_ratio = w / width, h / height
            if (
                0.10 <= x_ratio <= 0.25
                and 0.34 <= y_ratio <= 0.56
                and 0.06 <= w_ratio <= 0.14
                and 0.12 <= h_ratio <= 0.24
            ):
                center = ((x + w / 2) / width, (y + roi_y1 + h / 2) / height)
                card_matches.append((cv2.contourArea(contour), center))
        return max(card_matches, key=lambda item: item[0])[1] if card_matches else None

    @classmethod
    def _bonus_stage_candidates(cls, frame: np.ndarray) -> list[tuple[tuple[float, float], str]]:
        """Locate BONUS semantically first; keep its fixed anchor as fallback."""

        candidates: list[tuple[tuple[float, float], str]] = []

        label = cls._bonus_map_label(frame)
        if label is None and (content := content_crop(frame)).shape[1] < content.shape[0] * 1.55:
            # Keep the wider search for older layouts with a shifted label.
            items = _ocr_region(frame, (0, 0, 1, 1))
            label = next(((x, y) for word, score, x, y in items if "BONUS" in word.upper() and score >= .20), None)
        if label is not None:
            x, y = label
            candidates.append(((x, min(.62, y + .12)), "BONUS 字体定位"))

        # Second choice: the white rounded stage-card frame is stable even
        # though the portrait inside it changes with each event.
        card_center = cls._bonus_card_frame_center(frame)
        if card_center is not None:
            candidates.append((card_center, "关卡框定位"))

        # Last resort only. The user-facing log must make this degradation
        # visible instead of silently pretending it was recognized.
        deduplicated: list[tuple[tuple[float, float], str]] = []
        for candidate in candidates:
            if not any(
                abs(candidate[0][0] - existing[0][0]) < 0.025
                and abs(candidate[0][1] - existing[0][1]) < 0.025
                for existing in deduplicated
            ):
                deduplicated.append(candidate)
        # The caller has already confirmed the unlocked second page.
        deduplicated.append((ACTIVITY_BONUS_ANCHOR, "第二页 BONUS 固定位置"))
        return deduplicated

    def _stamina_insufficient_visible(self, frame: np.ndarray) -> bool:
        """Recognize shortage only from stage-ready shortage features."""

        red_cost_names = (
            "classification/basicDailyTasks/体力消耗关卡/体力不足时的核心参考特征1.png",
            "classification/basicDailyTasks/体力消耗关卡/体力不足时的核心参考特征2.png",
        )
        red_cost_visible = False
        for name in red_cost_names:
            template = self.recognizer.load_reference(name)
            match = locate_feature_template(frame, template, ratio_test=0.72)
            if match is not None and match.inliers >= 8:
                red_cost_visible = True
                break
        if not red_cost_visible:
            return False

        # The tiny red text alone can form an accidental homography against
        # unrelated UI text.  The supplement button is the second independent,
        # stage-ready-only feature required before declaring stamina shortage.
        supplement = self.recognizer.load_reference(
            "classification/basicDailyTasks/体力消耗关卡/补充体力按钮.png"
        )
        supplement_match = locate_feature_template(frame, supplement, ratio_test=0.70)
        return supplement_match is not None and supplement_match.inliers >= 8

    def _battle_tabs(self, frame: np.ndarray) -> dict[str, tuple[float, float]]:
        content = content_crop(frame)
        height, width = content.shape[:2]
        top = round(height * 0.18)
        side = round(width * 0.13)
        roi = cv2.cvtColor(content[top : round(height * 0.59), :side], cv2.COLOR_BGR2GRAY)
        found = {}
        for tab in ("主线", "活动", "挑战"):
            best = (0.0, (0.0, 0.0))
            for style in ("未选中", "选中ing"):
                name = f"classification/basicStatus/战斗选择页面/{tab}模式_{style}.png"
                template = self._reference_control(name, (0, 0, 1, 1))
                for factor in (0.82, 0.94, 1.06, 1.18):
                    scale = height / 822 * factor
                    scaled = cv2.resize(template, None, fx=scale, fy=scale)
                    h, w = scaled.shape
                    if h >= roi.shape[0] or w >= roi.shape[1]:
                        continue
                    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(roi, scaled, cv2.TM_CCOEFF_NORMED))
                    if score > best[0]:
                        best = (score, ((x + w / 2) / width, (top + y + h / 2) / height))
            if best[0] >= 0.67:
                found[tab] = best[1]
        if len(found) == 3:
            ys = [found[tab][1] for tab in ("主线", "活动", "挑战")]
            if all(0.07 < b - a < 0.15 for a, b in zip(ys, ys[1:])):
                return found
        items = _ocr_region(frame, (0.010, 0.170, 0.123, 0.600))
        return {
            tab: (x, y)
            for word, confidence, x, y in items
            for tab in ("主线", "活动", "挑战")
            if tab in word and confidence >= 0.25
        }

    def _map_title(self, frame: np.ndarray) -> str | None:
        for bounds in ((0.825, 0.174, 0.982, 0.270), (0.790, 0.165, 0.992, 0.260)):
            items = _ocr_region(frame, bounds)
            values = [word for word, confidence, _, _ in items if confidence >= 0.38 and len(word) >= 2]
            if values:
                return max(values, key=len)
        return None

    def _return_from_battle_subpage(self, frame: np.ndarray, title: str | None) -> bool:
        # Persisted story, activity and challenge maps use their named
        # upper-right entry control. Never tap an unrecognised overlay.
        if title and (
            any(word in title for word in ("剧情关卡", "多元裂缝", "虚轴之庭", "逐火之蛾"))
            or self._activity_page_feature_state(frame) in ACTIVITY_MAP_PAGES
        ):
            self.daily.tap_content(frame, 0.900, 0.220)
            return True
        if self._feature_visible(
            frame, "classification/basicStatus/战斗选择页面/退出剧情关卡返回.png", minimum_inliers=16,
        ):
            self.daily.tap_content(frame, 0.900, 0.220)
            return True
        return False

    @staticmethod
    def _timed_b_cards(frame: np.ndarray) -> list[tuple[float, float, float]]:
        items = _ocr_region(frame, (0.12, 0.18, 0.992, 0.99))
        results = []
        for word, confidence, x, y in items:
            if confidence < 0.18 or "难度指数" not in word:
                continue
            # EasyOCR has read the stylised B as & in earlier captures.
            if not re.search(r"难度指数[:：]?[B&]$", word.upper()):
                marker = next((
                    w for w, score, tx, ty in items
                    if score >= 0.15 and 0 < tx - x < 0.075 and abs(ty - y) < 0.025
                    and w.upper() in {"B", "&"}
                ), None)
                if marker is None:
                    continue
            row_items = items
            duration = next((
                w for w, score, tx, ty in row_items
                if score >= 0.14 and 0.035 < tx - x < 0.235 and abs(ty - y) < 0.035
                and "剩余时间" in w
            ), None)
            if duration is None:
                # Artwork can contaminate whole-page OCR. Re-read only the
                # verified B card's header, without guessing the event name.
                row_items = _ocr_region(frame, (
                    max(.12, x - .065), max(.18, y - .031),
                    min(.992, x + .18), min(.99, y + .031),
                ))
                duration = next((
                    w for w, score, tx, ty in row_items
                    if score >= .14 and .035 < tx - x < .235 and abs(ty - y) < .035
                    and "剩余时间" in w
                ), None)
                if duration is None:
                    continue
            amount = re.search(r"(\d+)(天|小时|时|分钟|分)?", duration)
            if amount is None:
                split = next((
                    w for w, score, tx, ty in row_items
                    if score >= 0.18 and 0.04 < tx - x < 0.24 and abs(ty - y) < 0.035
                    and re.fullmatch(r"\d+(?:天|小时|时|分钟|分)?", w)
                ), "")
                amount = re.search(r"(\d+)(天|小时|时|分钟|分)?", split)
            if amount is not None and not int(amount[1]):
                continue
            factor = {"天": 24.0, "小时": 1.0, "时": 1.0, "分钟": 1/60, "分": 1/60}
            # A blue notification dot can hide the time unit. Prefer fully
            # decoded durations but a positive, same-card countdown still
            # establishes that the event is available.
            hours = int(amount[1]) * factor[amount[2]] if amount is not None and amount[2] in factor else 0.0
            results.append((x, min(0.96, y + 0.12), hours))
        return results

    def enter_activity_from_home(self, frame: np.ndarray) -> np.ndarray:
        """Navigate from the confirmed lobby to the timed difficulty-B event."""
        current = self.daily.normalize_to_home(frame)
        self.daily.tap_content(current, 0.590, 0.085)
        current = self.daily.wait_for_change(current, "进入战斗页面", threshold=0.025)
        for layer in range(4):
            tabs = self._battle_tabs(current)
            if len(tabs) == 3:
                break
            title = self._map_title(current)
            if self._event_title and title == self._event_title and self._activity_page_feature_state(current) in ACTIVITY_MAP_PAGES:
                return current
            if layer >= 3 or not self._return_from_battle_subpage(current, title):
                self.daily.capture("BUG-bonus-battle-menu-not-found")
                raise AutomationBlocked("未确认主线/活动/挑战入口或可识别的战斗子页返回控件")
            current = self.daily.wait_for_change(
                current, f"返回战斗分类（{layer + 1}/3）", threshold=0.020,
            )

        cards = self._timed_b_cards(current)
        if not cards:
            self.daily.tap_content(current, *tabs["活动"])
            self._paced_pause(1.0)
            current, cards = self._await_evidence(self._timed_b_cards, "难度 B 及同卡剩余时间", timeout=18.0)

        x, y, hours = max(cards, key=lambda item: (item[2], -item[1]))
        self.logger(f"BONUS：选择有剩余时间的难度 B 活动 x={x:.2f}, y={y:.2f}" + (f"，约 {hours:g} 小时" if hours else ""))
        self.daily.tap_content(current, x, y)
        entered, _ = self._await_evidence(self._activity_page_feature_state, "限时活动地图", timeout=24.0)
        title = self._map_title(entered)
        if self._event_title and title != self._event_title:
            self.daily.capture("BUG-bonus-activity-changed")
            raise AutomationBlocked(f"活动已改变或名称无法确认：预期 {self._event_title}，当前 {title or '未知'}")
        self._event_title = title
        self.logger(f"BONUS：进入活动 {title or '名称未读出'}")
        return entered

    def _wait(
        self,
        pages: set[BonusPage],
        label: str,
        timeout: float = 20.0,
    ) -> tuple[np.ndarray, BonusPage]:
        deadline = time.monotonic() + timeout
        closest = BonusPage.UNKNOWN
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            time.sleep(0.8)
            frame = self.adb.screenshot(self.serial)
            # Waiting for combat is latency-sensitive.  This direct path avoids
            # EasyOCR and feature matching for states that cannot be relevant
            # once the stable battle HUD is already visible.
            if BonusPage.BATTLE in pages and battle_hud_visible(frame):
                return frame, BonusPage.BATTLE
            closest = self.recognize(frame)
            if closest in pages:
                return frame, closest

        # A transition can finish on the timeout boundary.  Re-sample once
        # before recording a failure so the BUG capture cannot show a state
        # that the waiter never evaluated.
        self.adb.raise_if_cancelled()
        frame = self.adb.screenshot(self.serial)
        if BonusPage.BATTLE in pages and battle_hud_visible(frame):
            self.logger(f"BONUS：在“{label}”超时边界复核到战斗 HUD，继续执行")
            return frame, BonusPage.BATTLE
        closest = self.recognize(frame)
        if closest in pages:
            self.logger(f"BONUS：在“{label}”超时边界复核到 {closest.value}，继续执行")
            return frame, closest
        self.daily.capture(f"BUG-bonus-{label}")
        raise AutomationBlocked(f"BONUS 等待“{label}”超时，最接近状态：{closest.value}")

    def _paced_pause(self, seconds: float) -> None:
        """Wait between UI transitions while keeping manual stop responsive."""

        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            time.sleep(min(0.4, max(0.0, deadline - time.monotonic())))

    def _switch_activity_page(
        self,
        frame: np.ndarray,
        expected: set[BonusPage],
        label: str,
        *,
        left: bool = False,
    ) -> tuple[np.ndarray, BonusPage]:
        """Switch the activity map and verify the destination independently."""
        current = frame
        source = self._activity_page_feature_state(frame)
        if source in expected:
            return current, source
        for attempt in range(2):
            self._paced_pause(1.0)
            self.daily.tap_content(current, 0.421 if left else 0.585, 0.920)
            try:
                return self._await_evidence(
                    lambda candidate: page if (page := self._activity_page_feature_state(candidate)) in expected else None,
                    label,
                    timeout=9.0,
                )
            except AutomationBlocked:
                current = self.adb.screenshot(self.serial)
                current_page = self._activity_page_feature_state(current)
                if current_page in expected:
                    return current, current_page
                if attempt or current_page != source:
                    raise
        raise AssertionError("unreachable")

    def _leave_preparation(self, frame: np.ndarray) -> np.ndarray:
        self.daily.tap_content(frame, 0.045, 0.184)
        current, _ = self._await_evidence(self._activity_page_feature_state, "退出备战并返回活动地图")
        return current

    def _return_without_replenishing(self, frame: np.ndarray) -> np.ndarray:
        self.logger("BONUS：体力不足，退出备战并停止；不会补充或兑换体力")
        return self._leave_preparation(frame)

    def _tap_embedded_dialog_button(
        self,
        relative_path: str,
        button_point: tuple[float, float],
        label: str,
    ) -> np.ndarray:
        template = self.recognizer.load_reference(relative_path)
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            time.sleep(0.6)
            frame = self.adb.screenshot(self.serial)
            match = locate_feature_template(frame, template, ratio_test=0.72)
            if match is None or match.inliers < 18:
                continue
            x, y = match.template_point(*button_point, template.shape)
            bounds = content_bounds(frame)
            self.adb.tap(self.serial, bounds.x + x, bounds.y + y)
            return frame
        self.daily.capture(f"BUG-bonus-{label}-dialog")
        raise AutomationBlocked(f"未定位到 BONUS 的“{label}”弹窗")

    def _open_next_stage_or_bonus(
        self, frame: np.ndarray,
    ) -> tuple[np.ndarray, str | None, int, bool]:
        page = self._activity_page_feature_state(frame)
        self.logger(f"BONUS：当前活动地图 {page.value if page else '未知'}")
        if page in {BonusPage.ACTIVITY_FIRST, BonusPage.ACTIVITY_INCOMPLETE}:
            frame, page = self._switch_activity_page(
                frame, {BonusPage.ACTIVITY_SECOND, BonusPage.ACTIVITY_SECOND_LOCKED},
                "检查第二页 BONUS",
            )
        if page == BonusPage.ACTIVITY_SECOND_LOCKED:
            first, _ = self._switch_activity_page(
                frame, {BonusPage.ACTIVITY_FIRST, BonusPage.ACTIVITY_INCOMPLETE},
                "从未解锁第二页切回第一页", left=True,
            )
            return self._open_first_page_prerequisite(first)
        if page != BonusPage.ACTIVITY_SECOND:
            raise AutomationBlocked("未确认活动地图或 BONUS 卡片")

        current = frame
        candidates = self._bonus_stage_candidates(frame)
        # The map may become recognizable before it accepts input after settlement.
        # Retry the fixed card once, only after confirming page 2 again.
        candidates.append((ACTIVITY_BONUS_ANCHOR, "复核后的第二页 BONUS 固定位置"))
        for attempt, (target, evidence) in enumerate(candidates, start=1):
            self.logger(f"BONUS：使用{evidence}进入关卡")
            self.daily.tap_content(current, *target)
            try:
                ready, (_, cost, insufficient) = self._await_current_prep(None, "BONUS", capture_timeout=False)
            except AutomationBlocked:
                current = self.adb.screenshot(self.serial)
                on_second_page = self._activity_page_feature_state(current) == BonusPage.ACTIVITY_SECOND
                if on_second_page and attempt < len(candidates):
                    continue
                details = None if on_second_page else self._ready_details(current)
                if details is None or details[0] != "BONUS":
                    self.daily.capture("BUG-bonus-BONUS 备战页")
                    raise
                ready, (_, cost, insufficient) = current, details
            if insufficient:
                return self._return_without_replenishing(ready), None, cost, True
            return ready, "BONUS", cost, False
        raise AssertionError("unreachable")

    def _open_first_page_prerequisite(self, frame: np.ndarray) -> tuple[np.ndarray, str | None, int, bool]:
        target = self._first_page_prerequisite(frame)
        if target is None:
            frame, target = self._await_evidence(
                self._first_page_prerequisite, "首通水晶或有编号的未通关卡片", timeout=8.0,
            )
        number, x, evidence = target
        title = f"1-{number}"
        self.logger(f"BONUS 前置：通过{evidence}定位 {title}")
        self.daily.tap_content(frame, x, 0.475)
        ready, (_, cost, insufficient) = self._await_current_prep(None, title)
        if insufficient:
            return self._return_without_replenishing(ready), None, cost, True
        return ready, title, cost, False

    def _first_page_prerequisite(self, frame: np.ndarray) -> tuple[int, float, str] | None:
        crystal = self._first_page_crystal_stage(frame)
        if crystal is not None:
            number, x, inliers = crystal
            evidence = f"首通水晶（{inliers} 个几何内点）" if inliers else "首通水晶图标"
            return number, x, evidence

        cards = stage_card_centers(frame)
        for number, x in self._first_page_stage_centers(frame):
            if any(abs(x - card_x) < 0.02 and not cleared for card_x, _, cleared in cards):
                return number, x, "关卡编号及未通关卡框"
        return None

    def _first_page_crystal_stage(self, frame: np.ndarray) -> tuple[int, float, int | None] | None:
        """Map the sole first-clear crystal to one of the three stage anchors."""

        template = self.recognizer.load_reference(
            "classification/basicDailyTasks/体力消耗关卡/未通关关卡水晶图标特征.png"
        )
        match = locate_feature_template(frame, template, ratio_test=0.72)
        content = content_crop(frame)
        anchors = tuple(enumerate(_first_page_stage_anchors(content), start=1))
        if match is not None and match.inliers >= 18:
            crystal_x = float(match.corners[:, 0].mean()) / content.shape[1]
            stage_number, anchor = min(anchors, key=lambda item: abs(item[1] - crystal_x))
            if -0.075 <= crystal_x - anchor <= 0.015:
                return stage_number, anchor, match.inliers

        # The small crystal may have too few ORB inliers at native 1080p.
        # Match its shape in each card region before treating gold background
        # pixels as evidence that the card itself has already been cleared.
        height, width = content.shape[:2]
        scores = []
        for number, anchor in anchors:
            region = content[
                round(0.35 * height) : round(0.65 * height),
                round((anchor - 0.10) * width) : round((anchor + 0.08) * width),
            ]
            score = max(
                float(cv2.matchTemplate(
                    region,
                    cv2.resize(template, None, fx=factor * width / 1920, fy=factor * width / 1920),
                    cv2.TM_CCOEFF_NORMED,
                ).max())
                for factor in (0.8, 1.0, 1.2, 1.4)
            )
            scores.append((score, number, anchor))
        best, second, _ = sorted(scores, reverse=True)
        if best[0] >= 0.68 and best[0] - second[0] >= 0.08:
            return best[1], best[2], None
        return None

    @staticmethod
    def _first_page_stage_centers(frame: np.ndarray) -> list[tuple[int, float]]:
        """Return visible page-one stage numbers using their OCR label positions.

        Event artwork changes every cycle, so bright/white image regions are
        not reliable card evidence.  Labels occupy three stable horizontal
        anchors.  Some fonts make ``1-1`` appear to OCR as a standalone ``1``;
        its anchor still identifies the stage unambiguously.
        """

        content = content_crop(frame)
        height, width = content.shape[:2]
        anchors = tuple(enumerate(_first_page_stage_anchors(content), start=1))
        found: dict[int, float] = {}
        for box, text, confidence in _get_ocr().readtext(content, detail=1):
            if confidence < 0.18:
                continue
            compact = re.sub(r"\s+", "", str(text)).replace("—", "-").replace("–", "-")
            if not re.fullmatch(r"1(?:[-_/]?[123])?", compact):
                continue
            cx = sum(point[0] for point in box) / max(1, len(box)) / width
            cy = sum(point[1] for point in box) / max(1, len(box)) / height
            if not (0.25 <= cy <= 0.62 and 0.10 <= cx <= 0.90):
                continue
            stage_number, anchor = min(anchors, key=lambda item: abs(item[1] - cx))
            if abs(anchor - cx) <= 0.13:
                found[stage_number] = anchor
        return sorted(found.items())

    def _select_backup_and_start(self, ready: np.ndarray) -> np.ndarray:
        self.daily.tap_content(ready, 0.585, 0.900)
        friends, _ = self._wait({BonusPage.FRIEND_SELECT}, "好友选择页")
        # The list persists its previous scroll position.  Pull it to the top
        # before locating the actual backup card; a fixed first-row click can
        # otherwise select a stranger and produce a post-battle friend prompt.
        self.logger("BONUS 助战：将好友列表拉回顶部")
        current = friends
        for _ in range(3):
            bounds = content_bounds(current)
            start = bounds.point(0.72, 0.30)
            end = bounds.point(0.72, 0.82)
            self.adb.swipe(self.serial, start[0], start[1], end[0], end[1], 650)
            self._paced_pause(0.8)
            current = self.adb.screenshot(self.serial)

        visible, _, assist_rows = self._friend_select_evidence(current)
        if not visible:
            self.daily.capture("BUG-bonus-friend-list-top-evidence-missing")
            raise AutomationBlocked(
                "好友列表已拉回顶部并找到备用装备，但未验证排序及至少3个助战卡片奖励条目"
            )
        items = _ocr_region(current, (0.19, 0.268, 0.495, 0.400))
        label = next((item for item in items if "备用装备" in item[0] and item[1] >= 0.28), None)
        if label is None:
            self.daily.capture("BUG-bonus-backup-assist-not-found")
            raise AutomationBlocked("好友列表已拉回顶部，但未读到首行左侧「备用装备」卡片")
        self.logger(f"BONUS 助战：已确认首行备用装备及 {assist_rows} 个友情点条目")
        self._paced_pause(1.0)

        def ready_to_start(candidate: np.ndarray):
            bonus = _ocr_region(candidate, (0.35, 0.51, 0.68, 0.62))
            if not any("备用装备" in item[0] for item in bonus):
                return None
            return next((
                (x, y) for text, score, x, y in _ocr_region(candidate, (0.51, 0.86, 0.88, 0.98))
                if "开战" in text and score >= 0.25
            ), None)

        self.daily.tap_content(current, label[2], label[3])
        confirm, start = self._await_evidence(ready_to_start, "备用装备与开战确认")
        self.daily.tap_content(confirm, *start)
        return self._wait_for_battle_entry()

    def _wait_for_battle_entry(self) -> np.ndarray:
        battle, _ = self._wait({BonusPage.BATTLE}, "进入战斗", timeout=30.0)
        return battle

    def _observe_combat(self, _cycle: int) -> CombatObservation:
        frame = self.adb.screenshot(self.serial)
        # On HUD loss release the current inputs before running OCR against
        # the death or settlement screen.
        return CombatObservation.CONTINUE if battle_hud_visible(frame) else CombatObservation.STOP

    def _wait_for_combat_settlement(self, timeout: float = 12.0) -> tuple[np.ndarray, BonusPage]:
        """Wait without sending input while the victory animation settles."""

        deadline = time.monotonic() + timeout
        frame = self.adb.screenshot(self.serial)
        page = self.recognize(frame)
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            if page in {BonusPage.RESULT, BonusPage.DEATH}:
                return frame, page
            time.sleep(1.0)
            frame = self.adb.screenshot(self.serial)
            page = self.recognize(frame)
        return frame, page

    def _tap_result_control(self, frame: np.ndarray, x: float, y: float, label: str) -> None:
        """Use deliberately slow clicks on the settlement screen.

        The clear animation and network reconnect overlay can briefly overlap
        the final controls.  A pre/post delay prevents a click intended for
        settlement from leaking through to the activity page underneath.
        """

        self.logger(f"BONUS 结算：等待界面稳定后点击{label}")
        time.sleep(1.0)
        self.daily.tap_content(frame, x, y)
        time.sleep(1.0)
        # Final confirmation can be followed by a friend-request prompt if a
        # non-backup assistant was selected in a previous/manual run.  Treat
        # it as a modal overlay and choose the safe bottom "返回" action.
        if abs(x - 0.675) < 0.03 and abs(y - 0.860) < 0.03:
            self._dismiss_friend_request_prompt_if_present()

    def _dismiss_friend_request_prompt_if_present(self) -> None:
        self._paced_pause(1.0)
        frame = self.adb.screenshot(self.serial)
        text = "".join(
            "".join(str(item).split())
            for item in _get_ocr().readtext(content_crop(frame), detail=0)
        )
        if "加为好友" not in text or "返回" not in text:
            return
        self.logger("BONUS 结算：检测到非好友助战邀请弹窗，点击返回关闭")
        self.daily.tap_content(frame, 0.500, 0.885)
        self._paced_pause(2.0)

    def _wait_first_clear_reward_animation(self, label: str) -> None:
        """Leave room for the non-interactive first-clear crystal animation."""

        self.logger(f"BONUS：{label}通关后预留 5 秒首次通关水晶动画缓冲")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            self.adb.raise_if_cancelled()
            time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))

    def _run_combat_with_one_restart(self) -> tuple[np.ndarray, bool]:
        for attempt in range(1, 3):
            result = CombatController(
                self.adb,
                self.serial,
                logger=self.logger,
            ).run(self._observe_combat)
            settled = self.adb.screenshot(self.serial)
            page = self.recognize(settled)
            if result.observation == CombatObservation.STOP:
                self.logger("BONUS：检测到战斗 HUD 消失；停止全部按键并等待最终结算")
                settled, page = self._wait_for_combat_settlement()
                if page == BonusPage.UNKNOWN and self._result_controls_visible(settled):
                    page = BonusPage.RESULT
            if page == BonusPage.RESULT:
                return settled, True
            if page != BonusPage.DEATH:
                self.daily.capture("BUG-bonus-combat-unknown")
                raise AutomationBlocked(f"BONUS 战斗离开正常 HUD，当前状态：{page.value}")
            if attempt == 1:
                self.logger("BONUS：首次死亡，确认重新开始")
                self.daily.tap_content(settled, 0.900, 0.890)
                self._tap_embedded_dialog_button(
                    "classification/basicDailyTasks/体力消耗关卡/点击重新开始后会弹出的重新开始弹窗提示.png",
                    (0.280, 0.865),
                    "重新开始确认",
                )
                self._wait({BonusPage.BATTLE}, "重新开始后的战斗", timeout=30.0)
                continue

            self.logger("BONUS：同一关连续失败2次，退出并停止体力任务")
            self.daily.tap_content(settled, 0.410, 0.890)
            self._tap_embedded_dialog_button(
                "classification/basicDailyTasks/体力消耗关卡/死亡状态下点击返回按钮会弹出的退出关卡弹窗提示.png",
                (0.280, 0.865),
                "退出关卡确认",
            )
            frame, _ = self._wait(
                {BonusPage.ACTIVITY_FIRST, BonusPage.ACTIVITY_SECOND, BonusPage.ACTIVITY_INCOMPLETE},
                "失败后返回活动页",
            )
            return frame, False
        raise AssertionError("unreachable")

    def run(self, activity_frame: np.ndarray, *, target_runs: int | None = None) -> BonusRunResult:
        """Clear prerequisites and the requested number of BONUS stages on the map."""
        goal = self.max_successful_runs if target_runs is None else target_runs
        if not 1 <= goal <= self.max_successful_runs:
            raise ValueError("BONUS 场数必须在本轮允许范围内")
        successful = 0
        spent = 0
        prerequisite_runs = 0
        current = activity_frame
        settled_stage = None

        while successful < goal:
            ready, title, cost, insufficient = self._open_next_stage_or_bonus(current)
            if insufficient:
                return BonusRunResult(successful, spent, stopped_for_stamina=True, settled_stage=settled_stage)
            if title is None:
                raise AutomationBlocked("活动关卡备战页缺少关卡编号")
            ready, (_, cost, insufficient) = self._ensure_loadout(ready, title)
            if insufficient:
                self._return_without_replenishing(ready)
                return BonusRunResult(successful, spent, stopped_for_stamina=True, settled_stage=settled_stage)

            is_bonus = title == "BONUS"
            if is_bonus:
                ready, cost, insufficient, no_ticket = self._apply_double_ticket(ready, cost)
                if insufficient or no_ticket:
                    return BonusRunResult(
                        successful, spent, stopped_for_stamina=insufficient,
                        stopped_for_ticket=no_ticket, settled_stage=settled_stage,
                    )

            self.logger(f"BONUS：{title} 备战显示消耗 {cost} 体力")
            self._select_backup_and_start(ready)
            result, success = self._run_combat_with_one_restart()
            if not success:
                return BonusRunResult(successful, spent, failed_in_combat=True, settled_stage=settled_stage)
            if not is_bonus or not self._bonus_clear_seen:
                self._wait_first_clear_reward_animation(title)
            if is_bonus:
                self._bonus_clear_seen = True
                successful += 1
            else:
                prerequisite_runs += 1

            # Result and map are observed separately; neither HUD disappearance
            # nor sending the confirm tap itself proves a settled clear.
            result, _ = self._await_evidence(self._result_controls_visible, f"{title} 结算控件")
            self._tap_result_control(result, 0.675, 0.860, "确认并返回活动页")
            current, page = self._await_evidence(self._activity_page_feature_state, f"{title} 结算后活动页", timeout=35.0)
            spent += cost
            settled_stage = title
            self.logger(f"BONUS：{title} 已结算，备战成本 {cost}，当前 {page.value}")
            if prerequisite_runs >= 3 and not is_bonus:
                if page != BonusPage.ACTIVITY_SECOND:
                    current, page = self._switch_activity_page(
                        current, {BonusPage.ACTIVITY_SECOND, BonusPage.ACTIVITY_SECOND_LOCKED},
                        "核对前置关完成后的 BONUS",
                    )
                if page != BonusPage.ACTIVITY_SECOND:
                    raise AutomationBlocked("前置关已完成三次，仍未确认 BONUS 解锁")

        return BonusRunResult(successful, spent, settled_stage=settled_stage)
