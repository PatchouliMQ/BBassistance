"""In-game reward-code redemption, independent of Presence tasks."""

import re
from string import ascii_letters, digits

import cv2
import numpy as np

from .daily import AutomationBlocked, DailyTaskId, TaskStatus, _get_ocr
from .redemption_settings import normalize_redemption_code
from .screen import content_crop


_ALREADY_REDEEMED = "该账号已兑换过此奖励"
_WEEKLY_MAIL_TITLE = "本周福利水晶兑换码"
_INBOX_HEADER = (.48, .155, .985, .245)


def redemption_result(message: str) -> tuple[TaskStatus, str] | None:
    for labels, detail in (
        (("过期", "失效"), "兑换码已过期或失效"),
        (("无效", "错误", "不存在", "不正确", "不合法"), "兑换码无效"),
        (("未到", "未开始", "稍后", "失败", "频繁", "不满足"), "游戏暂未接受兑换码"),
    ):
        if any(label in message for label in labels):
            return TaskStatus.SKIPPED, detail
    if any(word in message for word in ("兑换成功", "奖励已发放", "奖励已发送")):
        return TaskStatus.COMPLETED, "游戏确认兑换成功"
    if re.search(r"(?:已(?:经)?(?:兑换|领取|(?:被)?使用)|重复兑换|不可重复)", message):
        return TaskStatus.COMPLETED, _ALREADY_REDEEMED
    return None


def _redemption_input_matches(frame, code: str) -> bool:
    content = content_crop(frame)
    height, width = content.shape[:2]
    region = content[round(.925 * height):round(.987 * height), round(.005 * width):round(.70 * width)]
    read = _get_ocr().readtext
    options = dict(allowlist=ascii_letters + digits, detail=0)
    if read(region, **options) == [code]:
        return True

    # Thinning the dark strokes gives OCR a clearer gap on digit 6, which
    # EasyOCR can otherwise read as G in the native input bar.
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    if height != 1080:
        scale = 1080 / height
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    thinner = cv2.dilate(gray, np.ones((2, 2), dtype=np.uint8))
    return read(thinner, **options) == [code]


def _weekly_mail_position(frame):
    content = content_crop(frame)
    height, width = content.shape[:2]
    left, top = round(.24 * width), round(.258 * height)
    region = content[top:round(.95 * height), left:round(.83 * width)]
    candidates = []
    for box, value, _ in _get_ocr().readtext(region, detail=1):
        if "".join(value.split()) == _WEEKLY_MAIL_TITLE:
            x = (left + sum(point[0] for point in box) / 4) / width
            y = (top + sum(point[1] for point in box) / 4) / height
            candidates.append((x, y))
    return min(candidates, key=lambda point: point[1], default=None)


def collect_weekly_reward_mail(automation, frame, *, already_redeemed=False):
    """Open only the weekly code mail. The game claims its attachment on open."""
    read = automation._quick_battle_text
    automation.tap_content(frame, .865, .08)
    menu = automation.wait_for_state(
        lambda candidate: "我的消息" in read(candidate, (.43, .42, .62, .54)),
        "社交菜单中的我的消息", timeout=12,
    )
    automation.tap_content(menu, .51, .48)

    def inbox_visible(candidate):
        header = read(candidate, _INBOX_HEADER)
        return sum(label in header for label in ("一键删除", "体力领取", "一键领取")) >= 2

    inbox = automation.wait_for_state(inbox_visible, "我的消息列表", timeout=12)
    position = _weekly_mail_position(inbox)
    if position is None and already_redeemed:
        # A claimed message can be deleted by the player.
        return inbox, False
    if position is None:
        def mail_visible(candidate):
            nonlocal position
            if not inbox_visible(candidate):
                return False
            position = _weekly_mail_position(candidate)
            return position is not None

        inbox = automation.wait_for_state(mail_visible, "本周福利水晶兑换码邮件", timeout=12)

    automation.tap_content(inbox, *position)

    def mail_claimed(candidate):
        receipt = "成功领取奖励" in read(candidate, (.15, .605, .31, .665))
        # Reopening a claimed mail shows its title and Delete, but no receipt.
        previously_claimed = already_redeemed and "删除" in read(candidate, (.42, .86, .58, .925))
        if not (receipt or previously_claimed):
            return False
        if _WEEKLY_MAIL_TITLE not in read(candidate, (.15, .345, .46, .407)):
            return False
        content = content_crop(candidate)
        height, width = content.shape[:2]
        sender = content[round(.225 * height):round(.305 * height), round(.42 * width):round(.58 * width)]
        names = _get_ocr().readtext(sender, allowlist=ascii_letters, detail=0)
        return any(name.casefold() == "mihoyo" for name in names)

    settled = automation.wait_for_state(mail_claimed, "兑换邮件奖励已领取", timeout=15)
    automation.capture("redemption-mail-claimed", frame=settled)
    return settled, True


def redeem_reward(automation, frame, value: str):
    code = normalize_redemption_code(value)
    if not code:
        raise ValueError("请先填写兑换码")
    task = DailyTaskId.REDEMPTION
    read = automation._quick_battle_text

    def redemption_page(candidate):
        headings = read(candidate, (.10, .22, .90, .35))
        return "实物兑换" in headings and "兑换码兑换" in headings

    def editor_visible(candidate):
        return "确定" in read(candidate, (.92, .90, .99, .995)) and redemption_page(candidate)

    automation.report.mark(task, TaskStatus.IN_PROGRESS, "正在核对奖励兑换页面")
    def other_menu(candidate):
        entry = read(candidate, (.73, .68, .86, .78))
        return "奖励兑换" in entry or (
            "兑换" in entry and "用户中心" in read(candidate, (.73, .53, .86, .63))
        )

    page = frame
    if not redemption_page(page):
        home = frame if automation.is_lobby(frame) else automation.normalize_to_home(frame)
        automation.tap_content(home, .95, .08)
        try:
            menu = automation.wait_for_state(other_menu, "其他菜单与奖励兑换入口", timeout=15)
        except AutomationBlocked:
            current = automation.adb.screenshot(automation.serial)
            if not automation.is_lobby(current):
                raise
            automation.logger("奖励兑换：点击后仍在大厅，重新进入其他菜单")
            automation.tap_content(current, .95, .08)
            menu = automation.wait_for_state(other_menu, "其他菜单与奖励兑换入口", timeout=15)
        automation.tap_content(menu, .77, .73)
        page = automation.wait_for_state(redemption_page, "兑换码兑换页面", timeout=15)
    if not editor_visible(page):
        automation.tap_content(page, .67, .795)
        automation.wait_for_state(editor_visible, "兑换码编辑栏", timeout=10)
    automation.adb.keyevent(automation.serial, 123)  # Move to the end before clearing a previous value.
    for _ in range(max(len(code), 16)):
        automation.adb.keyevent(automation.serial, 67)
    automation.adb.input_alphanumeric(automation.serial, code)

    editor = automation.wait_for_state(
        lambda candidate: _redemption_input_matches(candidate, code), "已输入的兑换码", timeout=8,
    )
    automation.tap_content(editor, .95, .947)
    ready = automation.wait_for_state(
        lambda candidate: not editor_visible(candidate) and redemption_page(candidate),
        "兑换码编辑已确认", timeout=8,
    )
    automation.tap_content(ready, .825, .791)
    result = None
    overlay = False
    dialog = ""

    def finished(candidate):
        nonlocal result, overlay, dialog
        dialog = read(candidate, (.55, .665, .90, .75))
        result = redemption_result(dialog)
        if result is not None:
            return True
        dialog = read(candidate, (.28, .235, .72, .73))
        result = redemption_result(dialog)
        if result is None and "获得奖励" in dialog and ("水晶" in dialog or "100" in dialog):
            result = (TaskStatus.COMPLETED, "已获得兑换奖励")
        overlay = result is not None
        return overlay

    try:
        settled = automation.wait_for_state(finished, "奖励兑换结果", timeout=18)
    except AutomationBlocked as exc:
        automation.report.mark(task, TaskStatus.BLOCKED, "已提交一次，游戏未返回可核实结果")
        raise AutomationBlocked("已提交一次兑换，未确认游戏结果，请在游戏中查看") from exc
    if overlay:
        confirm = read(settled, (.40, .56, .61, .79))
        if any(label in confirm for label in ("好滴", "好的")):
            automation.tap_content(settled, .50, .618)
        elif "确定" in confirm:
            automation.tap_content(settled, .50, .73)
        elif "点击空白" in dialog:
            automation.tap_content(settled, .94, .86)
        settled = automation.wait_for_state(
            lambda candidate: redemption_page(candidate) and redemption_result(
                read(candidate, (.28, .235, .72, .73)),
            ) is None,
            "关闭兑换结果", timeout=10,
        )
    status, detail = result
    already_redeemed = detail == _ALREADY_REDEEMED
    mailed = any(word in dialog for word in ("我的消息", "查收", "邮箱"))
    if status == TaskStatus.COMPLETED and (mailed or already_redeemed):
        settled, claimed = collect_weekly_reward_mail(automation, settled, already_redeemed=already_redeemed)
        if claimed:
            detail = "本周兑换邮件已确认领取"
        else:
            detail = "游戏确认已兑换，未发现本周兑换邮件"
    automation.report.mark(task, status, detail)
    automation.logger(f"奖励兑换：{detail}")
    return automation.return_home_via_top_nav(settled, "奖励兑换后返回大厅")
