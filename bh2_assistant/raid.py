"""精神同调 map recognition and account contribution checks."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
import re
import time

import cv2
import numpy as np

from .bonus import BonusAutomation, _ocr_region, _compact
from .raid_combat import RAID_TAIL_WAIT_DEFAULT, RaidCombatController, raid_battle_hud_visible
from .daily import AutomationBlocked
from .screen import content_crop, content_bounds


@dataclass(frozen=True)
class RaidNode:
    number: int
    x: float
    y: float
    opened: bool | None
    shared_complete: bool = False


# Portrait centers measured relative to the game content, not the emulator window.
SEVEN_STAGE_CENTERS = (
    (.176, .402), (.297, .256), (.311, .508), (.446, .619),
    (.562, .456), (.684, .312), (.818, .414),
)
# The three regular stages reuse alternating seven-stage slots. The boss is
# above the middle regular stage, and has its own marker even when locked.
THREE_STAGE_CENTERS = (
    SEVEN_STAGE_CENTERS[1], SEVEN_STAGE_CENTERS[3], SEVEN_STAGE_CENTERS[5], (.429, .356),
)
_THREE_STAGE_REUSED_SLOTS = {2, 4, 6}


def _white_raid_frames(hsv):
    h, w = hsv.shape[:2]
    mask = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 210)).astype('uint8') * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if not (.070 < cw/w < .105 and .14 < ch/h < .24 and .16 < y/h < .65):
            continue
        inner = hsv[y+round(ch*.14):y+round(ch*.70), x+round(cw*.14):x+round(cw*.86)]
        saturation = float(inner[:, :, 1].mean())
        opened = None if 45 <= saturation <= 65 else saturation > 65
        found.append(((x+cw/2)/w, (y+ch*.43)/h, opened))
    return found


def _has_gold_frame(hsv, x: float, y: float) -> bool:
    """Read the square gold border, avoiding the crown and background tile."""
    height, width = hsv.shape[:2]

    def gold_fraction(left, top, right, bottom):
        x1, x2 = (round(width * (x + offset / 1920)) for offset in (left, right))
        y1, y2 = (round(height * (y + offset / 1080)) for offset in (top, bottom))
        band = hsv[y1:y2, x1:x2]
        return cv2.inRange(band, (13, 65, 190), (41, 255, 255)).mean() / 255

    return (
        gold_fraction(-82, -75, -72, 70) > .45
        and gold_fraction(72, -75, 82, 70) > .45
        and gold_fraction(-8, 83, 8, 101) > .45
        and (
            gold_fraction(-70, 72, 70, 82) > .35
            or gold_fraction(-70, -84, 70, -73) > .35
        )
    )


def _has_silver_frame(hsv, x: float, y: float) -> bool:
    """Confirm the silver crown and both sides of the wreath in a fixed slot."""
    height, width = hsv.shape[:2]
    left, right = (round(width * (x + offset / 1920)) for offset in (-140, 140))
    top, bottom = (round(height * (y + offset / 1080)) for offset in (-152, 105))
    region = hsv[top:bottom, left:right]
    if not region.size:
        return False
    mask = cv2.inRange(region, (0, 0, 211), (179, 44, 255))
    mask = cv2.resize(mask, (280, 257), interpolation=cv2.INTER_NEAREST)

    # The crown sits above the portrait and the wreath extends past both
    # edges of the ordinary white frame. The uppermost tip may be obscured.
    crown = mask[26:61, 113:167]
    left_leaves = mask[71:142, 18:47]
    right_leaves = mask[71:142, 233:262]
    if crown.mean() / 255 < .45 or min(left_leaves.mean(), right_leaves.mean()) / 255 < .20:
        return False

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        frame_left, _, frame_width, frame_height = cv2.boundingRect(contour)
        if 221 <= frame_width <= 280 and 184 <= frame_height <= 250 and abs(frame_left + frame_width / 2 - 140) <= 24:
            return True
    return False


def _nodes_at_centers(hsv, white_frames, centers):
    nodes = []
    anchors = set()
    for number, (x, y) in enumerate(centers, start=1):
        if _has_gold_frame(hsv, x, y) or _has_silver_frame(hsv, x, y):
            anchors.add(number)
            nodes.append(RaidNode(number, x, y, True, shared_complete=True))
            continue
        nearby = [
            opened for px, py, opened in white_frames
            if abs(px - x) < .028 and abs(py - y) < .048
        ]
        if len(nearby) == 1:
            anchors.add(number)
        opened = nearby[0] if len(nearby) == 1 else None
        if len(nearby) == 1 and opened is None and _progress_visible(hsv, x, y):
            opened = True
        nodes.append(RaidNode(number, x, y, opened))
    return tuple(nodes), anchors


def _progress_visible(hsv: np.ndarray, cx: float, cy: float) -> bool:
    """Recognize the vertical synchronization meter beside a portrait."""
    height, width = hsv.shape[:2]
    left, right = round(width * (cx + .045)), round(width * (cx + .069))
    top, bottom = round(height * (cy - .088)), round(height * (cy + .093))
    meter_area = hsv[top:bottom, left:right]
    white = cv2.inRange(meter_area, (0, 0, 182), (179, 65, 255))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (
            .052 <= (left + x + w / 2) / width - cx <= .063
            and -.085 <= (top + y) / height - cy <= -.065
            and .006 <= w / width <= .014
            and .140 <= h / height <= .175
        ):
            continue
        meter = white[y:y + h, x:x + w]
        edge_width = max(1, round(w / 4))
        if min(meter[:, :edge_width].mean(), meter[:, -edge_width:].mean()) >= .60 * 255:
            return True
    return False


def raid_nodes(frame) -> tuple[RaidNode, ...]:
    """Preserve fixed slot numbers even when some portrait frames are missing."""
    hsv = cv2.cvtColor(content_crop(frame), cv2.COLOR_BGR2HSV)
    white_frames = _white_raid_frames(hsv)
    nodes, anchors = _nodes_at_centers(hsv, white_frames, SEVEN_STAGE_CENTERS)
    if len(anchors) >= 5:
        return nodes
    if anchors <= _THREE_STAGE_REUSED_SLOTS:
        short_nodes, short_anchors = _nodes_at_centers(hsv, white_frames, THREE_STAGE_CENTERS)
        if 4 in short_anchors and len(short_anchors) >= 3:
            boss = short_nodes[-1]
            if boss.opened is not True and _progress_visible(hsv, boss.x, boss.y):
                return (*short_nodes[:-1], replace(boss, opened=True))
            return short_nodes
    if len(white_frames) == 4 and len(anchors) < 4:
        # Surface unidentified four-marker layouts without permitting actions.
        return tuple(RaidNode(i, *marker) for i, marker in enumerate(sorted(white_frames), 1))
    return ()


def is_three_stage_raid(nodes: tuple[RaidNode, ...]) -> bool:
    return tuple((node.x, node.y) for node in nodes) == THREE_STAGE_CENTERS


def active_batch(nodes: tuple[RaidNode, ...]) -> tuple[int, ...]:
    if is_three_stage_raid(nodes):
        boss = nodes[-1]
        if boss.opened is None or any(node.opened is False for node in nodes[:-1]):
            raise AutomationBlocked("三关制团本的开放状态不明确")
        return (4,) if boss.opened else (1, 2, 3)
    if len(nodes) == 4:
        raise AutomationBlocked("识别到四个团本标记，但未确认三关制的关卡位置")
    if len(nodes) != 7:
        raise AutomationBlocked(f"未确认团本布局（识别到 {len(nodes)} 个关卡），停止")
    batches = [
        batch for unlocked, batch in ((3, (1, 2, 3)), (6, (4, 5, 6)), (7, (7,)))
        if all(node.opened is None or node.opened == (node.number <= unlocked) for node in nodes)
    ]
    if len(batches) == 1:
        return batches[0]
    opened = tuple(node.number for node in nodes if node.opened is True)
    raise AutomationBlocked(f"团本开放批次不明确：已确认开放 {opened}")


class RaidAutomation(BonusAutomation):
    LOADOUT_KEYWORDS = ("团本", "打团")
    EQUIPMENT = ((.497, .403, "普西芬妮黑宴"), (.665, .403, "愿望杯"),
                 (.665, .682, "萌诶萌诶Q"), (.785, .682, "双界的交织点/LILAC H"))

    @staticmethod
    def _friend_select_evidence(frame):
        # Raid assistants are guild members; there is no sorting control.
        items = _ocr_region(frame, (.18,.25,.90,.94))
        text = '|'.join(item[0] for item in items)
        count = sum('友情点' in item[0] for item in items)
        return ('备用装备' in text and count >= 2 and any(role in text for role in ('团长','元老','团员')), text, count)

    def words(self, frame, box):
        return self.daily._quick_battle_text(frame, box)

    def wait(self, check, label, timeout=60, *, skip_dialogue=False):
        if not skip_dialogue:
            return self._await_evidence(check, "团本：" + label, timeout=timeout)

        def check_after_dialogue(frame):
            current = self.handle_dialogue(frame)
            result = check(current)
            return (current, result) if result else None

        _, ready = self._await_evidence(check_after_dialogue, "团本：" + label, timeout=timeout)
        return ready

    def _wait_for_battle_entry(self) -> np.ndarray:
        frame, _ = self.wait(raid_battle_hud_visible, '进入战斗', timeout=30, skip_dialogue=True)
        return frame

    def map_visible(self, frame):
        # A preparation or settlement overlay still shows the map underneath.
        content = content_crop(frame)
        height, width = content.shape[:2]
        back = content[round(.89 * height):round(.96 * height), round(.90 * width):round(.98 * width)]
        hsv = cv2.cvtColor(back, cv2.COLOR_BGR2HSV)
        if cv2.inRange(hsv, (85, 110, 180), (110, 255, 255)).mean() / 255 < .25:
            return False
        return "精神同调" in self.words(frame, (.81, .17, .99, .28)) and bool(raid_nodes(frame))

    def preparation(self, frame):
        title = self.words(frame, (.47, .16, .70, .24))
        body = self.words(frame, (.47, .72, .90, .96))
        if "精神同调" not in title or "消耗体力" not in body:
            return None
        assist = bool(re.search(r"选择助战.{1,2}友", body))
        if "同步率完美地达到100%" in body and not assist:
            return "shared_complete"
        completed = "贡献了20%" in body and "同步率" in body and not assist
        short = "补充体力" in body or "体力不足" in body
        return "complete" if completed else "short" if short else "ready" if assist else None

    def enter(self, frame):
        frame = self.handle_dialogue(frame)
        if self.map_visible(frame):
            return frame
        home = self.daily.normalize_to_home(frame)
        self.daily.tap_content(home, .590, .085)
        current = self.daily.wait_for_change(home, "进入战斗页面", threshold=.025)
        for _ in range(4):
            tabs = self._battle_tabs(current)
            if len(tabs) == 3:
                break
            if not self._return_from_battle_subpage(current, self._map_title(current)):
                raise AutomationBlocked("团本：无法确认战斗分类入口")
            current = self.daily.wait_for_change(current, "返回战斗分类", threshold=.02)
        else:
            raise AutomationBlocked("团本：无法返回战斗分类")
        self.daily.tap_content(current, *tabs['活动'])
        self._paced_pause(1)
        current = self.adb.screenshot(self.serial)
        # Rewind only the right event list, then scan it in order.
        for _ in range(4):
            self.daily.swipe_content(current, (.80, .35), (.80, .83))
            self._paced_pause(.5)
            current = self.adb.screenshot(self.serial)
        for _ in range(10):
            card = next(((x, y) for t, s, x, y in _ocr_region(current, (.57, .18, .97, .92))
                         if '精神羁绊' in t and s >= .25), None)
            if card is None:
                template = self.daily._load_template(self.daily.reference_dir / 'extra-tuanben/spirit-bond-title.png', '精神羁绊标题')
                match = self.daily._locate_scaled_colour_template(current,template,(.57,.18,.97,.94))
                if match is not None and match[2] >= .88:
                    card = match[:2]
            if card:
                self.daily.tap_content(current, *card)
                break
            self.daily.swipe_content(current, (.80, .82), (.80, .40))
            self._paced_pause(.8)
            current = self.adb.screenshot(self.serial)
        else:
            raise AutomationBlocked("活动列表未找到精神羁绊")
        current, _ = self.wait(lambda f: '精神同调' in self.words(f, (.05, .63, .30, .77)), '精神羁绊子菜单')
        self.daily.tap_content(current, .16, .70)
        self._paced_pause(1)
        current = self.adb.screenshot(self.serial)
        region = content_crop(current)
        h,w = region.shape[:2]
        button = cv2.cvtColor(region[round(h*.86):round(h*.94),round(w*.80):round(w*.93)], cv2.COLOR_BGR2HSV)
        gold = ((button[:,:,0] >= 15) & (button[:,:,0] <= 40) & (button[:,:,1] > 140) & (button[:,:,2] > 170)).mean()
        if gold < .2 or '进入' not in self.words(current, (.80,.85,.94,.96)):
            raise AutomationBlocked("精神同调未开放或入口不可用，停止团本")
        self.daily.tap_content(current, .865, .90)
        current, _ = self.wait(self.map_visible, '关卡地图', skip_dialogue=True)
        return current

    def verify_equipment(self, overview):
        # The blue knob sits left on 原装 and right on 备用.
        def original(f):
            content = content_crop(f); h,w = content.shape[:2]
            roi = cv2.cvtColor(content[round(h*.925):round(h*.963),round(w*.835):round(w*.893)],cv2.COLOR_BGR2HSV)
            mask = (roi[:,:,0]>85)&(roi[:,:,0]<115)&(roi[:,:,1]>150)&(roi[:,:,2]>130)
            yy,xx = np.where(mask)
            return bool(len(xx)>20 and xx.mean()/roi.shape[1]<.50)
        if not original(overview):
            self.daily.tap_content(overview,.849,.945)
            overview,_ = self.wait(lambda f: self._overview_slot(f) and original(f), '切到原装')
        for index,(x,y,expected) in enumerate(self.EQUIPMENT):
            px,py = content_bounds(overview).point(x,y)
            self.adb.swipe(self.serial,px,py,px,py,1000)
            detail,_ = self.wait(lambda f: '详情' in self.words(f,(.01,.29,.14,.37)) and re.search(r'\d+/\d+', self.words(f,(.66,.20,.82,.29))), '装备详情')
            self.daily.capture('raid-equipment-'+expected)
            name = self.words(detail,(.25,.185,.61,.25))
            normalized = re.sub(r'[^\w\u4e00-\u9fff]', '', _compact(name))
            # Exact title-image corroboration handles OCR's 诶/埃 and Q/0
            # confusions without accepting arbitrary similar equipment names.
            title_name = ('clothes', 'weapon', 'badge', 'badge2-lilac')[index]
            template = self.daily._load_template(self.daily.reference_dir / f'extra-tuanben/equipment/{title_name}-title.png', '团本装备名称')
            title_scale = content_crop(detail).shape[1] / 1920
            title_match = self.daily._locate_scaled_colour_template(detail, template, (.25,.18,.47,.27), scales=(title_scale,title_scale))
            matches = normalized == expected or (title_match is not None and title_match[2] >= .94)
            if index == 3:
                matches = normalized.upper() in ("双界的交织点", "LILACH") or (title_match is not None and title_match[2] >= .94)
            self.logger(f"团本装备核验：{name}（要求 {expected}）")
            self.daily.tap_content(detail,.045,.225)
            overview,_ = self.wait(self._overview_slot,'返回装备总览')
            if not matches:
                raise AutomationBlocked(f"原装装备不符合团本要求：识别为「{name}」，要求「{expected}」，停止当前账号团本")
        return overview

    def prepare_loadout(self, frame):
        if not self._loadout_checked:
            self.daily.tap_content(frame,.894,.280)
            overview,slot = self.wait(self._overview_slot,'装备总览')
            self.LOADOUT_KEYWORDS = ("全自动",)
            try:
                overview = self.select_loadout_from_overview(overview,slot)
                self.full_auto = self._last_selected_loadout is not None
            finally:
                self.LOADOUT_KEYWORDS = ("团本", "打团")
            if not self.full_auto:
                self.logger("团本：完整扫描未找到全自动套，查找团本/打团保底套")
                overview = self.select_loadout_from_overview(overview,self._overview_slot(overview),required=True)
                overview = self.verify_equipment(overview)
            else:
                self.logger("团本：已确认全自动套，采用等待及单次左转模式")
            self.daily.tap_content(overview,.049,.202)
            frame,_ = self.wait(self.preparation, '返回团本备战', skip_dialogue=True)
            self._loadout_checked=True
        return frame

    @staticmethod
    def _stage_label(stage_count, number):
        if stage_count == 4:
            return '3-首领' if number == 4 else f'3-{number}'
        return f'{stage_count}-{number}'

    def run(self, frame, *, max_stage_attempts=40, tail_wait_seconds=RAID_TAIL_WAIT_DEFAULT):
        current=self.enter(frame)
        completed = set()
        shared_complete = set()
        logged_unknown = set()
        attempts={}
        stage_count = None
        while True:
            self.adb.raise_if_cancelled()
            nodes=raid_nodes(current)
            batch=active_batch(nodes)
            if stage_count is None:
                stage_count = len(nodes)
                layout = "三关加首领" if stage_count == 4 else f"{stage_count} 关制"
                self.logger(f"团本：已识别{layout}地图")
            elif len(nodes) != stage_count:
                raise AutomationBlocked("返回团本地图后关卡布局发生变化，停止本轮")
            for node in nodes:
                if node.number in batch and node.shared_complete and node.number not in shared_complete:
                    shared_complete.add(node.number)
                    stage = self._stage_label(stage_count, node.number)
                    self.logger(f"团本：{stage} 已识别通关花环，社团同步率已达 100%，跳过")
            resolved = completed | shared_complete
            pending = [nodes[number - 1] for number in batch if number not in resolved]
            unknown = [node.number for node in pending if node.opened is None]
            for number in unknown:
                if number not in logged_unknown:
                    logged_unknown.add(number)
                    stage = self._stage_label(stage_count, number)
                    self.logger(f"团本：{stage} 外框未确认，继续检查后续固定位置")
            remaining = [node for node in pending if node.opened is True]
            if not remaining:
                if unknown:
                    self.daily.capture("BUG-raid-unconfirmed-nodes")
                    missing = "、".join(self._stage_label(stage_count, number) for number in unknown)
                    raise AutomationBlocked(f"其余可确认关卡已处理，仍未确认 {missing} 的状态")
                if any(number in shared_complete for number in batch):
                    return f"当前开放批次 {batch} 已处理，各关达到个人贡献上限或社团同步率 100%"
                return f"当前开放批次 {batch} 的账号贡献已达到上限"
            node = remaining[0]
            number = node.number
            stage = self._stage_label(stage_count, number)
            self.logger(f"团本：检查 {stage}，当前开放批次 {batch}")
            self.daily.tap_content(current,node.x,node.y)
            ready, status = self.wait(self.preparation, f'{stage} 备战', skip_dialogue=True)
            if status in ('complete', 'shared_complete'):
                if status == 'shared_complete':
                    shared_complete.add(number)
                    self.logger(f"团本：{stage} 备战页确认社团同步率已达 100%")
                else:
                    completed.add(number)
                label = 'shared-complete' if status == 'shared_complete' else 'contribution-complete'
                self.daily.capture(f'raid-{stage}-{label}')
                self.daily.tap_content(ready,.044,.192)
                current, _ = self.wait(self.map_visible, '返回地图并重新检查开放批次', skip_dialogue=True)
                continue
            if status=='short':
                raise AutomationBlocked(f"{stage} 体力不足，停止后续团本")
            ready=self.prepare_loadout(ready)
            if self.preparation(ready) != 'ready':
                raise AutomationBlocked(f"{stage} 装备核验后不再处于可挑战状态，停止团本")
            attempts[number]=attempts.get(number,0)+1
            if attempts[number]>max_stage_attempts:
                raise AutomationBlocked(f"{stage} 连续 {max_stage_attempts} 次仍未确认贡献上限，停止检查")
            battle=self._select_backup_and_start(ready)
            RaidCombatController(self.daily, dialogue=self.handle_dialogue, full_auto=self.full_auto).run(
                battle, tail_wait_seconds=tail_wait_seconds,
            )
            current=self.finish_battle(number, stage_count=stage_count)

    @cached_property
    def _story_skip_template(self):
        return self.daily._load_template(
            self.daily.reference_dir / 'extra-tuanben/equipment/story-skip.png', '剧情跳过',
        )

    def story_skip_visible(self, frame):
        scale = content_crop(frame).shape[1] / 1920
        match = self.daily._locate_scaled_colour_template(
            frame, self._story_skip_template, (.84, .055, .97, .16), scales=(scale, scale),
        )
        return match is not None and match[2] >= .94

    def story_confirmation_visible(self, frame):
        # Check the blue confirmation button before running OCR on a combat frame.
        content = content_crop(frame)
        height, width = content.shape[:2]
        button = content[round(.575 * height):round(.645 * height), round(.32 * width):round(.47 * width)]
        hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
        if cv2.inRange(hsv, (72, 100, 150), (106, 255, 255)).mean() / 255 < .45:
            return False
        prompt = self.words(frame, (.38, .31, .62, .39))
        return '跳过' in prompt and '剧情' in prompt

    def handle_dialogue(self, frame):
        """Skip only evidenced story overlays; preserve the caller combat phase."""
        for _ in range(8):
            self.adb.raise_if_cancelled()
            if self.story_confirmation_visible(frame):
                self.daily.tap_content(frame, .402, .610)
                self.logger('团本：确认跳过剧情')
            elif self.story_skip_visible(frame):
                self.daily.tap_content(frame, .905, .108)
                self.logger('团本：检测到剧情，点击跳过')
            else:
                return frame
            self._paced_pause(1)
            frame = self.adb.screenshot(self.serial)
        raise AutomationBlocked('团本剧情跳过后仍未关闭，停止输入')

    def defeat_screen(self, frame):
        revive = self.words(frame, (.30, .035, .70, .275))
        if '救救我' in revive and '水晶' in revive and '复活' in revive:
            return 'revive_offer'
        exit_prompt = self.words(frame, (.30, .295, .70, .56))
        if '退出关卡' in exit_prompt and ('要退出吗' in exit_prompt or '都将失去' in exit_prompt):
            return 'exit_confirmation'
        return None

    def exit_after_defeat(self, frame, state):
        """Confirm the exit from a defeated raid attempt."""
        def button(candidate, expected_state, text, bounds):
            if self.defeat_screen(candidate) != expected_state:
                return None
            matches = [(x, y) for word, score, x, y in _ocr_region(candidate, bounds)
                       if word == text and score >= .50]
            return matches[0] if len(matches) == 1 else None

        if state == 'revive_offer':
            def return_button(candidate):
                return button(candidate, 'revive_offer', '返回', (.54, .83, .72, .95))

            point = return_button(frame)
            if point is None:
                frame, point = self.wait(return_button, '死亡页右侧返回')
            self.daily.capture('raid-defeat-revive-offer')
            self.logger('团本：检测到死亡，点击返回')
            self.daily.tap_content(frame, *point)

        def confirm_button(candidate):
            return button(candidate, 'exit_confirmation', '确定', (.34, .58, .49, .68))

        point = confirm_button(frame) if state == 'exit_confirmation' else None
        if point is None:
            frame, point = self.wait(confirm_button, '退出关卡确认')
        self.daily.capture('raid-defeat-exit-confirmation')
        self.daily.tap_content(frame, *point)
        self.logger('团本：已确认退出，等待结算或返回地图')

    def finish_battle(self, number, *, stage_count=7):
        """Close an evidenced raid settlement, then read map/preparation again."""
        stage = self._stage_label(stage_count, number)
        deadline=time.monotonic()+60
        settled=False
        exited_defeat = False
        while time.monotonic()<deadline:
            self.adb.raise_if_cancelled()
            current=self.handle_dialogue(self.adb.screenshot(self.serial))
            if raid_battle_hud_visible(current):
                self.daily.capture(f'BUG-raid-{stage}-still-in-battle')
                raise AutomationBlocked(f"{stage} 仍处于战斗界面，尚未进入结算；已停止输入")
            defeat = self.defeat_screen(current)
            if defeat:
                if not exited_defeat:
                    self.exit_after_defeat(current, defeat)
                    exited_defeat = True
                    deadline = time.monotonic() + 60
                self._paced_pause(1)
                continue
            upgrade=self.daily._quick_battle_level_up_confirmation_point(current)
            if upgrade:
                self.daily.tap_content(current,*upgrade)
                self._paced_pause(1)
                continue
            if self.map_visible(current):
                if exited_defeat:
                    self.logger('团本：死亡退出后已回到地图，重新检查关卡进度')
                elif not settled:
                    self.logger(f'团本：{stage} 已回到地图，重新检查关卡进度')
                return current
            if (settled or exited_defeat) and self.preparation(current):
                self.daily.tap_content(current,.044,.192)
                return self.wait(self.map_visible, '结算后返回地图', skip_dialogue=True)[0]
            words=self.words(current,(.43,.15,.96,.77))
            controls=_ocr_region(current,(.42,.76,.95,.97))
            confirm=next(((x,y) for t,s,x,y in controls if t=='确定' and s>.5),None)
            if confirm and ('结算' in words or '同步率' in words or '战斗评价' in words):
                self.daily.capture(f'raid-{stage}-settlement')
                self.daily.tap_content(current,*confirm)
                settled=True
                self._paced_pause(2)
                continue
            self._paced_pause(1)
        self.daily.capture(f'BUG-raid-{stage}-settlement')
        raise AutomationBlocked("未确认团本结算及返回地图，停止输入")
