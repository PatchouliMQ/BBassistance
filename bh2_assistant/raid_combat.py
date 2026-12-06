"""Raid-only wish-cup traversal; never reuse BONUS's held attack keys."""
from __future__ import annotations

from functools import lru_cache
from itertools import product
import time

import cv2
import numpy as np

from .combat import CombatController
from .screen import content_bounds, content_crop
from .daily import AutomationBlocked


RAID_TAIL_WAIT_DEFAULT = 4
RAID_TAIL_WAIT_CHOICES = tuple(range(2, 13))
WISH_CUP_TAIL_FALLBACK_SECONDS = 30

_TAIL_TILE_WIDTH = 40
_TAIL_SEARCH_MARGIN = 8
_RIGHT_TAIL_WIDTH = 240
_WIDE_TAIL_WIDTH = 480


def scenery(frame):
    image=content_crop(frame)
    h,w=image.shape[:2]
    return cv2.resize(cv2.cvtColor(image[int(h*.18):int(h*.40),int(w*.20):int(w*.65)],cv2.COLOR_BGR2GRAY),(160,60))


def raid_battle_hud_visible(frame):
    """Match the fixed HP label and pause control even when the HP bar drains."""
    image = content_crop(frame)
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image[:round(height * .095)], cv2.COLOR_BGR2HSV)
    hp_label = hsv[round(height * .016):round(height * .066), round(width * .008):round(width * .052)]
    pause_button = hsv[:, round(width * .920):]
    pink = cv2.inRange(hp_label, (155, 70, 140), (179, 255, 255)).mean() / 255
    blue = cv2.inRange(pause_button, (85, 80, 140), (115, 255, 255)).mean() / 255
    return bool(pink >= .25 and blue >= .15)


def background_strip(frame):
    image = content_crop(frame)
    height = image.shape[0]
    strip = cv2.cvtColor(image[round(height * .14):round(height * .31)], cv2.COLOR_BGR2GRAY)
    return cv2.resize(strip, (320, 52), interpolation=cv2.INTER_AREA)


def tail_background(frame, *, wide=False):
    """Sample upper scenery, away from effects around the character."""
    image = content_crop(frame)
    height, width = image.shape[:2]
    left, bottom, sample_width = (.12, .28, _WIDE_TAIL_WIDTH) if wide else (.65, .18, _RIGHT_TAIL_WIDTH)
    region = image[round(height * .095):round(height * bottom), round(width * left):round(width * .965)]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (sample_width, 40), interpolation=cv2.INTER_AREA)


def textured_tail_tiles(background):
    for left in range(0, background.shape[1], _TAIL_TILE_WIDTH):
        right = left + _TAIL_TILE_WIDTH
        patch = background[:, left + _TAIL_SEARCH_MARGIN:right - _TAIL_SEARCH_MARGIN]
        if patch.std() >= 10:
            yield left, right, patch


def sample_tail_background(frame):
    nearby = tail_background(frame)
    if sum(1 for _ in textured_tail_tiles(nearby)) >= 4:
        return nearby
    return tail_background(frame, wide=True)


def tail_camera_still(previous, current):
    """Compare textured tiles in place within the same observation region."""
    if previous.shape != current.shape:
        return False
    stationary_tiles = 0
    for left, right, patch in textured_tail_tiles(previous):
        scores = cv2.matchTemplate(current[:, left:right], patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (peak_x, _) = cv2.minMaxLoc(scores)
        if peak_x == _TAIL_SEARCH_MARGIN and score >= .90:
            stationary_tiles += 1
    minimum = 5 if current.shape[1] == _WIDE_TAIL_WIDTH else 4
    return stationary_tiles >= minimum


@lru_cache(maxsize=1)
def _exit_ring_samples():
    """Precompute ellipse samples in the right-hand ground area."""
    ellipses = np.array(list(product(
        np.linspace(.725, .775, 11), np.linspace(.61, .70, 10),
        np.linspace(.083, .12, 9), np.linspace(.052, .087, 8),
    )), dtype=np.float32)
    x, y, horizontal_radius, vertical_radius = ellipses.T[:, :, None]
    angles = np.deg2rad(np.arange(0, 360, 5))
    dx, dy = horizontal_radius * np.cos(angles), vertical_radius * np.sin(angles)
    return tuple(
        (np.rint((y + scale * dy) * 540).astype(np.int32),
         np.rint((x + scale * dx) * 960).astype(np.int32))
        for scale in (.82, 1, 1.15)
    )


def raid_exit_halo_visible(frame):
    """Find the bright ground ring around the exit even if partly occluded."""
    image = cv2.resize(content_crop(frame), (960, 540), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 240), (179, 89, 255)) != 0
    inside, rim, outside = _exit_ring_samples()
    perimeter = white[rim] & ~(white[inside] | white[outside])
    quadrants = perimeter.reshape(-1, 4, 18).sum(axis=2)
    # Require a thin ring with bright arcs across three quadrants.
    if ((perimeter.mean(axis=1) >= .30) & ((quadrants >= 3).sum(axis=1) >= 3)).any():
        return True
    return _occluded_exit_halo_visible(hsv, rim, perimeter)


def _occluded_exit_halo_visible(hsv, rim, perimeter):
    """Find the far edge and concentric gold marks through foreground props."""
    candidates = np.flatnonzero(perimeter.sum(axis=1) >= 10)
    arcs = perimeter[candidates]
    streak = arcs[:, :-3] & arcs[:, 1:-2] & arcs[:, 2:-1] & arcs[:, 3:]
    # At least four consecutive samples on each side of the far edge.
    far_edge = streak[:, 36:52].any(axis=1) & streak[:, 56:69].any(axis=1)
    if not far_edge.any():
        return False

    arcs = arcs[far_edge]
    near_white = np.logical_or.reduce([np.roll(arcs, offset, axis=1) for offset in range(-2, 3)])
    near_white[:, :36] = False
    points = tuple(axis[candidates[far_edge]] for axis in rim)
    centers = tuple((axis[:, :1] + axis[:, 36:37]) * .5 for axis in points)
    radii = tuple(axis - center for axis, center in zip(points, centers))
    gold = cv2.inRange(hsv, (15, 42, 215), (39, 150, 255)) != 0

    def gold_at(scale):
        return gold[tuple(np.rint(center + radius * scale).astype(np.intp)
                          for center, radius in zip(centers, radii))]

    # Confirm the inner gold markings at one radius rather than treating a
    # large, continuous gold highlight or the prop paint as a halo.
    for scale in (.68, .72, .76, .80, .84):
        inner_ring = gold_at(scale) & ~(gold_at(scale - .10) | gold_at(scale + .10))
        if ((inner_ring & near_white).sum(axis=1) >= 5).any():
            return True
    return False


def camera_advanced_right(previous, current):
    """Rightward travel moves the same textured background left on screen."""
    left, right = 192, 246
    patch = previous[:, left:right]
    if patch.std() < 10:
        return False
    scores = cv2.matchTemplate(current, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, _) = cv2.minMaxLoc(scores)
    return score >= .82 and left - x >= 4


def background_has_advanced(start, current):
    """Catch travel that crossed more than one screen between observations."""
    changed = cv2.absdiff(start, current) > 20
    width = changed.shape[1]
    # Require changes across the upper scenery, away from most combat effects.
    return all(
        changed[:, start_x:end_x].mean() >= .25
        for start_x, end_x in ((0, width // 3), (width // 3, width * 2 // 3), (width * 2 // 3, width))
    )


class RaidCombatController:
    def __init__(self, daily, dialogue=None, full_auto=False):
        self.daily=daily
        self.full_auto=full_auto
        self.dialogue=dialogue or (lambda frame: frame)
        self.adb=daily.adb
        self.serial=daily.serial

    def pause(self, seconds):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            self.adb.raise_if_cancelled()
            time.sleep(min(.1,max(0,deadline-time.monotonic())))

    def observe_battle(self):
        """Resolve story overlays and give brief HUD occlusion time to clear."""
        interrupted = False
        for attempt in range(4):
            if attempt:
                self.pause(.6)
            captured = self.adb.screenshot(self.serial)
            frame = self.dialogue(captured)
            interrupted = interrupted or frame is not captured
            if raid_battle_hud_visible(frame):
                return frame, True, interrupted
            interrupted = True
        return frame, False, interrupted

    def run(self, frame, *, timeout=180, tail_wait_seconds=RAID_TAIL_WAIT_DEFAULT):
        if not raid_battle_hud_visible(frame):
            frame, in_battle, _ = self.observe_battle()
            if not in_battle:
                self.daily.capture('BUG-raid-entry-hud-unconfirmed', frame=frame)
                raise AutomationBlocked('团本入场后未确认战斗界面')
        entered_at = time.monotonic()
        forward_steps = changed_samples = 0
        movement_confirmed = self.full_auto
        if self.full_auto:
            self.daily.logger('团本全自动：入场不操作，等待自动前进')
            self.pause(1)
        else:
            # Establish right-facing direction before enabling automatic travel.
            self.pause(1)
            frame, in_battle, _ = self.observe_battle()
            if not in_battle:
                return frame
            bounds = content_bounds(frame)
            x, y = bounds.point(.132, .775)
            end_x, end_y = bounds.point(.190, .775)
            self.adb.swipe(self.serial,x,y,end_x,end_y,180)
            self.pause(.5)
            frame, in_battle, _ = self.observe_battle()
            if not in_battle:
                return frame
            start_strip = strip = background_strip(frame)
            self.use_cup(frame)
            self.daily.logger('团本：已短点愿望杯，正在核对自动右行')
        start_scene = scenery(frame) if self.full_auto else None
        previous = sample_tail_background(frame)
        started = time.monotonic()
        moved = False
        stable_scene = None
        stable_since = started
        waiting_for_halo = False
        while time.monotonic() - started < timeout:
            self.pause(.75 if movement_confirmed else 1)
            frame, in_battle, interrupted = self.observe_battle()
            if not in_battle:
                return frame
            observed_at = time.monotonic()
            if interrupted:
                stable_scene = None
            if not movement_confirmed:
                new_strip = background_strip(frame)
                forward_steps += int(camera_advanced_right(strip, new_strip))
                changed_samples = changed_samples + 1 if background_has_advanced(start_strip, new_strip) else 0
                strip = new_strip
                movement_confirmed = forward_steps >= 2 or changed_samples >= 2
                if not movement_confirmed:
                    if observed_at - started >= 18:
                        self.daily.capture('BUG-raid-cup-start-unconfirmed')
                        raise AutomationBlocked('愿望杯短点后未确认自动右行，已暂停团本')
                    continue
                self.daily.logger('团本：已确认愿望杯点击后场景前进')
                previous = sample_tail_background(frame)
                moved = True
                continue
            battle_seconds = observed_at - entered_at
            if not self.full_auto and battle_seconds >= WISH_CUP_TAIL_FALLBACK_SECONDS:
                self.daily.logger(f'团本：入场 {battle_seconds:.1f} 秒，执行解除愿望杯并左移兜底')
                break
            current = sample_tail_background(frame)
            if start_scene is not None and not moved:
                moved = (cv2.absdiff(start_scene, scenery(frame)) > 20).mean() > .10
            still = moved and tail_camera_still(previous, current)
            previous = current
            if not still:
                stable_scene = None
                continue
            # Compare against both the previous frame and the first still one
            # so slow scrolling cannot accumulate as time spent at the tail.
            if stable_scene is None or not tail_camera_still(stable_scene, current):
                stable_scene = current
                stable_since = observed_at
                continue
            if observed_at - stable_since >= tail_wait_seconds:
                if not raid_exit_halo_visible(frame):
                    if not waiting_for_halo:
                        self.daily.logger('团本：场景背景已停稳，等待通关光环出现')
                        waiting_for_halo = True
                    continue
                region = '整体背景' if current.shape[1] == _WIDE_TAIL_WIDTH else '右侧背景'
                self.daily.logger(f'团本：{region}连续稳定 {observed_at - stable_since:.1f} 秒，已确认通关光环')
                break
        else:
            self.daily.capture('BUG-raid-travel-timeout')
            if not movement_confirmed:
                raise AutomationBlocked('愿望杯短点后未确认自动右行，已暂停团本')
            if waiting_for_halo:
                raise AutomationBlocked('团本自动前进超时，场景背景曾停稳，未确认通关光环')
            raise AutomationBlocked('团本自动前进超时，未确认场景停止滚动')
        self.daily.capture('raid-scene-tail-candidate', frame=frame)
        return self.leave_tail(frame)

    def leave_tail(self, frame):
        if self.full_auto:
            if CombatController._focus_mumu_window():
                self.daily.logger('团本全自动：尾部仅短按一次 A 调整朝向')
                try:
                    CombatController._host_key(0x41, True)
                    self.pause(.15)
                finally:
                    CombatController._host_key(0x41, False)
            else:
                frame, in_battle, _ = self.observe_battle()
                if not in_battle:
                    return frame
                self.daily.logger('团本全自动：MuMu 未聚焦，使用屏幕摇杆短向左一次调整朝向')
                self._swipe_left(frame, 150)
            for _ in range(30):
                self.pause(1)
                frame, in_battle, _ = self.observe_battle()
                if not in_battle:
                    return frame
            self.daily.capture('BUG-raid-full-auto-left-unconfirmed')
            raise AutomationBlocked('全自动单次左转后未确认通关，停止；不重复转向或使用愿望杯')
        self.daily.logger('团本：再次点击愿望杯解除效果，短按向左寻找通关光环')
        self.use_cup(frame)
        self.pause(.6)
        for _ in range(20):
            self.adb.raise_if_cancelled()
            frame, in_battle, _ = self.observe_battle()
            if not in_battle:
                return frame
            self._swipe_left(frame, 180)
            self.pause(.5)
        self.daily.capture('BUG-raid-left-exit-unconfirmed')
        raise AutomationBlocked('团本向左移动后未确认通关，已释放按键；保留现场等待补充处理')

    def _swipe_left(self, frame, duration_ms):
        bounds = content_bounds(frame)
        start = bounds.point(.132, .775)
        end = bounds.point(.075, .775)
        self.adb.swipe(self.serial, *start, *end, duration_ms)

    def use_cup(self, frame):
        x, y = content_bounds(frame).point(.785, .880)
        # Keep the touch down across game frames without holding a toggle.
        self.adb.swipe(self.serial, x, y, x, y, 100)
