from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GameState(str, Enum):
    STARTUP = "游戏启动"
    LOGIN = "登录界面"
    LOGIN_POPUP = "登录奖励 / 活动弹窗"
    HOME = "待机主界面"
    BATTLE_MENU = "战斗 / 关卡选择"
    STORY_CHAPTER = "剧情章节"
    STAMINA_DIALOG = "体力确认"
    STAGE_READY = "关卡准备"
    ASSIST_READY = "助战确认"
    IN_BATTLE = "关卡战斗中"
    STAGE_CLEAR = "单关完成"
    RESULT = "关卡结算"
    EQUIPMENT = "装备总览"
    SHOP = "商店页面"
    SOCIAL = "社交页面"
    WISH = "祈愿页面"
    UNKNOWN = "未知页面"


@dataclass(frozen=True)
class Recognition:
    state: GameState
    score: float
    reference_name: str


@dataclass(frozen=True)
class SuggestedAction:
    label: str
    x_ratio: float | None = None
    y_ratio: float | None = None
    keyevent: int | None = None
    note: str = ""


REFERENCE_STATES: dict[str, GameState] = {
    "classification/loginSwitch/特殊登入情况.png": GameState.LOGIN,
    "classification/loginSwitch/账号切换示意图1.png": GameState.LOGIN,
    "classification/loginSwitch/登入成功示意图.png": GameState.LOGIN,
    "classification/basicStatus/战斗选择页面/逐火之蛾大厅页面.jpg": GameState.BATTLE_MENU,
    "classification/basicStatus/战斗选择页面/新生篇剧情关卡.jpg": GameState.STORY_CHAPTER,
    "classification/basicStatus/战斗选择页面/追溯篇剧情关卡.jpg": GameState.STORY_CHAPTER,
    "classification/basicStatus/战斗选择页面/传承篇剧情关卡.jpg": GameState.STORY_CHAPTER,
    "classification/basicDailyTasks/体力消耗关卡/bonus关卡准备界面参考图.png": GameState.STAGE_READY,
    "classification/basicDailyTasks/体力消耗关卡/bonus关卡准备界面双倍券选中状态完整界面参考图.png": GameState.STAMINA_DIALOG,
    "classification/basicDailyTasks/体力消耗关卡/好友选择参考界面.png": GameState.STAGE_READY,
    "classification/basicDailyTasks/体力消耗关卡/选中“备用装备”后的确认状态.png": GameState.ASSIST_READY,
    "classification/basicDailyTasks/体力消耗关卡/正常战斗进行中的完整画面.png": GameState.IN_BATTLE,
    "classification/basicDailyTasks/体力消耗关卡/结算后再次挑战也可以选二倍券.png": GameState.RESULT,
    # The classification tree is the current source of truth.  Keep paths
    # explicit so older same-purpose captures can coexist without winning by
    # filename collision.
    "classification/basicStatus/基础大厅状态.png": GameState.HOME,
    "classification/basicStatus/登入后弹窗及其跳转可能/大厅待机界面.png": GameState.HOME,
    "classification/basicStatus/装备总览页面.png": GameState.EQUIPMENT,
    "classification/basicStatus/商店系列页面/商店总览页面.png": GameState.SHOP,
    "classification/basicStatus/商店系列页面/礼包商店页面.png": GameState.SHOP,
    "classification/basicStatus/商店系列页面/崩坏屋相关页面/崩坏屋页面.png": GameState.SHOP,
    "classification/basicStatus/商店系列页面/崩坏屋相关页面/共鸣屋页面.png": GameState.SHOP,
    "classification/basicStatus/社交系列页面/社交总览页面.png": GameState.SOCIAL,
    "classification/basicStatus/社交系列页面/我的社团参考页面.png": GameState.SOCIAL,
    "classification/basicStatus/商店系列页面/祈愿页面.png": GameState.WISH,
    "classification/basicStatus/战斗选择页面/战斗页面.png": GameState.BATTLE_MENU,
    "classification/basicStatus/战斗选择页面/战斗页面挑战分页.png": GameState.BATTLE_MENU,
    "classification/basicStatus/战斗选择页面/限时活动关的第一页.png": GameState.BATTLE_MENU,
    "classification/basicStatus/战斗选择页面/限时活动关的第二页的bonus关卡.png": GameState.BATTLE_MENU,
}


# Only actions that are visually unambiguous in the supplied captures are offered.
SUGGESTED_ACTIONS: dict[GameState, SuggestedAction] = {
    GameState.LOGIN: SuggestedAction("轻触进入游戏", 0.50, 0.52, note="登录界面通常可轻触任意位置继续"),
    GameState.HOME: SuggestedAction("进入战斗页", 0.60, 0.075, note="点击顶部“战斗”入口"),
    GameState.STAGE_READY: SuggestedAction("选择助战好友", 0.56, 0.90, note="打开助战选择"),
    GameState.ASSIST_READY: SuggestedAction("开战", 0.62, 0.92, note="确认当前助战并开战"),
    GameState.STAGE_CLEAR: SuggestedAction("继续", 0.50, 0.50, note="轻触画面继续到结算"),
    GameState.RESULT: SuggestedAction("确认结算", 0.625, 0.855, note="返回关卡页；不会选择再次挑战"),
}
