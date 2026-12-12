"""剧情模式处理：判据与「委托助手」的剧情判断一致，三种模式各自照它的做法走。

判据（照委托助手的做法）：看游戏画面**右上角**有没有剧情按钮——
「菜单 / 跳过 / 自动」这三个词任意一个出现，就认为是剧情画面。
- 先看委托助手自己的区域「文本-剧情右上角」（1680,20,1840,165），
  找不到再扫整条右上角（1920x1080 下 1500~1920、0~200），按钮偏左也不会漏。
- 好感度对话优先由宿主保证：认出「好感度标题」时不走这个判据，
  否则大世界好感度对话右上角的「菜单」会被当成剧情，跳完剧情也回不到规则表。

三种模式（跟委托助手的三档语义对齐）：
- 自动点击（click）：**照委托助手的做法，一直点着让剧情往下走**——先点「右侧选项区域」
  的白字选项，再点「中间选项区域」的白字，都没有就直接点一下屏幕推进。
  这里不点菜单、也不跳过剧情，就是「陪剧情往下演」。
- 等剧情自动播放（auto）：只把自动播放打开，不点选项区域。
- 跳过剧情（skip）：点「跳过」→ 弹出「是否跳过…的剧情?」就点「确认」；
  点不到跳过时按白字兜底，再不行点「菜单/自动」展开剧情菜单。
兜底：连续多轮都在剧情画面、点按钮也没进展（可能点偏了或按钮没反应），
打一条警告后把这一轮交回普通对话处理，保证「跳过后继续按好感度答案选」。
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from one_dragon.base.geometry.point import Point
from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.operation.operation_round_result import OperationRoundResult
from one_dragon.utils.log_utils import log

if TYPE_CHECKING:
    from cv2.typing import MatLike

    from one_dragon.base.screen.screen_info import ScreenArea
    from zzz_od.context.zzz_context import ZContext

    from ..config import AffinityHelperConfig

from .affinity_dialogue import detect_agent

# 白色文字的颜色范围，跟委托助手跳过剧情一致
_WHITE_TEXT = [[240, 240, 240], [255, 255, 255]]
# 剧情按钮的关键词，顺序就是优先级（跟委托助手一致）
_STORY_WORDS: tuple[str, ...] = ('菜单', '跳过', '自动')
# 右上角整条画面（1920x1080）：Rect(左, 上, 右, 下)。
# 收起时只有「菜单/跳过」在 y≈132；点开菜单后「跳过/自动/回顾」三个按钮排到 y≈132/214/295，
# 所以扫到 y=400 才框得住展开后的三按钮。
_STORY_SCAN_RECT = Rect(1500, 0, 1920, 400)
# 连续这么多轮都在剧情、点了按钮也没进展，就交回普通对话处理
_MAX_STORY_ROUNDS = 15
# 同一个跳过确认框最多点几次；超过就停手不再点（防止点空了还一直连点）
_MAX_SKIP_CONFIRM_ATTEMPTS = 3


class StoryModeMixin:
    """给好感度对话模式加一层剧情识别；依赖宿主提供 ctx / config / 截屏 / round_* 方法。"""

    ctx: ZContext
    config: AffinityHelperConfig
    last_screenshot: MatLike
    _main_story_click_time: float
    _story_rounds: int
    _skip_confirm_attempts: int

    def _story_area(self) -> ScreenArea | None:
        """取委托助手画面里已有的「文本-剧情右上角」区域（判定和点按钮都用它）。"""
        return self.ctx.screen_loader.get_area('委托助手', '文本-剧情右上角')

    def _story_ocr_items(self, screen: MatLike) -> list[tuple[str, Point]]:
        """读右上角文字：先读委托助手那块区域，没有再扫整条右上角。"""
        items: list[tuple[str, Point]] = []
        areas: list[Rect] = []
        area = self._story_area()
        if area is not None:
            areas.append(area.rect)
        areas.append(_STORY_SCAN_RECT)
        for rect in areas:
            try:
                result = self.ctx.ocr_service.get_ocr_result_list(image=screen, rect=rect)
            except Exception as exc:  # OCR 出错不该让整个流程崩掉
                log.warning('好感度助手：识别右上角剧情按钮失败：%s', exc)
                continue
            for item in result or []:
                text = str(getattr(item, 'data', '') or '')
                if text.strip():
                    items.append((text, item.center))
            if items:
                break
        return items

    def _find_story_button(self, screen: MatLike) -> tuple[str, Point] | None:
        """在右上角找「菜单/跳过/自动」，返回命中的词和中心点；都没有返回 None。"""
        items = self._story_ocr_items(screen)
        for word in _STORY_WORDS:
            for text, pos in items:
                if word in text.replace(' ', ''):
                    return word, pos
        return None

    def _check_story(self, screen: MatLike) -> bool:
        """右上角有没有剧情按钮：有就是剧情画面（判据见文件头说明）。"""
        return self._find_story_button(screen) is not None

    def _story_round_if_any(self, screen: MatLike) -> OperationRoundResult | None:
        """手机模式复用：右上角有剧情按钮就按剧情模式处理并返回本轮结果；没有返回 None。

        手机邀约/密友同行也会遇到剧情（走到约会地点后先演一段），以前只等好感度对话，
        结果干等到超时；带上这层判断就能跳过剧情或等自动播放。
        好感度对话优先：认出「好感度标题」时一律交回宿主，免得点中间选项替玩家选答案。
        """
        if detect_agent(self.ctx, screen) is not None:
            return None
        # 跳过确认框先处理：它盖住右上角按钮，不先点掉的话下面永远找不到剧情按钮。
        if self._click_skip_confirm_area(screen):
            return self.round_wait('点了跳过剧情的确认', wait=0.2)
        story = self._find_story_button(screen)
        if story is None:
            return None
        return self._handle_story_mode(screen, story)

    def _skip_confirm_visible(self, screen: MatLike) -> bool:
        """画面上有没有「是否跳过…的剧情?」确认框（只认，不点）。

        必须扫整屏：确认框在画面中间，_story_ocr_items 只读右上角，读不到它。
        必须同时看到「是否跳过」和「确认」才算，避免把别处的确认键认成它。
        """
        try:
            items = self.ctx.ocr_service.get_ocr_result_list(image=screen) or []
        except Exception as exc:  # OCR 出错不该让流程崩
            log.warning('好感度助手：识别跳过确认框失败：%s', exc)
            return False
        pairs = [
            (str(getattr(item, 'data', '') or ''), item.center) for item in items
        ]
        joined = ''.join(text.replace(' ', '') for text, _pos in pairs)
        return '是否跳过' in joined and '确认' in joined

    def _click_skip_confirm_area(self, screen: MatLike) -> bool:
        """看到跳过剧情的确认框时，按「委托助手 / 对话框确认」按钮区域点一次。

        只按区域点、不按认出来的文字中心点：实测点文字中心经常点空（字在按钮里偏上），
        表现为「点了两次确认框还在」。同一个框连续点 _MAX_SKIP_CONFIRM_ATTEMPTS 次
        还关不掉就停手不再点，打一条警告交给下一轮/玩家，避免无脑连点。
        """
        if not self._skip_confirm_visible(screen):
            self._skip_confirm_attempts = 0
            return False
        if self._skip_confirm_attempts >= _MAX_SKIP_CONFIRM_ATTEMPTS:
            if self._skip_confirm_attempts == _MAX_SKIP_CONFIRM_ATTEMPTS:
                log.warning(
                    '好感度助手：跳过剧情的确认框已经点了 %d 次还没关掉，先不再点'
                    '（看看是不是弹了别的窗口，或游戏没收到点击）',
                    self._skip_confirm_attempts,
                )
                self._skip_confirm_attempts += 1  # 只警告一次
            return False
        result = self.round_by_find_and_click_area(
            screen, '委托助手', '对话框确认', pre_delay=0,
        )
        if not result.is_success:
            return False
        self._skip_confirm_attempts += 1
        self._main_story_click_time = time.time()
        log.info('好感度助手：跳过剧情，点了弹窗里的「确认」')
        return True

    def _handle_story_mode(
        self,
        screen: MatLike,
        story: tuple[str, Point] | None,
        in_dialogue: bool = False,
    ) -> OperationRoundResult | None:
        """识别到剧情画面时按模式处理，返回等待结果让本轮结束；没接管则返回 None。

        story 是宿主已经在右上角找到的按钮（词, 坐标），传进来避免重复识别；
        in_dialogue 表示这一轮已经认出好感度对话，此时即使有剧情按钮也不抢。
        """
        # 「是否跳过…的剧情?」确认框优先：它弹出来会盖住右上角的「跳过」，宿主就找不到
        # 剧情按钮了；原来只在找到剧情按钮时才去找确认键，结果框一直挂着没人点
        # （2026-12-10 22:57 实机：框在屏幕上等了 40 多秒，程序一直「等待剧情动画结束」）。
        if self._click_skip_confirm_area(screen):
            return self.round_wait('点了跳过剧情的确认', wait=0.2)
        mode = self.config.story_mode

        now = time.time()
        if story is None:
            # 不在剧情里：把连续计数清掉
            self._story_rounds = 0
            if in_dialogue:
                return None
            # 点过剧情菜单后的 5 秒动画保护期内不碰对话和黑屏
            if now - self._main_story_click_time <= 5:
                return self.round_wait('等待剧情动画结束', wait=0.1)
            return None

        word, pos = story
        if self._story_rounds == 0:
            log.info('好感度助手：右上角看到「%s」按钮(%d, %d)，按剧情画面处理',
                     word, pos.x, pos.y)
        self._story_rounds += 1
        if self._story_rounds > _MAX_STORY_ROUNDS:
            log.warning(
                '好感度助手：连续 %d 轮都判定为剧情、点了按钮画面也没变化，'
                '先交回好感度对话处理（点偏了/按钮没反应时不会再卡在这里）',
                _MAX_STORY_ROUNDS,
            )
            self._story_rounds = 0
            return None

        if mode == 'click':
            return self._handle_story_click(screen, word)
        if mode == 'auto':
            return self._handle_story_auto(screen)
        if mode == 'skip':
            return self._handle_story_skip(screen, word, pos, now)
        return None

    def _handle_story_click(self, screen: MatLike, word: str) -> OperationRoundResult | None:
        """自动点击：照委托助手的做法，一直点着让剧情往下走。

        顺序跟委托助手的 `_do_dialog_click` 一样：
        1. 点「右侧选项区域」的白字（剧情里有选项时，点第一条就会往下走）；
        2. 再点「中间选项区域」的白字（对话选项常在中间）；
        3. 都没有就直接点一下屏幕，让对话框继续往下翻。
        这里不点菜单、也不跳过剧情——用户要的就是「自动点着，让剧情自己演完」。

        只有确认是剧情画面（看到「跳过」或「自动」）才动手；只看到「菜单」时
        可能只是普通界面右上角的菜单键，点屏幕容易误触，交回宿主处理。
        """
        area = self._story_area()
        has_skip = area is not None and self.round_by_ocr(screen, '跳过', area=area).is_success
        if word not in ('跳过', '自动') and not has_skip:
            return None

        clicked = self._story_white_click(screen, '右侧选项区域')
        if clicked:
            log.info('好感度助手：剧情模式点了右侧白字「%s」，让剧情继续', clicked)
            return self.round_wait('点击剧情选项推进', wait=0.5)

        clicked = self._story_white_click(screen, '中间选项区域')
        if clicked:
            log.info('好感度助手：剧情模式点了中间白字「%s」，让剧情继续', clicked)
            return self.round_wait('点击剧情选项推进', wait=0.5)

        if self.ctx.controller.click(press_time=0.001):
            log.info('好感度助手：剧情模式点一下屏幕，让对话继续往下翻')
            return self.round_wait('点屏幕推进剧情', wait=0.4)
        return None

    def _story_white_click(self, screen: MatLike, area_name: str) -> str | None:
        """在「委托助手」画面的某块区域里找白字点一下，返回点到的文字。

        委托助手点剧情选项就是只认纯白字（240~255），这样能避开背景里的说明文字。
        """
        area = self.ctx.screen_loader.get_area('委托助手', area_name)
        if area is None:
            return None
        try:
            items = self.ctx.ocr_service.get_ocr_result_list(
                image=screen, rect=area.rect, color_range=_WHITE_TEXT
            )
        except Exception as exc:
            log.warning('好感度助手：读「%s」的白字失败：%s', area_name, exc)
            return None
        for item in items or []:
            text = str(getattr(item, 'data', '') or '').strip()
            if not text:
                continue
            if self.ctx.controller.click(item.center):
                return text
        return None

    def _handle_story_auto(self, screen: MatLike) -> OperationRoundResult | None:
        """等剧情自动播放，照抄委托助手的自动模式（commission_assistant_app.py 剧情模式 自动分支）。

        顺序：先点中间选项区域（模板定位，模板位置点了才有用）→ 看到「自动」就只等（1 秒看一眼）
        → 只看到「菜单」就点开菜单等动画 → 再点模板「按钮-自动」切自动。
        这里不点右侧区域，免得和好感度对话的选项框重叠、替玩家乱选答案。
        """
        result = self.round_by_find_and_click_area(
            screen, '委托助手', '中间选项区域', center_x=True, pre_delay=0,
        )
        if result.is_success:
            return self.round_wait('点击中间选项', wait=0.5)

        area = self._story_area()
        if area is not None:
            result = self.round_by_ocr(screen, '自动', area=area)
            if result.is_success:
                return self.round_wait('剧情自动播放中', wait=1)
            result = self.round_by_ocr_and_click(screen, '菜单', area=area, pre_delay=0)
            if result.is_success:
                return self.round_wait('尝试展开剧情菜单', wait=1)

        result = self.round_by_find_and_click_area(screen, '委托助手', '按钮-自动', pre_delay=0)
        if result.is_success:
            return self.round_wait('尝试切换到自动模式', wait=0.1)
        return None

    def _handle_story_skip(
        self, screen: MatLike, word: str, pos: Point, now: float
    ) -> OperationRoundResult | None:
        """跳过剧情：照抄委托助手的跳过模式（commission_assistant_app.py「剧情模式」跳过分支）。

        做法与原版一致：先点「跳过」（纯白字）；点不到就按「菜单 → 自动」优先级点，
        让菜单展开后再点；每一轮都看一眼「确认」弹窗，弹出来就点；点过剧情按钮后
        5 秒内只等（菜单展开有动画）。「点了没生效」不靠额外验证兜，靠下一轮再点一次。
        """
        area = self._story_area()

        clicked = False
        if area is not None:
            result = self.round_by_ocr_and_click(
                screen, '跳过', area=area, pre_delay=0, success_wait=0.4,
                color_range=_WHITE_TEXT,
            )
            clicked = result.is_success
        if clicked:
            log.info('好感度助手：剧情模式点到跳过键')
        elif area is not None:
            result = self.round_by_ocr_and_click_by_priority(
                ['菜单', '自动'], area=area, pre_delay=0, color_range=_WHITE_TEXT,
            )
            if result.is_success:
                self._main_story_click_time = now
                return self.round_wait(f'点击剧情按钮 {result.status}', wait=0.1)

        confirm = self._click_skip_confirm_area(self.screenshot())
        if confirm:
            return self.round_wait('跳过剧情', wait=0.1)

        if now - self._main_story_click_time <= 5:
            return self.round_wait('等待跳过键和确认框', wait=0.1)
        return None