"""好感度对话的画面识别与选项决策，供应用节点调用。"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
from cv2.typing import MatLike

from one_dragon.base.geometry.point import Point
from one_dragon.base.geometry.rectangle import Rect
from one_dragon.utils import cv2_utils, str_utils
from one_dragon.utils.i18_utils import gt
from one_dragon.utils.log_utils import log
from zzz_od.game_data.agent import AgentEnum

from ..decision import choose_option, load_rules, needs_dialogue

if TYPE_CHECKING:
    from one_dragon.base.matcher.match_result import MatchResult
    from zzz_od.context.zzz_context import ZContext

    from ..config import AffinityHelperConfig


@dataclass(frozen=True)
class OptionItem:
    """一个可见选项：文本 + 屏幕上的点击位置。"""

    text: str
    click_pos: Point
    confidence: float


def detect_agent(ctx: ZContext, screen: MatLike) -> str | None:
    """识别是否处于代理人好感度对话，命中则返回角色名，否则返回 None。"""
    area = ctx.screen_loader.get_area('大世界', '好感度标题')
    if area is None:
        log.warning('好感度助手：缺少画面区域「大世界 / 好感度标题」，无法识别角色名')
        return None
    ocr_result_list = ctx.ocr_service.get_ocr_result_list(image=screen, rect=area.rect)
    ocr_word_list = [item.data for item in ocr_result_list]
    agent_name_list = [item.value.agent_name for item in AgentEnum] + ['小黑']
    agent_name_list = [gt(name, 'game') for name in agent_name_list]
    idx1, idx2 = str_utils.find_most_similar(ocr_word_list, agent_name_list)
    if idx1 is None or idx2 is None:
        return None
    return agent_name_list[idx2]


# 黑屏过场和加载动画都在「暗画面」里，靠「整屏有多暗」区分：
# 几乎全黑（哪怕正中间有一行「和谁在哪见面了」的白字）就是黑屏过场，点一下让过场继续；
# 加载动画整屏偏暗但有成片亮内容（图标、进度条、转圈），点了没用，只能等它自己过去。
BLACK_MEAN_MAX = 10.0  # 整屏平均亮度低于它就算黑屏过场
DARK_MEAN_MAX = 45.0  # 平均亮度低于它算暗画面（再判断是黑屏还是加载）


def classify_black_screen(screen: MatLike) -> str:
    """判断这一屏要不要「点一下」：黑屏过场要点，加载动画只能等。

    返回：
    - ``'black'``：几乎全黑 → 点一下让过场继续（中间带一行白字的见面过场也算，
      实测那种画面整屏平均亮度只有 1 左右，不能因为有一行字就当成加载动画干等）；
    - ``'loading'``：整体偏暗但比纯黑亮（加载动画、转场） → 点了也没用，等它自己过去；
    - ``'other'``：正常亮度的画面，交给普通逻辑。
    """
    if screen is None or screen.size == 0:
        return 'other'
    try:
        hsv = cv2.cvtColor(screen, cv2.COLOR_RGB2HSV)
        v_channel = hsv[:, :, 2]
    except Exception as exc:
        log.warning('好感度助手：判断是不是黑屏时出错，这轮按普通画面处理：%s', exc)
        return 'other'
    mean_v = float(v_channel.mean())
    if mean_v >= DARK_MEAN_MAX:
        return 'other'
    if mean_v < BLACK_MEAN_MAX:
        return 'black'
    return 'loading'


# 选项文字是纯白色的，用这个颜色范围过滤掉界面上的其它文字。
_WHITE_TEXT = [[240, 240, 240], [255, 255, 255]]

# 选项都排在屏幕右侧竖排；左边的白色文字是对话正文、名字、图标。
_OPTION_MIN_X = 1380
# 只有一个字的通常是图标/装饰被 OCR 误读（实测「公」「A」就是这么来的）。
_OPTION_MIN_TEXT_LEN = 2
# 纯符号/纯数字的也不当选项。
_SYMBOL_ONLY = re.compile(r'[^\w\u4e00-\u9fff]+')
# 这些是按钮/系统文字，不是对话答案（实测「手机退出」「取消」「关闭」「返回」会被读进选项区，
# 用户 m16186 就遇到「手机退出」被当成好感度选项点了）。
_NOT_OPTION_WORDS = (
    '退出', '取消', '关闭', '返回', '跳过', '自动',
    # 同行界面/手机界面的固定文字，实测会被读进选项区（用户 m20194 就遇到把「赴约对象：」当选项点了）。
    '赴约对象', '开始同行', '开始邀约同行', '密友同行', '邀约同行', '选择同行区域',
    '全部联系人', '日常信息', '剩余邀约', 'MAPS LIST', 'TRAVEL LOG', 'ACCOMPANY',
)


def _is_option_text(text: str) -> bool:
    """粗筛选项文字：太短、全是符号、没有汉字、或者其实是界面按钮，都不算选项。"""
    if len(text) < _OPTION_MIN_TEXT_LEN or len(text) > 22:
        return False
    if _SYMBOL_ONLY.fullmatch(text):
        return False
    # 对话选项一定是中文；右侧 HUD 上的 Enter / M / N / P 这类英文不是选项。
    if not any('\u4e00' <= char <= '\u9fff' for char in text):
        return False
    # 只有「整行就是这些词」才算界面按钮；真答案里带这些字（如「先返回集合点」）要保留。
    bare = text.strip().strip('「」『』《》〈〉（）()[]【】 　.,，。!！?？:：;；')
    if bare in _NOT_OPTION_WORDS:
        return False
    # 带冒号结尾的多半是「赴约对象：」这种标题/标签，不是能点的答案。
    if text.strip().endswith(('：', ':')):
        return False
    return True


# 黑屏过场照「委托助手」的判法：不看点了多少次，只看屏幕中间那一块有没有颜色。
# 没颜色（一片黑，黑底上只有一行白字也算没颜色）→ 轻轻点一下让它继续；
# 有颜色（正常画面、加载动画的图标/进度条）→ 一下都不点，等它自己过去。
_BLACK_CHECK_RECT = (0.30, 0.26, 0.70, 0.74)  # 屏幕中间那块（宽、高的比例）


def look_black(screen: MatLike | None) -> bool:
    """屏幕中间那一块没有颜色 → 当作黑屏过场（要点一下）。"""
    if screen is None or screen.size == 0:
        return False
    height, width = screen.shape[:2]
    x1 = int(width * _BLACK_CHECK_RECT[0])
    y1 = int(height * _BLACK_CHECK_RECT[1])
    x2 = int(width * _BLACK_CHECK_RECT[2])
    y2 = int(height * _BLACK_CHECK_RECT[3])
    center = screen[y1:y2, x1:x2]
    if center.size == 0:
        return False
    try:
        return not cv2_utils.is_colorful(
            center, saturation_threshold=1, color_ratio_threshold=0.01
        )
    except Exception as exc:
        log.warning('好感度助手：判断中间区域有没有颜色时出错，这轮按正常画面处理：%s', exc)
        return False


# 复用委托助手的「对话框内容」区域来判断当前是不是有对话正文。
_DIALOG_AREA_SCREEN = '委托助手'
_DIALOG_AREA_NAME = '对话框内容'


def dialog_text_rect(ctx: ZContext) -> Rect | None:
    """取「对话框内容」区域（底部字幕那一块），拿不到返回 None。"""
    area = ctx.screen_loader.get_area(_DIALOG_AREA_SCREEN, _DIALOG_AREA_NAME)
    if area is None:
        return None
    return area.rect


def has_dialog_text(ctx: ZContext, screen: MatLike) -> bool:
    """当前画面底部有没有对话正文（字幕）。

    用在「不是好感度对话、也不是黑屏」的时候：剧情对话（NPC 说话、
    没有选项、右上角也没有跳过按钮）就靠这个认出来，然后点一下让剧情往下走。
    判据和委托助手一样：框里能认到中文就算有对话。
    """
    rect = dialog_text_rect(ctx)
    if rect is None:
        return False
    # 先看这块是不是黑白配色（和委托助手 _check_dialog 一样）。
    # 不做这步的话，大世界里那片区域万一有彩色广告牌上的中文，就会被当成对话乱点。
    try:
        if not cv2_utils.is_in_gray_mask(screen, rect=rect):
            return False
    except Exception as exc:
        log.warning('好感度助手：判断对话框配色出错，这轮按没有对话处理：%s', exc)
        return False
    try:
        ocr_result_list = ctx.ocr_service.get_ocr_result_list(image=screen, rect=rect)
    except Exception as exc:
        log.warning('好感度助手：识别对话框文字出错，这轮按没有对话处理：%s', exc)
        return False
    for item in ocr_result_list:
        if str_utils.with_chinese(str(item.data)):
            return True
    return False


def _expanded_option_rect(base: Rect) -> Rect:
    """在配置的选项区域基础上外扩，覆盖对话框上下浮动的情况。

    屏幕按 1920x1080 计算：左右各外扩 40 像素、上边外扩 100 像素、
    下边只外扩 60 像素。下边原来扩 220（到 1024），会把底部的对话正文
    「绳匠，我在这儿呢…」和白字一起圈进来，被当成选项乱点。
    """
    return Rect(
        max(0, base.x1 - 40),
        max(0, base.y1 - 100),
        min(1920, base.x2 + 40),
        min(1080, base.y2 + 60),
    )


def _to_option_items(ocr_result_list) -> list[OptionItem]:
    """把 OCR 结果里真正像选项的那些，整理成按屏幕从上到下排序的选项列表。"""
    items: list[OptionItem] = []
    for item in ocr_result_list:
        text = str(item.data).strip()
        if not _is_option_text(text):
            continue
        if item.center.x < _OPTION_MIN_X:
            continue
        items.append(
            OptionItem(
                text=text,
                click_pos=item.center,
                confidence=float(item.confidence),
            )
        )
    items.sort(key=lambda item: item.click_pos.y)
    return items


def read_options(ctx: ZContext, screen: MatLike) -> list[OptionItem]:
    """读取好感度选项，返回按屏幕从上到下的选项列表。

    在配置区域基础上外扩（对话框整体下移时选项会跟着往下跑），但只认
    右侧竖排的白色选项文字：左边的对话正文、名字、单字图标噪声都不算。
    返回的位置是屏幕绝对坐标。
    """
    area = ctx.screen_loader.get_area('大世界', '好感度选项')
    if area is None:
        log.warning('好感度助手：缺少画面区域「大世界 / 好感度选项」，无法读取选项')
        return []
    rect = _expanded_option_rect(area.rect)
    ocr_result_list = ctx.ocr_service.get_ocr_result_list(
        image=screen,
        rect=rect,
        color_range=_WHITE_TEXT,
    )
    items = _to_option_items(ocr_result_list)
    if items:
        return items

    # 白字过滤在这个小区域里偶尔会整片认不出来（实测「（倒吸一口凉气）」这种
    # 带括号的特殊选项，白字掩码后 OCR 会漏）。这时退一步：同一块区域不按颜色
    # 过滤再认一遍，仍然只认右侧、有一定长度的文字。
    ocr_result_list = ctx.ocr_service.get_ocr_result_list(image=screen, rect=rect)
    items = _to_option_items(ocr_result_list)
    if items:
        log.info('好感度助手：选项区白字没认出来，改用不滤颜色的方式读到了 %d 条', len(items))
    return items


class OptionClickGuard:
    """防止刚进对话时误点、以及同一选项一直点画面不动时卡死。

    计时从「一组选项首次出现」开始，而不是每次点击都重置，
    否则计时永远不到超时阈值，卡住保护就失效了。
    """

    HOLD_SEC = 0.5  # 刚出现选项的短时间内，点当前鼠标位置即可
    STUCK_SEC = 2.0  # 同一组选项持续超过这个时间还没变化，认为是卡住了

    def __init__(self) -> None:
        self.dialog_started_at: float = 0.0
        self.last_option: str = ''
        self.last_option_set: frozenset[str] = frozenset()
        self.skipped_options: set[str] = set()

    def in_hold(self, now: float) -> bool:
        """这组选项是否刚出现、还处在保护期。"""
        return self.dialog_started_at > 0 and now - self.dialog_started_at < self.HOLD_SEC

    def is_stuck(self, now: float, option: str, option_set: set[str]) -> bool:
        """同一选项在同一组文字里长时间没变化，说明点了没生效。"""
        return (
            self.dialog_started_at > 0
            and now - self.dialog_started_at > self.STUCK_SEC
            and option == self.last_option
            and option_set == set(self.last_option_set)
        )

    def record(self, now: float, option: str, option_set: set[str]) -> None:
        """记录点击的选项；选项集合变了才算进入新对话，重新计时。"""
        if option_set != set(self.last_option_set):
            self.dialog_started_at = now
            self.last_option_set = frozenset(option_set)
            self.skipped_options.clear()
        self.last_option = option

    def skip(self, option: str, now: float) -> None:
        """记下一个点了没反应的选项；下一轮直接点新选项，不再走保护期。"""
        self.skipped_options.add(option)
        self.dialog_started_at = now - self.HOLD_SEC
        self.last_option = ''


class AffinityDecision:
    """加载规则表并给出选择；内置表打底，用户表按 id 覆盖。"""

    def __init__(
        self,
        builtin_path: Path,
        user_path: Path | None,
        characters_dir: Path | None = None,
    ) -> None:
        self.load_errors: list[str] = []
        if characters_dir is None:
            # 角色规则表放在 plugin_data 里（插件升级不会覆盖用户改的内容）
            from .meet_place import characters_dir as user_characters_dir

            characters_dir = user_characters_dir()
        for path in (builtin_path, user_path):
            if path is None or not path.is_file():
                continue
            try:
                load_rules(path, None)
            except Exception as exc:
                self.load_errors.append(f'{path}: {exc}')
        self.rules = load_rules(builtin_path, user_path, characters_dir)

    def needs_dialogue(self, agent: str, options: list[OptionItem]) -> bool:
        """这一轮要不要额外读整屏对话：有「对话关键词」规则、且它的选项出现在屏幕上时才要。"""
        if not self.rules or not options:
            return False
        return needs_dialogue(agent, [item.text for item in options], self.rules)

    def choose(
        self,
        agent: str,
        options: list[OptionItem],
        use_rule_table: bool,
        default_option: str,
        dialogue_text: str = '',
    ) -> tuple[int, bool]:
        """返回 (选中下标, 是否命中规则)。选项为空返回 (-1, False)。

        dialogue_text 传这一屏识别到的全部文字（用于「小黑受伤别摸摸」这类避让）。
        """
        if not options:
            return -1, False
        if not use_rule_table or not self.rules:
            index = len(options) - 1 if default_option == 'last' else 0
            return index, False
        texts = [item.text for item in options]
        index = choose_option(agent, texts, self.rules, default_option, dialogue_text)
        matched = self._is_rule_match(agent, texts[index])
        return index, matched

    def _is_rule_match(self, agent: str, option: str) -> bool:
        """判断选中的选项是否真的由某条启用规则命中（用于日志和提示）。"""
        from ..decision import RULE_AGENT_ALL, _agent_matches, _rule_score

        for rule in self.rules:
            if not rule.get('enabled', False):
                continue
            rule_agent = str(rule.get('agent', ''))
            if rule_agent != RULE_AGENT_ALL and not _agent_matches(rule_agent, agent):
                continue
            if _rule_score(option, rule) > 0:
                return True
        return False


def log_decision(
    data_dir: Path,
    agent: str,
    options: list[OptionItem],
    chosen_index: int,
    rule_matched: bool,
    enabled: bool,
) -> None:
    """把一次决策追加到本地日志；关闭记录或无效下标时不写。"""
    if not enabled or chosen_index < 0 or chosen_index >= len(options):
        return
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        chosen = options[chosen_index].text
        all_options = ' | '.join(item.text for item in options)
        source = '规则' if rule_matched else '未知选项'
        line = f'{now}\t{agent}\t{source}\t{chosen}\t候选=[{all_options}]\n'
        with (data_dir / 'decisions.log').open('a', encoding='utf-8') as file:
            file.write(line)
    except OSError as exc:
        log.warning('好感度助手：写决策日志失败 %s', exc)


# 决策日志保留天数：启动时清掉早于这个天数的旧记录。
# 用户 2026-11-30 要求默认从 30 天改成 7 天。
LOG_RETAIN_DAYS = 7


def clean_old_decisions(data_dir: Path, retain_days: int = LOG_RETAIN_DAYS) -> int:
    """启动时清理决策日志里过期的行，返回删掉的行数。

    每行以「年-月-日 时:分:秒」开头，解析不了的旧行一律保留，避免误删。
    """
    log_path = data_dir / 'decisions.log'
    if not log_path.is_file():
        return 0
    try:
        lines = log_path.read_text(encoding='utf-8').splitlines(keepends=True)
        if not lines:
            return 0
        cutoff = datetime.now() - timedelta(days=retain_days)
        kept: list[str] = []
        removed = 0
        for line in lines:
            stamp = line.split('\t', 1)[0].strip()
            try:
                line_time = datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S')
            except ValueError:
                kept.append(line)
                continue
            if line_time < cutoff:
                removed += 1
            else:
                kept.append(line)
        if removed:
            log_path.write_text(''.join(kept), encoding='utf-8')
            log.info('好感度助手：清理决策日志 %d 行（保留最近 %d 天）', removed, retain_days)
        return removed
    except OSError as exc:
        log.warning('好感度助手：清理决策日志失败 %s', exc)
        return 0


def now_seconds() -> float:
    """当前单调时钟秒数，用于超时判断。"""
    return time.monotonic()
