"""赴约段的识别工具：判断地图开着、读约在哪、读和谁约、判断已进入好感度对话。

手机邀约和密友同行两个流程共用这里的函数；画面区域来自插件自带的
screen_info/partner_meet_map.yml（screen_name = 赴约地图）。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from one_dragon.utils.log_utils import log

from .affinity_dialogue import OptionItem, detect_agent, read_options

if TYPE_CHECKING:
    from cv2.typing import MatLike

    from zzz_od.context.zzz_context import ZContext

MEET_MAP_SCREEN = '赴约地图'
AREA_MAP_PLACE = '地点-标题'
AREA_MAP_ENCOUNTER = '卡片-相遇'
AREA_MAP_NAV = '地图-快捷导航'
AREA_MAP_GO = '按钮-前往'

# 「和波可娜的相遇」→ 取中间的「波可娜」
_ENCOUNTER_PATTERN = re.compile(r'和(.{1,10}?)的相遇')
# 地名里不该出现英文字母；出现就说明读到的是地图英文标注
_ASCII_LETTER = re.compile(r'[A-Za-z]')
# 地图界面上其它短词，读到了也不能当地名
_PLACE_BLACKLIST = {
    '快捷导航', '区域信息', '区域切换', '前往', '出发', '返回',
    '地图', '坐标', '缩放', '平移', '旋转', '合作者',
}

# 拼提示文字用的固定前缀
_HINT_PREFIX = '好感度助手：'


def _area_texts(ctx: ZContext, screen: MatLike, area_name: str) -> list[str]:
    """读指定画面区域的文字；区域缺失返回空列表并记一条 warning。"""
    area = ctx.screen_loader.get_area(MEET_MAP_SCREEN, area_name)
    if area is None:
        log.warning('好感度助手：缺少画面区域「%s / %s」', MEET_MAP_SCREEN, area_name)
        return []
    ocr_list = ctx.ocr_service.get_ocr_result_list(image=screen, rect=area.rect)
    return [str(item.data).strip() for item in ocr_list]


def _is_place_like(text: str) -> bool:
    """判断一段文字像不像地名：2-12 个字、全中文、不在黑名单。"""
    if not text or len(text) < 2 or len(text) > 12:
        return False
    if _ASCII_LETTER.search(text):
        return False
    if text in _PLACE_BLACKLIST:
        return False
    return all('\u4e00' <= char <= '\u9fff' or char in '·・' for char in text)


def read_map_place(ctx: ZContext, screen: MatLike) -> str | None:
    """读地图左上角的地点名；读不到返回 None。"""
    for text in _area_texts(ctx, screen, AREA_MAP_PLACE):
        if _is_place_like(text):
            return text
    return None


def read_encounter_agent(ctx: ZContext, screen: MatLike) -> str | None:
    """从「和 X 的相遇」卡片里读出角色名；读不到返回 None。"""
    for text in _area_texts(ctx, screen, AREA_MAP_ENCOUNTER):
        match = _ENCOUNTER_PATTERN.search(text.replace(' ', ''))
        if match is not None:
            return match.group(1)
    return None


def map_open(ctx: ZContext, screen: MatLike) -> bool:
    """判断赴约地图是否开着：看到「快捷导航」或「前往」就算开着。"""
    return bool(_area_texts(ctx, screen, AREA_MAP_NAV) or _area_texts(ctx, screen, AREA_MAP_GO))


def world_dialogue(ctx: ZContext, screen: MatLike) -> tuple[str | None, list[OptionItem]]:
    """判断是否进了大世界好感度对话：返回 (角色名, 白色选项)。"""
    agent = detect_agent(ctx, screen)
    options = read_options(ctx, screen)
    return agent, options


def _clean_spots(spot: str | list[str] | None) -> list[str]:
    """把「具体去哪」统一成列表：一句话算一项，列表逐项去空去重。"""
    if isinstance(spot, str):
        text = spot.strip()
        return [text] if text else []
    if not spot:
        return []
    result: list[str] = []
    for item in spot:
        text = str(item).strip()
        if text and text not in result:
            result.append(text)
    return result


def _has_place_prefix(item: str, place: str) -> bool:
    """这条去处是不是已经带着地点（「光映广场的俱乐部」/「光映广场HIA俱乐部」）。"""
    return bool(place) and (item.startswith(place) or '的' in item)


def _join_place(place: str | None, spot: str | list[str] | None) -> str | None:
    """把「哪张卡」和「到了以后具体去哪」拼成一句地名，避免重复。

    现在表格里是一对一对填的，存下来的 spot 通常已经写成「光映广场的俱乐部」；
    老数据只写「HIA俱乐部」时，用 place 补成「光映广场的HIA俱乐部」。
    多个去处时：都带地点就按「A / B」列出来，否则退回「光映广场（A / B）」。
    """
    place_text = (place or '').strip()
    spots = _clean_spots(spot)
    if not spots:
        return place_text or None
    if len(spots) == 1:
        one = spots[0]
        if place_text and not _has_place_prefix(one, place_text):
            return f'{place_text}的{one}'
        return one
    if all(_has_place_prefix(item, place_text) for item in spots):
        return ' / '.join(spots)
    if place_text:
        return f'{place_text}（{" / ".join(spots)}）'
    return ' / '.join(spots)


def build_hint(place: str | None, agent: str | None, spot: str | list[str] | None = None) -> str:
    """拼一句给玩家的提示：走到哪、找谁、到了会怎样。

    place 是「选择同行区域」上那张卡的地点（例如 光映广场），spot 是到了以后
    具体去哪（例如 HIA俱乐部），可以给多个；两个都填就拼成「光映广场的HIA俱乐部」。
    """
    target = _join_place(place, spot)
    if target and agent:
        return f'{_HINT_PREFIX}请自己走到「{target}」，跟 {agent} 对话；到了自动选选项'
    if target:
        return f'{_HINT_PREFIX}请自己走到「{target}」；到了出现好感度对话就自动选选项'
    if agent:
        return f'{_HINT_PREFIX}请走到 {agent} 约好的地点；到了出现好感度对话就自动选选项'
    return (
        f'{_HINT_PREFIX}请按 M 打开地图看约在哪个地点，自己走过去；'
        '出现好感度对话后自动选选项'
    )


def build_meet_hint(entries: list[tuple[str, list[str]]], agent: str | None) -> str:
    """拼多个同行区域的提示：每个区域写「地点：去处、去处」，一次说清这次能去哪几个地方。

    entries 是 `meet.yml` 里的 [(地点, [去处…]), …]；一个都没填就退回老提示。
    """
    parts: list[str] = []
    for place, spots in entries or []:
        place_text = (place or '').strip()
        spot_list = _clean_spots(spots)
        if not place_text and not spot_list:
            continue
        if place_text and spot_list:
            parts.append(f'{place_text}：{"、".join(spot_list)}')
        elif place_text:
            parts.append(place_text)
        else:
            parts.append('、'.join(spot_list))
    if not parts:
        return build_hint(None, agent)
    target = '；'.join(parts)
    if agent:
        return f'{_HINT_PREFIX}请自己走到「{target}」，跟 {agent} 对话；到了自动选选项'
    return f'{_HINT_PREFIX}请自己走到「{target}」；到了出现好感度对话就自动选选项'