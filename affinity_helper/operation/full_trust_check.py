"""查满好感流程：去合作者界面逐个角色看好感度，把好感已满的人记下来。

判据（用户确认）：角色详情页顶部信赖进度条上有 4 个表情圆，4 个全亮（没有灰的）
= 好感度已满。表情圆读不准（数量不是 4 个、被动画遮住等）时，才打开「信赖奖励」
弹窗看「提升信赖至『信赖』」那一行的按钮：领取/已领取=满，未领取/未解锁=未满；
两条路都读不准就停下报错，不猜。不能只看有没有「密友同行」按钮（第二等阶就会出现）。

流程分两层：先按左侧阵营列表逐个点阵营，再查这个阵营里的角色卡（超过 4 张就点右箭头翻页）。
按「一个节点只做一件事」拆开，任何一步做不成都停下报错，
上层会写明停在哪个节点、附截图，不会悄悄跳过：
准备传送 → 打开合作者 → 读取阵营 → 选阵营 → 读取列表 → 点角色 → 读表情条
（读不准→信赖奖励弹窗）→ 读取列表 …（查完本阵营的角色卡）→ 读取阵营
（这一屏都查过就往下滚，滚出新的阵营名算还有）→ 阵营滚动 … → 查满收工。
"""

from __future__ import annotations

import re
import time
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

import cv2
import numpy as np

from one_dragon.base.geometry.point import Point
from one_dragon.base.operation.operation_edge import node_from
from one_dragon.base.operation.operation_node import operation_node
from one_dragon.base.operation.operation_round_result import OperationRoundResult
from one_dragon.utils.log_utils import log
from zzz_od.operation.transport import Transport
from zzz_od.operation.zzz_operation import ZOperation

from .trust_shared import popup_only_names as shared_popup_names

if TYPE_CHECKING:
    from zzz_od.context.zzz_context import ZContext

    from ..config import AffinityHelperConfig

# 本流程用到的画面区域，来自插件自带的 screen_info/partner_trust.yml。
SCREEN_NAME = '合作者'
AREA_MENU_PANEL = '标题-功能菜单'
AREA_CURRENT = '角色-当前'
AREA_TRUST_BUTTON = '按钮-信赖奖励'
AREA_INVITE_BUTTON = '按钮-前往邀约'
AREA_ROLE_LIST = '角色-底部列表'
AREA_TRUST_TITLE = '标题-信赖奖励'
AREA_TRUST_LIST = '信赖奖励-列表'
AREA_TRUST_BUTTON_STATE = '信赖档-按钮'
AREA_TRUST_FACES = '信赖-表情条'
AREA_CLOSE_PANEL = '按钮-关闭弹窗'
AREA_PAGE_NEXT = '按钮-翻页(右)'
AREA_PAGE_PREV = '按钮-翻页(左)'
AREA_FACTION_LIST = '阵营-列表'
AREA_FACTION_UP = '按钮-阵营上翻'
AREA_FACTION_DOWN = '按钮-阵营下翻'
AREA_BACK = '按钮-返回'


class FullTrustCheckOperation(ZOperation):
    """逐个角色查好感是否已满，把满的角色名写进 full_agents。"""

    # 判据文字：OCR 命中这些词就认定对应状态，可按实机识别结果修改。
    TEXT_MENU_PARTNER = '合作者'
    TEXT_TRUST_REWARD = '信赖奖励'
    TEXT_TRUST_INVITE = '前往邀约'
    TEXT_TRUST_ROW = '提升信赖至'
    TEXT_TRUST_TIER = '信赖'
    TEXT_TIER_NEAR = '亲近'
    TEXT_TIER_EARLY = ('友好', '亲近')  # 信赖之前的档位：只要有一档没做完，就肯定没满
    TEXT_CLAIMED = '已领取'
    TEXT_CLAIMABLE = '领取'
    TEXT_NOT_CLAIMED = '未领取'
    TEXT_LOCKED = ('未解锁', '未达成', '未开启', '未完成')
    # 还没获得这个角色时，「信赖奖励」那一块不是档位列表，而是一段灰掉的解锁说明。
    # 实测（珂蕾妲·贝洛伯格）读到：「达成以下条件可解锁信赖事件」「获得代理人」
    # 「完成委托「安比的困扰」」「完成代理人秘闻『满级小学生』」——没有已领取/未完成按钮。
    # 没获得肯定不可能满，所以判「没满」直接跳过，绝不再因为读不到档位而整场报错。
    TEXT_NOT_OWNED: tuple[str, ...] = ('获得代理人', '达成以下条件', '解锁信赖事件')

    # 这些词不是角色名/阵营名，是界面上的固定文字，读列表时要排掉。
    SKIP_WORDS = (
        '合作者', '信赖奖励', '前往邀约', '已领取', '未领取', '未解锁', '查看详情', '信赖',
        '阵营', '地区', '街区', '代理人',
    )

    MAX_MENU_RETRY = 20  # 按 ~ 后最多等多少轮功能菜单
    MENU_PANEL_MIN_CJK = 2  # 「标题-功能菜单」区域里至少读到这么多段汉字，才算功能菜单真的打开了
    MAX_ROLE_RETRY = 30  # 单个动作的重试上限（兼容旧用法）
    MAX_ROLE_TOTAL = 80  # 一次运行最多查多少个角色，防止翻页停不下来时死循环
    MAX_CARD_PAGE = 12  # 单个阵营最多翻多少页卡片
    MAX_LIST_MISS = 3  # 连续这么多轮读不到角色/阵营列表，就回「打开合作者」重来
    MAX_REOPEN = 3  # 重开几次合作者界面还读不到列表就报错停
    MAX_OPEN_TRUST_RETRY = 3  # 点「信赖奖励」尝试几次
    MAX_READ_RETRY = 4  # 读信赖档状态重试几次（弹窗列表能滚，多给两次滚动机会）
    MAX_CLICK_ROLE_RETRY = 2  # 点角色后名字不对，最多再点几次

    # 阵营层的限制：左侧阵营列表一次显示 6 行，往下滚能看到更多阵营。
    MAX_FACTION = 30  # 最多查多少个阵营，防止阵营列表滑不到头时死循环
    MAX_FACTION_SCROLL = 60  # 单个阵营最多往上滑几次（每个阵营重新数；阵营多也不怕）
    FACTION_STILL_ROUNDS = 3  # 连续这么多次滑动后整列文字（名字+位置）完全没变，就当到底了
    MAX_FACTION_CLICK_RETRY = 2  # 点阵营后没切换，最多再点几次

    # 翻页箭头「亮/暗」判据：亮着的箭头是大片高亮像素，暗的是灰的。
    # 截图实测第一页：右箭头亮像素约 8.7%、左箭头约 1.3%，中间取 3.5% 当分界。
    ARROW_LIT_RATIO = 3.5  # 区域里亮像素占比（百分比）达到这个值算「亮」
    ARROW_VAL_MIN = 170  # 亮度下限（V）
    ARROW_SAT_MAX = 70  # 饱和度上限（S），亮白/亮灰的箭头饱和度都不高

    # 表情条判据：在「信赖-表情条」区域里找 4 个彩色圆（实测截图是 65x65 像素）。
    FACE_COUNT = 4  # 进度条上一共几个表情圆
    FACE_SAT_MIN = 90  # 饱和度低于这个值算灰色，不算亮
    FACE_VAL_MIN = 90  # 亮度低于这个值算暗，不算亮
    FACE_WIDTH_MIN = 50  # 圆块宽度下限（像素）
    FACE_WIDTH_MAX = 85  # 圆块宽度上限
    FACE_HEIGHT_MIN = 50  # 圆块高度下限
    FACE_HEIGHT_MAX = 85  # 圆块高度上限
    FACE_AREA_MIN = 1200  # 圆块面积下限，过滤小色块
    FACE_PATCH_RADIUS = 35  # 以圆心为中心取正方形算占比时的半边长
    FACE_LIT_RATIO = 0.35  # 方框里彩色像素占比达到这个值算这个表情亮着

    # 跟异格角色共用一条信赖度的本体：卡片上那 4 个表情不代表异格角色，
    # 一律走「信赖奖励」弹窗看档位，这样记下的结论对本体和异格都成立。
    # 具体名单不写死：由 trust_shared 从角色表自动认（星辉比利→比利、零号安比→安比），
    # 以后出新异格不用改代码。这里只留自动认不出时的手工补充。
    POPUP_ONLY_AGENTS: tuple[str, ...] = ()

    def __init__(
        self,
        ctx: ZContext,
        config: AffinityHelperConfig,
        full_agents: set[str],
        only_agents: set[str] | None = None,
        skip_first_transport: bool = False,
        force_popup_agents: set[str] | None = None,
    ) -> None:
        """full_agents 由调用方传入，本流程往里填好感已满的角色名。

        only_agents 不为空时只查这些人（手机邀约时「橙色表情看不清」才会这样点名叫查），
        其它角色卡直接算查过、不点开，查完这几个人就收工。

        skip_first_transport 为 True 时，第一次进「准备传送」不再传送：手机模式一轮里
        已经传过一次，后面的补查接着在同一个地方跑就行。

        force_popup_agents 里的人不看顶部 4 个表情，直接开「信赖奖励」弹窗看档位：
        「星辉比利」这种异格角色跟本体共用一条信赖度，卡片上的 4 个表情是本体自己的，
        不代表它，只能看档位领取情况。
        """
        super().__init__(ctx, op_name='查满好感')
        self.config = config
        self.full_agents = full_agents
        self.skip_first_transport = skip_first_transport
        self.only_agents: set[str] | None = (
            {self._norm(name) for name in only_agents} if only_agents else None
        )
        self.force_popup: set[str] = (
            {self._norm(name) for name in force_popup_agents} if force_popup_agents else set()
        )
        self.processed: set[str] = set()
        self.processed_factions: set[str] = set()
        self.current_faction: str | None = None
        self.current_target: str | None = None
        self.faction_visible: set[str] = set()
        self.faction_scroll_count = 0
        self.faction_no_new = 0
        self.faction_click_retry = 0
        self.open_retry = 0
        self.list_miss = 0
        self.reopen_count = 0
        self.page_count = 0
        self.click_role_retry = 0
        self.open_trust_retry = 0
        self.read_retry = 0
        self.close_retry = 0
        self.face_judged = 0  # 靠表情条判出结果的次数
        self.panel_judged = 0  # 靠信赖奖励弹窗兜底判出结果的次数
        self._transported = False  # 本轮是否已经传送过（跳过再传送用）

    def _only_agents_done(self) -> bool:
        """只查指定角色时，这些角色都查过了就返回 True（可以提前收工）。

        卡片上写的是全名（如「比利·奇德」），指定角色里是短名（「比利」），
        所以要按包含关系认，不能直接比字符串。
        """
        if self.only_agents is None:
            return False
        return all(self._agent_checked(agent) for agent in self.only_agents)

    def _agent_checked(self, agent: str) -> bool:
        """这个角色短名是不是已经在查过的名单里（卡片上的全名也算）。"""
        if not agent:
            return False
        for done in self.processed:
            if done == agent or (len(agent) >= 2 and agent in done):
                return True
        return False

    def _name_wanted(self, name: str) -> bool:
        """卡片上的这个名字是不是我们要查的其中之一。"""
        if self.only_agents is None:
            return True
        plain = self._norm(name)
        for agent in self.only_agents:
            if agent == plain or (len(agent) >= 2 and agent in plain):
                return True
        return False

    def _force_popup(self, name: str) -> bool:
        """这个名字是不是只能靠「信赖奖励」弹窗看档位（表情条不代表它）。

        三类：调用方点名叫查的异格角色；跟异格角色共用一条信赖度的本体
        （「比利」——他的 4 个表情只代表他自己，不代表「星辉比利」，
        所以干脆一律看档位，这样记下来的「满」对两边都算数）；以及手工补充表里的名字。
        """
        plain = self._norm(name)
        pool = (
            {self._norm(agent) for agent in self.POPUP_ONLY_AGENTS}
            | {self._norm(agent) for agent in shared_popup_names()}
            | self.force_popup
        )
        for agent in pool:
            if agent == plain or (len(agent) >= 2 and agent in plain):
                return True
        return False

    # ---------- 状态机节点 ----------

    @operation_node(name='准备传送', is_start_node=True)
    def check_prepare(self) -> OperationRoundResult:
        """传送到录像店-房间：knock knock 只在这个范围里能用。"""
        if self.skip_first_transport and not self._transported:
            self._transported = True
            log.info('查满好感：本轮已经传送过，跳过再传送')
            return self.round_success()
        op = Transport(self.ctx, '录像店', '房间')
        result = op.execute()
        if not result.success:
            return self.round_fail(f'传送到录像店-房间失败：{result.status}')
        self._transported = True
        return self.round_success()

    @node_from(from_name='准备传送')
    @node_from(from_name='读取阵营', status='reopen')
    @node_from(from_name='读取列表', status='reopen')
    @operation_node(name='打开合作者')
    def check_open_partner(self) -> OperationRoundResult:
        """按 ~ 打开功能菜单，点「合作者」；进入后确认能看到「信赖奖励」按钮。"""
        self.open_retry += 1
        if self.open_retry > self.MAX_MENU_RETRY:
            return self.round_fail(
                f'按 ~ 打开功能菜单后 {self.MAX_MENU_RETRY} 轮仍没进入「合作者」界面；'
                '请确认已传送到录像店-房间、游戏窗口在前台、按 ~ 能打开功能菜单'
            )

        if self._partner_screen_ready():
            self.open_retry = 0
            return self.round_success('partner_opened')

        menu_texts = self._area_texts(AREA_MENU_PANEL)
        target = self._find_pos(menu_texts, self.TEXT_MENU_PARTNER)
        if target is not None:
            self.ctx.controller.click(target)
            time.sleep(1.0)
            return self.round_wait('已点「合作者」，等待界面打开', wait=0.4)

        words = [text for text, _pos in menu_texts]
        cjk_words = [text for text in words if self._has_cjk(text)]
        if len(cjk_words) >= self.MENU_PANEL_MIN_CJK:
            # 菜单已经开着，只是没读到「合作者」：别再按 ~，免得把菜单关掉。
            log.info('功能菜单区域读到：%s', '、'.join(words))
            return self.round_wait('功能菜单已打开，但没读到「合作者」，等待', wait=0.6)

        # 大世界右上角那排快捷键（C/F1/F2/F3/F4/Enter/M/N/P）也会被这块区域框进来，
        # 但它们全是拉丁字母，没有汉字，所以不能用「区域里有字」判断菜单开没开。
        if words:
            log.info('功能菜单区域只读到：%s（没有汉字，判定菜单还没开）', '、'.join(words))

        self._press_menu_key()
        return self.round_wait('功能菜单没出现，按 ~ 重试', wait=0.8)

    @node_from(from_name='打开合作者', status='partner_opened')
    @node_from(from_name='阵营滚动', status='scrolled')
    @node_from(from_name='读取列表', status='faction_done')
    @operation_node(name='读取阵营')
    def check_read_faction(self) -> OperationRoundResult:
        """读左侧阵营列表：没查过的阵营就点它；都查过了就看 ▼ 还亮不亮，决定继续往下滚还是收工。"""
        rows = self._faction_rows()
        if not rows:
            self.list_miss += 1
            if self.list_miss >= self.MAX_LIST_MISS:
                self.list_miss = 0
                self.reopen_count += 1
                if self.reopen_count > self.MAX_REOPEN:
                    return self.round_fail(
                        '重新打开合作者界面 3 次仍读不到左侧阵营列表；'
                        '可能是画面没在合作者界面，或坐标表里的「阵营-列表」没框对'
                    )
                self.current_faction = None
                return self.round_success('reopen')
            return self.round_wait('左侧没读到阵营名字，等待重试', wait=0.6)
        self.list_miss = 0
        self.reopen_count = 0  # 同「读取列表」：读到了就清零，只算连续读不到
        self.faction_visible = {self._norm(name) for name, _pos in rows}

        # 只查指定角色时：这些人都查过就收工，不用再挨个阵营翻。
        if self._only_agents_done():
            log.info('查满好感：指定的角色都查过了，提前收工')
            return self.round_success('factions_done')

        # 刚进合作者时游戏已经把某个阵营选中了（黄底那一行），它的角色卡就在底下，
        # 不用再点，直接查；只有它还没查过时才走这条路。
        if self.current_faction is None:
            selected = self._selected_faction(rows)
            if selected is not None and self._norm(selected) not in self.processed_factions:
                log.info('查满好感：进入合作者时已选中的阵营是「%s」，直接扫描', selected)
                self._start_faction(selected)
                return self.round_success('faction_ready')

        pending = [name for name, _pos in rows if self._norm(name) not in self.processed_factions]
        if pending:
            self.current_faction = pending[0]
            self.faction_click_retry = 0
            return self.round_success('faction_pending')

        if len(self.processed_factions) >= self.MAX_FACTION:
            return self.round_fail(
                f'已经查了 {self.MAX_FACTION} 个阵营还没到头，可能阵营列表滚不到底或「阵营-列表」框错了'
            )

        # 这一屏的阵营都查过了：不管界面上有没有「▼」小箭头，都先往下滚看看。
        # 早期版本靠「▼ 亮不亮」判断还有没有阵营，但那个箭头在实机截图里根本框不到
        # （135,965,250,1050 那块是左下角的彩色底图，亮像素占比 0%），阵营多到一屏放不下时会直接
        # 误判成「到底了」把后面整个阵营漏掉。改成「滚了之后有没有冒出新的阵营名」来判断。
        log.info(
            '查满好感：这一屏 %d 个阵营都查过了，往下翻看看还有没有更多阵营',
            len(rows),
        )
        return self.round_success('faction_scroll')

    @node_from(from_name='读取阵营', status='faction_pending')
    @operation_node(name='选阵营')
    def check_click_faction(self) -> OperationRoundResult:
        """点阵营列表里的这一行，并确认真的切过去了（黄底变到这一行，或底部角色卡换了一批）。"""
        target = self.current_faction
        if target is None:
            return self.round_fail('内部状态丢失：要点的阵营是空的')

        pos = self._find_faction_pos(target)
        if pos is None:
            self.faction_click_retry += 1
            if self.faction_click_retry > self.MAX_FACTION_CLICK_RETRY + 2:
                return self.round_fail(f'阵营列表里能读到「{target}」，但按名字找不到可点的位置')
            return self.round_wait(f'没找到「{target}」这一行，等待重试', wait=0.5)

        before = {self._norm(name) for name in self._role_names()}
        self.ctx.controller.click(pos)
        time.sleep(0.9)
        self.screenshot()
        selected = self._selected_faction(self._faction_rows())
        after = {self._norm(name) for name in self._role_names()}
        if selected is not None and self._same_agent(selected, target):
            log.info('查满好感：已切到阵营「%s」（黄底已移到这一行）', target)
            self._start_faction(target)
            return self.round_success('faction_selected')
        if after and after != before:
            log.info('查满好感：点了阵营「%s」，底部角色卡已换人 %s', target, sorted(after))
            self._start_faction(target)
            return self.round_success('faction_selected')

        self.faction_click_retry += 1
        if self.faction_click_retry >= self.MAX_FACTION_CLICK_RETRY:
            return self.round_fail(
                f'点了阵营「{target}」这一行，但底部角色没变、黄底也没切到它；'
                '可能是点空了，或阵营列表还在滚动'
            )
        return self.round_wait(f'点了「{target}」没切换，再点一次', wait=0.4)

    @node_from(from_name='读取阵营', status='faction_scroll')
    @operation_node(name='阵营滚动')
    def check_scroll_faction(self) -> OperationRoundResult:
        """按住往上游一下左边那个阵营列表（这个列表不认鼠标滚轮）。

        「到底了」的判据不是「有没有冒出新的阵营名」，而是「滑完这一列文字
        （名字 + 所在位置）一个都没变」：只滑了半行时名字还是原来那几个，
        但每行会整体上移，位置变了就说明还能继续滑，不能当成到底。
        连续 FACTION_STILL_ROUNDS 轮滑完完全没变化，才认为真的到底了。
        """
        if self.faction_scroll_count >= self.MAX_FACTION_SCROLL:
            log.warning(
                '查满好感：阵营列表往上滑了 %d 次，一直还有新的阵营冒出来，先按到底处理；'
                '如果确实还有阵营没查到，把日志发我，我把上限调大',
                self.MAX_FACTION_SCROLL,
            )
            return self.round_success('faction_done')

        before = self._faction_snapshot()
        area_rect = self.ctx.screen_loader.get_area(SCREEN_NAME, AREA_FACTION_LIST).rect
        cx = (area_rect.x1 + area_rect.x2) // 2
        start_y = min(area_rect.y2 - 40, area_rect.y1 + int((area_rect.y2 - area_rect.y1) * 0.82))
        end_y = max(area_rect.y1 + 40, area_rect.y1 + int((area_rect.y2 - area_rect.y1) * 0.18))
        # 第一个参数是终点：从下面往上拖，列表就往下翻，能看到后面的阵营
        self.ctx.controller.drag_to(Point(cx, end_y), Point(cx, start_y), duration=0.8)
        time.sleep(0.8)
        self.screenshot()
        self.faction_scroll_count += 1

        after = self._faction_snapshot()
        self.faction_visible = {name for name, _y in after}
        new_names = {name for name, _y in after} - {name for name, _y in before}
        if new_names:
            self.faction_no_new = 0
            log.info('查满好感：阵营列表往上滑，看到新阵营 %s', sorted(new_names))
            return self.round_success('scrolled')
        if after != before:
            # 名单没变但整列位置动了＝还在滑（只滑了半行的情形），不能算到底
            self.faction_no_new = 0
            log.info('查满好感：阵营列表滑了一点（位置变了），继续滑')
            return self.round_success('scrolled')

        self.faction_no_new += 1
        if self.faction_no_new >= self.FACTION_STILL_ROUNDS:
            log.info('查满好感：阵营列表连续 %d 次滑动完全没变化，按到底处理', self.faction_no_new)
            return self.round_success('faction_done')
        return self.round_wait('阵营列表没滑动，再试一次', wait=0.4)

    @node_from(from_name='读取阵营', status='faction_ready')
    @node_from(from_name='选阵营', status='faction_selected')
    @node_from(from_name='关闭信赖奖励', status='panel_closed')
    @node_from(from_name='读表情条', status='faces_full')
    @node_from(from_name='读表情条', status='faces_not_full')
    @operation_node(name='读取列表')
    def check_read_list(self) -> OperationRoundResult:
        """读底部 4 张角色卡：有没查过的就点它；都查过就点右箭头翻页。"""
        if self._trust_panel_open():
            return self.round_success('close_panel')

        names = self._role_names()
        if not names:
            self.list_miss += 1
            if self.list_miss >= self.MAX_LIST_MISS:
                self.list_miss = 0
                self.reopen_count += 1
                if self.reopen_count > self.MAX_REOPEN:
                    return self.round_fail(
                        '重新打开合作者界面 3 次仍读不到底部角色列表；'
                        '可能是角色卡名字被遮挡，或坐标表里的「角色-底部列表」没框对'
                    )
                return self.round_success('reopen')
            return self.round_wait('底部没读到角色名字，等待重试', wait=0.6)
        self.list_miss = 0
        self.reopen_count = 0  # 读到了就清零：只算「连着读不到」的次数，别把偶尔一次攒成整场失败

        pending = [name for name in names if self._norm(name) not in self.processed]
        if self.only_agents is not None:
            # 只查指定角色：别人直接算查过，不点开（省时间，也避免误点）。
            for name in list(pending):
                if not self._name_wanted(name):
                    self.processed.add(self._norm(name))
                    pending.remove(name)
        if self.only_agents is not None and self._only_agents_done():
            log.info('查满好感：指定的角色都查过了，提前收工')
            return self.round_success('factions_done')
        if pending:
            self.current_target = pending[0]
            self.click_role_retry = 0
            self.open_trust_retry = 0
            self.read_retry = 0
            return self.round_success('has_target')

        if len(self.processed) >= self.MAX_ROLE_TOTAL:
            return self.round_fail(
                f'已经查了 {len(self.processed)} 个角色还没扫完，可能翻页停不下来，'
                '或「角色-底部列表」框错了'
            )

        # 这一页都查过了：先看右箭头亮不亮。暗=这个阵营的角色卡到底了；亮=右边还有。
        # 左箭头只打日志（亮=左边还有上一页），翻页方向只认右箭头。
        lit_next = self._arrow_lit(AREA_PAGE_NEXT)
        lit_prev = self._arrow_lit(AREA_PAGE_PREV)
        log.info(
            '查满好感：阵营「%s」底部箭头亮像素 左=%s 右=%s（>=%.1f%% 算亮）',
            self.current_faction or '未知',
            '判不了' if lit_prev is None else f'{lit_prev:.2f}%',
            '判不了' if lit_next is None else f'{lit_next:.2f}%',
            self.ARROW_LIT_RATIO,
        )
        if lit_next is not None and lit_next < self.ARROW_LIT_RATIO:
            log.info('查满好感：阵营「%s」已查完（右箭头不亮）', self.current_faction or '未知')
            self.current_faction = None
            self._reset_card_paging()
            return self.round_success('faction_done')

        if self.page_count >= self.MAX_CARD_PAGE:
            log.warning(
                '查满好感：阵营「%s」翻了 %d 页还没翻到头，先按查完处理（可能有角色没查到，'
                '把日志发我看是不是翻页坐标要调）',
                self.current_faction or '未知', self.MAX_CARD_PAGE,
            )
            self.current_faction = None
            self._reset_card_paging()
            return self.round_success('faction_done')

        before = {self._norm(name) for name in names}
        arrow = self._area_center(AREA_PAGE_NEXT)
        if arrow is None:
            log.warning('查满好感：画面坐标表里没有「按钮-翻页(右)」，按这个阵营查完处理')
            self.current_faction = None
            self._reset_card_paging()
            return self.round_success('faction_done')
        self.ctx.controller.click(arrow)
        time.sleep(0.7)
        self.screenshot()
        after = {self._norm(name) for name in self._role_names()}
        if after == before:
            # 点箭头没翻动，改成把角色条拖一下（坐标在「角色-底部列表」里取，界面改了也不会拖到别处）
            card_area = self.ctx.screen_loader.get_area(SCREEN_NAME, AREA_ROLE_LIST)
            if card_area is not None:
                rect = card_area.rect
                y_mid = (rect.y1 + rect.y2) // 2
                start = Point(rect.x1 + 60, y_mid)
                end = Point(rect.x2 - 60, y_mid)
                self.ctx.controller.drag_to(end, start, duration=0.5)
                time.sleep(0.8)
                self.screenshot()
                after = {self._norm(name) for name in self._role_names()}
        if after == before:
            log.warning(
                '查满好感：阵营「%s」点箭头和拖动都没翻出新的角色卡（右箭头亮度 %s），按查完处理',
                self.current_faction or '未知',
                '判不了' if lit_next is None else f'{lit_next:.2f}%',
            )
            self.current_faction = None
            self._reset_card_paging()
            return self.round_success('faction_done')
        self.page_count += 1
        log.info(
            '查满好感：阵营「%s」翻到第 %d 页，当前底部角色 %s',
            self.current_faction or '未知', self.page_count, sorted(after),
        )
        return self.round_wait('翻到下一页角色', wait=0.3)

    @node_from(from_name='读取列表', status='has_target')
    @operation_node(name='点角色')
    def check_click_role(self) -> OperationRoundResult:
        """点中目标角色卡，并核对顶部显示的名字确实是它。"""
        target = self.current_target
        if target is None:
            return self.round_fail('内部状态丢失：要点的角色是空的')

        pos = self._find_role_pos(target)
        if pos is None:
            self.click_role_retry += 1
            if self.click_role_retry > self.MAX_CLICK_ROLE_RETRY + 2:
                return self.round_fail(f'列表里能读到「{target}」，但按名字找不到可点的卡片位置')
            return self.round_wait(f'没找到「{target}」的卡片位置，等待重试', wait=0.5)

        self.ctx.controller.click(pos)
        time.sleep(0.9)
        self.screenshot()
        shown = self._current_agent()
        if shown is not None and self._same_agent(shown, target):
            log.info('查满好感：已选中「%s」（顶部显示「%s」）', target, shown)
            return self.round_success('role_selected')

        self.click_role_retry += 1
        if self.click_role_retry >= self.MAX_CLICK_ROLE_RETRY:
            return self.round_fail(
                f'点了「{target}」的卡片，但顶部显示的是「{shown or "读不到"}」；'
                '可能是点错了卡，或角色列表还在切换'
            )
        return self.round_wait(f'顶部名字不是「{target}」，再点一次', wait=0.4)

    @node_from(from_name='点角色', status='role_selected')
    @operation_node(name='读表情条')
    def check_read_faces(self) -> OperationRoundResult:
        """看顶部信赖进度条的 4 个表情：全亮=好感已满，有灰的=未满。

        找不到 4 个圆就算这一页读不准，交给「信赖奖励」弹窗兜底，绝不按「未满」蒙。
        """
        name = self.current_target or '未知角色'
        if self._not_owned_notice():
            # 没获得这个角色：信赖那一块是灰的解锁说明，根本没有档位。
            # 没获得就不可能有信赖度，直接按「没满」记下来跳过，别再去点「信赖奖励」然后报错。
            log.info(
                '查满好感：%s 还没获得（这一页写着「达成以下条件可解锁信赖事件」「获得代理人」），'
                '肯定没满，跳过', name,
            )
            self.face_judged += 1
            self.processed.add(self._norm(name))
            return self.round_success('faces_not_full')
        if self._force_popup(name):
            log.info(
                '查满好感：%s 是跟本体共用一条信赖度的异格角色，卡片上那 4 个表情是本体自己的、'
                '不代表它，直接打开「信赖奖励」看档位领取情况', name,
            )
            self.open_trust_retry = 0
            self.read_retry = 0
            return self.round_success('faces_unclear')
        result = self._read_trust_faces()
        if result is None:
            log.info('查满好感：%s 的表情条读不准，改用信赖奖励弹窗判断', name)
            self.open_trust_retry = 0
            self.read_retry = 0
            return self.round_success('faces_unclear')

        full, ratios = result
        self.face_judged += 1
        self.processed.add(self._norm(name))
        ratio_text = '、'.join(f'{ratio:.2f}' for ratio in ratios)
        if full:
            self.full_agents.add(name)
            log.info('查满好感：%s 好感已满（4 个表情全亮，占比 %s）', name, ratio_text)
            return self.round_success('faces_full')
        log.info('查满好感：%s 好感未满（表情没全亮，占比 %s）', name, ratio_text)
        return self.round_success('faces_not_full')

    @node_from(from_name='读表情条', status='faces_unclear')
    @operation_node(name='打开信赖奖励')
    def check_open_trust(self) -> OperationRoundResult:
        """点「信赖奖励」按钮，并确认弹窗真的打开了。"""
        if self._trust_panel_open():
            self.open_trust_retry = 0
            return self.round_success('panel_opened')
        if self._not_owned_notice():
            # 没获得的角色没有弹窗可开，那一块是嵌在详情页里的解锁说明；
            # 直接当「面板已到位」，交给「读信赖状态」判没满，免得连点三次后整场报错。
            self.open_trust_retry = 0
            return self.round_success('panel_opened')

        self.open_trust_retry += 1
        if self.open_trust_retry > self.MAX_OPEN_TRUST_RETRY:
            return self.round_fail(
                f'角色「{self.current_target or "未知"}」这一页找不到或点不开「信赖奖励」按钮'
            )

        pos = self._find_pos(self._area_texts(AREA_TRUST_BUTTON), self.TEXT_TRUST_REWARD)
        if pos is None:
            return self.round_wait('没看到「信赖奖励」按钮，等待', wait=0.5)
        self.ctx.controller.click(pos)
        time.sleep(1.0)
        return self.round_wait('已点「信赖奖励」，等待弹窗打开', wait=0.4)

    @node_from(from_name='打开信赖奖励', status='panel_opened')
    @operation_node(name='读信赖状态')
    def check_read_trust(self) -> OperationRoundResult:
        """读「信赖」那一档的奖励按钮：已领取/领取=满，未领取/未解锁=未满。"""
        name = self.current_target or '未知角色'
        if self._not_owned_notice():
            log.info('查满好感：%s 还没获得（信赖奖励那一块是灰的解锁说明，不是档位列表），肯定没满', name)
            self.panel_judged += 1
            self.processed.add(self._norm(name))
            self.read_retry = 0
            return self.round_success('state_read')

        state = self._read_trust_state()
        if state is None:
            self.read_retry += 1
            if self.read_retry > self.MAX_READ_RETRY:
                return self.round_fail(
                    f'角色「{self.current_target or "未知"}」的信赖奖励弹窗里没读到「信赖」档的奖励状态；'
                    '可能是文字识别失败或弹窗还没加载完'
                )
            # 读不到多半是「信赖」那档被弹窗顶边/底边截掉了：第 2 次先向下滚一屏，
            # 第 3 次向上滚回去，第 4 次再向下，反复两遍再放弃。
            if self.read_retry >= 2:
                self._scroll_trust_list(3 if self.read_retry % 2 == 0 else -3)
            return self.round_wait('没读到信赖档奖励状态，重试', wait=0.6)

        name = self.current_target or '未知角色'
        self.panel_judged += 1
        if state:
            self.full_agents.add(name)
            log.info('查满好感：%s 好感已满（信赖档奖励已领取）', name)
        else:
            log.info('查满好感：%s 好感未满（信赖档奖励未领取）', name)
        self.processed.add(self._norm(name))
        self.read_retry = 0
        return self.round_success('state_read')

    @node_from(from_name='读信赖状态', status='state_read')
    @node_from(from_name='读取列表', status='close_panel')
    @operation_node(name='关闭信赖奖励')
    def check_close_trust(self) -> OperationRoundResult:
        """点弹窗右上角的 X 关掉；X 点两下还关不掉再按 ESC，仍不行就报错停。"""
        if not self._trust_panel_open():
            self.close_retry = 0
            return self.round_success('panel_closed')

        if self.close_retry <= 1:
            # 先连续点两下 X：X 是图标按钮，第一下可能被过场动画吃掉。
            # 只点一下 X 就转按 ESC 的话，ESC 在游戏里是「打开功能菜单」，
            # 反而会多弹出一层菜单盖住画面。
            pos = self._area_center(AREA_CLOSE_PANEL)
            if pos is None:
                return self.round_fail('画面坐标表里没有「按钮-关闭弹窗」，没法关闭信赖奖励弹窗')
            self.ctx.controller.click(pos)
        elif self.close_retry <= 3:
            self.ctx.controller.btn_controller.press('esc', press_time=0.05)
        else:
            return self.round_fail(
                f'角色「{self.current_target or "未知"}」的信赖奖励弹窗关不掉'
                '（点了两次 X、按了两次 ESC 都没关闭）'
            )
        self.close_retry += 1
        return self.round_wait('关闭信赖奖励弹窗', wait=0.6)

    @node_from(from_name='读取阵营', status='factions_done')
    @node_from(from_name='阵营滚动', status='faction_done')
    @node_from(from_name='读取列表', status='factions_done')
    @operation_node(name='查满收工')
    def check_done(self) -> OperationRoundResult:
        """点左上角返回箭头退出合作者界面，带上统计摘要。"""
        for _ in range(3):
            if not self._partner_screen_ready():
                break
            pos = self._area_center(AREA_BACK)
            if pos is None:
                log.warning('查满好感：画面坐标表里没有「按钮-返回」，停在合作者界面不动')
                break
            self.ctx.controller.click(pos)
            time.sleep(0.8)
            self.screenshot()

        if self._partner_screen_ready():
            log.warning('查满好感：点了 3 次返回仍停在合作者界面，请手动确认')

        summary = (
            f'好感已满 {len(self.full_agents)} 人（本次扫描 {len(self.processed)} 人 / '
            f'{len(self.processed_factions)} 个阵营；'
            f'表情判定 {self.face_judged} 人，弹窗兜底 {self.panel_judged} 人）'
        )
        log.info('查满好感完成：%s', summary)
        return self.round_success(summary)

    # ---------- 颜色辅助 ----------

    def _read_trust_faces(self) -> tuple[bool, list[float]] | None:
        """读顶部信赖进度条上的 4 个表情圆。

        Returns:
            第一个值：4 个表情是否全亮（True=好感已满）。
            第二个值：每个圆的彩色像素占比，写进日志方便实机校准。
            找不到正好 4 个圆时返回 None，表示这一页读不准，交给信赖奖励弹窗兜底。
        """
        area = self.ctx.screen_loader.get_area(SCREEN_NAME, AREA_TRUST_FACES)
        if area is None:
            log.warning('查满好感：画面坐标表里没有「%s」，改用信赖奖励弹窗判断', AREA_TRUST_FACES)
            return None
        if self.last_screenshot is None:
            log.warning('查满好感：还没有截图，读不了表情条')
            return None

        rect = area.rect
        crop = self.last_screenshot[rect.y1:rect.y2, rect.x1:rect.x2]
        if crop.size == 0:
            log.warning('查满好感：「%s」区域是空的，读不了表情条', AREA_TRUST_FACES)
            return None

        # 彩色 = 饱和度够高且亮度够高；灰掉的表情饱和度会明显偏低。
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        mask = (
            (hsv[:, :, 1] >= self.FACE_SAT_MIN) & (hsv[:, :, 2] >= self.FACE_VAL_MIN)
        ).astype(np.uint8)

        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        centers: list[tuple[float, float]] = []
        for index in range(1, count):
            width = int(stats[index, cv2.CC_STAT_WIDTH])
            height = int(stats[index, cv2.CC_STAT_HEIGHT])
            pixels = int(stats[index, cv2.CC_STAT_AREA])
            if not (self.FACE_WIDTH_MIN <= width <= self.FACE_WIDTH_MAX):
                continue
            if not (self.FACE_HEIGHT_MIN <= height <= self.FACE_HEIGHT_MAX):
                continue
            if pixels < self.FACE_AREA_MIN:
                continue
            centers.append((float(centroids[index][0]), float(centroids[index][1])))

        if len(centers) != self.FACE_COUNT:
            log.info(
                '查满好感：表情条找到 %d 个圆（应为 %d 个），这一页读不准',
                len(centers), self.FACE_COUNT,
            )
            return None

        centers.sort()
        radius = self.FACE_PATCH_RADIUS
        ratios: list[float] = []
        for cx, cy in centers:
            x0 = max(0, int(cx) - radius)
            y0 = max(0, int(cy) - radius)
            patch = mask[y0:y0 + radius * 2, x0:x0 + radius * 2]
            ratios.append(float(patch.mean()) if patch.size > 0 else 0.0)

        return all(ratio >= self.FACE_LIT_RATIO for ratio in ratios), ratios

    # ---------- OCR 辅助 ----------

    @staticmethod
    def _has_cjk(text: str) -> bool:
        """这段文字里有没有汉字（大世界的快捷键标签全是拉丁字母）。"""
        return any('\u4e00' <= ch <= '\u9fff' for ch in text)

    # ---------- 按键辅助 ----------

    def _press_menu_key(self) -> None:
        """按 `~` 打开功能菜单。

        这里不能用 btn_controller.press('~')：pynput 遇到「要按住 Shift 才打得出来」的
        字符（`~` 在键盘上是 Shift + `）会把按键退化成「Unicode 文本事件」（wVk=0），
        游戏只认虚拟键码，收到就等于没按；字母数字（q、m 这类）键码正常所以没事。
        所以直接用 ` 键的虚拟键码 0xC0（VK_OEM_3）发送。
        """
        btn = self.ctx.controller.btn_controller
        pynput_keyboard = getattr(btn, 'keyboard', None)
        if pynput_keyboard is not None:
            try:
                from pynput.keyboard import KeyCode

                code = KeyCode.from_vk(0xC0)
                pynput_keyboard.press(code)
                time.sleep(0.05)
                pynput_keyboard.release(code)
                return
            except Exception:  # noqa: BLE001 - 发不出去就退回普通按键方式
                log.warning('按 ` 键（菜单键）失败，改用普通按键', exc_info=True)
        btn.press('~', press_time=0.05)

    def _area_texts(self, area_name: str) -> list[tuple[str, Point]]:
        """指定区域 OCR，返回 (文字, 屏幕绝对中心点) 列表。"""
        area = self.ctx.screen_loader.get_area(SCREEN_NAME, area_name)
        if area is None:
            return []
        ocr_map = self.ctx.ocr.crop_and_run_ocr(self.last_screenshot, area.rect)
        items: list[tuple[str, Point]] = []
        for text, match_list in ocr_map.items():
            best = match_list.max
            if best is None:
                continue
            items.append((str(text), best.center + area.left_top))
        return items

    def _area_center(self, area_name: str) -> Point | None:
        """取区域中心点；坐标表里没有这个区域时返回 None。"""
        area = self.ctx.screen_loader.get_area(SCREEN_NAME, area_name)
        if area is None:
            return None
        return area.rect.center

    def _arrow_lit(self, area_name: str) -> float | None:
        """算箭头区域里「亮像素」占的百分比（0-100），达到 ARROW_LIT_RATIO 就算亮着。

        亮着的箭头是白/亮灰的高亮块，灰掉的箭头饱和度、亮度都低。还没截图、坐标表里没有
        这个区域、区域裁出来是空的，都返回 None（表示没法判断）。
        """
        area = self.ctx.screen_loader.get_area(SCREEN_NAME, area_name)
        if area is None:
            log.warning('查满好感：画面坐标表里没有「%s」，没法判断箭头亮不亮', area_name)
            return None
        if self.last_screenshot is None:
            return None
        rect = area.rect
        crop = self.last_screenshot[rect.y1:rect.y2, rect.x1:rect.x2]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        mask = (hsv[:, :, 2] >= self.ARROW_VAL_MIN) & (hsv[:, :, 1] <= self.ARROW_SAT_MAX)
        return float(mask.mean() * 100.0)

    def _faction_rows(self) -> list[tuple[str, Point]]:
        """读左侧阵营列表，返回 (阵营名, 屏幕中心点)，按画面从上到下的顺序。"""
        rows: list[tuple[str, Point]] = []
        seen: set[str] = set()
        for text, pos in self._area_texts(AREA_FACTION_LIST):
            name = self._clean_name(text, max_len=8)
            if name is None:
                continue
            key = self._norm(name)
            if key in seen:
                continue
            seen.add(key)
            rows.append((name, pos))
        return rows

    def _faction_snapshot(self) -> list[tuple[str, int]]:
        """左侧阵营列表当前的样子：[(阵营名, 每行中心 y), ...]，用来判断滑没滑动。

        只看名字会漏掉「只滑了半行」的情况（名字还是那几个、位置却上移了），
        所以把每行的 y 也带上一起比。
        """
        return [(self._norm(name), pos.y) for name, pos in self._faction_rows()]

    def _selected_faction(self, rows: list[tuple[str, Point]]) -> str | None:
        """看哪一行是黄底高亮（= 游戏里当前选中的阵营）；认不出来返回 None。"""
        if self.last_screenshot is None:
            return None
        for name, pos in rows:
            # 名字左边一小块是阵营行的底色；被选中的那一行会大片偏黄
            x0 = max(0, pos.x - 120)
            x1 = max(0, pos.x - 80)
            y0 = max(0, pos.y - 12)
            y1 = pos.y + 12
            patch = self.last_screenshot[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            yellow = (hue >= 10) & (hue <= 40) & (sat >= 90) & (val >= 120)
            if float(yellow.mean()) >= 0.5:
                return name
        return None

    def _find_faction_pos(self, name: str) -> Point | None:
        """在左侧阵营列表里找指定阵营那一行的中心点。"""
        for text, pos in self._faction_rows():
            if self._same_agent(text, name):
                return pos
        return None

    def _start_faction(self, name: str) -> None:
        """记下正在查的阵营，并把卡片翻页计数清零。"""
        self.current_faction = name
        self.processed_factions.add(self._norm(name))
        self.faction_click_retry = 0
        self.faction_scroll_count = 0  # 换了一个阵营，往上滑的次数重新数（原来是全程累计，容易提前当到底）
        self._reset_card_paging()

    def _reset_card_paging(self) -> None:
        self.page_count = 0

    def _find_pos(self, items: list[tuple[str, Point]], keyword: str) -> Point | None:
        """找第一个包含关键词的文字，返回它的中心点。"""
        for text, pos in items:
            if keyword in text:
                return pos
        return None

    def _partner_screen_ready(self) -> bool:
        """看到「信赖奖励」或「前往邀约」按钮，就说明已经在合作者界面了。"""
        for text, _pos in self._area_texts(AREA_TRUST_BUTTON):
            if self.TEXT_TRUST_REWARD in text:
                return True
        for text, _pos in self._area_texts(AREA_INVITE_BUTTON):
            if self.TEXT_TRUST_INVITE in text:
                return True
        return False

    def _trust_panel_open(self) -> bool:
        """信赖奖励弹窗是否开着：看弹窗标题，或看列表里的「提升信赖至」行。"""
        for text, _pos in self._area_texts(AREA_TRUST_TITLE):
            if self.TEXT_TRUST_REWARD in text:
                return True
        for text, _pos in self._area_texts(AREA_TRUST_LIST):
            if self.TEXT_TRUST_ROW in text:
                return True
        return False

    def _clean_name(self, text: str, max_len: int = 12) -> str | None:
        """把一段 OCR 文字当角色名/阵营名处理：不是中文名就返回 None。"""
        name = text.strip()
        if not name or len(name) > max_len:
            return None
        if not any('\u4e00' <= ch <= '\u9fff' for ch in name):
            return None
        if any(('a' <= ch <= 'z') or ('A' <= ch <= 'Z') for ch in name):
            return None
        if name in self.SKIP_WORDS:
            return None
        return name

    @staticmethod
    def _norm(name: str) -> str:
        """比名字时去掉空格、间隔号等，避免「安比·德玛拉」和「安比德玛拉」当成两个人。"""
        return ''.join(ch for ch in name if ch not in ' \t·・•．.、')

    def _same_agent(self, first: str, second: str) -> bool:
        """两个名字是不是同一个角色：完全相同、互相包含，或相似度够高。"""
        a, b = self._norm(first), self._norm(second)
        if not a or not b:
            return False
        if a == b or a in b or b in a:
            return True
        return SequenceMatcher(None, a, b).ratio() >= 0.7

    def _role_names(self) -> list[str]:
        """读底部角色列表里当前能看到的角色名（只认中文名）。"""
        names: list[str] = []
        for text, _pos in self._area_texts(AREA_ROLE_LIST):
            name = self._clean_name(text)
            if name is None:
                continue
            if name not in names:
                names.append(name)
        return names

    def _current_agent(self) -> str | None:
        """读顶部当前角色的名字；读不到返回 None。"""
        candidates: list[str] = []
        for text, _pos in self._area_texts(AREA_CURRENT):
            name = self._clean_name(text)
            if name is not None:
                candidates.append(name)
        if not candidates:
            return None
        return max(candidates, key=len)

    def _find_role_pos(self, name: str) -> Point | None:
        """在底部角色列表里找指定角色的卡片中心点。"""
        for text, pos in self._area_texts(AREA_ROLE_LIST):
            cleaned = self._clean_name(text)
            if cleaned is None:
                continue
            if self._same_agent(cleaned, name):
                return pos
        return None

    def _scroll_trust_list(self, notches: int = 3) -> None:
        """信赖奖励弹窗的档位列表能滚动：看不清「信赖」那档时，滚一滚再读。

        notches 为正＝向下滚（看后面的档位），为负＝向上滚（看前面的档位）。
        """
        center = self._area_center(AREA_TRUST_LIST)
        if center is None:
            log.warning('查满好感：画面坐标表里没有「%s」，没法滚动弹窗列表', AREA_TRUST_LIST)
            return
        self.ctx.controller.scroll(notches, center)
        time.sleep(0.4)

    def _find_tier_row_y(self, rows: list[tuple[str, Point]], tier: str) -> int | None:
        """在一堆 OCR 文字里找某一档（如「信赖」）那一行的 y 坐标。

        先按括号里的档位名精确匹配；再退回「切掉『提升信赖至』前缀后还含该档位名」。
        切前缀很重要：「提升信赖至」这几个字本身就带「信赖」，不切的话
        「友好」「亲近」那几行都会被当成「信赖」行。
        """
        for text, pos in rows:
            match = re.search(r'[「『]([^」』]+)[」』]', text)
            if match is not None and match.group(1).strip() == tier:
                return pos.y
        for text, pos in rows:
            rest = text
            if self.TEXT_TRUST_ROW in rest:
                rest = rest.split(self.TEXT_TRUST_ROW, 1)[1]
            if tier in rest and self.TEXT_TIER_NEAR not in rest:
                return pos.y
        return None

    def _not_owned_notice(self) -> bool:
        """这一页是不是「还没获得这个角色」的灰底说明（不是档位列表）。

        没获得的角色，信赖那一块没有「提升信赖至…」这类档位，只有一段解锁说明：
        「达成以下条件可解锁信赖事件」/「获得代理人」/「完成委托…」。读到任意一句就算。
        """
        texts = self._area_texts(AREA_TRUST_LIST)
        for text, pos in texts:
            if any(word in text for word in self.TEXT_NOT_OWNED):
                return True
        return False

    def _read_trust_state(self) -> bool | None:
        """看信赖档奖励按钮的文字：True=已满，False=未满，None=读不到。

        弹窗里的档位是一列（友好 / 亲近 / 信赖…），列表能上下滚，所以
        「信赖」那一档经常被弹窗顶边或底边截掉、只剩按钮。三条判断：
        ① 「信赖」那一行看得到 → 直接看它下面的按钮；
        ② 弹窗里任何一档写着「未完成/未领取/未解锁」→ 一定没满
           （信赖度是一档一档往上升的，前面没做完后面不可能做完）；
        ③ 全是「已领取」但「信赖」那行被截在视野外 → 返回 None，让上层滚一滚再读。
        """
        rows = self._area_texts(AREA_TRUST_LIST)
        buttons = self._area_texts(AREA_TRUST_BUTTON_STATE)
        log.info('查满好感：弹窗里读到档位 %s；按钮 %s',
                 [text for text, _pos in rows], [text for text, _pos in buttons])

        row_y = self._find_tier_row_y(rows, self.TEXT_TRUST_TIER)
        if row_y is not None:
            state = self._button_state_below(buttons, row_y)
            if state is not None:
                return state

        for text, pos in buttons:
            if self._is_undone_button(text):
                log.info('查满好感：弹窗里读到「%s」这一档还没做完，判定这个角色没满', text)
                return False

        # 三档（友好/亲近/信赖）都写着「已领取」＝这个角色已经满了
        claimed = [text for text, pos in buttons if self.TEXT_CLAIMED in text]
        if len(claimed) >= 3:
            log.info('查满好感：弹窗里 %d 档都是「已领取」，判定这个角色已满', len(claimed))
            return True

        # 只有一档的角色（异格之类）：整页只读到一个按钮，而且写着已领取/可领取，就按「满」算。
        # 前面的「任何一档没做完」已经先判过了，所以走到这里不可能是未完成。
        if row_y is None and len(buttons) == 1:
            only_text = buttons[0][0]
            if self.TEXT_CLAIMED in only_text or self.TEXT_CLAIMABLE in only_text:
                log.info('查满好感：弹窗里只有一档「%s」，按已满处理', only_text)
                return True

        if row_y is not None:
            log.info('查满好感：「信赖」那一行的按钮没读到（可能被弹窗边截掉），滚一滚再读')
        return None

    def _is_undone_button(self, text: str) -> bool:
        """这段按钮文字是不是「还没领取」（未完成/未领取/未解锁…）。

        游戏里的按钮只有三种：「已领取」「可领取」「未完成」。OCR 常把「未完成」
        认成「木元成」这种怪字，所以除了按关键词判，再加一条兜底：
        既不是已领取、也不是可领取、又不含数字的短文字（1~6 个字）就当它还没完成。
        不含数字是为了不把奖励数量（30、5000、15000）当成按钮。
        """
        if any(word in text for word in self.TEXT_LOCKED):
            return True
        if self.TEXT_NOT_CLAIMED in text:
            return True
        if self.TEXT_CLAIMED in text or self.TEXT_CLAIMABLE in text:
            return False
        if any(ch.isdigit() for ch in text):
            return False
        return 1 <= len(text.strip()) <= 6

    def _button_state_below(self, buttons: list[tuple[str, Point]], row_y: int) -> bool | None:
        """在某一档标题下面 20~150 像素处找奖励按钮：True=已领取/可领取，False=未完成/未领取。"""
        for text, pos in buttons:
            dy = pos.y - row_y
            if dy < 20 or dy > 150:
                continue
            # 先判「未领取/未完成」，再判「已领取/领取」，
            # 否则「未领取」会被「领取」当已满，「已领取」也可能被误判。
            if self._is_undone_button(text):
                return False
            if self.TEXT_CLAIMED in text or self.TEXT_CLAIMABLE in text:
                return True
        return None