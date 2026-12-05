"""手机邀约流程：在录像店范围内用 knock knock 逐个邀约在线代理人。

流程按用户口述实现，判据文字集中在类常量区，方便实机校准。
镜头区域来自插件自带的 screen_info/phone_invite.yml，首次实机可能需要微调。
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np
from cv2.typing import MatLike

from one_dragon.base.geometry.point import Point
from one_dragon.base.operation.operation_edge import node_from
from one_dragon.base.operation.operation_node import operation_node
from one_dragon.base.operation.operation_round_result import OperationRoundResult
from one_dragon.utils import str_utils
from one_dragon.utils.log_utils import log
from zzz_od.operation.transport import Transport
from zzz_od.operation.zzz_operation import ZOperation

from .affinity_dialogue import (
    AffinityDecision,
    OptionItem,
    classify_black_screen,
    look_black,
    read_options,
)
from .phone_contact import AREA_CONTACTS, PhoneContactMixin
from .story_mode import StoryModeMixin

if TYPE_CHECKING:
    from zzz_od.context.zzz_context import ZContext

    from ..config import AffinityHelperConfig

# 本流程用到的画面区域，来自插件自带的 screen_info/phone_invite.yml。
SCREEN_NAME = '手机邀约'
AREA_TITLE = '标题-手机'
AREA_REMAINING = '剩余邀约'
AREA_INVITE_BUTTON = '按钮-邀约'
AREA_CLOSE = '按钮-关闭手机'
AREA_DIALOGUE_OPTIONS = '邀约对话-选项栏'
AREA_DIALOGUE_TEXT = '邀约对话-文本框'
AREA_INVITE_SLOTS = '邀约时段'
AREA_JOIN_SCHEDULE = '邀约时段-加入日程'


class PhoneInviteOperation(StoryModeMixin, PhoneContactMixin, ZOperation):
    """手机邀约子流程：传送 → 开手机 → 逐个联系人邀约 → 收工。

    统计成功/尝试/跳过次数，结束时给出一句摘要；失败时给出具体原因。
    """

    SCREEN_NAME = '手机邀约'  # 共用工具 PhoneContactMixin 读联系人框时要用

    # 判据文字：OCR 命中这些词就认定对应状态，可按实机识别结果修改。
    TEXT_PHONE_TITLE = 'knock knock'
    TEXT_BUSY = '联络中'
    TEXT_BUSY_WORK = '忙碌'
    TEXT_FULL_RANK = '信赖等阶已满'
    TEXT_FULL_VALUE = '信赖已到达当前等阶满值'
    TEXT_USED_UP = '今天邀约次数已用完'
    TEXT_START_COMPANION = '开始邀约'
    TEXT_JOIN_SCHEDULE = '加入日程'
    TEXT_VIEW_SCHEDULE = '查看日程'
    TEXT_CANCEL = '取消'
    TEXT_CONFIRM = '确认'
    # 四个时段按这个顺序往后轮；从设置里选的时段开始，约一个往后挪一个。
    SLOT_ORDER = ('上午', '下午', '夜晚', '凌晨')
    # 时段卡和「加入日程」的判据：点完时段后下面的「加入日程」才会从灰变亮。
    # 时段好坏看「这格里还有没有白字」：全部黑掉的格子（白字都看不见了）才是今天不能约的；
    # 只看平均亮度会误判——凌晨格子 mean 15.6 看着很暗，但它是一整格黑、没有白字，
    # 而上午 mean 17.7 却白字清清楚楚。数值按 1920x1080 截图量的，实机看日志校准。
    SLOT_BRIGHT_PX_MIN = 30  # 格子里 V>=200 的白字像素少于这个数，就当今天不能约（实测黑格 0、可选 145+）
    SLOT_BRIGHT_V = 200  # 算作「白字」的亮度下限
    SCHEDULE_LIT_MEAN_V_MIN = 45.0  # 「加入日程」亮过这个值才算能点（灰的时候约 26，亮了 108）
    SLOT_PATCH_HALF_W = 45  # 量格子时取的小块半宽
    SLOT_PATCH_HALF_H = 18

    MAX_OPEN_RETRY = 20  # 按 Q 后最多等多少轮手机界面
    MAX_DIALOGUE_ROUNDS = 40  # 单次邀约对话最多点多少轮，防止死循环
    MAX_FINISH_RETRY = 120  # 结束界面最多等多少轮（要熬过黑屏过场 + 地图加载 + 见面对话）
    MAX_SLOT_TRIES = 4  # 时段最多试几个（正好四个）
    MAX_EMPTY_ROUNDS = 10  # 对话里连续这么多轮没角色名也没选项，就认为对话结束
    MAX_BLACK_CLICKS = 6  # 黑屏过场（含黑底白字见面画面）最多点几下，点完还没变化就当这一位约好了
    # 点完「发起邀约同行」后是黑屏 → 加载地图 → 见面剧情。黑屏只点前几次，
    # 之后只等不点（那种带字的黑屏多半是在加载地图，点它没用）。
    MAX_BLACK_CLICKS_AFTER_INVITE = 4
    MAX_WORLD_DIALOGUE_ROUNDS = 60  # 见面后的好感度对话最多点多少轮

    def __init__(
        self,
        ctx: ZContext,
        config: AffinityHelperConfig,
        decision: AffinityDecision,
        full_agents: set[str] | None = None,
        only_agents: set[str] | None = None,
        skip_first_transport: bool = False,
    ) -> None:
        """保存配置和决策器，重置本轮统计。full_agents 里是查满好感已确认满的角色。

        only_agents 不为空时，本轮只邀这些人（第二轮补邀：橙色表情看不清、去合作者查过之后没满的）。

        skip_first_transport 为 True 时，第一次进「准备传送」不再传送：手机模式一轮里
        已经传过一次，后面的补邀接着在同一个地方跑就行。
        """
        super().__init__(ctx, op_name='手机邀约')
        self.config: AffinityHelperConfig = config
        self.decision: AffinityDecision = decision
        self.skip_first_transport = skip_first_transport
        self._transported = False
        self.contact_scroll_count: int = 0  # 联系人列表往下滑了几次
        self.contact_no_new: int = 0  # 连续几次滑动都没看到新名字
        self.empty_contact_rounds: int = 0  # 连续几轮读不到有效名字
        self._last_contact_keys: set[str] | None = None  # 上一屏读到的联系人名字
        self.full_agents: set[str] = set(full_agents or [])
        self.only_agents: set[str] | None = (
            {self._norm_name(name) for name in only_agents} if only_agents else None
        )
        self.pending_agents: set[str] = set()  # 橙色表情看不清、等查满确认的角色
        self.success_count: int = 0
        self.attempt_count: int = 0
        self.skip_full_trust: int = 0
        self.processed_contacts: set[str] = set()
        self.current_contact: str = ''  # 当前正在邀约的联系人（对话规则按它对角色）
        self.open_retry: int = 0
        self.phone_gone_rounds: int = 0  # 连续几轮看不到手机界面（要连续两轮才重开手机）
        self.dialogue_rounds: int = 0
        # 邀约对话里的点击状态（照委托助手：点完 0.5 秒内照原位置继续点，避免按钮变透明读不到）
        self._chosen_pos: Point | None = None
        self._chosen_at: float = 0.0
        self._same_option_text: list[str] | None = None
        self._same_option_rounds: int = 0
        self.finish_retry: int = 0
        self._black_clicks: int = 0  # 这次邀约里黑屏过场点了几次
        self._world_rounds: int = 0  # 见面后大世界好感度对话点了几轮
        self.slot_used: int = 0  # 这一轮已经成功约了几个人（决定下一个用哪个时段）
        self.end_reason: str = ''
        # 剧情画面的计数（StoryModeMixin 用；手机模式里遇到剧情也要能跳过/自动）
        self._story_rounds: int = 0
        self._main_story_click_time: float = 0.0

    def _summary(self, reason: str) -> str:
        """生成一句结果摘要，作为通知里的状态显示。"""
        return (
            f'成功邀约 {self.success_count} 次、尝试 {self.attempt_count} 次、'
            f'跳过信赖已满 {self.skip_full_trust} 人（{reason}）'
        )

    # ---------- OCR 辅助 ----------

    def _area_texts(self, area_name: str) -> list[tuple[str, Point]]:
        """读取指定区域的文字和中心点；区域缺失返回空列表。"""
        area = self.ctx.screen_loader.get_area(SCREEN_NAME, area_name)
        if area is None:
            log.warning('手机邀约：缺少画面区域「%s / %s」', SCREEN_NAME, area_name)
            return []
        ocr_map = self.ctx.ocr.crop_and_run_ocr(self.last_screenshot, area.rect)
        result: list[tuple[str, Point]] = []
        for text, match_list in ocr_map.items():
            best = match_list.max
            if best is None:
                continue
            result.append((str(text), best.center + area.left_top))
        return result

    def _all_texts(self) -> list[tuple[str, Point]]:
        """读取整屏文字和中心点，用于判定弹窗、状态等全屏提示。"""
        ocr_list = self.ctx.ocr_service.get_ocr_result_list(image=self.last_screenshot)
        return [(str(item.data), item.center) for item in ocr_list]

    @staticmethod
    def _matches(text: str, keyword: str) -> bool:
        """判断一段文字是否命中关键词（包含或高相似）。"""
        return keyword in text or str_utils.find_by_lcs(keyword, text, 0.6)

    def _has_text(self, texts: list[tuple[str, Point]], keyword: str) -> bool:
        """判断文字列表里是否出现关键词。"""
        return any(self._matches(text, keyword) for text, _ in texts)

    def _click_text(self, texts: list[tuple[str, Point]], keyword: str) -> bool:
        """点击文字列表里第一个匹配关键词的位置。"""
        for text, pos in texts:
            if self._matches(text, keyword):
                self.ctx.controller.click(pos)
                return True
        return False

    def _area_center(self, area_name: str) -> Point:
        """取按钮区域中心；区域缺失时返回屏幕中心，避免空指针。"""
        area = self.ctx.screen_loader.get_area(SCREEN_NAME, area_name)
        if area is None:
            log.warning('手机邀约：缺少按钮区域「%s / %s」', SCREEN_NAME, area_name)
            return Point(960, 540)
        return area.rect.center

    def _remaining_zero(self) -> bool:
        """读取剩余邀约，显示 0/3 时返回 True；读不到返回 False（不参与成功判定）。"""
        for text, _ in self._area_texts(AREA_REMAINING):
            match = re.search(r'(\d+)\s*[/／]\s*3', text)
            if match is not None and int(match.group(1)) == 0:
                return True
        return False

    def _is_full_trust(self, name: str) -> bool:
        """判断联系人是否已在查满好感里确认好感已满。

        名字先归到角色本名（「比利·奇德」→「比利」），再按「共用一个信赖度的异格角色」
        换算（「星辉比利」→「比利」）。两个都归到角色表里的名字，只认完全相同，
        避免把「零号安比」当成「安比」这种其实是两个角色、信赖度各自独立的情况；
        只有不在角色表里的自建角色，才退回「一字不差写着同一个名字」的比法。
        """
        key = self.trust_shared_key(name)
        for full_name in self.full_agents:
            if self.trust_shared_key(full_name) == key:
                return True

        # 自建角色（不在角色表里）：名字一字不差写的一样才算满
        plain = self._norm_name(name)
        if self._known_agent_name(plain) is not None:
            return False
        for full_name in self.full_agents:
            other = self._norm_name(full_name)
            if other == plain:
                return True
            if self._known_agent_name(other) is None and (
                other in plain or plain in other
            ):
                return True
        return False

    # ---------- 联系人卡片表情 ----------

    def _contact_face_stage(self, screen: object, name: str) -> int | None:
        """读联系人卡片名字右边那个圆形表情的颜色，返回信赖档位 1~4；判不了返回 None。

        位置不写死（用户截图裁过边，绝对坐标不可靠）：先从整屏 OCR 里找到这个名字，
        再看名字右边一条窄带里最大的那个饱和色块，按色相分档。
        档位颜色：1 蓝 / 2 绿 / 3 黄 / 4 橙（橙=第 4 档=好感已满）。
        """
        items = self.ctx.ocr_service.get_ocr_result_list(image=screen) or []
        key = self._norm_name(name)
        # 同一个人名会在左边联系人列表和右边详情卡各出现一次，取右边那个大字的名字。
        candidates = []
        for item in items:
            text = self._norm_name(str(getattr(item, 'data', '') or ''))
            if not text:
                continue
            if text == key or (len(key) >= 2 and key in text) or str_utils.find_by_lcs(key, text, 0.8):
                candidates.append(item)
        if not candidates:
            return None
        right_side = [item for item in candidates if int(item.x) >= screen.shape[1] * 0.45]
        anchor = (right_side or candidates)[0]

        y1 = max(0, int(anchor.y) - 40)
        y2 = min(screen.shape[0], int(anchor.y) + int(anchor.h) + 40)
        x1 = max(0, int(anchor.x) + int(anchor.w) + 90)
        x2 = min(screen.shape[1], int(anchor.x) + int(anchor.w) + 260)
        if x2 - x1 < 20 or y2 - y1 < 20:
            return None

        patch = screen[y1:y2, x1:x2]
        # 框架的截图是 RGB 顺序（仓库里其它颜色判断都用 RGB2HSV）
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array([0, 140, 140]), np.array([180, 255, 255]))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        best: tuple[int, int] | None = None
        for i in range(1, count):
            bx, by, bw, bh, area = stats[i]
            if area < 300 or bw < 15 or bh < 15 or bw > 90 or bh > 90:
                continue
            # 贴着窄带边缘的块可能被裁掉了一半，不要
            if bx <= 1 or by <= 1 or bx + bw >= patch.shape[1] - 1 or by + bh >= patch.shape[0] - 1:
                continue
            if best is None or area > best[0]:
                best = (int(area), int(i))
        if best is None:
            return None

        pixels = hsv[labels == best[1]]
        hues = pixels[:, 0][pixels[:, 1] >= 140]
        if hues.size == 0:
            return None
        hue = float(np.median(hues))
        if 85 <= hue <= 115:
            return 1
        if 35 <= hue <= 70:
            return 2
        if 20 <= hue <= 33:
            return 3
        if 8 <= hue <= 19:
            return 4
        centres = {1: 99.0, 2: 46.0, 3: 27.0, 4: 14.0}
        return min(centres, key=lambda k: abs(centres[k] - hue))

    # ---------- 状态机节点 ----------

    @operation_node(name='准备传送', is_start_node=True)
    def phone_prepare(self) -> OperationRoundResult:
        """先传送到录像店-房间，knock knock 只能在这个范围内打开。

        第一次进这个节点时，如果本轮已经传送过（手机模式里先跑了查满），就跳过传送。
        """
        if self.skip_first_transport and not self._transported:
            self._transported = True
            log.info('手机邀约：本轮已经传送过，跳过再传送')
            return self.round_success('已传送到录像店-房间')
        op = Transport(self.ctx, '录像店', '房间')
        result = op.execute()
        if result.success:
            self._transported = True
            return self.round_success('已传送到录像店-房间')
        self.end_reason = f'传送到录像店-房间失败：{result.status}'
        log.error('手机邀约失败：%s', self.end_reason)
        return self.round_fail(self.end_reason)

    @node_from(from_name='准备传送')
    @node_from(from_name='联系人列表', status='phone_closed')
    @operation_node(name='打开手机')
    def phone_open(self) -> OperationRoundResult:
        """按 Q 唤出手机界面，未出现就继续等。

        注意：Q 是「开/关」切换键。必须先看当前这一帧有没有手机界面，确认关着才按 Q；
        每一轮都按 Q 会把上一轮刚打开的手机又关掉（2026-11-29 的「联系人列表一直是空的」
        就是这个原因）。
        """
        screen = self.screenshot()
        texts = [
            (str(item.data), item.center)
            for item in (self.ctx.ocr_service.get_ocr_result_list(image=screen) or [])
        ]
        if self._phone_open_now(texts):
            self.open_retry = 0
            self.phone_gone_rounds = 0
            return self.round_success('手机界面已打开')
        self.ctx.controller.btn_controller.press('q', press_time=0.1)
        self.open_retry += 1
        if self.open_retry >= self.MAX_OPEN_RETRY:
            self.end_reason = (
                f'按 Q {self.open_retry} 次仍未出现 knock knock 界面；'
                '请确认已传送到录像店-房间且游戏窗口在前台'
            )
            log.error('手机邀约失败：%s', self.end_reason)
            return self.round_fail(self.end_reason)
        time.sleep(0.9)
        return self.round_wait('等待手机界面出现', wait=0.5)

    @node_from(from_name='打开手机')
    @node_from(from_name='联系人列表', status='face_full')
    @node_from(from_name='联系人列表', status='face_pending')
    @node_from(from_name='邀约后检查', status='back_contacts')
    @node_from(from_name='邀约后检查', status='spent_today')
    @node_from(from_name='信赖等阶已满', status='cancel')
    @node_from(from_name='结束界面', status='back_contacts')
    @node_from(from_name='邀约对话', status='chat_done')
    @operation_node(name='联系人列表')
    def phone_contacts(self) -> OperationRoundResult:
        """从上到下找下一个还能约的联系人：名字下面写着「联络中」「忙碌」的是今天已经约过的，跳过。"""
        if self._remaining_zero():
            self.end_reason = '剩余邀约显示 0/3，提前收工'
            return self.round_success('remaining_zero')
        if self.attempt_count >= self.config.invite_max_attempts:
            self.end_reason = f'已达到尝试次数上限 {self.config.invite_max_attempts} 次'
            return self.round_success('attempt_limit')

        # 手机可能停在上一次的聊天页（中间那个人头）：先点最左边的「电话簿」页签再读。
        if not self._on_contacts_page() and self._ensure_contacts_tab():
            return self.round_wait('切回「电话簿」页签，等界面出来', wait=0.6)

        rows = self._contact_rows()
        if not rows:
            # 手机被意外关掉（按到 Esc、切窗口等）时不要空等，回去重新按 Q。
            # 判断「手机还开着吗」不能只看 knock knock 标题：停在电话簿页时标题已经不在了，
            # 以前就因为只看标题把开着的手机当成关了，又按一次 Q 把它关掉。
            if not self._phone_open_now():
                self.phone_gone_rounds += 1
                if self.phone_gone_rounds >= 2:
                    log.info('手机邀约：连续两轮都看不到手机界面，重新打开手机')
                    self.phone_gone_rounds = 0
                    return self.round_success('phone_closed')
                log.info('手机邀约：这一轮看不到手机界面，再确认一轮')
                return self.round_wait('再确认手机还在不在', wait=0.6)
            self.phone_gone_rounds = 0
            # 某一帧没识别到不代表列表空了：连续几轮都读不到才收工。
            self.empty_contact_rounds += 1
            if self.empty_contact_rounds >= self.CONTACT_EMPTY_ROUNDS:
                self.end_reason = '联系人列表里没有可邀约的人了'
                return self.round_success('no_more')
            log.info('手机邀约：这一轮联系人列表没读出来，再等一轮（第 %d 次）', self.empty_contact_rounds)
            time.sleep(0.4)
            return self.round_wait('联系人列表还没读出来，再等一轮', wait=0.6)
        self.empty_contact_rounds = 0

        for name, pos in rows:
            key = self._norm_name(name)
            if key in self.processed_contacts:
                continue
            self.processed_contacts.add(key)
            # 第二轮补邀：只邀名单里的人（其余在这一轮里不碰）。
            if self.only_agents is not None and key not in self.only_agents:
                continue
            if self._is_full_trust(name):
                log.info('手机邀约：%s 已在查满好感中确认好感已满，跳过', name)
                continue
            if not self._name_allowed(name):
                continue
            status = self._contact_status(pos)
            if status:
                log.info('手机邀约：%s 的状态是「%s」（今天已经约过，不能再约），跳过', name, status)
                continue
            self.current_contact = name
            log.info('手机邀约：当前角色=%s', name)
            self.ctx.controller.click(pos)
            time.sleep(0.6)
            detail_now = self._all_texts()
            if not self.opened_contact_matches(name, detail_now):
                log.warning(
                    '手机邀约：点了「%s」，但打开的不是这个人（画面里找不到这个名字），退回列表重找',
                    name,
                )
                self.current_contact = None
                self.processed_contacts.discard(key)
                if not self._leave_contact_detail():
                    return self._fail(
                        f'点了「{name}」但打开的是别人，也退不回联系人列表；请确认左上角返回箭头还能点'
                    )
                time.sleep(0.6)
                return self.round_wait('手机邀约：点到了别人，退回联系人列表重找', wait=0.5)
            # 「橙色表情先判」：看清了就直接定（橙=第 4 档=满，其它档=没满，照常邀约）；
            # 看不清才去合作者页看 4 个表情、再看信赖奖励（那一趟由 app 调查满流程完成）。
            if self.config.phone_face_check and self.only_agents is None:
                stage = self._contact_face_stage(self.screenshot(), name)
                if stage == 4:
                    log.info('手机邀约：%s 卡片是橙色表情（第 4 档），好感已满，跳过', name)
                    self.skip_full_trust += 1
                    # 用户要求：看完卡片只切回「电话簿」页签继续挑，不要做「退回详情」那套动作。
                    self._ensure_contacts_tab()
                    return self.round_success('face_full')
                elif stage is not None:
                    log.info('手机邀约：%s 的卡片表情是第 %d 档（没满），照常邀约', name, stage)
                else:
                    log.info(
                        '手机邀约：%s 的卡片表情看不清，先去合作者页看 4 个表情，'
                        '还看不清再看信赖奖励', name,
                    )
                    self.pending_agents.add(name)
                    self._ensure_contacts_tab()
                    return self.round_success('face_pending')
            # 「联络中 / 忙碌」= 今天已经约过（游戏不让再约），上面已按状态跳过，不点、也不计数。
            # 走到这里的人才是真要发邀请：点一下「邀约」按钮才算一次尝试（点进去没约成也算）。
            self.ctx.controller.click(self._area_center(AREA_INVITE_BUTTON))
            self.attempt_count += 1
            log.info('手机邀约：向 %s 发出邀约（第 %d 次尝试）', name, self.attempt_count)
            return self.round_success('invite_clicked')

        # 这一屏没有可点的了：可能联系人比一屏多，往下滑一段再看。
        keys_now = {self._norm_name(name) for name, _ in rows}
        if keys_now == self._last_contact_keys:
            self.contact_no_new += 1
        else:
            self.contact_no_new = 0
        self._last_contact_keys = keys_now
        if (
            self.contact_scroll_count >= self.MAX_CONTACT_SCROLL
            or self.contact_no_new >= self.MAX_CONTACT_NO_NEW
        ):
            self.end_reason = '联系人列表里没有可邀约的人了'
            return self.round_success('no_more')
        self.contact_scroll_count += 1
        log.info('手机邀约：这一屏没有可邀约的人了，往下滑一段（第 %d 次）', self.contact_scroll_count)
        self.ctx.controller.scroll(3, Point(390, 760))
        time.sleep(0.6)
        return self.round_wait('往下滑一屏找更多联系人', wait=0.6)

    @node_from(from_name='联系人列表', status='invite_clicked')
    @operation_node(name='邀约后检查')
    def phone_check_popup(self) -> OperationRoundResult:
        """点邀约后判定：次数用完 / 信赖面板 / 进入对话。"""
        time.sleep(0.6)
        detail = self._all_texts()
        # 「今天已与代理人共度美好时光」= 这个角色今天已经陪过了
        # （今天三次邀约用完、再去点别人时也会弹这一屏）。
        if self.dismiss_spent_today(detail):
            if self._remaining_zero():
                self.end_reason = '今天已经陪过这个代理人，剩余邀约也是 0/3，收工'
                log.info('手机邀约：剩余邀约 0/3，收工')
                return self.round_success('used_up')
            log.info('手机邀约：换个联系人接着约')
            return self.round_success('spent_today')
        if self._has_text(detail, self.TEXT_USED_UP):
            self._click_text(detail, self.TEXT_CONFIRM)
            self.end_reason = '今天邀约次数已用完，收工'
            return self.round_success('used_up')
        if self._has_text(detail, self.TEXT_FULL_RANK):
            return self.round_success('full_rank')
        if self._has_text(detail, self.TEXT_FULL_VALUE):
            self._click_text(detail, self.TEXT_CANCEL)
            self.skip_full_trust += 1
            return self.round_success('back_contacts')
        return self.round_success('dialogue')

    @node_from(from_name='邀约后检查', status='full_rank')
    @operation_node(name='信赖等阶已满')
    def phone_full_rank(self) -> OperationRoundResult:
        """信赖已满弹窗：按配置点确认继续，或点取消换人。"""
        detail = self._all_texts()
        if self.config.invite_full_trust:
            self._click_text(detail, self.TEXT_CONFIRM)
            log.info('手机邀约：信赖已满，按配置点确认继续邀约')
            return self.round_success('continue')
        self._click_text(detail, self.TEXT_CANCEL)
        self.skip_full_trust += 1
        log.info('手机邀约：信赖已满，点取消换下一个')
        return self.round_success('cancel')

    @node_from(from_name='邀约后检查', status='dialogue')
    @node_from(from_name='信赖等阶已满', status='continue')
    @node_from(from_name='邀约对话', status='option_clicked')
    @node_from(from_name='邀约对话', status='chat_advanced')
    @operation_node(name='邀约对话')
    def phone_dialogue(self) -> OperationRoundResult:
        """点白色选项条；没有选项就点最下方那条消息，快速把对话推下去。

        做法照「委托助手」（commission_assistant_app.py 的 check_knock_knock /
        _click_dialog_options）：选项只认白底的那些字，聊天面板标题、REPLY 标签不点；
        点完 0.5 秒内照原位置再点一次（游戏按钮点完会变透明，OCR 会瞬间读不到）；
        没有选项时点对话框里最下方那条文字，0.3 秒一次，连点能把对话加速推下去；
        最下方出现「以上为最新」说明聊到底了，关掉手机回联系人列表。
        """
        # 邀约对话里夹剧情时，先按剧情模式处理，别把剧情选项当好感度选项点。
        story_result = self._story_round_if_any(self.last_screenshot)
        if story_result is not None:
            return story_result
        self.dialogue_rounds += 1
        if self.dialogue_rounds > self.MAX_DIALOGUE_ROUNDS:
            self.end_reason = f'邀约对话点了 {self.dialogue_rounds} 轮仍未结束，可能卡在选项上'
            log.error('手机邀约失败：%s', self.end_reason)
            return self.round_fail(self.end_reason)

        detail = self._all_texts()
        if self._has_text(detail, self.TEXT_START_COMPANION) or self._has_text(detail, self.TEXT_JOIN_SCHEDULE):
            self.dialogue_rounds = 0
            self._reset_dialog_click()
            return self.round_success('end_screen')

        # 点击保护：刚点过的 0.5 秒内，选项可能已经变透明、OCR 读不到，照原位置再点一下。
        now = time.time()
        if self._chosen_pos is not None and now - self._chosen_at <= self.CHOSEN_OPT_HOLD_SEC:
            self.click_dialog_point(self._chosen_pos)
            return self.round_wait('刚点过选项，再点一下让它生效', wait=self.DIALOG_OPTION_WAIT)

        options = self._read_dialogue_options()
        if options:
            texts = [text for text, _ in options]
            if texts == self._same_option_text:
                self._same_option_rounds += 1
            else:
                self._same_option_text = texts
                self._same_option_rounds = 1
            if self._same_option_rounds > self.SAME_OPTION_MAX_ROUNDS:
                log.warning('手机邀约：选项「%s」连着 %d 轮都没点掉，改成点最下方那条',
                            '、'.join(texts), self._same_option_rounds)
            else:
                option_items = [
                    OptionItem(text=text, click_pos=pos, confidence=1.0) for text, pos in options
                ]
                # 这里必须把 OptionItem 整组传进去：AffinityDecision.choose 内部要读
                # 每个选项的 .text，传字符串列表会在有选项时报 AttributeError。
                index, _matched = self.decision.choose(
                    self.current_contact or '邀约对话',
                    option_items,
                    self.config.use_rule_table,
                    self.config.default_option,
                    ' '.join(text for text, _ in detail),
                )
                if index < 0 or index >= len(option_items):
                    index = 0
                chosen = option_items[index]
                self._chosen_pos = chosen.click_pos
                self._chosen_at = now
                self.click_dialog_point(chosen.click_pos)
                log.info('手机邀约：点选项「%s」（第 %d 轮）', chosen.text, self.dialogue_rounds)
                return self.round_success('option_clicked')

        # 黑屏过场（包括黑底白字「和某某在某地见面了」那种）：点一下让它继续，
        # 不点会一直停在黑屏上、读不到选项也读不到下方文字，最后白白等到超时。
        if self.click_black_if_any(self.last_screenshot) == 'black':
            log.info('手机邀约：黑屏过场（画面中间有字），点一下让它继续')
            return self.round_success('chat_advanced')

        bottom = self.read_chat_bottom_text(AREA_DIALOGUE_TEXT)
        if bottom is None:
            return self.round_wait('等待对话选项或结束界面', wait=self.DIALOG_ADVANCE_WAIT)

        bottom_text, bottom_pos = bottom
        if '以上为最新' in bottom_text:
            log.info('手机邀约：对话到底了（最下方是「以上为最新」），回「联系人」列表接着挑下一个')
            self._reset_dialog_click()
            self.dialogue_rounds = 0  # 这个人的对话结束了，别把轮数带到下一个人身上
            self.back_to_contacts()
            return self.round_success('chat_done')
        if '密友同行' in bottom_text:
            # 这是密友同行入口，不是本次邀约的对话，别乱点。
            return self.round_wait('最下方是密友同行入口，等画面变化', wait=1.0)

        self._chosen_pos = bottom_pos
        self._chosen_at = now
        self.click_dialog_point(bottom_pos)
        log.info('手机邀约：没有选项，点最下方「%s」让对话继续', bottom_text)
        return self.round_success('chat_advanced')

    def _reset_dialog_click(self) -> None:
        """清掉对话点击的临时状态（进下一轮对话、收工时用）。"""
        self._chosen_pos = None
        self._chosen_at = 0.0
        self._same_option_text = None
        self._same_option_rounds = 0

    def _read_dialogue_options(self) -> list[tuple[str, Point]]:
        """读取手机邀约对话的白色选项条，按屏幕从上到下排序。

        只认白底的选项条：聊天面板标题（波可娜）、蓝色 REPLY 框里的白字都会被排除，
        否则按 y 排序会把标题当成第一个选项，点了等于没点。
        """
        return self.read_dialogue_options(AREA_DIALOGUE_OPTIONS, exclude=(self.current_contact,))

    def _world_after_invite_round(self) -> OperationRoundResult | None:
        """点完「发起邀约同行」、人已经离开手机时的这一轮：处理黑屏过场、地图加载、见面对话。

        用户口述（2026-12-03）：「点击了发起邀约同行就会黑屏中间有字，进入下一个地图，
        就要进入好感度对话系统。」所以这里要一路陪着：黑屏只点前几次、之后只等；
        到了见面对话就按规则表选白色选项、没有选项就点最下面那段字幕推进；
        等对话结束、游戏把手机重新打开，再交回上面的时段选择逻辑。
        返回 None 表示这一帧既不是黑屏也不是对话。
        """
        image = self.last_screenshot
        if image is None:
            return None

        # 黑屏过场：照「委托助手」，中间那块没颜色才轻点一下，有颜色（含加载动画）不点。
        if self.click_black_if_any(image) == 'black':
            log.info('手机邀约：见面过场黑屏，点一下让它继续')
            return self.round_wait('黑屏过场，等一下画面变化', wait=0.3)
        if look_black(image):
            return self.round_wait('等地图加载完', wait=1.0)

        self._black_clicks = 0

        options = read_options(self.ctx, image)
        if options:
            self._world_rounds += 1
            if self._world_rounds > self.MAX_WORLD_DIALOGUE_ROUNDS:
                return self.round_fail(f'见面后的好感度对话点了 {self._world_rounds} 轮还没结束，可能卡住了')
            index, _matched = self.decision.choose(
                self.current_contact or '见面',
                options,
                self.config.use_rule_table,
                self.config.default_option,
                ' '.join(str(item.text) for item in options),
            )
            if index < 0 or index >= len(options):
                index = 0
            chosen = options[index]
            self.click_dialog_point(chosen.click_pos)
            log.info('手机邀约：见面对话点选项「%s」（第 %d 轮）', chosen.text, self._world_rounds)
            return self.round_wait('点了见面对话的选项', wait=0.6)

        bottom = self.world_dialogue_bottom()
        if bottom is not None:
            self._world_rounds += 1
            if self._world_rounds > self.MAX_WORLD_DIALOGUE_ROUNDS:
                return self.round_fail(f'见面后的好感度对话点了 {self._world_rounds} 轮还没结束，可能卡住了')
            self.click_dialog_point(bottom)
            log.info('手机邀约：见面对话点最下方那段字，让对话继续（第 %d 轮）', self._world_rounds)
            return self.round_wait('点对话让它继续', wait=0.6)

        return None

    @node_from(from_name='邀约对话', status='end_screen')
    @operation_node(name='结束界面')
    def phone_finish_invite(self) -> OperationRoundResult:
        """对话结束后的时段选择：点一个时段 → 点「加入日程」→ 回联系人列表。

        用户口述：一天能约 3 次，每个时段只用一次；例如第一个人约下午、第二个人约夜晚。
        所以这里从设置里选的时段开始，每成功约一个人就往后挪一个时段
        （顺序 上午 → 下午 → 夜晚 → 凌晨）。「开始邀约」只是进入这个时段选择，
        「同行」是密友同行，另一套流程，这里不碰。
        """
        self.finish_retry += 1
        if self.finish_retry > self.MAX_FINISH_RETRY:
            self.end_reason = '时段选择界面等待超时，没找到「加入日程」或四个时段'
            log.error('手机邀约失败：%s', self.end_reason)
            return self.round_fail(self.end_reason)

        # 点完「开始邀约」有时先弹「是否向…发出邀约同行?」，先点确认再看时段。
        if self.confirm_invite_dialog():
            log.info('手机邀约：确认了「是否向…发出邀约同行」，等见面过场/时段选择出现')
            return self.round_wait('等待见面过场或时段选择出现', wait=0.5)

        # 确认之后人会离开手机：黑屏过场 → 加载地图 → 见面剧情/好感度对话，
        # 聊完游戏才会把手机重新打开（那时候才有时段可以选）。
        if not self._phone_open_now():
            handled = self._world_after_invite_round()
            if handled is not None:
                return handled

        # 还在手机里、画面却是黑屏过场：照「委托助手」，中间那块没颜色才轻点一下。
        if self.click_black_if_any(self.last_screenshot) == 'black':
            log.info('手机邀约：黑屏过场，点一下让它继续')
            return self.round_wait('黑屏过场，等画面变化', wait=0.3)
        if look_black(self.last_screenshot):
            return self.round_wait('等画面自己过去', wait=1.0)
        self._black_clicks = 0

        slot_texts = self._area_texts(AREA_INVITE_SLOTS)
        detail = self._all_texts()
        has_slots = any(text.strip() in self.SLOT_ORDER for text, _ in slot_texts)
        if not has_slots:
            has_slots = any(text.strip() in self.SLOT_ORDER for text, _ in detail)
        if not has_slots and not self._has_text(detail, self.TEXT_JOIN_SCHEDULE):
            # 有的角色先出现「开始邀约」按钮，点一下才展开时段选择。
            if self._click_text(detail, self.TEXT_START_COMPANION):
                log.info('手机邀约：点了「开始邀约」，等待时段选择出现')
                return self.round_wait('等待时段选择出现', wait=0.5)
            return self.round_wait('等待时段选择界面', wait=0.5)

        # 用户口述：点完时段之后，下面的「加入日程」才会从灰变亮，亮了才点得动。
        # 所以先按「从设置里的时段往后轮」挑一个，点完看它亮没亮；还是灰的就换下一个时段。
        slot_state = self._slot_state(self.last_screenshot)
        self._black_clicks = 0  # 看到时段了，黑屏计数归零
        wanted = self._next_slot()
        candidates = self._slot_candidates(slot_state, wanted)
        if not candidates:
            has_slots = any(text.strip() in self.SLOT_ORDER for text, _ in self._all_texts())
            if not has_slots:
                return self.round_wait(f'时段里没找到「{wanted}」，等待重试', wait=0.5)

        slot = ''
        for name, pos in candidates[: self.MAX_SLOT_TRIES]:
            self.ctx.controller.click(pos)
            time.sleep(0.4)  # 等按钮从灰变亮
            lit = self._schedule_lit(self.screenshot())
            usable = lit >= self.SCHEDULE_LIT_MEAN_V_MIN
            log.info('手机邀约：点了时段「%s」，「加入日程」亮度 %.1f（%s）',
                     name, lit, '亮了可以点' if usable else '还是灰的')
            if usable:
                slot = name
                break
        if not slot:
            self.end_reason = '四个时段都点过了，「加入日程」还是灰的（这个角色今天可能约不了）'
            log.error('手机邀约失败：%s', self.end_reason)
            return self.round_fail(self.end_reason)

        if not self._click_area(AREA_JOIN_SCHEDULE):
            self._click_text(self._all_texts(), self.TEXT_JOIN_SCHEDULE)
        self.success_count += 1
        self.slot_used += 1
        self.finish_retry = 0
        self.dialogue_rounds = 0
        self._world_rounds = 0  # 这个人约完了，见面聊天的轮数清零，别带到下一个人身上
        log.info(
            '手机邀约：%s 已选时段「%s」并加入日程，这是这一轮第 %d 个约成功的人',
            self.current_contact or '当前联系人', slot, self.success_count,
        )
        # 用户要求：加入日程后按钮会变成「查看日程」，看到它就别再按 Q 来回关开手机，
        # 直接点左下角的「联系人」页签回到列表，接着约下一个（列表没出来才退到关手机重开）。
        time.sleep(0.6)
        after = self._all_texts()
        if self._has_text(after, self.TEXT_VIEW_SCHEDULE):
            log.info('手机邀约：看到「查看日程」，这次已经记上了，点「联系人」页签回列表')
            if self._ensure_contacts_tab():
                time.sleep(0.6)
                if self._has_text(self._all_texts(), '全部联系人'):
                    log.info('手机邀约：已回到联系人列表，接着约下一个')
                else:
                    log.warning('手机邀约：点了「联系人」页签但列表没出来，关掉手机重新打开')
                    self._close_phone()
        if self._remaining_zero():
            # 用户要求：不要看到「查看日程」就收工；但剩余邀约已经是 0/3 时没必要再开手机约人。
            self.end_reason = '剩余邀约已经 0/3，这一次都约完了，收工'
            log.info('手机邀约：%s', self.end_reason)
            return self.round_success('remaining_zero')
        return self.round_success('back_contacts')

    def _next_slot(self) -> str:
        """这一轮该用哪个时段：按设置页勾选的时段顺序轮（勾了几个就轮几个）。"""
        order = [item for item in self.config.invite_slots_list if item in self.SLOT_ORDER]
        if not order:
            order = list(self.SLOT_ORDER)
        return order[self.slot_used % len(order)]

    def _patch_mean_v(self, screen: MatLike, center: Point,
                      half_w: int = 45, half_h: int = 18) -> float:
        """取一小块画面的平均亮度（HSV 的 V 通道，0~255）。

        用来区分「灰的、点不动」和「亮着的、能点」，比认字更稳。
        """
        if screen is None:
            return 0.0
        height, width = screen.shape[:2]
        x1 = max(int(center.x) - half_w, 0)
        x2 = min(int(center.x) + half_w, width)
        y1 = max(int(center.y) - half_h, 0)
        y2 = min(int(center.y) + half_h, height)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        patch = screen[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        return float(hsv[:, :, 2].mean())

    def _slot_bright_px(self, screen: MatLike, center: Point,
                        half_w: int = 45, half_h: int = 18) -> int:
        """数一小块画面里「白字」的像素个数（HSV 的 V 高于 SLOT_BRIGHT_V）。

        时段卡整格黑掉（今天不能约）时，这一格里几乎一个字都看不见；
        能约的格子白字清楚，很容易数出上百个白像素。
        """
        if screen is None:
            return 0
        height, width = screen.shape[:2]
        x1 = max(int(center.x) - half_w, 0)
        x2 = min(int(center.x) + half_w, width)
        y1 = max(int(center.y) - half_h, 0)
        y2 = min(int(center.y) + half_h, height)
        if x2 <= x1 or y2 <= y1:
            return 0
        patch = screen[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        return int((hsv[:, :, 2] >= self.SLOT_BRIGHT_V).sum())

    def _slot_state(self, screen: MatLike) -> dict[str, tuple[Point, int]]:
        """读四个时段各自的位置和白字像素数；有白字的才是今天还能约的时段。"""
        state: dict[str, tuple[Point, int]] = {}
        for text, pos in self._area_texts(AREA_INVITE_SLOTS):
            name = text.strip()
            if name in self.SLOT_ORDER and name not in state:
                state[name] = (pos, self._slot_bright_px(
                    screen, pos, self.SLOT_PATCH_HALF_W, self.SLOT_PATCH_HALF_H))
        if state:
            log.info('手机邀约：时段白字像素 %s', '，'.join(
                f'{name}={value}' for name, (_pos, value) in state.items()))
        return state

    def _slot_candidates(self, state: dict[str, tuple[Point, int]],
                         wanted: str) -> list[tuple[str, Point]]:
        """按「从设置里的时段往后轮」的顺序给候选时段，优先还有白字（能点）的那些。"""
        order = list(self.SLOT_ORDER)
        base = order.index(wanted) if wanted in order else 0
        rotated = [order[(base + i) % len(order)] for i in range(len(order))]
        lit = [name for name in rotated
               if name in state and state[name][1] >= self.SLOT_BRIGHT_PX_MIN]
        rest = [name for name in rotated if name in state and name not in lit]
        return [(name, state[name][0]) for name in lit + rest]

    def _schedule_lit(self, screen: MatLike) -> float:
        """量「加入日程」按钮的亮度：灰的时候约 26，亮起来明显更高。"""
        area = self.ctx.screen_loader.get_area(SCREEN_NAME, AREA_JOIN_SCHEDULE)
        if area is None:
            return 0.0
        return self._patch_mean_v(screen, area.rect.center, 45, 22)

    @node_from(from_name='联系人列表', status='remaining_zero')
    @node_from(from_name='结束界面', status='remaining_zero')
    @node_from(from_name='联系人列表', status='attempt_limit')
    @node_from(from_name='联系人列表', status='no_more')
    @node_from(from_name='邀约后检查', status='used_up')
    @operation_node(name='收工')
    def phone_done(self) -> OperationRoundResult:
        """关闭手机界面，结束流程并带上统计摘要。"""
        self._click_area(AREA_CLOSE)
        reason = self.end_reason or '正常收工'
        summary = self._summary(reason)
        log.info('手机邀约完成：%s', summary)
        return self.round_success(summary)

    def _click_area(self, area_name: str) -> bool:
        """点击区域的中心点。"""
        area = self.ctx.screen_loader.get_area(SCREEN_NAME, area_name)
        if area is None:
            return False
        self.ctx.controller.click(area.rect.center)
        return True
