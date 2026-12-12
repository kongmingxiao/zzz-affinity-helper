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
    PHONE_BLANK_POINT,
    AffinityDecision,
    OptionItem,
    classify_black_screen,
    look_black,
    read_options,
    read_phone_latest_message,
    read_phone_reply_options,
)
from .companion_end import END_CONFIRM, classify_end_screen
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
    # 「去见面」这条路的入口按钮。注意它包含「开始邀约」四个字，所以找「开始邀约」时必须
    # 用完全相等来比，否则会把「开始邀约同行」当成「展开时段」的按钮点掉（issue #1 的根因）。
    TEXT_START_TOGETHER = '开始邀约同行'
    TEXT_JOIN_SCHEDULE = '加入日程'
    TEXT_VIEW_SCHEDULE = '查看日程'
    TEXT_CANCEL = '取消'
    TEXT_CONFIRM = '确认'
    # 赴约确认框上的字样（手机邀约「是否向…发出邀约同行？」/ 密友「是否与…赴约同行？」）。
    # 这几个词和 companion_area 里同一份判据保持一致，免得两处各写一套、改了一处漏另一处。
    TEXT_INVITE_ASK = ('是否向', '是否与', '发出邀约同行', '赴约同行', '邀约同行')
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

    MEET_EXIT_MAX_ROUNDS = 4  # 卡在赴约页连点几次「退出同行」还退不出去就报错
    MAX_OPEN_RETRY = 20  # 按 Q 后最多等多少轮手机界面
    MAX_DIALOGUE_ROUNDS = 40  # 单次邀约对话最多点多少轮，防止死循环
    INVITE_RETRY_MAX = 2  # 点了「邀约」没进聊天页（还停在详情页）时，最多补点几次
    # 过期邀约的红色倒三角：挂在中间「私聊」会话行的右边缘（用户 2026-12-12 定的判据，只看这个标记）。
    # 待校准：下面几个位置按 2026-12-12 的截图量的，实机点偏了就改这里。
    AREA_CHAT_TAB: tuple[int, int, int, int] = (480, 248, 566, 320)  # 正上方中间「私聊」页签
    EXPIRE_STRIP_X: tuple[int, int] = (600, 670)  # 私聊列表右边缘，倒三角所在的窄条
    EXPIRE_STRIP_Y: tuple[int, int] = (300, 840)  # 列表上下范围（避开底部「日常信息」栏）
    EXPIRE_ROW_CLICK_X = 470  # 点会话行时落在名字上
    EXPIRE_DOT_S_MIN = 150  # 红色饱和度下限
    EXPIRE_DOT_V_MIN = 130  # 红色亮度下限
    EXPIRE_DOT_HUE_LOW = 10  # 红色色相（0~10）
    EXPIRE_DOT_HUE_HIGH = 170  # 红色色相（170~180）
    EXPIRE_DOT_ROW_MIN = 6  # 这一行红像素至少这么多才算有倒三角
    STUCK_MAX_ROUNDS = 4  # 同一个选项连着这么多轮点不掉（换也没得换），就停下报错
    MAX_FINISH_RETRY = 120  # 结束界面最多等多少轮（要熬过黑屏过场 + 地图加载 + 见面对话）
    MAX_SLOT_TRIES = 4  # 时段最多试几个（正好四个）
    MAX_EMPTY_ROUNDS = 10  # 对话里连续这么多轮没角色名也没选项，就认为对话结束
    MAX_BLACK_CLICKS = 6  # 黑屏过场（含黑底白字见面画面）最多点几下，点完还没变化就当这一位约好了
    # 点完「发起邀约同行」后是黑屏 → 加载地图 → 见面剧情。黑屏只点前几次，
    # 之后只等不点（那种带字的黑屏多半是在加载地图，点它没用）。
    MAX_BLACK_CLICKS_AFTER_INVITE = 4
    # 见面后的好感度对话不设「总轮数」上限（玩家可能走得慢），只在「点了没变化」时报错：
    # 同一批选项连着几轮都没消掉，就改点最下方那段字；这样还连着几轮一动不动，才判卡住。
    MEET_SAME_OPTION_ROUNDS = 3
    MEET_STUCK_ROUNDS = 3
    # 连续几轮「没对话、没手机、也没有『邀约同行』那一栏」就当这一位做完了（玩家中途退出、
    # 见面播完直接收回手机、或者这次邀约没成都长这样）。连认两轮是为了躲开换画面的一帧空档。
    MEET_NOTHING_ROUNDS = 2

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

        only_agents 不为空时，本轮只邀这些人：第一轮里橙色表情实在看不清的人，
        app 会先去合作者页只查这几人，再把没满的交给第二轮补邀。

        pending_agents 记的就是第一轮「看不清」的人：当轮不点，等合作者页补查完再决定。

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
        self.pending_agents: set[str] = set()  # 卡片橙色表情看不清、留到合作者页补查的人
        self.success_count: int = 0
        self.attempt_count: int = 0
        self.invite_retry: int = 0  # 点了「邀约」但没进聊天页时，重试次数
        self.skip_full_trust: int = 0
        self.processed_contacts: set[str] = set()
        self.meet_exit_retry: int = 0  # 连续几轮卡在赴约页（超过上限就报错）
        self.in_expired_chat: bool = False  # 当前这段聊天是不是过期邀约（回完只回私聊，不点邀约）
        self._expired_closed: int = 0  # 过期私聊连续几轮看不到聊天页（2 轮就当它关了）
        self.current_contact: str = ''  # 当前正在邀约的联系人（对话规则按它对角色）
        self.open_retry: int = 0
        self.phone_gone_rounds: int = 0  # 连续几轮看不到手机界面（要连续两轮才重开手机）
        self.dialogue_rounds: int = 0
        # 邀约对话里的点击状态（照委托助手：点完 0.5 秒内照原位置继续点，避免按钮变透明读不到）
        self._chosen_pos: Point | None = None
        self._chosen_at: float = 0.0
        self._same_option_text: list[str] | None = None
        self._same_option_rounds: int = 0
        self._last_option_text: str = ''  # 上一次点过的选项（归一化后），用来判断该不该换一个
        self._stuck_rounds: int = 0  # 选项连着几轮点不掉
        self._chat_click_at: float = 0.0  # 手机聊天里最近一次「推进对话」点击的时间
        self._chat_blank_toggle: bool = False  # 上一轮点的是空白处还是消息气泡（两者交替）
        self.finish_retry: int = 0
        self._black_clicks: int = 0  # 这次邀约里黑屏过场点了几次
        self._world_rounds: int = 0  # 见面后大世界好感度对话点了几轮
        self.slot_used: int = 0  # 这一轮已经成功约了几个人（决定下一个用哪个时段）
        # 用户要求：邀约次数（手机左下角「剩余邀约 x/3」）用完了就收工，
        # 指定角色名单里还有没做的也不许再约。看到过一次就记住，免得 OCR 有一帧没认出又去约人。
        self.invite_used_up: bool = False
        # 「去见面」那条路的状态：点了「开始邀约同行」并确认之后，剩下的都要等玩家自己完成，
        # 插件只等「是否结束与…的同行」弹窗并点确认（用户口述：不论成功不成功都消耗一次次数，
        # 等玩家见面不设上限）。
        self.in_meet_line: bool = False
        self.meet_wait_rounds: int = 0  # 在「等玩家见面」这一段已经等了多少轮（只用来打日志）
        self._meet_option_key: tuple[str, ...] | None = None  # 上一轮见面对话的选项文字
        self._meet_same_rounds: int = 0  # 同一批选项连续几轮没变化
        self._meet_bottom_rounds: int = 0  # 改点最下方之后连续几轮画面还是那个样
        self._meet_nothing_rounds: int = 0  # 连续几轮什么都没有（判断这一位是不是已经完了）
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
        """读取整屏文字和中心点，用于判定弹窗、状态等全屏提示。

        每次都先重新截图：`last_screenshot` 只在进入节点时刷新，节点里点完再读会拿到旧画面。
        """
        self.screenshot()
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

    def _click_text_exact(self, texts: list[tuple[str, Point]], target: str) -> bool:
        """只点文字完全等于 target 的那一段。

        必须用完全相等，不能用 `_click_text` 的模糊匹配：手机邀约里「开始邀约同行」包含
        「开始邀约」四个字，模糊匹配会把「出发去见面」的按钮当成「展开时段」的按钮点掉。
        OCR 有时会在按钮字后面带逗号句号，所以第二步去掉首尾标点再比一次。
        """
        cleaned_target = target.strip()
        for text, pos in texts:
            if text.strip() == cleaned_target:
                self.ctx.controller.click(pos)
                return True
        for text, pos in texts:
            if text.strip().strip('。，、！!？?：:；;') == cleaned_target:
                self.ctx.controller.click(pos)
                return True
        return False

    def _click_text_contains(self, texts: list[tuple[str, Point]], target: str) -> bool:
        """点文字里包含 target 的那一段（用于「开始邀约同行」这种最长、不会被别人包含的按钮名）。"""
        for text, pos in texts:
            if target in text:
                self.ctx.controller.click(pos)
                return True
        return False

    def _click_start_together(self, texts: list[tuple[str, Point]]) -> bool:
        """点「开始邀约同行」。

        OCR 偶尔会把按钮中间的字认丢，所以放宽成「含『开始邀约』且含『同行』」。
        不能只认「开始邀约」四个字：手机邀约里展开时段那个按钮就叫「开始邀约」，
        放宽后仍要求同时出现「同行」，才不会把两个按钮搞混。
        另外排除同时含「确认/取消/是否」的整行：OCR 可能把标题、按钮粘成一行，
        那一行的中心点落在弹窗空白处，点下去没有意义。
        """
        for text, pos in texts:
            if self._is_start_together(text):
                self.ctx.controller.click(pos)
                return True
        return False

    @staticmethod
    def _is_start_together(text: str) -> bool:
        cleaned = ''.join(text.split())
        has_name = '开始邀约同行' in cleaned or ('开始邀约' in cleaned and '同行' in cleaned)
        if not has_name:
            return False
        return not any(word in cleaned for word in ('确认', '取消', '是否'))

    def _fail(self, reason: str) -> OperationRoundResult:
        """统一失败出口：写清原因，交给上层报截图和日志。

        「点到了别人又退不回列表」这类死路要在这里收，否则会变成 AttributeError，
        报错窗口只显示一句看不懂的异常，盖住真正的原因。
        """
        self.end_reason = reason
        log.error('手机邀约停止：%s', reason)
        return self.round_fail(reason)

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

    # 判据固定（用户已定，改前先确认）：橙色=第 4 档=好感已满 → 跳过；没橙（含认不出颜色）
    # =没满 → 照常邀约。满了的人点邀约不会弹「信赖等满」，所以不能拿弹窗兜底，也不能绕
    # 去合作者页补查——只看这一处橙色即可。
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

        # 2026-12-10 修：窄带原来从「名字右边 90px」起，正好卡在表情圆点的左边缘上，
        # 圆点被当成「贴边裁掉一半」直接丢弃 → 每张卡都判成看不清。改成从 +40 起、
        # 放宽到 +380，上下各留 60，圆点完整落在带内。
        y1 = max(0, int(anchor.y) - 60)
        y2 = min(screen.shape[0], int(anchor.y) + int(anchor.h) + 60)
        x1 = max(0, int(anchor.x) + int(anchor.w) + 40)
        x2 = min(screen.shape[1], int(anchor.x) + int(anchor.w) + 380)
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
            # 贴着窄带右/下边缘的块可能被裁掉了一半，不要；左边缘允许贴着
            # （窄带是从名字右边切出来的，圆点本来就可能紧贴左侧）。
            if bx + bw >= patch.shape[1] - 1 or by + bh >= patch.shape[0] - 1:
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
        # 和密友同行一样：人还停在「赴约页」（开始同行 / 赴约对象）时按 Q 唤不出手机，
        # 先点左上角「退出同行」回到大世界，再按 Q。2026-12-12 夜实测这一页按 Q 会一直等不到界面。
        if any(self._has_text(texts, word) for word in ('开始同行', '开始邀约同行', '赴约对象')):
            self.meet_exit_retry += 1
            if self.meet_exit_retry > self.MEET_EXIT_MAX_ROUNDS:
                return self.round_fail('连点几次「退出同行」都没离开赴约页，先停下')
            if self._exit_meet_page():
                log.info('手机邀约：已退出赴约页，下一轮重开手机')
            return self.round_wait('先退出赴约页，再开手机', wait=0.8)
        self.ctx.controller.btn_controller.press('q', press_time=0.1)
        self.open_retry += 1
        if self.open_retry >= self.MAX_OPEN_RETRY:
            self.end_reason = (
                f'按 Q {self.open_retry} 次仍未出现 knock knock 界面；'
                '请确认已传送到录像店-房间且游戏窗口在前台'
            )
            log.error('手机邀约失败：%s', self.end_reason)
            return self.round_fail(self.end_reason)
        time.sleep(self._wait_ratio(0.9))
        return self.round_wait('等待手机界面出现', wait=0.5)

    @node_from(from_name='处理过期', status='to_contacts')
    @node_from(from_name='联系人列表', status='face_full')
    @node_from(from_name='联系人列表', status='face_unclear')
    @node_from(from_name='邀约后检查', status='back_contacts')
    @node_from(from_name='邀约后检查', status='spent_today')
    @node_from(from_name='信赖等阶已满', status='cancel')
    @node_from(from_name='结束界面', status='back_contacts')
    @node_from(from_name='邀约对话', status='chat_done')
    @operation_node(name='联系人列表')
    def phone_contacts(self) -> OperationRoundResult:
        """从上到下找下一个还能约的联系人：名字下面写着「联络中」「忙碌」的是今天已经约过的，跳过。"""
        if self._remaining_zero():
            self.invite_used_up = True
            self.end_reason = '剩余邀约显示 0/3，提前收工'
            return self.round_success('remaining_zero')
        if self.invite_used_up:
            self.end_reason = '这一轮已经看到剩余邀约 0/3 了，收工'
            log.info('手机邀约：%s', self.end_reason)
            return self.round_success('remaining_zero')
        if self.attempt_count >= self.config.invite_max_attempts:
            self.end_reason = f'已达到尝试次数上限 {self.config.invite_max_attempts} 次'
            return self.round_success('attempt_limit')
        # 用户要求：选了「指定角色」时，名单里的人都有了交代就收工，
        # 不能还按「全部联系人」那套一屏一屏往下滑。
        if self._wanted_done():
            self.end_reason = '指定角色名单里的人都约过了，收工'
            log.info('手机邀约：%s', self.end_reason)
            return self.round_success('no_more')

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
            time.sleep(self._wait_ratio(0.4))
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
            time.sleep(self._wait_ratio(0.6))
            detail_now = self._all_texts()
            # 用户要求：点完必须确认真的进了详情页。左侧联系人列表本来就有这个名字，
            # 只认「名字出现」会把「根本没点开」误当成「点开了、只是表情看不清」。
            if not self.on_contact_detail(detail_now):
                log.warning('手机邀约：点了「%s」但没进详情页（没看到「邀约」按钮），再点一次', name)
                self.ctx.controller.click(pos)
                time.sleep(self._wait_ratio(0.8))
                detail_now = self._all_texts()
                if not self.on_contact_detail(detail_now):
                    shot = self.save_stage_screenshot(f'未进详情页_{name}')
                    log.error('手机邀约：点了「%s」两次都没进详情页%s',
                              name, f'；截图：{shot}' if shot else '')
                    return self._fail(
                        f'点了「{name}」两次都没打开详情页（没看到「邀约」按钮）'
                        + (f'；截图：{shot}' if shot else '')
                    )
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
                time.sleep(self._wait_ratio(0.6))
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
                elif stage is None:
                    # 用户口径（2026-12-09）：看得清就按橙色定（橙=满跳过，其它档=没满照约）；
                    # 实在看不清才去合作者页补查这几人，当轮先不点、也不浪费一次邀约。
                    # 补查没满的，app 会回头补邀一轮（only_agents）。
                    shot = self.save_stage_screenshot(f'表情看不清_{name}')
                    log.info('手机邀约：%s 的详情页上没找到表情圆点%s',
                             name, f'；截图：{shot}' if shot else '')
                    self.pending_agents.add(self._norm_name(name))
                    log.info(
                        '手机邀约：%s 的卡片橙色表情看不清，记下来留到合作者页补查，这一轮先不点',
                        name,
                    )
                    return self.round_success('face_unclear')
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
        time.sleep(self._wait_ratio(0.6))
        return self.round_wait('往下滑一屏找更多联系人', wait=0.6)

    @node_from(from_name='打开手机')
    @node_from(from_name='邀约对话', status='expired_done')
    @operation_node(name='处理过期')
    def phone_expired(self) -> OperationRoundResult:
        """过期邀约在「私聊」页：切过去，找到带红倒三角的会话点开回复，不点「邀约」。

        用户 2026-12-12 口径：红三角只出现在中间「私聊」的会话列表里（左边电话簿没有）；
        点那条会话就直接进聊天，回复照规则表选（没命中走「未知选项=第一个」）。
        处理过期不算今天的邀约次数，清完再回电话簿约今天的。
        """
        time.sleep(self._wait_ratio(0.4))
        if not self._switch_chat_page():
            return self.round_wait('切到「私聊」页签，等会话列表出来', wait=0.8)
        row_y = self._expired_triangle_y()
        if row_y is None:
            self.in_expired_chat = False
            if self._ensure_contacts_tab():
                log.info('手机邀约：私聊里没有待回复的过期邀约，回电话簿约今天的')
                return self.round_success('to_contacts')
            return self.round_wait('切回「电话簿」页签，等列表出来', wait=0.6)
        self.in_expired_chat = True
        self.ctx.controller.click(Point(self.EXPIRE_ROW_CLICK_X, int(row_y)))
        time.sleep(self._wait_ratio(0.8))
        if self._chat_page_open():
            self.current_contact = ''  # 过期对话从画面里认角色名，不沿用上一个人
            log.info('手机邀约：点开了带红三角的会话（y=%d），按规则回复', int(row_y))
            return self.round_success('dialogue')
        if self.invite_retry < self.INVITE_RETRY_MAX:
            self.invite_retry += 1
            self.ctx.controller.click(Point(self.EXPIRE_ROW_CLICK_X, int(row_y)))
            log.warning('手机邀约：点了带红三角的会话没进聊天，再点一次（第 %d 次）', self.invite_retry)
            return self.round_wait('再点一次那条会话', wait=0.8)
        shot = self.save_stage_screenshot('过期邀约点不开')
        self.end_reason = '点了带红三角的私聊会话，一直没进聊天页'
        log.error('手机邀约失败：%s%s', self.end_reason, f'；截图：{shot}' if shot else '')
        return self._fail(self.end_reason)

    @node_from(from_name='联系人列表', status='invite_clicked')
    @operation_node(name='邀约后检查')
    def phone_check_popup(self) -> OperationRoundResult:
        """点邀约后判定：次数用完 / 信赖面板 / 进入对话。"""
        time.sleep(self._wait_ratio(0.6))
        detail = self._all_texts()
        # 「今天已与代理人共度美好时光」= 这个角色今天已经陪过了
        # （今天三次邀约用完、再去点别人时也会弹这一屏）。
        if self.dismiss_spent_today(detail):
            if self._remaining_zero():
                self.invite_used_up = True
                self.end_reason = '今天已经陪过这个代理人，剩余邀约也是 0/3，收工'
                log.info('手机邀约：剩余邀约 0/3，收工')
                return self.round_success('used_up')
            log.info('手机邀约：换个联系人接着约')
            return self.round_success('spent_today')
        if self._has_text(detail, self.TEXT_USED_UP):
            self._click_text(detail, self.TEXT_CONFIRM)
            self.invite_used_up = True
            self.end_reason = '今天邀约次数已用完，收工'
            return self.round_success('used_up')
        if self._has_text(detail, self.TEXT_FULL_RANK):
            return self.round_success('full_rank')
        if self._has_text(detail, self.TEXT_FULL_VALUE):
            self._click_text(detail, self.TEXT_CANCEL)
            self.skip_full_trust += 1
            return self.round_success('back_contacts')
        if not self._chat_page_open():
            # 点了「邀约」但还停在联系人详情页：按钮可能没生效，补点一次再判。
            if self.invite_retry < self.INVITE_RETRY_MAX:
                self.invite_retry += 1
                self.ctx.controller.click(self._area_center(AREA_INVITE_BUTTON))
                log.warning(
                    '手机邀约：点了「邀约」还没进聊天页，画面还停在联系人详情页，再点一次（第 %d 次）',
                    self.invite_retry,
                )
                return self.round_wait('再点一次「邀约」', wait=0.8)
            self.end_reason = '连点「邀约」都没进聊天页，画面一直停在联系人详情页'
            log.error('手机邀约失败：%s', self.end_reason)
            return self._fail(self.end_reason)
        self.invite_retry = 0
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
    @node_from(from_name='处理过期', status='dialogue')
    @node_from(from_name='信赖等阶已满', status='continue')
    @node_from(from_name='邀约对话', status='option_clicked')
    @node_from(from_name='邀约对话', status='chat_advanced')
    @operation_node(name='邀约对话')
    def phone_dialogue(self) -> OperationRoundResult:
        """点 REPLY 面板里的选项；没有选项就点最新消息/空白处，把对话推下去。

        判据与好感度对话统一（用户 2026-12-12 定的，面板两边一样）：只认 REPLY 标签
        下面那几条白底长条，聊天气泡（含玩家自己发出去的那条）都不算选项。
        点完 0.5 秒内照原位置再点一次（游戏按钮点完会变透明，OCR 会瞬间读不到）；
        选项连着几轮点不掉就先跳过、换一个点，只剩它一个时改成推进对话，再不行就停下报错；
        没有选项时点最新一条消息、点空白处，两者交替，0.9 秒一次；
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
        # 过期邀约那种私聊：回复完游戏可能直接把聊天关掉、回到私聊列表。
        # 连续两轮看不到聊天页就回「处理过期」重新扫红倒三角，别在这里对着列表乱点。
        if self.in_expired_chat and not self._chat_page_open():
            self._expired_closed += 1
            if self._expired_closed >= 2:
                self.in_expired_chat = False
                self._expired_closed = 0
                log.info('手机邀约：过期邀约那一段聊天已经关了，回私聊列表看还有没有别的')
                return self.round_success('expired_done')
        else:
            self._expired_closed = 0
        if self._has_text(detail, self.TEXT_START_COMPANION) or self._has_text(detail, self.TEXT_JOIN_SCHEDULE):
            self.dialogue_rounds = 0
            self._reset_dialog_click()
            return self.round_success('end_screen')

        if self._has_text(detail, '的印象') and not self._chat_page_open():
            # 停在联系人详情页（点「邀约」没生效）：这页点空白处不会推进，只会空转。
            if self.invite_retry < self.INVITE_RETRY_MAX:
                self.invite_retry += 1
                self.ctx.controller.click(self._area_center(AREA_INVITE_BUTTON))
                log.warning('手机邀约：对话页没打开，还停在联系人详情页，再点一次「邀约」（第 %d 次）',
                            self.invite_retry)
                return self.round_wait('再点一次「邀约」', wait=0.8)
            self.end_reason = '邀约对话里一直停在联系人详情页，连点「邀约」也没进聊天页'
            log.error('手机邀约失败：%s', self.end_reason)
            return self._fail(self.end_reason)

        # 点击保护：刚点过的 0.5 秒内，选项可能已经变透明、OCR 读不到，照原位置再点一下。
        now = time.time()
        if self._chosen_pos is not None and now - self._chosen_at <= self.CHOSEN_OPT_HOLD_SEC:
            self.click_dialog_point(self._chosen_pos)
            return self.round_wait('刚点过选项，再点一下让它生效', wait=self.DIALOG_OPTION_WAIT)

        options = self._read_dialogue_options()
        if options:
            norm_texts = [self._norm_name(text) for text, _ in options]
            if norm_texts == self._same_option_text:
                self._same_option_rounds += 1
            else:
                self._same_option_text = norm_texts
                self._same_option_rounds = 1
                self._stuck_rounds = 0
            if self._same_option_rounds > self.SAME_OPTION_MAX_ROUNDS:
                # 照委托助手：点不掉的选项先跳过、换一个点；没得换（只剩它一个）才推进对话。
                fresh = [
                    (text, pos) for text, pos in options
                    if self._norm_name(text) != self._last_option_text
                ]
                if fresh:
                    self._stuck_rounds += 1
                    if self._stuck_rounds > self.STUCK_MAX_ROUNDS:
                        self.end_reason = (
                            f'选项「{"、".join(text for text, _ in options)}」连着 '
                            f'{self._same_option_rounds} 轮点不掉，换一个也没反应，停下报错'
                        )
                        log.error('手机邀约失败：%s', self.end_reason)
                        return self.round_fail(self.end_reason)
                    log.warning('手机邀约：选项「%s」连着 %d 轮都没点掉，换「%s」点',
                                '、'.join(text for text, _ in options), self._same_option_rounds,
                                fresh[0][0])
                    return self._click_option(fresh[0], now)
                self._stuck_rounds += 1
                if self._stuck_rounds > self.STUCK_MAX_ROUNDS:
                    self.end_reason = (
                        f'选项「{options[0][0]}」连着 {self._stuck_rounds} 轮点不掉，停下报错'
                    )
                    log.error('手机邀约失败：%s', self.end_reason)
                    return self.round_fail(self.end_reason)
                log.warning('手机邀约：选项「%s」点不掉，改成点最下方那条推进对话', options[0][0])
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
                return self._click_option(options[index], now)

        # 黑屏过场（包括黑底白字「和某某在某地见面了」那种）：点一下让它继续，
        # 不点会一直停在黑屏上、读不到选项也读不到下方文字，最后白白等到超时。
        if self.click_black_if_any(self.last_screenshot) == 'black':
            log.info('手机邀约：黑屏过场（画面中间有字），点一下让它继续')
            return self.round_success('chat_advanced')

        bottom = self.read_chat_bottom_text(AREA_DIALOGUE_TEXT)
        if bottom is not None:
            bottom_text = bottom[0]
            if '以上为最新' in bottom_text:
                # 用户 2026-12-12 定的：不再「约完一个马上跑去见面」，因为程序判断不了对方聊没聊完。
                # 聊到底就回联系人列表接着约下一个；整轮约完由 app 统一切到好感度对话。
                log.info('手机邀约：对话到底了（最下方是「以上为最新」），回联系人列表接着约下一个')
                self._reset_dialog_click()
                self.dialogue_rounds = 0  # 这个人的对话结束了，别把轮数带到下一个人身上
                self.back_to_contacts()
                if self.in_expired_chat:
                    self.in_expired_chat = False
                    log.info('手机邀约：过期邀约这段对话回复完了')
                    return self.round_success('expired_done')
                return self.round_success('chat_done')
            if '密友同行' in bottom_text:
                # 这是密友同行入口，不是本次邀约的对话，别乱点。
                return self.round_wait('最下方是密友同行入口，等画面变化', wait=1.0)

        # 没有可点的选项：点最新一条消息 / 点空白处，轮流把对话推下去
        # （用户 2026-12-12 要求，和好感度对话同一套；0.9 秒内只点一次，避免把话跳掉）。
        if now - self._chat_click_at >= 0.9:
            latest = read_phone_latest_message(self.last_screenshot)
            if latest is not None and not self._chat_blank_toggle:
                self._chat_click_at = now
                self._chat_blank_toggle = True
                self.click_dialog_point(latest)
                log.info('手机邀约：没有选项，点最新一条消息让对话继续')
                return self.round_success('chat_advanced')
            self._chat_click_at = now
            self._chat_blank_toggle = False
            self.click_dialog_point(PHONE_BLANK_POINT)
            log.info('手机邀约：没有选项，点一下空白处加速对话')
            return self.round_success('chat_advanced')
        return self.round_wait('刚点过，等对话往下走', wait=self.DIALOG_ADVANCE_WAIT)

    def _click_option(self, chosen: tuple[str, Point], now: float) -> OperationRoundResult:
        """点一个选项，并记住它，供下一轮判断「点不掉就换一个」。"""
        text, pos = chosen
        self._chosen_pos = pos
        self._chosen_at = now
        self._last_option_text = self._norm_name(text)
        self.click_dialog_point(pos)
        log.info('手机邀约：点选项「%s」（第 %d 轮）', text, self.dialogue_rounds)
        return self.round_success('option_clicked')

    def _reset_dialog_click(self) -> None:
        """清掉对话点击的临时状态（进下一轮对话、收工时用）。"""
        self._chosen_pos = None
        self._chosen_at = 0.0
        self._same_option_text = None
        self._same_option_rounds = 0
        self._last_option_text = ''
        self._stuck_rounds = 0

    def _switch_chat_page(self) -> bool:
        """切到中间「私聊」页签；已经在私聊页就直接返回 True。"""
        if self._has_text(self._all_texts(), self.TEXT_CHAT_PAGE):
            return True
        x1, y1, x2, y2 = self.AREA_CHAT_TAB
        self.ctx.controller.click(Point((x1 + x2) // 2, (y1 + y2) // 2))
        time.sleep(self._wait_ratio(0.8))
        return self._has_text(self._all_texts(), self.TEXT_CHAT_PAGE)

    def _expired_triangle_y(self) -> int | None:
        """私聊列表里最上面一条带红倒三角的会话，返回那一行的 y；没有就 None。

        只看红色像素、不看字（用户 2026-12-12 定的判据）：红三角挂在会话行右边缘。
        """
        image = self.screenshot()
        x1, x2 = self.EXPIRE_STRIP_X
        y1, y2 = self.EXPIRE_STRIP_Y
        patch = image[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        hue = hsv[:, :, 0]
        red = (
            (hsv[:, :, 1] >= self.EXPIRE_DOT_S_MIN)
            & (hsv[:, :, 2] >= self.EXPIRE_DOT_V_MIN)
            & ((hue <= self.EXPIRE_DOT_HUE_LOW) | (hue >= self.EXPIRE_DOT_HUE_HIGH))
        )
        rows = [i for i, count in enumerate(red.sum(axis=1)) if count >= self.EXPIRE_DOT_ROW_MIN]
        if not rows:
            return None
        start = rows[0]
        end = start
        for row in rows[1:]:
            if row - end <= 3:
                end = row
            else:
                break
        return y1 + (start + end) // 2

    def _chat_page_open(self) -> bool:
        """当前这一帧是不是「聊天页」：有 REPLY 面板里的选项，或有白底消息气泡。

        联系人详情页上也有「对××的印象」「剩余邀约」，不能拿这些字当聊天页证据；
        点了「邀约」没生效时画面会一直停在详情页，只能靠聊天页独有的元素区分。
        """
        image = self.last_screenshot
        if image is None:
            image = self.screenshot()
        if read_phone_reply_options(self.ctx, image):
            return True
        return read_phone_latest_message(image) is not None

    def _read_dialogue_options(self) -> list[tuple[str, Point]]:
        """读取手机聊天 REPLY 面板里的选项，按屏幕从上到下排序。

        用户 2026-12-12 定的判据（手机邀约和好感度对话统一）：只有 REPLY 标签
        下面那几条白底长条是选项；聊天气泡（包括玩家自己发出去的那条）都不算。
        """
        image = self.last_screenshot
        if image is None:
            return []
        pills = read_phone_reply_options(self.ctx, image)
        return [(pill.text, pill.click_pos) for pill in pills]

    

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
            key = tuple(item.text for item in options)
            if key == self._meet_option_key:
                self._meet_same_rounds += 1
            else:
                self._meet_option_key = key
                self._meet_same_rounds = 0
                self._meet_bottom_rounds = 0

            # 同一批选项连着几轮都没消掉：多半点在透明按钮上没生效，改点最下方那段字往前推。
            if self._meet_same_rounds >= self.MEET_SAME_OPTION_ROUNDS:
                bottom = self.world_dialogue_bottom()
                if bottom is not None:
                    self.click_dialog_point(bottom)
                    log.info('手机邀约：同一批选项连续 %d 轮没变化，改点最下方那段字（第 %d 轮）',
                             self._meet_same_rounds, self._world_rounds)
                    return self.round_wait('改点最下方让它继续', wait=0.6)
                self._meet_bottom_rounds += 1
                if self._meet_bottom_rounds >= self.MEET_STUCK_ROUNDS:
                    return self.round_fail(
                        f'见面后的好感度对话点了 {self._world_rounds} 轮都没变化，可能卡住了')
                return self.round_wait('选项没变化，再等一轮', wait=0.6)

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
            self._meet_option_key = None
            self._meet_same_rounds = 0
            self._meet_bottom_rounds = 0
            self.click_dialog_point(bottom)
            log.info('手机邀约：见面对话点最下方那段字，让对话继续（第 %d 轮）', self._world_rounds)
            return self.round_wait('点对话让它继续', wait=0.6)

        return None

    @node_from(from_name='邀约对话', status='end_screen')
    @operation_node(name='结束界面')
    def phone_finish_invite(self) -> OperationRoundResult:
        """对话结束后的收尾，按画面分两条路（用户口述，两条路都存在）。

        路线 A「选时段」：底部出现「上午/下午/夜晚/凌晨 + 加入日程」→ 选时段 → 加入日程。
        路线 B「去见面」：出现「开始邀约同行」→ 点它 → 弹「是否向…发出邀约同行」→ 确认 →
        游戏自动送到见面地点 → **玩家自己走过去见面、按 Y、自己点退出** →
        游戏弹「是否结束与…的同行」→ **插件点「确认」** → 这次结束，回列表接着约。

        两条路不论成不成功都消耗一次邀约次数（尝试次数在点「邀约」时已记）；
        等玩家见面不设上限。
        """
        # 路线 B 一旦进入，就只等玩家走完见面；只有「手机又出现了」才交回下面的时段逻辑。
        if self.in_meet_line:
            meet_result = self._meet_line_round()
            if meet_result is not None:
                return meet_result
            log.info('手机邀约：见面结束、手机又出现了，接着走时段选择/加入日程')
            self.in_meet_line = False
            self.finish_retry = 0

        self.finish_retry += 1
        if self.finish_retry > self.MAX_FINISH_RETRY:
            self.end_reason = '时段选择界面等待超时，没找到「加入日程」或四个时段'
            log.error('手机邀约失败：%s', self.end_reason)
            return self.round_fail(self.end_reason)

        # 路线 B 的入口按钮：「开始邀约同行」。
        # 这里用「包含」来找是安全的：这个按钮名最长，别的按钮不会包含它；
        # 反过来绝不能用「开始邀约」去模糊匹配，否则会把这个按钮点掉（issue #1 的根因）。
        detail_all = self._all_texts()
        # 兜底：不管走哪条路，只要冒出「是否结束与…的同行」就直接点「确认」结束这一次，
        # 免得在时段这条路上一路等下去。
        if classify_end_screen(detail_all) == END_CONFIRM:
            if self._click_text_exact(detail_all, '确认'):
                log.info('手机邀约：看到「是否结束与…的同行」，点了「确认」，这次邀约结束')
                self._after_invite_success()
                return self.round_success('back_contacts')
        if self._click_start_together(detail_all):
            log.info('手机邀约：点了「开始邀约同行」，等确认弹窗/自动传送')
            return self.round_wait('点了「开始邀约同行」', wait=0.6)

        # 点完「开始邀约同行」会弹「是否向…发出邀约同行?」，确认后进入「去见面」这条路。
        if self.confirm_invite_dialog():
            self.in_meet_line = True
            self.meet_wait_rounds = 0
            self.finish_retry = 0
            log.info('手机邀约：确认了「是否向…发出邀约同行」，这次走「去见面」这条路，等你走过去见面')
            return self.round_wait('等待见面过场/自动传送', wait=0.5)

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
            # 少数角色还有第三种「先点一下「开始邀约」才展开时段」，这条仍用完全相等匹配，
            # 免得把上面已经处理掉的「开始邀约同行」再点一次。
            if self._click_text_exact(detail, self.TEXT_START_COMPANION):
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
            time.sleep(self._wait_ratio(0.4))  # 等按钮从灰变亮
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
        if self.current_contact:
            # 这个人已经约上了，记下来——「指定角色」名单判「都约过了」时不会因为他没在列表里而漏掉。
            self.processed_contacts.add(self._norm_name(self.current_contact))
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
        time.sleep(self._wait_ratio(0.6))
        after = self._all_texts()
        if self._has_text(after, self.TEXT_VIEW_SCHEDULE):
            log.info('手机邀约：看到「查看日程」，这次已经记上了，点「联系人」页签回列表')
            if self._ensure_contacts_tab():
                time.sleep(self._wait_ratio(0.6))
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

    def _meet_line_round(self) -> OperationRoundResult | None:
        """「去见面」这条路上的一轮。

        这一段的实际操作由玩家完成（走过去、见面、按 Y、点退出），插件插不上手，
        硬点反而会误点。插件只做三件事：
        1) 看到「是否结束与…的同行」就点「确认」，这次邀约结束；
        2) 见面结束、游戏把手机重新打开时返回 None，把控制权交回给时段选择逻辑
           （有的情况见完面手机上还会出现四个时段/加入日程，不能在这里干等）；
        3) 剩下的时间只等，等多久都不设上限（用户要求），只每 20 轮打一条进度日志。
        """
        detail = self._all_texts()

        # ① 「是否结束与…的邀约同行？」→ 点「确认」，这次邀约结束，回联系人列表接着约。
        if classify_end_screen(detail) == END_CONFIRM:
            if self._click_text_exact(detail, '确认'):
                log.info('手机邀约：看到「是否结束与…的邀约同行」，点了「确认」，这次邀约结束')
                self._after_invite_success()
                return self.round_success('back_contacts')
            log.warning('手机邀约：看到了结束确认框，但没认出「确认」按钮，再等一轮')

        # ② 已经记上了：看到「查看日程」就算这一次完成（见面回来自动记上的情况）。
        if self._phone_open_now(detail) and self._has_text(detail, self.TEXT_VIEW_SCHEDULE):
            log.info('手机邀约：看到「查看日程」，这次已经记上了，接着约下一个')
            self._after_invite_success()
            return self.round_success('back_contacts')

        # ③ 手机又打开了：出现四个时段或「加入日程」就交回给时段那段逻辑去选；
        #    出现「全部联系人」说明已经回到列表、这次邀约算完了，接着约下一个。
        if self._phone_open_now(detail):
            has_slot = any(self._has_text(detail, slot) for slot in self.SLOT_ORDER)
            if has_slot or self._has_text(detail, '加入日程'):
                self._meet_nothing_rounds = 0
                return None
            if self._has_text(detail, '全部联系人'):
                self._meet_nothing_rounds += 1  # 连认两轮才算，躲开换页的一帧空档
                if self._meet_nothing_rounds >= self.MEET_NOTHING_ROUNDS:
                    log.info('手机邀约：手机回来以后没有时段也没有「查看日程」，这一位按做完处理')
                    self._mark_contact_done()
                    return self.round_success('back_contacts')
                return self.round_wait('手机刚回来，确认一下还有没有时段', wait=0.6)
            self._meet_nothing_rounds = 0

        # ④ 还没出发（还停在赴约对象页）：看到「开始邀约同行」就点它。
        if self._click_start_together(detail):
            self._meet_nothing_rounds = 0
            log.info('手机邀约：点了「开始邀约同行」，等确认弹窗')
            return self.round_wait('点了「开始邀约同行」', wait=0.6)

        # ⑤ 赴约确认框（「是否向…发出邀约同行？」/「是否与…赴约同行？」）→ 点「确认」。
        if any(self._has_text(detail, word) for word in self.TEXT_INVITE_ASK):
            if self.confirm_invite_dialog(detail):
                return self.round_wait('点了「确认」，等游戏送到见面地点', wait=0.8)

        # ⑥ 见面对话：和密友同行一样，按好感度规则表自动选白色选项、没有选项就点最下方那段字
        # 让对话往前走（用户要求：见面期间选项要由程序按规则选，不能让玩家自己点）。
        # 走路、开始对话、最后的「退出」仍然由玩家操作。
        meet_dialog = self._world_after_invite_round()
        if meet_dialog is not None:
            self._meet_nothing_rounds = 0
            return meet_dialog

        # ⑦ 连两轮什么都没有（没对话、没手机、也没有「邀约同行」那一栏）：玩家中途退出、
        #    见面播完直接收回手机、或者这次邀约没成 —— 都按这一位做完了处理，回列表约下一个。
        if self._has_text(detail, '邀约同行') or self._has_text(detail, 'ACCOMPANY'):
            self._meet_nothing_rounds = 0
        else:
            self._meet_nothing_rounds += 1
        if self._meet_nothing_rounds >= self.MEET_NOTHING_ROUNDS:
            log.info('手机邀约：连续 %d 轮既没对话也没见面提示，这一位按做完处理',
                     self._meet_nothing_rounds)
            self._mark_contact_done()
            return self.round_success('back_contacts')

        self.meet_wait_rounds += 1
        if self.meet_wait_rounds % 20 == 1:
            log.info('手机邀约：在等你去见面（已等 %d 轮），你走过去、按 Y 点「退出同行」，我来点「确认」',
                     self.meet_wait_rounds)
        return self.round_wait('等玩家走过去见面', wait=1.0)

    def _after_invite_success(self) -> None:
        """一次邀约收尾后把跟这一次有关的计数清干净，免得带到下一个人身上。"""
        self.success_count += 1
        # 这个人已经约上了，记下来，免得「指定角色」名单里只剩他时又去列表里找他。
        if self.current_contact:
            self.processed_contacts.add(self._norm_name(self.current_contact))
        self._reset_one_invite()

    def _mark_contact_done(self) -> None:
        """这一位这一轮做完（但没见过「是否结束与…」的确认框）：记下名字，回列表接着约下一个。"""
        if self.current_contact:
            self.processed_contacts.add(self._norm_name(self.current_contact))
        self._reset_one_invite()

    def _reset_one_invite(self) -> None:
        """把「这一次邀约」相关的状态全部清零，换下一个联系人时不会带着上一个人的痕迹。"""
        self.in_meet_line = False
        self.invite_retry = 0
        self.meet_wait_rounds = 0
        self.finish_retry = 0
        self.dialogue_rounds = 0
        self._world_rounds = 0
        self._black_clicks = 0
        self._meet_option_key = None
        self._meet_same_rounds = 0
        self._meet_bottom_rounds = 0
        self._meet_nothing_rounds = 0

    def _next_slot(self) -> str:
        """这一轮该用哪个时段：按设置页勾选的时段顺序轮（勾了几个就轮几个）。"""
        order = [item for item in self.config.invite_slots_list if item in self.SLOT_ORDER]
        if not order:
            order = list(self.SLOT_ORDER)
        return order[self.slot_used % len(order)]

    def _wanted_done(self) -> bool:
        """「指定角色」名单里的人都处理过了吗。

        处理过 = 这一轮点开过这个人（记在 processed_contacts 里），或者看名字就知道
        今天已经约过、当场跳过。名单里的人都全有了交代就该停，不必再去列表里滑着找。
        名单写的是能认出的角色名时只认完全对上（和 _name_allowed 同一套规则，
        免得「安比」把「安东」也算进来）。
        """
        wanted = self._wanted_names()
        if not wanted:
            return False
        seen = set(self.processed_contacts)
        for item in wanted:
            mapped = self._known_agent_name(item)
            if mapped is not None:
                if self._norm_name(mapped) not in seen:
                    return False
                continue
            if not any(item in key or str_utils.find_by_lcs(item, key, 0.8) for key in seen):
                return False
        return True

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
