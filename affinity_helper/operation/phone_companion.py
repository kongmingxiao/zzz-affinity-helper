"""密友同行流程：在录像店范围内按 Q 开手机，找有同行按钮的代理人逐个同行。

流程按用户口述实现：传送 → 开手机 → 联系人页点「密友同行」→ 赴约对象页点「开始同行」
→ 选择同行区域页先选目的地、再把地点卡片都选一遍 → 点出发 → 屏幕上提示目的地、等玩家自己走到
→ 出现同行对话后把选项逐个点完 → 出结束印象 → 换下一个。

判据文字集中在类常量区，方便实机校准；画面区域来自插件自带的 screen_info。
联系人没有「密友同行」按钮（同行选项没开）时不再直接停：退回列表换下一个，
这一屏都试完就往下滑继续找；整份名单都没有才停下报错，把停在哪个节点、原因交给上层写截图和日志。
"""

from __future__ import annotations

import time
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from one_dragon.base.geometry.point import Point
from one_dragon.base.operation.operation_edge import node_from
from one_dragon.base.operation.operation_node import operation_node
from one_dragon.base.operation.operation_round_result import OperationRoundResult
from one_dragon.utils import str_utils
from one_dragon.utils.log_utils import log
from zzz_od.operation.transport import Transport
from zzz_od.operation.zzz_operation import ZOperation

from ..screen_notice import hide_notice, show_notice
from .affinity_dialogue import AffinityDecision, classify_black_screen, look_black, read_options
from .companion_area import CompanionAreaMixin
from .companion_end import END_CONFIRM, classify_end_screen, find_text_pos
from .meet_place import (
    characters_dir, read_destination, read_destination_list, read_meet_places, read_rule_spots,
)
from .meet_scene import build_hint, build_meet_hint
from .phone_contact import PhoneContactMixin
from .story_mode import StoryModeMixin

if TYPE_CHECKING:
    from zzz_od.context.zzz_context import ZContext

    from ..config import AffinityHelperConfig

# 本流程用到的画面区域，来自插件自带的 screen_info/phone_companion.yml。
SCREEN_NAME = '密友同行'


class PhoneCompanionOperation(StoryModeMixin, PhoneContactMixin, CompanionAreaMixin, ZOperation):
    """密友同行子流程：传送 → 开手机 → 逐个联系人同行 → 收工。"""

    SCREEN_NAME = '密友同行'  # 共用工具 PhoneContactMixin 读联系人框时要用

    # 判据文字：OCR 命中这些词就认定对应画面/按钮，可按实机识别结果修改。
    TEXT_PHONE_TITLE = 'knock knock'
    TEXT_COMPANION_BUTTON = '密友同行'
    TEXT_APPOINTEE = '赴约对象'
    TEXT_CONTACT_DETAIL = '的印象'  # 联系人详情页上的「对××的印象：」，用来判断点「密友同行」后有没有进去
    TEXT_START_COMPANION = '开始同行'  # 赴约对象卡片上的按钮文字（实测就是「开始同行」）
    # 密友同行的按钮就叫「开始同行」；「开始邀约同行」是手机邀约那条路的按钮，
    # 两条路是两个不同选项（用户确认），这里绝不能把「开始邀约同行」也点掉。
    START_COMPANION_WORDS = ('开始同行',)
    TEXT_CLOSE = '全部联系人'

    MAX_OPEN_RETRY = 20  # 按 Q 后最多等多少轮手机界面
    MAX_STEP_RETRY = 20  # 单个步骤找不到目标时最多等多少轮
    MEET_EXIT_MAX_ROUNDS = 4  # 卡在赴约页连点几次「退出同行」还退不出去就报错
    START_BUTTON_WAIT_ROUNDS = 12  # 「赴约对象」页等「开始同行」按钮画出来，最多等这么多轮（约 7 秒）
    MAX_AREA_TRIES = 4  # 「选择同行区域」页最多试几次出发（点卡+点出发算一次）；每轮最多等 3.5 秒
    NO_COMPANION_ROUNDS = 3  # 点完「密友同行」连续这么多轮还停在详情页（约 1.5 秒），就判这个人没有同行按钮
    # 点了「密友同行」之后页面要切到「赴约对象」页，一般 1~2 秒；等 6 轮（约 3 秒）还进不去就停下报错，
    # 不要像以前那样一直干等到 20 轮（用户实测会被卡在那里等到人手动结束）。
    AT_APPOINTEE_WAIT_ROUNDS = 6
    # 点开联系人后，详情页要「的印象」才算真打开：最多再等 3 次（约 1.8 秒）；还没进就补点一次。
    DETAIL_WAIT_EXTRA_ROUNDS = 3
    # 详情页按钮画得比文字慢：判「没有密友同行按钮」之前，最多再等 3 次（约 2 秒）确认。
    NO_BUTTON_WAIT_ROUNDS = 3
    MAX_DIALOGUE_ROUNDS = 40  # 单次同行对话最多点多少轮
    MAX_WALK_WAIT_ROUNDS = 180  # 已经在同行里、等你走过去，最多等多少轮（约 3 分钟），超了就报错停下
    HINT_REPEAT = 20.0  # 屏幕提示每隔多久重新亮一下
    MAX_CONTACT_SCROLL = 8  # 联系人列表最多往下滑几次
    ENTER_DETAIL_RETRY = 3  # 点完联系人后没进他的详情页，最多再补点几次
    # 联系人列表在左边（x 大约 130~660），右侧资料卡从 700 往右；名字只有出现在右边才算「进了他的页」。
    DETAIL_PANEL_X_MIN = 700

    def _brief(self, texts: list[tuple[str, Point]], limit: int = 10) -> str:
        """把这一屏读到的文字压成一行，写进日志当证据（免得日志只有结论、看不到它看到了什么）。"""
        words = [str(text).strip() for text, _pos in texts if str(text).strip()]
        if len(words) > limit:
            words = words[:limit] + [f'…共 {len(words)} 条']
        return ' / '.join(words) if words else '（什么都没读到）'

    def _wait_ratio(self, default_seconds: float) -> float:
        """把写死的等待秒数按设置里的「检查间隔」缩放后再睡。

        检查间隔 = 多久看一次画面（默认 0.5 秒）。以 0.5 为基准缩放：
        调小整体变快、调大整体变慢；只允许 0.3~3 倍，避免极端设置下点太快或慢到卡住。
        """
        try:
            interval = float(self.config.phone_check_interval)
        except Exception:
            interval = 0.5
        ratio = max(0.3, min(interval / 0.5, 3.0))
        return default_seconds * ratio

    def _name_seen(self, texts: list[tuple[str, Point]], name: str, min_x: int = 0) -> bool:
        """这一屏的文字里有没有这个人的名字（允许 OCR 多认/少认一两个字）。

        min_x 用来只看右半边：左侧联系人列表里本来就有名字，拿它当「已进详情页」会错判，
        必须看到右侧资料卡上的名字才算数。
        """
        target = self._norm_name(name)
        if not target:
            return False
        for text, pos in texts:
            if pos.x < min_x:
                continue
            got = self._norm_name(str(text))
            if not got:
                continue
            if target in got or got in target:
                return True
            if SequenceMatcher(None, target, got).ratio() >= 0.7:
                return True
        return False

    def _entered_detail(self, texts: list[tuple[str, Point]], name: str) -> bool:
        """点完联系人后，判断是不是真进了「这个人」的详情页。

        只看名字不够、只看"画面上有名字"更不够：名字在左边列表里一直有。
        必须同时满足「右侧资料卡上出现他的名字」和「右侧资料卡出现『印象』那行」。
        """
        if self._has_text(texts, self.TEXT_COMPANION_BUTTON):
            return True
        return self._name_seen(texts, name, min_x=self.DETAIL_PANEL_X_MIN) and self._has_text(
            texts, self.TEXT_CONTACT_DETAIL
        )

    def _close_detail_card(self) -> bool:
        """右侧资料卡开着时，左边联系人列表点不动，所以点人之前先把它关掉、回到纯列表。

        判断「资料卡还开着」用「印象」那行：只有右侧资料卡上才有，回到纯列表它就不见了。
        """
        texts = self._all_texts()
        if not self._has_text(texts, self.TEXT_CONTACT_DETAIL):
            return True
        area = self.ctx.screen_loader.get_area(self.SCREEN_NAME, self.AREA_TAB_CONTACTS)
        for attempt in (1, 2):
            log.info('密友同行：右侧还开着联系人资料卡，先点「电话簿」页签回列表（第 %d 次）', attempt)
            if area is not None:
                self.ctx.controller.click(area.center)
            else:
                point = self._find_phone_back_button(self.screenshot())
                if point is None:
                    log.warning('密友同行：没有「%s」区域也没找到返回箭头，资料卡关不掉', self.AREA_TAB_CONTACTS)
                    return False
                self.ctx.controller.click(point)
            time.sleep(self._wait_ratio(0.8))
            texts = self._all_texts()
            if not self._has_text(texts, self.TEXT_CONTACT_DETAIL):
                log.info('密友同行：资料卡已关，回到纯联系人列表')
                return True
        log.warning('密友同行：资料卡还是没关掉（这一屏读到：%s）', self._brief(texts))
        return False

    def _locate_contact(self, name: str, fallback: Point) -> Point:
        """点之前重新读一遍联系人列表，按最新的行位置去点。

        一轮里会连点好几个人，中间开过详情页又退回列表，列表可能有轻微位移；
        沿用开局时记下的位置就可能点到别人的行或空白，点完画面一点没变。
        """
        try:
            target = self._norm_name(name)
            for got, pos in self._contact_rows():
                if self._norm_name(got) == target:
                    return pos
        except Exception:
            log.warning('密友同行：重新读联系人列表失败，沿用原位置', exc_info=True)
        return fallback

    def __init__(
        self,
        ctx: ZContext,
        config: AffinityHelperConfig,
        decision: AffinityDecision,
        skip_first_transport: bool = False,
    ) -> None:
        """保存配置和决策器，重置本轮统计。

        skip_first_transport 为 True 时，第一次进「准备传送」不再传送：手机模式一轮里
        已经传过一次，同行接着在同一个地方跑就行。
        """
        super().__init__(ctx, op_name='密友同行')
        self.config: AffinityHelperConfig = config
        self.decision: AffinityDecision = decision
        self.skip_first_transport = skip_first_transport
        self._transported = False
        self._after_finish: bool = False  # 刚做完一个人的同行：下一轮不用再传送，直接按 Q 开手机
        self.leave_retry: int = 0  # 「做完一个人的同行后点电话簿页签回列表」试了几次
        self.success_count: int = 0  # 本轮完成同行的人数
        self.processed_contacts: set[str] = set()
        # 本轮真正做完同行的角色名：「指定角色」模式下用它判断名单是不是都做完了，
        # 都做完了就该收工，不再去联系人列表里滑着找别人（用户反馈过两个人都做完了还在继续点）。
        self.completed_agents: set[str] = set()
        self.contact_scroll_count: int = 0
        self.contact_no_new: int = 0
        self.empty_contact_rounds: int = 0
        self.tried_contacts: int = 0  # 本轮点开过、看过有没有同行按钮的人数
        self._last_contact_keys: set[str] | None = None
        self.open_retry: int = 0
        self.phone_gone_rounds: int = 0  # 连续几轮看不到手机界面（要连续两轮才重开手机）
        self.step_retry: int = 0
        self.start_retry: int = 0  # 「赴约对象」页等「开始同行」按钮画出来的轮数
        self.meet_exit_retry: int = 0  # 连续几轮卡在赴约页（超过上限就报错）
        self.dialogue_rounds: int = 0
        self._black_clicks: int = 0  # 黑屏过场点了几次（只用于日志）
        self.walk_wait_rounds: int = 0  # 已经在同行里、等你走过去的等待轮数（超过上限就报错，别无限等）
        self.companion_page_rounds: int = 0  # 连续几轮看到「赴约对象/开始同行」页（说明这一段同行已结束）
        # 同行对话里的点击状态（照委托助手：点完 0.5 秒内照原位置继续点，避免按钮变透明读不到）
        self._chosen_pos: Point | None = None
        self._chosen_at: float = 0.0
        self._same_option_text: list[str] | None = None
        self._same_option_rounds: int = 0
        self.end_reason: str = ''
        self.selected_cards: set[str] = set()
        # 赴约段（玩家自己走路）用到的状态
        self.dest_place: str | None = None  # 「心愿目的地」读到的地名（具体去处）
        self.meet_place: str | None = None  # 表格里点了哪张地点卡（第一个区域，留着兼容旧逻辑）
        self.meet_spot: list[str] | None = None  # 表格里填的具体去哪（第一个区域），写进屏幕提示
        self.meet_pairs: list[tuple[str, list[str]]] = []  # 表格里的全部区域：[(地点, [去处…]), …]
        self.meet_agent: str | None = None  # 这次同行的联系人名字，提示里用
        # 设置页勾了多个地区时：dest_queue=这次还要去的地区，dest_done=已经做完的，dest_current=正在做
        self.dest_queue: list[str] = []
        self.dest_done: list[str] = []  # 形如「角色|地区」，见 _dest_done_key
        self.dest_current: str = ''
        self.hint_text: str = ''
        self.hint_shown_at: float = 0.0
        self.hint_fallback_done: bool = False
        # 剧情画面的计数（StoryModeMixin 用；同行段遇到剧情也要能跳过/自动）
        self._story_rounds: int = 0
        self._main_story_click_time: float = 0.0

    def _summary(self, reason: str) -> str:
        """生成一句结果摘要，作为通知里的状态显示。"""
        return f'完成同行 {self.success_count} 人（{reason}）'

    def _wanted_done(self) -> bool:
        """「指定角色」名单里的人都同行过了吗。

        只看真正做完同行的人（completed_agents）：点开过但没做成的、名字没认出来的，
        都还会留在列表里继续试，不算「做完」。名单写的是能认出的角色名时只认完全对上，
        和 _name_allowed 同一套规则，免得「安比」把「安东」也算进来。
        """
        wanted = self._wanted_names()
        if not wanted:
            return False
        for item in wanted:
            mapped = self._known_agent_name(item)
            if mapped is not None:
                if self._norm_name(mapped) not in self.completed_agents:
                    return False
                continue
            if not any(item in name or str_utils.find_by_lcs(item, name, 0.8)
                       for name in self.completed_agents):
                return False
        return True

    # ---------- OCR 辅助 ----------

    def _all_texts(self) -> list[tuple[str, Point]]:
        """读取整屏文字和中心点，用于判定画面和点击按钮。

        每次先重新截图：`last_screenshot` 只在进入节点时刷新，节点里点完人再读，
        读到的还是点之前那一帧（右侧资料卡还停在上一个人），判据就会把别人的页面当成目标人物。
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

    def _find_text_pos(self, texts: list[tuple[str, Point]], keyword: str) -> Point | None:
        """找到关键词对应的位置，找不到返回 None。"""
        for text, pos in texts:
            if self._matches(text, keyword):
                return pos
        return None

    def _fail(self, reason: str) -> OperationRoundResult:
        """统一失败出口：写清原因，交给上层报截图和日志。"""
        self.end_reason = reason
        log.error('密友同行停止：%s', reason)
        return self.round_fail(reason)

    # ---------- 状态机节点 ----------

    @node_from(from_name='同行收工', status='next_contact')
    @operation_node(name='准备传送', is_start_node=True)
    def companion_prepare(self) -> OperationRoundResult:
        """先传送到录像店-房间，knock knock 只能在这个范围内打开。

        同行结束后也从这里回来：先传送再按 Q，比在街边按 Q 稳。
        第一次进这个节点时，如果本轮已经传送过（手机模式里先跑了邀约/查满），就跳过传送。
        """
        # 上一个人的同行刚做完时，手机界面通常还开着：这时既不用再传送一趟录像店，
        # 也不用再按 Q（Q 是开关，按一下反而会把手机按关）。先看一眼再决定。
        screen = self.screenshot()
        texts = [
            (str(item.data), item.center)
            for item in (self.ctx.ocr_service.get_ocr_result_list(image=screen) or [])
        ]
        # 只有「刚做完一个人的同行」才会走到下面这段：这时候画面可能还停在手机里的
        # 「赴约对象 / 开始同行」页。用户要求：**不退出手机**，点「电话簿」页签回列表、接着点下一个人；
        # 翻不回去也只是这一轮等一下、下一轮再点，不按 Esc（按了就是把整台手机收起来，还得重开）。
        # 本轮刚开始（不是换人）时绝不走这段：那种情况应该先正常传送。
        if self._after_finish and any(
            ('赴约对象' in str(text)) or ('开始同行' in str(text)) for text, _pos in texts
        ):
            # 这一页的出口是左上角那颗「退出同行」。程序替玩家点一次、再点一下确认框的「确认」，
            # 然后回电话簿接着找下一个人；**绝不连点、绝不按 Esc** —— 连点或反复 Esc 会一路退到游戏主页。
            if self._leave_contact_detail():
                self.leave_retry = 0
                time.sleep(self._wait_ratio(0.6))
                return self.round_wait('已回到联系人列表，接着找下一个人', wait=0.6)
            self.leave_retry += 1
            if self.leave_retry > 3:
                self.leave_retry = 0
                return self.round_fail('点了 3 次「退出同行」都没离开这一页，先停下')
            log.warning('密友同行：这一页还没退出去（第 %d 次），下一轮再点一次「退出同行」', self.leave_retry)
            return self.round_wait('等画面稳定后再点一次「退出同行」', wait=1.2)

        if self._phone_open_now(texts):
            log.info('密友同行：手机界面还开着（刚做完上一个人），不用再传送、也不用再按 Q')
            self._transported = True
            self._after_finish = False
            return self.round_success('手机还开着，直接继续找人')

        # 刚做完上一个人的同行：人本来就还在录像店，不用再传送一趟，直接去按 Q 开手机。
        if self._after_finish:
            self._after_finish = False
            self._transported = True
            log.info('密友同行：刚做完上一个人，跳过传送，直接按 Q 开手机')
            return self.round_success('跳过传送，直接开手机')

        if self.skip_first_transport and not self._transported:
            self._transported = True
            log.info('密友同行：本轮已经传送过，跳过再传送')
            return self.round_success('已传送到录像店-房间')
        op = Transport(self.ctx, '录像店', '房间')
        result = op.execute()
        if result.success:
            self._transported = True
            return self.round_success('已传送到录像店-房间')
        return self._fail(f'传送到录像店-房间失败：{result.status}')

    @node_from(from_name='准备传送')
    @node_from(from_name='联系人列表', status='phone_closed')
    @node_from(from_name='赴约对象页', status='phone_closed')
    @operation_node(name='打开手机')
    def companion_open(self) -> OperationRoundResult:
        """按 Q 唤出手机界面，未出现就继续等。

        注意：Q 是「开/关」切换键。先看这一帧有没有手机界面，确认关着才按 Q，
        否则会把上一轮刚打开的手机又关掉（同「手机邀约」里修过的问题）。
        """
        screen = self.screenshot()
        texts = [
            (str(item.data), item.center)
            for item in (self.ctx.ocr_service.get_ocr_result_list(image=screen) or [])
        ]
        # 刚做完同行时，游戏会把人送回「赴约页」（大世界那种：右下「开始同行」+ 左上「密友同行」）。
        # 这一页按 Q 是唤不出手机的，得先点左上角「退出」回到大世界，再按 Q。
        # 2026-12-12 23:19 的实测：这一页连等 6 轮手机界面，什么也没发生。
        if not self._phone_open_now(texts) and (
            self._has_text(texts, self.TEXT_APPOINTEE)
            or any('开始同行' in text for text, _pos in texts)
        ):
            self.meet_exit_retry += 1
            if self.meet_exit_retry > self.MEET_EXIT_MAX_ROUNDS:
                return self.round_fail('连点几次「退出同行」都没离开赴约页，先停下')
            if self._exit_meet_page():
                log.info('密友同行：已退出赴约页，这就不按 Q 了，下一轮重开手机')
            else:
                log.info('密友同行：还停在赴约页，下一轮再点一次「退出同行」（不连点）')
            return self.round_wait('先退出赴约页，再开手机', wait=0.8)
        if self._phone_open_now(texts):
            self.open_retry = 0
            self.phone_gone_rounds = 0
            return self.round_success('手机界面已打开')
        self.ctx.controller.btn_controller.press('q', press_time=0.1)
        self.open_retry += 1
        if self.open_retry >= self.MAX_OPEN_RETRY:
            return self._fail(
                f'按 Q {self.open_retry} 次仍未出现 knock knock 界面；'
                '请确认已传送到录像店-房间且游戏窗口在前台'
            )
        time.sleep(self._wait_ratio(0.9))
        return self.round_wait('等待手机界面出现', wait=0.5)

    @node_from(from_name='打开手机')
    @node_from(from_name='赴约对象页', status='spent_today')
    @node_from(from_name='赴约对象页', status='no_companion')
    @operation_node(name='联系人列表')
    def companion_contacts(self) -> OperationRoundResult:
        """找一个有「密友同行」按钮的人点进去。

        没有同行按钮（同行选项没开）就退回联系人列表、换名单里的下一个；
        这一屏都试完就往下滑一屏继续找；全都没有才停下报错。
        指定角色模式下只看「添加可选角色」名单里的人。
        """
        # 手机可能停在中间那个人头（聊天）页签：先点回最左边的「电话簿」再读人名。
        if not self._on_contacts_page():
            if not self._ensure_contacts_tab():
                # 刚结束上一个人的同行时，手机会停在那个人的详情页：先退回列表，别当成手机没了。
                if self._phone_open_now() and self._leave_contact_detail():
                    log.info('密友同行：已从联系人详情页退回「电话簿」')
                else:
                    return self.round_wait('还没回到「电话簿」，再等一轮', wait=0.4)
            # 页签已经切过来了，这一轮直接往下读人名：
            # 原来切完还要多等一整轮（每轮两次整屏识别，约 4~6 秒），用户实测「点完电话簿一直在等」。

        rows = self._contact_rows()
        if not rows:
            # 手机被意外关掉（按到 Esc、切窗口等）时不要空等，回去重新按 Q。
            # 不能只看 knock knock 标题：停在电话簿页时标题已经不在了。
            if not self._phone_open_now():
                self.phone_gone_rounds += 1
                if self.phone_gone_rounds >= 2:
                    log.info('密友同行：连续两轮都看不到手机界面，重新打开手机')
                    self.phone_gone_rounds = 0
                    return self.round_success('phone_closed')
                log.info('密友同行：这一轮看不到手机界面，再确认一轮')
                return self.round_wait('再确认手机还在不在', wait=0.6)
            self.phone_gone_rounds = 0
            self.empty_contact_rounds += 1
            if self.empty_contact_rounds >= self.CONTACT_EMPTY_ROUNDS:
                return self._fail(
                    '联系人列表里读不到可用的代理人名字；'
                    '请确认手机 knock knock 界面在前台、联系人列表没有被其他弹窗挡住'
                )
            return self.round_wait('联系人列表还没读出来，再等一轮', wait=0.6)
        self.empty_contact_rounds = 0

        # 「指定角色」名单里的人都同行过了就收工：名单是用户这一轮的全部任务，
        # 都做完了还继续在联系人列表里滑着找别人，只会多跑腿、还可能动到没指定的角色。
        if self._wanted_done():
            final = self._summary('指定角色名单里的人都同行过了，收工')
            log.info('密友同行完成：%s', final)
            return self.round_success(final)

        # 设置页「选择目的地」勾过地区的角色排在前面先做，免得先跑去做了没设置的人（用户 m19971 反馈）。
        def _dest_rank(item: tuple[str, object]) -> int:
            try:
                return 0 if self._read_user_dest(item[0]) else 1
            except Exception:
                return 1

        try:
            rows = sorted(rows, key=_dest_rank)
        except Exception:
            log.warning('密友同行：按目的地排序联系人失败，保持原顺序', exc_info=True)

        for name, pos in rows:
            if name in self.processed_contacts:
                continue
            if not self._name_allowed(name):
                continue
            self.processed_contacts.add(name)
            self.tried_contacts += 1
            self.meet_agent = name
            self.start_retry = 0
            # 换人了：上一个人的地区/点位/提示都要清干净，否则会拿上一个人的地点去提示（用户 m19493 反馈过）。
            self.dest_place = None
            self.meet_place = None
            self.meet_spot = None
            self.meet_pairs = []
            self._hide_meet_hint()
            log.info('密友同行：点开联系人「%s」，看有没有同行按钮', name)
            # 不在这儿去关右边那张资料卡：点左边名单里的名字本来就能进下一个人的页面，
            # 关卡片要整屏认两次字、再点两次页签（实测 4~5 秒），纯属白等。
            # 真点不开时，下面的补点循环里才会去关卡片。
            click_pos = self._locate_contact(name, pos)
            log.info('密友同行：点「%s」的位置=%s', name, click_pos)
            self.ctx.controller.click(click_pos)
            time.sleep(self._wait_ratio(0.6))
            after = self._all_texts()
            if self.dismiss_spent_today(after):
                log.info('密友同行：%s 今天已经陪过了，退回列表换下一个', name)
                return self.round_wait('换下一个联系人', wait=0.4)
            # 点完先认人：没进他的详情页就换个落点补点；几次都进不去就停下报错，
            # 绝不拿别人的页面当证据判「这个人没有同行按钮」（凯撒就是这样被误判的）。
            for attempt in range(self.ENTER_DETAIL_RETRY):
                if self._entered_detail(after, name):
                    break
                self._close_detail_card()
                click_pos = self._locate_contact(name, pos)
                # 名字那一块可能不是可点区域：往头像方向挪一点，再往名字右边挪一点，轮流试。
                offset = -80 if attempt % 2 == 0 else 40
                click_pos = Point(max(0, click_pos.x + offset), click_pos.y)
                log.info('密友同行：点「%s」后画面没变，换个位置再点（第 %d 次，位置=%s）',
                         name, attempt + 1, click_pos)
                self.ctx.controller.click(click_pos)
                time.sleep(self._wait_ratio(0.9))
                after = self._all_texts()
            if not self._entered_detail(after, name):
                shot = self.save_stage_screenshot(f'没点开_{name}')
                log.warning(
                    '密友同行：点了「%s」%d 次都没进他的详情页（这一屏读到：%s；截图：%s）',
                    name, self.ENTER_DETAIL_RETRY + 1, self._brief(after), shot,
                )
                return self._fail(
                    f'点了「{name}」{self.ENTER_DETAIL_RETRY + 1} 次都没打开他的详情页（每次点完画面都没变）'
                )
            if not self._has_text(after, self.TEXT_COMPANION_BUTTON):
                # 详情页的按钮比文字画得慢，别拿第一帧就判「这个人没有」：最多再等 3 次（约 2 秒）。
                for _ in range(self.NO_BUTTON_WAIT_ROUNDS):
                    time.sleep(self._wait_ratio(0.7))
                    after = self._all_texts()
                    if self._has_text(after, self.TEXT_COMPANION_BUTTON):
                        break
            if not self._has_text(after, self.TEXT_COMPANION_BUTTON):
                # 确认没有同行按钮：留一张现场图，之后能直接看出是「真没有」还是「没点开」。
                shot = self.save_stage_screenshot(f'无同行按钮_{name}')
                log.info('密友同行：%s 没有「密友同行」按钮（已确认在他详情页；这一屏读到：%s；截图：%s）',
                         name, self._brief(after), shot)
                if not self._leave_contact_detail():
                    return self._fail(
                        f'点了「{name}」后没有同行按钮，也退不回联系人列表；'
                        '请确认左上角返回箭头还能点'
                    )
                return self.round_wait('退回联系人列表，继续找下一个有同行按钮的人', wait=0.4)
            log.info('密友同行：联系人「%s」有同行按钮，点进去', name)
            # 这个角色在设置页勾了几个地区，就按顺序一个个做；已经做过的跳过。
            self.meet_agent = name
            self.dest_current = ''
            self.dest_queue = [
                item
                for item in self._read_user_dest(name)
                if self._dest_done_key(name, item) not in self.dest_done
            ]
            if self.dest_queue:
                log.info(
                    '密友同行：「%s」这次还要去 %d 个地区：%s',
                    name,
                    len(self.dest_queue),
                    '、'.join(self.dest_queue),
                )
            if not self._click_text(after, self.TEXT_COMPANION_BUTTON):
                return self._fail(f'联系人「{name}」的「密友同行」按钮点不到')
            self.step_retry = 0
            return self.round_success('entered_companion')

        # 这一屏没有能试的人了：联系人可能比一屏多，往下滑一段再看。
        keys_now = {name for name, _pos in rows}
        if keys_now == self._last_contact_keys:
            self.contact_no_new += 1
        else:
            self.contact_no_new = 0
        self._last_contact_keys = keys_now
        if (
            self.contact_scroll_count < self.MAX_CONTACT_SCROLL
            and self.contact_no_new < self.MAX_CONTACT_NO_NEW
        ):
            self.contact_scroll_count += 1
            log.info('密友同行：这一屏没有可试的人了，往下滑一段（第 %d 次）', self.contact_scroll_count)
            self.ctx.controller.scroll(3, Point(390, 760))
            time.sleep(self._wait_ratio(0.9))
            return self.round_wait('往下滑一屏继续找有同行按钮的人', wait=0.6)

        if self.config.invite_target != 'all':
            wanted = self.config.invite_names.replace('，', ',').replace('\n', ',')
            names = '、'.join(part.strip() for part in wanted.split(',') if part.strip())
            return self._fail(
                f'指定角色里「{names}」都没有「密友同行」按钮'
                f'（已试 {self.tried_contacts} 人、往下滑 {self.contact_scroll_count} 次）；'
                '请先提升好感度，或把「邀请对象」改回全部联系人再跑'
            )
        return self._fail(
            f'联系人列表里试了 {self.tried_contacts} 个联系人都没有「密友同行」按钮'
            f'（已往下滑 {self.contact_scroll_count} 次）；请先提升好感度再跑同行'
        )

    @node_from(from_name='联系人列表', status='entered_companion')
    @node_from(from_name='同行收工', status='next_region')
    @operation_node(name='赴约对象页')
    def companion_target(self) -> OperationRoundResult:
        """进入同行页后确认赴约对象，点「开始同行」。"""
        self.step_retry += 1
        detail = self._all_texts()
        if self.dismiss_spent_today(detail):
            log.info('密友同行：%s 今天已经陪过了，退回列表换下一个', self.meet_agent)
            return self.round_success('spent_today')
        if self.dismiss_need_invite_first(detail):
            # 用户要求：这里只换下一个人，绝不退出手机（以前退不回列表就按 ESC，等于整台手机收起来）。
            # 手机留在前台，退回电话簿继续点下一个人；退不回也交给下一轮「联系列列表」自己切页签。
            log.warning(
                '密友同行：%s 今天的邀约任务还没做完，游戏不让同行（点了「确认」），退回电话簿换下一个人',
                self.meet_agent,
            )
            if self._leave_contact_detail():
                time.sleep(self._wait_ratio(0.6))
            else:
                log.warning('密友同行：还没回到电话簿，下一轮再切一次页签（不退出手机）')
            return self.round_success('no_companion')
        if not self._has_text(detail, self.TEXT_APPOINTEE):
            # 页面切换有 1~2 秒的过场，头一两轮还可能是详情页，不能一看到「的印象」就判死；
            # 连等几轮（约 3 秒）都还停在详情页，才说明这个人真的没有可用的同行按钮。
            if self.step_retry >= self.NO_COMPANION_ROUNDS and self._has_text(
                detail, self.TEXT_CONTACT_DETAIL
            ):
                # 还停在详情页、按钮文字却还在：可能第一次没点中，先补点一次再判。
                if (
                    self.step_retry <= self.NO_COMPANION_ROUNDS
                    and self._has_text(detail, self.TEXT_COMPANION_BUTTON)
                ):
                    log.info('密友同行：还停在详情页，再点一次「%s」', self.TEXT_COMPANION_BUTTON)
                    self._click_text(detail, self.TEXT_COMPANION_BUTTON)
                    time.sleep(self._wait_ratio(0.8))
                    return self.round_wait('再点一次密友同行按钮，等页面切换', wait=0.5)
                log.warning(
                    '密友同行：点了「密友同行」但还是停在联系人详情页（%s 大概没有同行按钮），退回列表换下一个',
                    self.meet_agent,
                )
                if self._leave_contact_detail():
                    time.sleep(self._wait_ratio(0.6))
                else:
                    # 退不回列表也不收手机：下一轮「联系人列表」自己再切页签/点箭头。
                    log.warning('密友同行：退不回联系人列表，下一轮再试（不退出手机）')
                return self.round_success('no_companion')
            if self.step_retry >= self.AT_APPOINTEE_WAIT_ROUNDS:
                return self._fail(f'点了「密友同行」后等 {self.AT_APPOINTEE_WAIT_ROUNDS} 轮仍没进入「赴约对象」页，当前画面文字：{[t for t, _ in detail][:6]}')
            return self.round_wait('等待进入赴约对象页', wait=0.5)
        self.step_retry = 0
        # 赴约对象默认就是刚选中的联系人；确认页直接点右下角那颗「开始同行」。
        # 注意：手机邀约那页的「开始邀约同行」不归这里点（那是另一个界面，用户 2026-12-12 指出过）。
        clicked_word: str | None = None
        for word in self.START_COMPANION_WORDS:
            if self._click_text(detail, word):
                clicked_word = word
                break
        if clicked_word is None:
            # 这一页打开后按钮有时要等一会儿才画出来（实测只剩「赴约对象：」一行字），
            # 所以先多等几轮，别在第一帧就判死。等满 START_BUTTON_WAIT_ROUNDS 还没出来才报错。
            self.start_retry += 1
            if self.start_retry < self.START_BUTTON_WAIT_ROUNDS:
                log.info(
                    '密友同行：赴约对象页还没出现「开始同行」按钮（第 %d 次等），当前画面文字：%s',
                    self.start_retry,
                    [t for t, _ in detail][:8],
                )
                return self.round_wait('等「开始同行」按钮画出来', wait=0.6)
            return self._fail(
                '赴约对象页找不到「开始同行」按钮，当前画面文字：'
                f'{[t for t, _ in detail][:8]}'
            )
        self.start_retry = 0
        log.info(f'密友同行：点了「{clicked_word}」')
        return self.round_success('started')

    @node_from(from_name='赴约对象页', status='started')
    @node_from(from_name='同行对话', status='back_to_area')
    @operation_node(name='选择同行区域')
    def companion_area(self) -> OperationRoundResult:
        """选择同行区域页：先选目的地，再把地点卡片都点一遍，最后点出发。"""
        self.step_retry += 1
        detail = self._all_texts()
        # 点完「出发」＋「确认」之后，游戏会直接进同行、不再回到这个选区域页。
        # 所以先看画面上有没有「密友同行」那块界面：有就说明已经在同行里了。
        if self.in_companion_hud(detail):
            log.info('密友同行：看到「密友同行」界面，说明已经进到同行里了，接着等对话')
            self.step_retry = 0
            if not self.meet_agent:
                # 不知道这次跟谁在同行时，靠左上角那个头像认（认不出就算了）。
                self.meet_agent = self.hud_agent_by_avatar()
                if self.meet_agent:
                    log.info('密友同行：靠头像认出这次同行的是「%s」', self.meet_agent)
            if self.meet_agent:
                self.learn_hud_avatar(self.meet_agent)
            if self.dest_place or self.meet_place:
                self._refresh_meet_hint(time.monotonic())
            return self.round_success('departed')
        if self.confirm_invite_dialog(detail):
            # 点「确认」＝邀约已经发出去了，游戏会直接开始进地图见面，不会再回到这个选区域页。
            # 以前这里写成「等选择同行区域页」，等的是一个永远不会出现的页面（2026-12-03 19:02 就卡在这）。
            # 注意：这里先不弹屏幕提示——此刻还在加载/过场，人还没进地图，
            # 等真看到「密友同行」界面（下面那段或「同行对话」里）再弹，才是「该走了」的时机。
            log.info('密友同行：点了「确认」发出邀约，接下来会直接进地图见面，不会再回选区域页')
            self.step_retry = 0
            return self.round_success('departed')
        if not self.area_screen_visible():
            # 两道保险：黑屏过场（中间可能有一行「和X在Y见面了」的字）＝已经在进地图；
            # 手机界面已经不在了＝已经回到大世界。两种都算「已经出发」，交给后面的对话节点。
            kind = classify_black_screen(self.last_screenshot)
            if kind in ('black', 'loading'):
                log.info('密友同行：画面是黑屏过场（中间可能有字），说明已经在进地图见面的路上了，接着等对话')
                self.step_retry = 0
                return self.round_success('departed')
            if not self._phone_open_now(detail):
                log.info('密友同行：手机界面已经不在了，说明已经进地图了，接着等对话')
                self.step_retry = 0
                return self.round_success('departed')
            if self.step_retry >= self.MAX_STEP_RETRY:
                return self._fail(
                    f'等待「选择同行区域」页超时，当前画面文字：{[t for t, _ in detail][:6]}'
                )
            return self.round_wait('等待进入选择同行区域页', wait=0.5)

        pairs = self._read_meet_card()
        self.meet_pairs = pairs
        places = [place for place, _ in pairs]
        self.meet_place = places[0] if places else None
        self.meet_spot = pairs[0][1] if pairs else None
        # 设置页「选择目的地」给这个角色勾的地区，优先级最高（可以多个，按顺序做）
        user_dest = list(self.dest_queue)
        if not user_dest and self.meet_agent:
            user_dest = [
                item
                for item in self._read_user_dest(self.meet_agent)
                if self._dest_done_key(self.meet_agent, item) not in self.dest_done
            ]
            self.dest_queue = list(user_dest)
        if user_dest:
            log.info(
                '密友同行：设置页给「%s」勾的目的地还有：%s，优先点这些卡',
                self.meet_agent,
                '、'.join(user_dest),
            )
        else:
            log.info(
                '密友同行：「%s」在设置页没勾目的地，按游戏里的粉色标记/心愿目的地走（要指定就去设置页「选择目的地」勾上）',
                self.meet_agent,
            )
        status = self.choose_area_and_depart(places, priority_place=user_dest)
        if status == 'click_failed':
            return self._fail(
                '在「选择同行区域」页点了「出发」，游戏画面完全没反应。\n'
                '多半是游戏窗口没在最前面、或者被别的窗口挡住了（比如聊天窗口盖在上面）；'
                '请把游戏切到最前面再跑一次。'
            )
        if status != 'departed':
            if self.step_retry >= self.MAX_AREA_TRIES:
                detail = self._all_texts()
                return self._fail(
                    f'在「选择同行区域」页点了 {self.step_retry} 次还是没能出发，'
                    f'当前画面文字：{[t for t, _ in detail][:6]}'
                )
            return self.round_wait('还没找到「出发」按钮，等待重试', wait=0.5)
        self.step_retry = 0
        self.dest_current = self._as_text(self.dest_place)
        # 走到这里说明这次真的出发了（选区域页没了/黑屏过场）。
        return self.round_success('departed')

    def _dest_done_key(self, agent: str, place: str) -> str:
        """「某角色做完某地区」的标记键。

        标记必须带角色名：只记地区名的话，安比做完「光映广场、六分街」之后，
        比利的同样两个地区会被当成已经做过了、整段被过滤掉。
        """
        return f'{(agent or "").strip()}|{(place or "").strip()}'

    def _read_user_dest(self, name: str) -> list[str]:
        """读设置页给这个人勾的目的地：全名、短名、异格归本体都试一遍。"""
        chars = characters_dir()
        candidates: list[str] = []
        plain = (name or '').strip()
        if plain:
            candidates.append(plain)
        try:
            known = self._known_agent_name(plain)
        except Exception:
            known = None
        if known and known not in candidates:
            candidates.append(known)
        try:
            shared = self.trust_shared_key(plain)
        except Exception:
            shared = ''
        if shared and shared not in candidates:
            candidates.append(shared)
        for candidate in candidates:
            try:
                found = read_destination_list(chars, candidate)
            except Exception:
                log.warning('读取「%s」的目的地失败', candidate, exc_info=True)
                continue
            if found:
                if candidate != plain:
                    log.info(
                        '密友同行：设置页里「%s」是按「%s」存的，就用它的目的地：%s',
                        plain, candidate, '、'.join(found),
                    )
                return list(found)
        return []

    def _read_meet_card(self) -> list[tuple[str, list[str]]]:
        """读「选项规则表」里这个角色填的全部同行区域；没填返回空列表。"""
        if not self.meet_agent:
            return []
        folder = characters_dir()
        pairs = read_meet_places(folder, self.meet_agent)
        log.info(
            '密友同行：当前角色=%s，同行地点表=%s（共 %d 个区域）',
            self.meet_agent,
            '；'.join(f'{place}：{"、".join(spots)}' for place, spots in pairs) or '空',
            len(pairs),
        )
        return pairs

    def _hide_meet_hint(self) -> None:
        """收起屏幕提示条，并清掉显示记录。"""
        hide_notice()
        self.hint_text = ''
        self.hint_shown_at = 0.0

    def _chosen_pairs(self) -> list[tuple[str, list[str]]]:
        """只留「这次真的选中的那个地区」。

        不知道这次去哪（没读到「心愿目的地」/没点成卡）时直接返回空——
        以前会退回「同行地点表的第一条」，于是提示写成了角色档案里的第一个地区，
        跟这次实际去的地方对不上（用户 m19493：「显示的字幕跟地方不对」）。
        """
        if not self.meet_pairs:
            return []
        dest = (self.dest_place or '').strip()
        if not dest:
            return []
        for place, spots in self.meet_pairs:
            if place and self._same_place(place, dest):
                return [(place, spots)]
            if any(spot and self._same_place(spot, dest) for spot in spots):
                return [(place, spots)]
        return []

    @staticmethod
    def _same_place(left: str, right: str) -> bool:
        """两个地名是不是同一个地方。

        游戏两处印法常差一个尾巴（「芭莱大厦广场」vs 卡片「芭莱大厦前」），
        除互相包含外，开头 4 个字相同也算同一个地方。
        """
        a = (left or '').strip()
        b = (right or '').strip()
        if not a or not b:
            return False
        if a == b or a in b or b in a:
            return True
        common = 0
        for x, y in zip(a, b):
            if x != y:
                break
            common += 1
        return common >= 4

    def _spots_for_place(self, place: str) -> list[str]:
        """只取「这个地区」在同行地点表里的去处，别把别的地区的地点混进来。"""
        for pair_place, spots in self.meet_pairs:
            if pair_place and self._same_place(pair_place, place):
                return list(spots or [])
        return []

    @staticmethod
    def _as_text(value: object) -> str:
        """把「地区/去处」这种可能是列表的值转成一句文字（多选地区后 meet_spot 可能是列表）。"""
        if isinstance(value, (list, tuple)):
            for item in value:
                text = str(item).strip()
                if text:
                    return text
            return ''
        return str(value or '').strip()

    def _refresh_meet_hint(self, now: float) -> None:
        """显示或更新屏幕提示；只提示这次选中的那个地区，关掉开关只写日志。"""
        if not self.meet_pairs and self.meet_agent:
            # 进同行这一步有时候还没读过同行地点表，就地补读一次，
            # 这样提示才能直接写出「去哪一带」，而不是干脆不弹。
            self.meet_pairs = self._read_meet_card()
        chosen = self._chosen_pairs()
        if chosen:
            place, spots = chosen[0]
            # 具体位置优先取「规则表里属于这个地区的地点」（用户 m20262：程序选了光映广场，就该显示规则表里光映广场的地点）；
            # 规则表没有就只写地区，绝不拿同行地点表去猜。
            # 密友同行只该提示「同行地点」里的点位；同行地点这一地区没写，才退回规则表里同地区的地点。
            rule_spots = read_rule_spots(characters_dir(), self.meet_agent, place)
            all_spots: list[str] = []
            source = list(spots or []) or list(rule_spots)
            for item in source:
                text_spot = str(item or '').strip()
                # 「照小姐只会秉公办事!」「要不要玩会儿秋千?」这种是事件台词，不是地点，跳过。
                if any(ch in text_spot for ch in '！？!?「」'):
                    continue
                if text_spot and text_spot != place and text_spot not in all_spots:
                    all_spots.append(text_spot)
            if all_spots:
                # 用户要求：这个地区写了多少地点就全列出来，不要只显示 4 个。
                text = f'好感度助手：请走到「{place}」：{"、".join(all_spots)}；跟 {self.meet_agent} 对话；到了自动选选项'
            else:
                text = f'好感度助手：请走到「{place}」；跟 {self.meet_agent} 对话；到了自动选选项'
        else:
            # 还不知道这次去哪个地方时先不弹（「约好的地点」这种等于没说，
            # 用户 m16179 直接问「不应该弹地点吗」）。等「心愿目的地」读到再提示。
            where = self._as_text(self.dest_place) or self._as_text(self.meet_place)
            if not where:
                log.info('密友同行：还没读到这次去哪个地方，先不弹提示，等读完地点再显示')
                return
            text = build_hint(
                where,
                self.meet_agent,
                # 只给这个地区自己的地点；对不上就只写地区，别拿别的地区的去处凑
                #（实机事故：提示写成「芭莱大厦广场（玩具店…）」，那四家店属于六分街）。
                self._spots_for_place(where) or [where],
            )
        if text != self.hint_text:
            log.info('密友同行：同行提示 —— %s', text)
        if not self.config.meet_screen_hint:
            self.hint_text = text
            return
        need_show = text != self.hint_text or now - self.hint_shown_at >= self.HINT_REPEAT
        if not need_show:
            return
        if not show_notice(text) and not self.hint_fallback_done:
            self.hint_fallback_done = True
            self._fallback_notify(text)
        self.hint_text = text
        self.hint_shown_at = now

    def _fallback_notify(self, text: str) -> None:
        """置顶窗开不出来时，用一条龙窗口里的提醒兜底（游戏全屏可能看不见）。"""
        try:
            from one_dragon.base.operation.context_notify_event import ContextNotifyEvent
            self.ctx.dispatch_event(
                ContextNotifyEvent.EVENT_ID,
                ContextNotifyEvent.info('好感度助手', text),
            )
        except Exception as exc:
            log.warning('好感度助手：屏幕提示和窗口提醒都用不了（%s），提示只写在日志里', exc)

    @node_from(from_name='选择同行区域', status='departed')
    @node_from(from_name='同行对话', status='option_clicked')
    @node_from(from_name='同行对话', status='chat_advanced')
    @operation_node(name='同行对话')
    def companion_dialogue(self) -> OperationRoundResult:
        """点白色选项条；没有选项就点最下方那条消息，直到出现结束印象。

        做法照「委托助手」（commission_assistant_app.py 的 check_knock_knock /
        _click_dialog_options）：只点白底的选项条，聊天标题、REPLY 标签不点；
        点完 0.5 秒内照原位置再点一次（点了会变透明，OCR 会瞬间读不到）；
        没有选项时点对话框最下方那条文字，0.3 秒一次，连点能把对话快速推下去。
        """
        # 还停在「选择同行区域」页（出发没生效、或页面还没切走）：回上一个节点重新选，别把页面文字当对话点。
        if self.area_screen_visible():
            self.dialogue_rounds = 0
            self.step_retry = 0
            return self.round_success('back_to_area')
        # 赴约确认框（「是否与××一同前往××赴约同行？」）：只点右边「确认」。
        # 绝不能把它当对话去点最下面那行字——那行字正是「取消」，一点就把邀约取消了。
        dialog_texts = self._all_texts()
        # 地图打开时右边「区域信息」那列地区名会被当成选项（2026-12-12 点了「六分街」「卫非地」）：
        # 这一整段只等、不点，等地图关掉再继续。
        if any('区域信息' in text or '区域切换' in text for text, _pos in dialog_texts):
            return self.round_wait('地图「区域信息」开着，先不点（等你关掉地图）', wait=0.8)
        if self._invite_dialog_visible(dialog_texts):
            if self._click_invite_confirm(dialog_texts):
                log.info('密友同行：出现「是否与…赴约同行」确认框，点了右边的「确认」')
            return self.round_wait('赴约确认框还在，先点掉它', wait=0.6)
        # 已经做完这一段、游戏退回到「赴约对象」页（右边挂着「开始同行」按钮）：
        # 这一页左上角也有「密友同行」四个字，以前会被当成「还在同行里等走路」，一直干等。
        # 连续认到 2 轮才算数，免得把刚点完「开始同行」还没来得及出发的那一瞬当结束。
        if any('赴约对象' in text or '开始同行' in text for text, _pos in dialog_texts):
            self.companion_page_rounds += 1
            if self.companion_page_rounds >= 2:
                self.companion_page_rounds = 0
                self.dialogue_rounds = 0
                self.walk_wait_rounds = 0
                self._reset_dialog_click()
                log.info('密友同行：回到「赴约对象/开始同行」页，说明这一段同行已经结束')
                return self.round_success('finished_one')
            return self.round_wait('看到「赴约对象」页，确认这一段同行是否已结束', wait=0.6)
        self.companion_page_rounds = 0
        # 已经在同行里、但对话还没开始（主人还在自己走过去）：只等，不点，也不把等待算进对话轮数。
        # 判断依据：画面上没有选项、也没有大世界的字幕条、也没有结束印象，就说明只是「同行中，还没开口」。
        hud_texts = self._all_texts()
        if self.in_companion_hud(hud_texts):
            if self.meet_agent:
                self.learn_hud_avatar(self.meet_agent)
            if (not self._read_dialogue_options()
                    and self.world_dialogue_bottom() is None
                    and not self._has_text(hud_texts, '印象')):
                # 真的进到同行里了（左上角「密友同行」+ 目标行/距离都读到），这时候才提示「该走过去了」。
                if self.dest_place or self.meet_place:
                    self._refresh_meet_hint(time.monotonic())
                self.dialogue_rounds = 0
                self.walk_wait_rounds += 1
                if self.walk_wait_rounds > self.MAX_WALK_WAIT_ROUNDS:
                    return self._fail(
                        f'已经在同行里，但等了你大概 {self.walk_wait_rounds} 秒还没走到代理人那儿，'
                        '先停下来；请确认人物是不是被卡住了'
                    )
                return self.round_wait('已经在同行里，等走到代理人那儿开始对话', wait=1.0)
        elif self._phone_open_now(hud_texts) and not self._read_dialogue_options():
            # 已经回到手机界面、又没有选项：说明这次同行已经结束（玩家自己结束的也算），
            # 那行屏幕提示就跟着收起来，别一直挂在屏幕上。
            self._hide_meet_hint()
        # 同行对话里夹剧情时，先按剧情模式处理，别把剧情选项当成好感度选项点。
        story_result = self._story_round_if_any(self.last_screenshot)
        if story_result is not None:
            return story_result
        self.dialogue_rounds += 1
        if self.dialogue_rounds > self.MAX_DIALOGUE_ROUNDS:
            return self._fail(f'同行对话点了 {self.dialogue_rounds} 轮仍未结束，可能卡在选项上')

        detail = self._all_texts()
        # 同行结束那屏（暗底，先于黑屏/加载判断处理）：
        # 「是否结束与××的同行？」→ 点「确认」。
        # 「退出同行」由玩家自己点（游戏里那一栏插件认不到，也不去乱点）。
        stage = classify_end_screen(detail)
        if stage == END_CONFIRM:
            pos = find_text_pos(detail, '确认')
            if pos is not None:
                self.click_dialog_point(pos)
                log.info('密友同行：点了「确认」结束这次同行，换下一个')
                self._hide_meet_hint()
                self.dialogue_rounds = 0
                self._reset_dialog_click()
                return self.round_success('finished_one')
        options = self._read_dialogue_options()
        # 点完「出发」后人会离开手机：黑屏过场 → 加载地图 → 见面剧情/同行对话。
        # 那时对话在大世界里，不是手机聊天里的白色选项条，改用大世界的读法。
        in_world = not self._phone_open_now(detail)
        if in_world and not options:
            options = [(item.text, item.click_pos) for item in read_options(self.ctx, self.last_screenshot)]
        # 对话一出现就把屏幕提示收起来，别再挡着看。
        if options or self._has_text(detail, '印象'):
            self._hide_meet_hint()
        # 结束印象通常是一行长文字：出现「印象」且已经没有选项，就算本轮同行结束。
        if self._has_text(detail, '印象') and not options:
            self.dialogue_rounds = 0
            self._reset_dialog_click()
            return self.round_success('finished_one')

        # 点击保护：刚点过的 0.5 秒内，选项可能已经变透明、OCR 读不到，照原位置再点一下。
        now = time.time()
        if self._chosen_pos is not None and now - self._chosen_at <= self.CHOSEN_OPT_HOLD_SEC:
            self.click_dialog_point(self._chosen_pos)
            return self.round_wait('刚点过选项，再点一下让它生效', wait=self.DIALOG_OPTION_WAIT)

        if options:
            texts = [text for text, _ in options]
            if texts == self._same_option_text:
                self._same_option_rounds += 1
            else:
                self._same_option_text = texts
                self._same_option_rounds = 1
            if self._same_option_rounds <= self.SAME_OPTION_MAX_ROUNDS:
                # 同行对话的选项是「逐个点完」，不走好感度规则打分，点最上面那条就行。
                option_text, option_pos = options[0]
                self._chosen_pos = option_pos
                self._chosen_at = now
                self.click_dialog_point(option_pos)
                log.info('密友同行：点选项「%s」（第 %d 轮）', option_text, self.dialogue_rounds)
                return self.round_success('option_clicked')
            log.warning('密友同行：选项「%s」连着 %d 轮都没点掉，改成点最下方那条',
                        '、'.join(texts), self._same_option_rounds)

        # 黑屏过场：照「委托助手」，只看屏幕中间那块有没有颜色——
        # 没颜色才轻点一下；有颜色（正常画面/加载动画）一下都不点，免得乱点。
        if not in_world:
            if self.click_black_if_any(self.last_screenshot) == 'black':
                log.info('密友同行：黑屏过场，点一下让它继续')
                return self.round_success('chat_advanced')
            if look_black(self.last_screenshot):
                return self.round_wait('黑屏/加载中，等它自己过去', wait=0.3)
        self._black_clicks = 0

        # 大世界对话（点完出发后的见面剧情）：用底部字幕区域点最下面那段字推进。
        if in_world:
            bottom = self.world_dialogue_bottom()
            if bottom is not None:
                self._chosen_pos = bottom
                self._chosen_at = now
                self.click_dialog_point(bottom)
                log.info('密友同行：大世界对话点最下方那段字，让对话继续（第 %d 轮）', self.dialogue_rounds)
                return self.round_success('chat_advanced')

        bottom = self.read_chat_bottom_text('同行对话-文本框')
        if bottom is None:
            return self.round_wait('等待同行对话选项或结束印象', wait=self.DIALOG_ADVANCE_WAIT)
        bottom_text, bottom_pos = bottom
        if self._is_dialog_ui_text(bottom_text):
            # 最下面那行是「取消 / 确认 / 退出」这类界面按钮，点它会把邀约取消掉。
            return self.round_wait('最下方看到的是界面按钮（%s），先不点' % bottom_text, wait=0.8)
        self._chosen_pos = bottom_pos
        self._chosen_at = now
        self.click_dialog_point(bottom_pos)
        log.info('密友同行：没有选项，点最下方「%s」让对话继续', bottom_text)
        return self.round_success('chat_advanced')

    def _reset_dialog_click(self) -> None:
        """清掉对话点击的临时状态（一轮结束、收工时用）。"""
        self._chosen_pos = None
        self._chosen_at = 0.0
        self._same_option_text = None
        self._same_option_rounds = 0

    def _read_dialogue_options(self) -> list[tuple[str, Point]]:
        """读取同行对话的白色选项条，按屏幕从上到下排序。

        只认白底的选项条：聊天面板标题、蓝色 REPLY 框里的白字都会被排除，
        否则按 y 排序会把标题当成第一个选项，点了等于没点。
        """
        return self.read_dialogue_options('同行对话-选项栏', exclude=(self.meet_agent,))

    @node_from(from_name='同行对话', status='finished_one')
    @operation_node(name='同行收工')
    def companion_done(self) -> OperationRoundResult:
        """一个地区同行完成：还有没做的地区就接着做同一个角色，做完才换人。"""
        self._hide_meet_hint()
        self.hint_fallback_done = False
        self.dialogue_rounds = 0
        self.selected_cards.clear()
        # 这次去的地区记成"已做"，下次不再选它。标记一定带角色名：
        # 只记地区名的话，安比做完「光映广场、六分街」会把比利的同样两个地区也算成做过了。
        done_key = self._dest_done_key(self.meet_agent, self.dest_current)
        if self.dest_current and done_key not in self.dest_done:
            self.dest_done.append(done_key)
            log.info('密友同行：「%s」的「%s」做完了', self.meet_agent, self.dest_current)
        self.dest_current = ''
        remaining = [
            item
            for item in self.dest_queue
            if self._dest_done_key(self.meet_agent, item) not in self.dest_done
        ]
        if remaining:
            self.dest_queue = remaining
            log.info(
                '密友同行：「%s」还有 %d 个地区要做：%s，接着做下一个',
                self.meet_agent,
                len(remaining),
                '、'.join(remaining),
            )
            # 这个人的地区还没做完：点「确认」退出来后，游戏会停回这个人的「开始同行」页，
            # 不用回电话簿、也不用重新开手机，直接在那一页再点「开始同行」选下一个地区。
            self.processed_contacts.discard(self.meet_agent)
            self.step_retry = 0
            self.start_retry = 0
            return self.round_success('next_region')
        # 这个人的地区全做完了：记进「本轮已处理」，否则回到联系人列表又会被点开一遍
        # （用户 m20837 反馈：安比两个地区都做完了，回到列表后又点了安比）。
        if self.meet_agent:
            self.processed_contacts.add(self.meet_agent)
            self.completed_agents.add(self._norm_name(self.meet_agent))
        self.success_count += 1
        reason = f'已完成 {self.success_count} 人'
        summary = self._summary(reason)
        log.info('密友同行：%s', summary)
        # 「同行最多做几个人」是这一轮的上限，避免无限换人（和「尝试邀约次数」分开设置）。
        if self.success_count >= self.config.companion_max_people:
            final = self._summary(f'已达本轮人数上限 {self.config.companion_max_people} 人，收工')
            log.info('密友同行完成：%s', final)
            return self.round_success(final)
        # 干净的 status 才能被 @node_from(status='next_contact') 精确匹配。
        # 换下一个人：不用再传送（人还在录像店），直接去按 Q 开手机就行。
        self._after_finish = True
        return self.round_success('next_contact')
