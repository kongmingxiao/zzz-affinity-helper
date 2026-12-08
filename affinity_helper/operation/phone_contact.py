"""手机联系人列表的共用工具：读名字、对角色表、退回列表、往下滑找更多人。

手机邀约（phone_invite.py）和密友同行（phone_companion.py）都要在同一个联系人列表里
找人，读法完全一样，所以放在一个混入类里共用，避免两边各写一份、改一边忘了另一边。

使用前提（宿主类必须有）：
- `SCREEN_NAME`：这个操作对应的画面名（「手机邀约」/「密友同行」）
- `last_screenshot` / `screenshot()` / `ctx`：框架给的操作上下文

注意：这里**不要**定义 `_all_texts` / `_matches` / `_has_text` / `_click_text`
这类宿主已有的方法，混入类在 MRO 前面，同名会把宿主的实现盖掉。
"""

from __future__ import annotations

import re
import time
from difflib import SequenceMatcher

import cv2
import numpy as np
from cv2.typing import MatLike
from one_dragon.base.geometry.point import Point
from one_dragon.utils import str_utils
from one_dragon.utils.log_utils import log
from zzz_od.game_data.agent import AgentEnum

from .affinity_dialogue import classify_black_screen, look_black
from .avatar_face import AvatarBook, build_book
from ..const import APP_ID
from .trust_shared import popup_only_names as shared_popup_names
from .trust_shared import trust_shared_key as shared_trust_key

AREA_CONTACTS = '联系人列表'
AREA_CLOSE_PHONE = '按钮-关闭手机'  # 手机界面右上角的关闭按钮（不是所有画面都配了）

TEXT_CONFIRM = '确认'
TEXT_INVITE_CONFIRM = ('是否向', '是否与')  # 手机邀约「是否向…发出邀约同行？」/ 密友「是否与…一同前往…赴约同行？」
TEXT_SPENT_TODAY = '共度美好时光'  # 「今天已与代理人共度美好时光」：这个角色今天已经陪过了
TEXT_NEED_INVITE_FIRST = '请先完成该代理人的邀约任务'  # 「请先完成该代理人的邀约任务后再进行密友同行」：这个角色今天的邀约还没做完

# 「密友同行」这块界面：左上角「密友同行 / ACCOMPANY」+ 一个圆形头像 + 「和X前往Y」。
# 看到它就说明已经进到同行里了（在手机里只是选地点，出来才算真的开始同行）。
TEXT_COMPANION_HUD: tuple[str, ...] = ('密友同行', 'ACCOMPANY')

# 头像位置（1920×1080 实测，待更多截图校准）：
# 同行界面左上角那个圆形头像；手机联系人列表每行左侧的圆形头像。
HUD_AVATAR_RECT: tuple[int, int, int, int] = (384, 36, 456, 110)  # 同行界面左上角那块圆形头像（实测坐标，等更多截图再校准）
# 手机联系人列表：实测圆头像圆心 x≈404~408、半径≈43，且圆心比名字中心低 ≈16 像素
# （名字 y=381/479/576/673/769 时，圆心 y≈396/494/590/690）。以前直接拿名字中心当圆心，
# 裁出来的头像整体偏上、右边还带进一点名字文字，跟游戏里看到的头像位置对不上。
CONTACT_AVATAR_X: tuple[int, int] = (360, 452)  # 左右边界（圆心 x≈406，左右各 46）
CONTACT_AVATAR_HALF_H: int = 46  # 以「名字中心 y + 16」为圆心，上下各取 46 像素
CONTACT_AVATAR_DY: int = 16  # 名字中心 → 头像圆心的垂直偏移（实测）

# 联系人框里这些是界面文字（页签、标题），不是人名。
# 以前把它们也当成一行去比头像，比到别人脸上，日志里出现「全部联系人」被认成「露西」这类错认。
# 「在线/忙碌/离线/未读」不放在这里——它们是名字前后的状态词，交给 _clean_contact_name 剥掉。
CONTACT_UI_WORDS: tuple[str, ...] = (
    '全部联系人', '日常信息', '剩余邀约', '联系人', '聊天', '群聊', '待办', '已办',
)


class PhoneContactMixin:
    """读联系人列表、把名字对到角色表、退回列表、往下滑。

    子类至少要设置 `SCREEN_NAME`；名字过滤/滑动上限可以通过类常量改。
    """

    SCREEN_NAME: str

    # 联系人列表里不属于人名、必须过滤掉的字样
    CONTACT_SKIP_WORDS: tuple[str, ...] = (
        '全部联系人', '联系人', '剩余邀约', '在线', '忙碌', '离线', '空闲', '联络中', '请选择',
    )

    MAX_CONTACT_SCROLL = 10  # 联系人列表最多往下滑几次
    MAX_CONTACT_NO_NEW = 2  # 连续这么多次滑动都没看到新联系人，就当到底了
    CONTACT_EMPTY_ROUNDS = 8  # 连续这么多轮读不到有效名字，才认定联系人列表没人

    # 跟本体共用同一条信赖度的「异格」角色：合作者名单里只有本体那一张卡，
    # 信赖奖励也在本体那页领，所以判满/查状态时都按本体算。
    # 名单本身不在这里写死，由 `trust_shared.py` 从角色表自动认（星辉比利→比利、零号安比→安比），
    # 以后出新异格不用改代码。
    def trust_shared_key(self, name: str) -> str:
        """把共用一条信赖度的异格角色名换成本体名（星辉比利 → 比利），其它名字原样返回。"""
        plain = self._norm_name(name)
        agent = self._known_agent_name(plain) or plain
        return shared_trust_key(agent)

    def is_shared_trust_agent(self, name: str) -> bool:
        """这个名字是不是「异格」或它的本体（跟本体共用信赖度，表情/档位要分开看）。"""
        plain = self._norm_name(name)
        agent = self._known_agent_name(plain) or plain
        return agent in shared_popup_names()

    # ---------- 头像认人 ----------

    def _avatar_book(self) -> AvatarBook | None:
        """拿到头像库（第一次用时才建，建不出来就返回 None，不影响别的流程）。"""
        book = getattr(self, '_avatar_book_cache', None)
        if book is not None:
            return book
        try:
            data_dir = self.ctx.get_plugin_data_dir(APP_ID)
        except Exception:
            log.warning('%s：拿不到插件数据目录，头像认人这次跳过', self.SCREEN_NAME, exc_info=True)
            return None
        if not data_dir:
            return None
        book = build_book(str(data_dir))
        self._avatar_book_cache = book
        return book

    def in_companion_hud(self, texts: list[tuple[str, Point]] | None = None) -> bool:
        """画面上有没有「密友同行 / ACCOMPANY」那块界面（有＝已经进到同行里了）。

        「选择同行区域」页（TRAVEL LOG、NO.01/NO.02 那一页）上也可能带「密友同行」字样，
        那种还在手机里选地方，不算进同行 —— 所以先把选区域页排除掉。
        """
        detail = self._all_texts() if texts is None else texts
        # 选区域页的英文标题（TRAVEL LOG / MAPS LIST）也一起排除：
        # 实测有时中文标题「选择同行区域」没被认出来，只剩这两个英文词，就会误判成「已经进同行」。
        # 「赴约对象」页（右边有「开始同行」按钮）左上角也挂着「密友同行」四个字，同样要排除：
        # 那是「这一段同行已经做完、回到开始同行页」，不是还在走路。
        for text, _pos in detail:
            upper = text.upper()
            if '选择同行区域' in text or 'TRAVEL LOG' in upper or 'MAPS LIST' in upper:
                return False
            if '赴约对象' in text or '开始同行' in text:
                return False
        for text, _pos in detail:
            for keyword in TEXT_COMPANION_HUD:
                if keyword in text:
                    return True
        return False

    def learn_hud_avatar(self, name: str) -> None:
        """知道同行对象是谁时，顺手把左上角那个头像存进头像库。"""
        if not name:
            return
        book = self._avatar_book()
        if book is None:
            return
        try:
            book.learn(name, self.screenshot(), HUD_AVATAR_RECT)
        except Exception:
            log.warning('%s：存同行界面头像失败', self.SCREEN_NAME, exc_info=True)

    def hud_agent_by_avatar(self) -> str | None:
        """同行界面里靠左上角头像认人（名字读不到时用）。"""
        book = self._avatar_book()
        if book is None:
            return None
        try:
            hit = book.match(self.screenshot(), HUD_AVATAR_RECT)
        except Exception:
            log.warning('%s：比对同行界面头像失败', self.SCREEN_NAME, exc_info=True)
            return None
        return hit[0] if hit else None

    def _contact_avatar_rect(self, name_y: int) -> tuple[int, int, int, int]:
        x1, x2 = CONTACT_AVATAR_X
        cy = int(name_y) + CONTACT_AVATAR_DY
        return (x1, cy - CONTACT_AVATAR_HALF_H, x2, cy + CONTACT_AVATAR_HALF_H)

    def _contact_area_texts(self) -> list[tuple[str, Point]]:
        """读取「联系人列表」区域的文字和中心点；区域缺失返回空列表。"""
        area = self.ctx.screen_loader.get_area(self.SCREEN_NAME, AREA_CONTACTS)
        if area is None:
            log.warning('%s：缺少画面区域「%s」', self.SCREEN_NAME, AREA_CONTACTS)
            return []
        ocr_map = self.ctx.ocr.crop_and_run_ocr(self.last_screenshot, area.rect)
        result: list[tuple[str, Point]] = []
        for text, match_list in ocr_map.items():
            best = match_list.max
            if best is None:
                continue
            result.append((str(text), best.center + area.left_top))
        return result

    # 名字下面这行小字表示「今天已经约过、不能再约」：联络中=已经定好时间，忙碌=今天约满了
    CONTACT_BUSY_WORDS: tuple[str, ...] = ('联络中', '忙碌')

    def _contact_status(self, name_pos: Point) -> str | None:
        """看名字下方那行小字：是「联络中」「忙碌」就返回它，否则返回 None。"""
        for text, pos in self._contact_area_texts():
            plain = self._norm_name(text)
            if not any(word in plain for word in self.CONTACT_BUSY_WORDS):
                continue
            if 0 <= pos.y - name_pos.y <= 80 and abs(pos.x - name_pos.x) <= 260:
                return text
        return None

    AREA_TAB_CONTACTS = '按钮-页签联系人'
    # 「赴约对象 / 开始同行」整页左上角的「退出同行」按钮（这页没有手机顶部页签）。
    AREA_EXIT_COMPANION = '按钮-退出同行'
    # 手机左上角有三个页签：最左是「电话簿」（联系人卡片）、中间是人头（聊天）、最右是群聊。
    # 只有「电话簿」页读得到真正的人名；停在聊天页时读到的是一堆会话标题（「[待办]约会，事故？」这种）。
    TEXT_CONTACTS_PAGE = '全部联系人'
    TEXT_CHAT_PAGE = '日常信息'

    def _on_contacts_page(self, texts: list[tuple[str, Point]] | None = None) -> bool:
        """当前这一帧是不是停在「电话簿」（最左边那个页签）上。

        「全部联系人」这几个字在「赴约对象」「聊天」页也会残留（那一行是列表标题，一直画着），
        所以光有它不算回列表：还看到「赴约对象」「开始同行」「日常信息」就说明仍在别的页里。
        """
        detail = texts if texts is not None else self._all_texts()
        if not self._has_text(detail, self.TEXT_CONTACTS_PAGE):
            return False
        for word in ('赴约对象', '开始同行', self.TEXT_CHAT_PAGE):
            if self._has_text(detail, word):
                return False
        return True

    def _phone_open_now(self, texts: list[tuple[str, Point]] | None = None) -> bool:
        """手机界面是不是还开着。

        「knock knock」标题只在刚打开那一屏出现；停在电话簿或聊天页时标题已经不在了，
        所以还要看「全部联系人」「日常信息」「剩余邀约 2/3」这些只有手机里才有的字样。
        """
        detail = texts if texts is not None else self._all_texts()
        for word in (self.TEXT_PHONE_TITLE, self.TEXT_CONTACTS_PAGE,
                     self.TEXT_CHAT_PAGE, '剩余邀约', '赴约对象', '开始同行'):
            if self._has_text(detail, word):
                return True
        return any(re.search(r'\d\s*[/／]\s*3', str(text)) for text, _pos in detail)

    def _ensure_contacts_tab(self) -> bool:
        """切回最左边的「电话簿」页签；返回 True 表示现在就在电话簿页。

        用户要求：聊天结束后、密友同行停在中间人头页时，都要点回电话簿。
        点一次等 0.8 秒；还在过场动画里就再点一次。
        """
        if self._on_contacts_page():
            return True
        area = self.ctx.screen_loader.get_area(self.SCREEN_NAME, self.AREA_TAB_CONTACTS)
        if area is None:
            log.warning('%s：缺少画面区域「%s」，没法切页签', self.SCREEN_NAME, self.AREA_TAB_CONTACTS)
            return False
        for attempt in (1, 2):
            log.info('%s：现在不在「电话簿」页，点一下最左边的「电话簿」页签（第 %d 次）',
                     self.SCREEN_NAME, attempt)
            self.ctx.controller.click(area.center)
            time.sleep(0.8)
            if self._on_contacts_page():
                log.info('%s：已经回到「电话簿」页', self.SCREEN_NAME)
                return True
        log.warning('%s：点了两次「电话簿」页签还没回去（这一帧可能是过场动画）', self.SCREEN_NAME)
        return False

    def _close_phone(self) -> None:
        """关掉手机界面：优先点右上角「关闭手机」按钮，按钮点不到才退回按一次 Q。"""
        area = self.ctx.screen_loader.get_area(self.SCREEN_NAME, AREA_CLOSE_PHONE)
        if area is not None:
            log.info('%s：点右上角「关闭手机」按钮', self.SCREEN_NAME)
            self.ctx.controller.click(area.center)
            time.sleep(0.6)
            return
        log.warning('%s：没有配「%s」区域，退回按一次 Q 关手机', self.SCREEN_NAME, AREA_CLOSE_PHONE)
        self.ctx.controller.btn_controller.press('q', press_time=0.05)
        time.sleep(0.6)

    def back_to_contacts(self, retries: int = 3) -> bool:
        """聊完一个联系人后回「联系人」列表：点左边页签，点不动就再点，不关手机。

        用户要求：不要按 Q 把手机整个关掉——关了还得重开，慢；点「联系人」页签回去继续挑下一个。
        只有当天邀约机会用完（剩余 0/3）才关手机。
        """
        for attempt in range(retries):
            if self._ensure_contacts_tab():
                log.info('%s：已回到「电话簿」联系人列表，接着挑下一个', self.SCREEN_NAME)
                return True
            log.info('%s：还没回到「电话簿」列表，再试一次（第 %d 次）',
                     self.SCREEN_NAME, attempt + 1)
            time.sleep(0.5)
        log.warning('%s：试了 %d 次都没回到「电话簿」列表（先不关手机，交给下一轮再试）',
                    self.SCREEN_NAME, retries)
        return False

    def confirm_invite_dialog(self, detail: list[tuple[str, Point]] | None = None) -> bool:
        """看到邀约确认弹窗（是否向…发出邀约同行 / 是否与…一同前往…赴约同行）就点「确认」；没有弹窗返回 False。"""
        texts = detail if detail is not None else self._all_texts()
        if not any(self._has_text(texts, word) for word in TEXT_INVITE_CONFIRM):
            return False
        if self._click_text(texts, TEXT_CONFIRM):
            log.info('%s：看到邀约确认弹窗，点了「确认」', self.SCREEN_NAME)
            time.sleep(0.4)
            return True
        log.warning('%s：有邀约确认弹窗，但没点到「确认」', self.SCREEN_NAME)
        return False

    def dismiss_spent_today(self, detail: list[tuple[str, Point]] | None = None) -> bool:
        """看到「今天已与代理人共度美好时光」提示框就点「确认」；有这个框返回 True。

        这屏是给玩家看的暗底提示框（整屏平均亮度约 21，会被当成「加载动画」干等），
        意思是这个角色今天已经陪过了；今天三次邀约都用完后再去点别人，也会弹这一屏。
        """
        texts = detail if detail is not None else self._all_texts()
        if not self._has_text(texts, TEXT_SPENT_TODAY):
            return False
        if self._click_text(texts, TEXT_CONFIRM):
            log.info('%s：看到「今天已与代理人共度美好时光」，点了「确认」', self.SCREEN_NAME)
            time.sleep(0.4)
            return True
        log.warning('%s：有「今天已与代理人共度美好时光」提示框，但没点到「确认」', self.SCREEN_NAME)
        return False

    def dismiss_need_invite_first(self, detail: list[tuple[str, Point]] | None = None) -> bool:
        """看到「请先完成该代理人的邀约任务后再进行密友同行」提示框就点「确认」；有这个框返回 True。

        这是游戏在角色**今天的邀约任务还没做完**时挡密友同行的提示。
        不用停任务：点掉「确认」，退回联系人列表换下一个角色就行。
        """
        texts = detail if detail is not None else self._all_texts()
        if not self._has_text(texts, TEXT_NEED_INVITE_FIRST):
            return False
        if self._click_text(texts, TEXT_CONFIRM):
            log.info(
                '%s：看到「请先完成该代理人的邀约任务后再进行密友同行」，点了「确认」',
                self.SCREEN_NAME,
            )
            time.sleep(0.4)
            return True
        log.warning(
            '%s：有「请先完成该代理人的邀约任务」提示框，但没点到「确认」', self.SCREEN_NAME
        )
        return False

    def _find_phone_back_button(self, screen: object) -> Point | None:
        """找联系人详情页左上角那个红色圆形返回箭头；找不到返回 None。"""
        x1, y1, x2, y2 = 40, 0, 340, 140
        patch = screen[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([12, 255, 255]))
        mask = cv2.bitwise_or(
            mask,
            cv2.inRange(hsv, np.array([168, 120, 120]), np.array([180, 255, 255])),
        )
        count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        best: tuple[int, int, int, int, int] | None = None
        for i in range(1, count):
            bx, by, bw, bh, area = stats[i]
            if area < 150 or bw < 10 or bh < 10:
                continue
            if best is None or area > best[0]:
                best = (int(area), int(bx), int(by), int(bw), int(bh))
        if best is None:
            return None
        _area, bx, by, bw, bh = best
        return Point(x1 + bx + bw // 2, y1 + by + bh // 2)

    def _leave_contact_detail(self) -> bool:
        """从联系人详情页/聊天页/赴约对象页退回「电话簿」列表；返回 True 表示已经回到电话簿。

        顺序：① 停在「赴约对象 / 开始同行」整页时，点左上角那颗「退出同行」按钮（只点一次），
            等它弹出「是否结束与…的同行？」就点右边「确认」，然后回电话簿列表；
            **绝不连点、也绝不按 Esc** —— 连点或按 Esc 会把界面一路退到游戏主页（用户实测过）；
        ② 其余情况先点最左边的「电话簿」页签（用户要求：聊天结束后也点它）；
        ③ 还不行再点左上角的返回箭头；④ 都不行返回 False 交给下一轮再试。
        这一页右上角的小图标是游戏自己的按钮（说明/退出同行），**绝不点它**，
        一点就把整个同行界面关掉了。也绝不再连点同一个坐标——以前连点两次 (110,50) 把手机整个点没了。
        """
        texts = self._all_texts()
        if any(self._has_text(texts, word) for word in ('开始同行', '赴约对象')):
            area = self.ctx.screen_loader.get_area(self.SCREEN_NAME, self.AREA_EXIT_COMPANION)
            if area is None:
                log.warning('%s：缺少画面区域「%s」，这一页没法自己退，交给下一轮', self.SCREEN_NAME, self.AREA_EXIT_COMPANION)
                return False
            log.info('%s：点一次左上角「退出同行」，结束这一段同行（只点一次）', self.SCREEN_NAME)
            self.ctx.controller.click(area.center)
            time.sleep(1.0)
            texts = self._all_texts()
            if self._has_text(texts, '结束') and self._has_text(texts, '同行') or self._has_text(texts, '确认'):
                confirm = self._find_text_pos(texts, '确认')
                if confirm is not None:
                    log.info('%s：弹出「是否结束与…的同行？」确认框，点右边的「确认」', self.SCREEN_NAME)
                    self.ctx.controller.click(confirm)
                    time.sleep(1.2)
                    texts = self._all_texts()
            if any(self._has_text(texts, word) for word in ('开始同行', '赴约对象')):
                log.warning('%s：点了一次「退出同行」还没离开这一页，交给下一轮再试（不连点）', self.SCREEN_NAME)
                return False
            if self._ensure_contacts_tab():
                return True
            log.warning('%s：已经离开这一页，但还没回到「电话簿」列表，交给下一轮', self.SCREEN_NAME)
            return False
        if self._ensure_contacts_tab():
            return True
        point = self._find_phone_back_button(self.screenshot())
        if point is not None:
            log.info('%s：点左上角的返回箭头回列表', self.SCREEN_NAME)
            self.ctx.controller.click(point)
            time.sleep(0.8)
            if self._ensure_contacts_tab():
                return True
        log.warning('%s：点了「电话簿」页签和返回箭头都没回到联系人列表', self.SCREEN_NAME)
        return False

    @staticmethod
    def _norm_name(name: str) -> str:
        """去掉名字里的空格、间隔符号和括号，方便跟别的画面读到的名字比对。

        括号也要去：手机里「11号」有时会被读成带引号的「「11号」」，不去掉就对不上。
        """
        for ch in ' \u3000·・•．.、●○◆◇▲△「」『』《》〈〉（）()[]【】':
            name = name.replace(ch, '')
        return name

    def _clean_contact_name(self, text: str) -> str | None:
        """把联系人列表里的一行文字清洗成角色名；不像人名的返回 None。

        列表区域里混着「在线」「忙碌」「联络中」这类状态字，还有「全部联系人」
        「剩余邀约 2/3」这类标题；直接当人名去点会点错位置，所以这里统一过滤。
        """
        name = text.strip()
        for word in ('在线', '忙碌', '离线', '空闲', '联络中'):
            if name.startswith(word):
                name = name[len(word):].strip()
            if name.endswith(word):
                name = name[: -len(word)].strip()
        name = self._norm_name(name)
        # 一个字的名字大多是 OCR 切出来的碎片（例如把「安比」读成「机」），不是真人名；
        # 但角色表里确实有单字名字（本 / 柳 / 雅 / 简），这些要留下。
        if len(name) < 2 and not re.search(r'\d', name) and name not in self._agent_names():
            return None
        if not name or len(name) > 12:
            return None
        if not re.search(r'[\u4e00-\u9fff]', name):
            return None
        if re.search(r'[/／:：]', name):
            return None
        if any(word in name for word in self.CONTACT_SKIP_WORDS):
            return None
        return name

    _AGENT_NAMES: tuple[str, ...] | None = None

    # 全名和角色表短名对不上的几个（其余全名都是「短名 + 后缀」，按开头就能对上）
    _AGENT_ALIASES: dict[str, str] = {
        '猫宫又奈': '猫又',
        '月城柳': '柳',
        '星见雅': '雅',
        # 异格「星徽·比利」：游戏里写「星徽」，一条龙角色表里写「星辉」，两种写法都认。
        '星徽比利': '星辉比利',
        '星徽': '星辉比利',
    }

    @classmethod
    def _agent_names(cls) -> tuple[str, ...]:
        """一条龙角色表里的短名 + 「选项规则表」文件夹里自己新建的角色名。

        自己新建的角色（`data/characters/<角色>/`）不一定在一条龙角色表里，
        但用户可能就是想在指定角色里约他，所以这里一并算作「认得出的名字」。
        """
        names: list[str] = [agent.value.agent_name for agent in AgentEnum]
        extras = cls._extra_character_names()
        for extra in extras:
            if extra not in names:
                names.append(extra)
        # 同一个角色有多个形态时（挽昼 → 三个带「挽昼」的完整名字），角色表里的光杆名字
        # 「挽昼」分不清是哪个形态，不再算「认得出的名字」，只留文件夹里的完整名字。
        from .meet_place import drop_generic_form_names

        return tuple(drop_generic_form_names(names, extras))

    @classmethod
    def _extra_character_names(cls) -> list[str]:
        """`data/characters` 下自己新建的角色文件夹名；读不到就当没有。"""
        try:
            from .meet_place import characters_dir

            folder = characters_dir()
            if not folder.is_dir():
                return []
            return sorted(path.name for path in folder.iterdir() if path.is_dir())
        except Exception as exc:  # noqa: BLE001 - 读不到不该让整个流程停下
            log.warning('好感度助手：读取自己新建的角色文件夹失败（%s）', exc)
            return []

    def _known_agent_name(self, name: str) -> str | None:
        """把读到的名字对到角色表里的短名；对不上返回 None。

        电话本上显示的是全名（安比·德玛拉、冯·莱卡恩、亚历山德丽娜·莎芭…），角色表里是短名
        （安比、莱卡恩、丽娜…）。所以按四步对：
        ① 完全相同；
        ② 别名（猫又 ↔ 猫宫又奈、柳 ↔ 月城柳、雅 ↔ 星见雅）；
        ③ 短名出现在这个名字里（开头/中间/结尾都算），取最长的那个——
           「冯·莱卡恩」→莱卡恩（短名在结尾）、「亚历山德丽娜·莎芭」→丽娜（在中间）；
           「零号安比」里同时含「零号安比」和「安比」，取最长就认成它自己，不会抢成「安比」。
           只算两个字以上的短名：「机」会命中「扳机」，正是之前误判的坑。
        ④ 相似度 ≥0.6 **且首字相同**（救 OCR 把名字读差一两个字的情况）。

        比较时两边都要过 `_norm_name`：角色表里有的名字自带间隔号（「德蕾琪娜·挽昼」），
        而画面上读到的名字、`_norm_name` 处理后的 key 都不带「·」，直接比会全部落空，
        最后只剩角色表里的短名「挽昼」被 ③ 命中，规则就永远用不上。
        """
        key = self._norm_name(name)
        agents = self._agent_names()
        # 归一化后的名字 -> 角色表里的原名（返回原名，规则文件里的 agent 字段就是原名）
        norm: dict[str, str] = {}
        for agent in agents:
            norm.setdefault(self._norm_name(agent), agent)
        # ① 完全相同（单字角色名 本/柳/雅/简 也走这里）
        if key in norm:
            return norm[key]
        if not key:
            return None
        # ② 别名（全名换了说法、开头对不上的几个）
        alias = self._AGENT_ALIASES.get(key)
        if alias is not None:
            return alias
        # ③ 短名出现在名字里，取最长的那个
        inside = [plain for plain in norm if len(plain) >= 2 and plain in key]
        if inside:
            return norm[max(inside, key=len)]
        # ③b 单字短名（本、柳、雅、简…）是名字的开头就认：「本·比格」→本。
        # 前提是名字比短名长（key 至少 2 个字），否则「机」这种残字会被硬认成「扳机」。
        single = [
            plain for plain in norm
            if len(plain) == 1 and len(key) >= 2 and key.startswith(plain)
        ]
        if single:
            return norm[single[0]]
        # ④ 相似度 ≥0.6 且首字相同（救 OCR 读错字的情况）
        best_agent: str | None = None
        best_ratio = 0.0
        for plain, agent in norm.items():
            if len(plain) < 2 or not key.startswith(plain[0]):
                continue
            ratio = SequenceMatcher(None, key, plain).ratio()
            if ratio > best_ratio:
                best_agent, best_ratio = agent, ratio
        if best_agent is not None and best_ratio >= 0.6:
            return best_agent
        return None

    def _wanted_names(self) -> list[str]:
        """「指定角色」里写的人名（去掉空格和标点）；选「全部联系人」时返回空列表。"""
        if self.config.invite_target == 'all':
            return []
        raw = self.config.invite_names or ''
        for sep in ('，', '、', '；', ';', '\n', '\r'):
            raw = raw.replace(sep, ',')
        return [self._norm_name(part) for part in raw.split(',') if part.strip()]

    def _name_allowed(self, name: str) -> bool:
        """根据设置里的「邀约对象」判断联系人是否在名单内。

        邀约和同行共用同一份「添加可选角色」名单：选「全部联系人」时都放行，
        选「指定角色」时只留名单里的人（名单用逗号或换行分隔，支持模糊匹配）。
        """
        if self.config.invite_target == 'all':
            return True
        wanted = self._wanted_names()
        if not wanted:
            return True
        key = self._norm_name(name)
        for item in wanted:
            # 名单里写的是能认出来的角色名时，只认「完全对上」——
            # 不能再用相似度模糊匹配，否则「安比」会连带放过「安东」（两个字只差一个字，
            # 公共子序列长度已经够阈值），用户明明只指定了安比，插件却去点安东。
            mapped = self._known_agent_name(item)
            if mapped is not None:
                # 角色原名带「·」（德蕾琪娜·挽昼），key 已经去掉「·」；两边都归一化再比，
                # 否则带「·」的名字永远对不上，指定角色里写了也会被当成「不在名单」跳过。
                if self._norm_name(mapped) == key:
                    return True
                continue
            # 名单里写的是自由文字（比如只写了「波可」）时才做包含/相似度匹配。
            if item in key or str_utils.find_by_lcs(item, key, 0.8):
                return True
        return False

    # ---------- 对话选项与推进（照「委托助手」的做法） ----------

    # 真选项是白色圆角条：行背景白底占比实测 0.93；聊天标题/REPLY 在深色或蓝色底上，只有 0.02~0.04。
    OPTION_WHITE_V_MIN = 200  # 白底：亮度下限
    OPTION_WHITE_S_MAX = 40  # 白底：饱和度上限（把蓝色 REPLY 框排除掉）
    OPTION_WHITE_RATIO = 0.85  # 文字这一行的白底占比达到多少才算「选项条」
    OPTION_BAND_HALF_HEIGHT = 8  # 取文字中心上下各多少像素当「这一行」
    DIALOG_OPTION_WAIT = 0.25  # 点完选项后等多久进下一轮（比原来 0.5 快一倍）
    DIALOG_ADVANCE_WAIT = 0.30  # 没有选项、点最下方文字推进时的间隔（照委托助手 0.3 秒）
    CHOSEN_OPT_HOLD_SEC = 0.5  # 点完选项的保护时间：这段时间照原位置继续点，不重新判断
    SAME_OPTION_MAX_ROUNDS = 3  # 同一批选项连续这么多轮都没点掉，就改点最下方文字
    NON_OPTION_WORDS: tuple[str, ...] = ('REPLY',)  # 一定不是选项的字样

    def _is_white_bar(self, screen: object, center_y: int, x_left: int, x_right: int) -> bool:
        """判断文字所在这一行是不是白底（选项条）。

        手机聊天的选项区域里混着「波可娜」这种聊天面板标题、还有蓝色 REPLY 框里的白字，
        按 y 排序会排到真选项前面，点了等于没点。用「行背景是不是白色」能稳定区分。
        """
        half = self.OPTION_BAND_HALF_HEIGHT
        y1 = max(0, center_y - half)
        y2 = min(screen.shape[0], center_y + half + 1)
        x1 = max(0, x_left)
        x2 = min(screen.shape[1], x_right)
        band = screen[y1:y2, x1:x2]
        if band.size == 0:
            return False
        hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
        white_ratio = float(
            ((hsv[:, :, 2] >= self.OPTION_WHITE_V_MIN) & (hsv[:, :, 1] <= self.OPTION_WHITE_S_MAX)).mean()
        )
        return white_ratio >= self.OPTION_WHITE_RATIO

    def read_dialogue_options(
        self,
        area_name: str,
        exclude: tuple[str, ...] = (),
    ) -> list[tuple[str, Point]]:
        """读对话框里的白色选项条，按屏幕从上到下返回 (文字, 点击点)。

        exclude 里的字（一般是当前角色名）出现的行不算选项。
        """
        area = self.ctx.screen_loader.get_area(self.SCREEN_NAME, area_name)
        if area is None:
            log.warning('%s：缺少画面区域「%s」', self.SCREEN_NAME, area_name)
            return []
        screen = self.last_screenshot
        excluded = [self._norm_name(word) for word in exclude if word]
        items = self.ctx.ocr_service.get_ocr_result_list(
            image=screen,
            rect=area.rect,
            crop_first=True,
        ) or []
        result: list[tuple[str, Point]] = []
        for item in items:
            text = str(item.data).strip()
            if not text or len(text) > 24:
                continue
            if any(word.upper() in text.upper() for word in self.NON_OPTION_WORDS):
                continue
            plain = self._norm_name(text)
            if any(word and word in plain for word in excluded):
                continue
            if not self._is_white_bar(screen, int(item.center.y), area.rect.x1, area.rect.x2):
                continue
            result.append((text, item.center))
        result.sort(key=lambda pair: pair[1].y)
        return result

    def read_chat_bottom_text(self, area_name: str) -> tuple[str, Point] | None:
        """读对话框区域里最下方的那条文字（最新内容），照「委托助手」的点法。

        手机聊天里最新的消息总是排在最下面，所以「点最下方」既能推进对话，
        也不会点到面板标题上。
        """
        area = self.ctx.screen_loader.get_area(self.SCREEN_NAME, area_name)
        if area is None:
            log.warning('%s：缺少画面区域「%s」', self.SCREEN_NAME, area_name)
            return None
        items = self.ctx.ocr_service.get_ocr_result_list(
            image=self.last_screenshot,
            rect=area.rect,
            crop_first=True,
        ) or []
        bottom: tuple[str, Point] | None = None
        for item in items:
            text = str(item.data).strip()
            if not text:
                continue
            # 蓝色的 REPLY 标签也在这一块里，它不是对话文字，不能点
            if any(word.upper() in text.upper() for word in self.NON_OPTION_WORDS):
                continue
            if bottom is None or item.center.y > bottom[1].y:
                bottom = (text, item.center)
        return bottom

    def click_dialog_point(self, pos: Point) -> bool:
        """快速点一下鼠标（按下时间 0.001 秒，和委托助手一样，连点能加速对话）。"""
        return self.ctx.controller.click(pos, press_time=0.001)

    def world_dialogue_bottom(self) -> Point | None:
        """大世界对话：在「对话框内容」区域里找最下面那段文字，点它推进对话。

        点完「发起邀约同行」以后人会离开手机（黑屏过场 → 加载地图 → 见面剧情/好感度对话），
        那时候对话在屏幕底部，不是手机聊天里那种白色选项条，只能用这块区域找最下方文字点掉。
        """
        from .affinity_dialogue import dialog_text_rect

        rect = dialog_text_rect(self.ctx)
        image = self.last_screenshot
        if rect is None or image is None:
            return None
        try:
            results = self.ctx.ocr_service.get_ocr_result_list(image=image, rect=rect)
        except Exception as exc:
            log.warning('%s：读大世界对话框文字出错：%s', self.SCREEN_NAME, exc)
            return None
        bottom: Point | None = None
        for item in results:
            text = str(item.data).strip()
            if not text or not str_utils.with_chinese(text):
                continue
            if self._is_dialog_ui_text(text):
                continue
            if bottom is None or item.center.y > bottom.y:
                bottom = item.center
        return bottom

    @staticmethod
    def _is_dialog_ui_text(text: str) -> bool:
        """这段字是不是界面按钮/标题，而不是对话字幕。

        2026-12-04 21:05 的教训：点完「出发」弹出的「是否与…一同前往…赴约同行」确认框，
        最下面那行是「取消」，被当成对话字幕点了，直接把这次邀约取消掉。
        """
        cleaned = text.strip()
        upper = cleaned.upper()
        for word in ('取消', '确认', '出发', '返回', '关闭', '跳过', '自动', '选择同行区域',
                     '退出同行', '说明'):
            if word in cleaned:
                return True
        for word in ('MAPS LIST', 'TRAVEL LOG', 'ACCOMPANY'):
            if word in upper:
                return True
        return False

    def click_black_if_any(self, screen: MatLike | None = None) -> str:
        """黑屏过场（包括黑底白字「和某某在某地见面了」那种）轻轻点一下让它继续。

        照「委托助手」的做法：不看点了多少次，只看屏幕中间那块有没有颜色——
        没颜色就点一下，有颜色（正常画面、加载动画的图标/进度条）一下都不点。
        返回 `black` 表示刚点了一下，`other` 表示没点。
        """
        image = screen if screen is not None else self.last_screenshot
        if image is None:
            return 'other'
        if look_black(image):
            height, width = image.shape[:2]
            self.ctx.controller.click(Point(width // 2, height // 2), press_time=0.001)
            return 'black'
        return 'other'

    def opened_contact_matches(
        self,
        name: str | None,
        texts: list[tuple[str, Point]] | None = None,
    ) -> bool:
        """点开联系人后，确认打开的确实是这个人。

        手机联系人列表在滑动/加载动画里时，按读到的位置去点会差一行，
        结果点到隔壁的人（例如想点「安东」却打开了「安比」）。点完读一遍
        详情页上的文字，找不到这个名字就说明点歪了。
        """
        if not name:
            return True
        detail = texts if texts is not None else self._all_texts()
        plain = self._norm_name(name)
        if not plain:
            return True
        # 必须是同一个人：光「包含」会把「零号安比」当成「安比」、把「星辉比利」当成「比利」。
        # 认得出是同一条信赖度的异格（安比↔零号安比）也算对；认不出来就按名字相等/开头比。
        want_key = self.trust_shared_key(name)
        for text, _pos in detail:
            norm = self._norm_name(text)
            if not norm:
                continue
            known = self._known_agent_name(norm)
            if known is not None:
                if known == plain or self.trust_shared_key(known) == want_key:
                    return True
                continue
            if norm == plain or norm.startswith(plain):
                return True
        return False

    def _contact_rows(self) -> list[tuple[str, Point]]:
        """读联系人列表这一屏，返回 (角色名, 点击点)；读不准的行丢掉并打日志。"""
        if not self._on_contacts_page():
            log.info('%s：这一帧不在「电话簿」页（可能在聊天页），先切回电话簿再读联系人',
                     self.SCREEN_NAME)
            return []
        rows: list[tuple[str, Point]] = []
        raw_count = 0
        book = self._avatar_book()
        for raw_name, pos in self._contact_area_texts():
            raw_count += 1
            raw_text = str(raw_name).strip()
            if not raw_text or len(raw_text) > 20:
                continue
            # 先清洗（去掉「在线/忙碌」这类前后缀），再判是不是人名；
            # 以前把带「在线/忙碌」的整行直接扔掉，等于把「在线 安比」这种行也丢了。
            name = self._clean_contact_name(raw_name)
            if name is None or name in CONTACT_UI_WORDS:
                continue
            agent: str | None = None
            if name is not None:
                agent = self._known_agent_name(name)
                if agent is None:
                    # 角色表里没有、但用户在「指定角色」里一字不差写了的名字也放行，
                    # 这样一条龙角色表还没收录的新角色、或自己新建的角色也能约。
                    if name in self._wanted_names():
                        agent = name
            if agent is not None:
                # 名字读准了：顺手把这行左边的头像存进头像库（自学习，不用主人准备图）。
                if book is not None:
                    try:
                        book.learn(agent, self.last_screenshot, self._contact_avatar_rect(pos.y))
                    except Exception:
                        log.warning('%s：存「%s」的头像失败', self.SCREEN_NAME, agent, exc_info=True)
                rows.append((agent, pos))
                continue
            # 名字没读准：试试靠这行的头像认人，认得出就照用，认不出就当没这行。
            if book is not None:
                try:
                    hit = book.match(self.last_screenshot, self._contact_avatar_rect(pos.y))
                except Exception:
                    hit = None
                if hit is not None:
                    # 头像库里的名字可能存成别名/全名，先用角色表归一成标准短名再往下用；
                    # 归不出来、也不在指定角色里的，就不认，免得拿错人的规则去点。
                    avatar_name = self._known_agent_name(hit[0]) or (
                        hit[0] if hit[0] in self._wanted_names() else None
                    )
                    if avatar_name is not None:
                        log.info('%s：这行名字没读准（原始文字「%s」），靠头像认出是「%s」',
                                 self.SCREEN_NAME, raw_name, avatar_name)
                        if book is not None:
                            try:
                                book.learn(avatar_name, self.last_screenshot,
                                           self._contact_avatar_rect(pos.y))
                            except Exception:
                                pass
                        rows.append((avatar_name, pos))
                        continue
                    log.info('%s：头像像「%s」，但这个名字对不上角色表，先跳过', self.SCREEN_NAME, hit[0])
            if name is not None:
                log.info('%s：读到「%s」，但和已知角色名对不上，跳过', self.SCREEN_NAME, name)
        if not rows:
            log.info('%s：联系人框里没读到可用名字（框内原始文字 %d 段）', self.SCREEN_NAME, raw_count)
        return rows