"""密友同行的「选择同行区域」这一步，抽出来给邀约和同行两个流程共用。

点完「开始邀约同行」和点完「开始同行」之后，游戏都会进这个页面：
先点「心愿目的地」记下这次约在哪，再把几张地点卡点一遍，最后点「出发」。
两边逻辑一样，所以放在这里，免得改一处漏一处。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from one_dragon.base.geometry.point import Point
from one_dragon.utils.log_utils import log

if TYPE_CHECKING:
    from cv2.typing import MatLike

    from zzz_od.context.zzz_context import ZContext


class CompanionAreaMixin:
    """给手机邀约 / 密友同行共用的「选择同行区域」操作。"""

    # 判据文字（「确认」「是否向」这两个在 PhoneContactMixin 里共用，这里不再重复定义）
    TEXT_SELECT_AREA = '选择同行区域'
    TEXT_DESTINATION = '心愿目的地'
    TEXT_DEPART = '出发'
    # 点完「出发」后弹的那个确认框：「是否与某某一同前往某某赴约同行？」左边「取消」、右边「确认」。
    TEXT_INVITE_ASK = ('是否向', '是否与', '发出邀约同行', '赴约同行', '邀约同行')
    TEXT_INVITE_CONFIRM = '确认'
    TEXT_INVITE_OK = ('确认', '确定')  # 这个框的确认按钮可能写「确认」也可能写「确定」
    TEXT_INVITE_CANCEL = '取消'

    # 地点卡片上的文字，用于确认卡片点过；实机可能不同，按截图 OCR 填写。
    # 截图实测一屏 3 张、要翻页；已知卡名：六分街 / 光映广场 / 芭莱大厦前 / 野火镇 / 热望角 / 治安局办事处，
    # 另外角色表里还出现过厄匹斯港、澄辉坪、绮梦度假村、布亚斯特、斯科特哨站、黑雁工地旧址（待实机校准）。
    AREA_CARD_TEXTS = (
        '六分街',
        '光映广场',
        '芭莱大厦前',
        '野火镇',
        '热望角',
        '治安局办事处',
        '厄匹斯港',
        '澄辉坪',
        '绮梦度假村',
        '布亚斯特',
        '斯科特哨站',
        '黑雁工地旧址',
        # 3.0 新区域，卡片文字还没在实机截图里确认过，先按「维尔乌姆」写，待校准
        '维尔乌姆',
    )

    # 「心愿目的地」和卡片上的印字可能差一个尾巴（实机：心愿目的地写「芭莱大厦广场」，
    # 卡片印「芭莱大厦前」）。开头有这么多字相同就按同一地区认，不再退回猜粉色标记。
    DEST_NAME_PREFIX_MIN = 4

    # 「心愿目的地」那张卡上会插一面粉色地图标（截图实测：色相 140~178、S≥60、V≥90，
    # 面积 600~1300；同屏只有一张卡带这个标记，别的卡一块粉色都没有）。
    PINK_HUE_MIN = 140
    PINK_HUE_MAX = 178
    PINK_S_MIN = 60
    PINK_V_MIN = 90
    PINK_AREA_MIN = 400
    PINK_AREA_MAX = 4000
    # 一个粉色图标的碎块之间最多隔这么远（像素），超过就当成另一个标记。
    PINK_CLUSTER_GAP = 240

    # 一屏只放 3 张地点卡，更多要左右翻页。箭头位置按截图估的，实机可能偏，标「待校准」。
    NEXT_PAGE_POINT = Point(1420, 596)
    PREV_PAGE_POINT = Point(505, 586)
    MAX_AREA_PAGES = 6

    ctx: ZContext
    last_screenshot: MatLike
    selected_cards: set[str]
    dest_place: str | None
    depart_no_effect: bool

    def area_screen_visible(self) -> bool:
        """当前画面是不是「选择同行区域」页。"""
        return self._has_text(self._all_texts(), self.TEXT_SELECT_AREA)

    def choose_area_and_depart(
        self,
        preferred_cards: list[str] | str | None = None,
        priority_place: str | list[str] | None = None,
    ) -> str:
        """在「选择同行区域」页选地点并点出发。

        选哪张卡按这个顺序：
        0. 设置页「选择目的地」给这个角色指定的地区（就是这里的 `priority_place`）；
        1. 卡上有粉色地图标的那张（游戏把它标成这次的心愿目的地）；
        2. 「选项规则表」里这个角色填的同行地点（`meet.yml` 的 place，可以有好几个区域，
           按填的顺序找，找到哪张点哪张）；
        3. 都没有就按页面上的候选卡挨个点一遍（老办法）。

        一屏只有 3 张卡，要找的卡不在这一页就点右箭头翻页，最多翻 6 页。

        返回：
            'departed' 点了出发；
            'wait' 页面在，但还没找到「出发」（可能卡片没点全）；
            'absent' 当前不是这个页面。
        """
        detail = self._all_texts()
        if self.confirm_invite_dialog(detail):
            return 'wait'
        if not self._has_text(detail, self.TEXT_SELECT_AREA):
            return 'absent'

        self.depart_no_effect = False
        self._confirm_clicked = False
        cards = self._normalize_cards(preferred_cards)
        if self._pick_card(cards, priority_place):
            if self._depart_and_wait():
                log.info('选择同行区域：选好地点「%s」，点了「出发」', self.dest_place or '、'.join(cards) or '')
                return 'departed'
            if self.depart_no_effect:
                # 点了「出发」画面毫无变化：不是「慢慢等就会好」，再点也是白点。
                log.warning(
                    '选择同行区域：点了「出发」之后画面完全没变化，说明这一下没点进去'
                    '（游戏窗口可能没在最前面、或被别的窗口挡住了），不再重试'
                )
                return 'click_failed'
            # 第一次点「出发」没离开这一页：**绝对不能再点卡片**。
            # 卡片上盖着「是否与…一同前往…赴约同行」确认框时点下去，很容易点到弹窗的
            # 「取消」，把这次邀约取消掉（2026-12-04 两次事故就是这么来的）。
            for attempt in range(2):
                if self._game_stopped():
                    log.info('选择同行区域：检测到你按了暂停/停止，不再重试')
                    return 'wait'
                detail = self._all_texts()
                if self._invite_dialog_visible(detail):
                    log.info('选择同行区域：确认框还挂在屏幕上，点了左边的「取消」旁边那个「确认」继续')
                    if self._click_invite_confirm(detail) and self._wait_left_area_page(seconds=3.0):
                        log.info('选择同行区域：点了「确认」之后已经离开选区域页')
                        return 'departed'
                    return 'wait'
                if not self._still_on_area_page(detail):
                    log.info('选择同行区域：已经看不到选区域页了，当成已经在进地图')
                    return 'departed'
                log.warning(
                    '选择同行区域：点了「出发」还停在这一页，第 %d 次重试（不点卡片，只再点一次「出发」）',
                    attempt + 1,
                )
                if not self._click_text(detail, self.TEXT_DEPART):
                    log.warning('选择同行区域：这一页已经找不到「出发」按钮了，交给上层处理')
                    return 'wait'
                if self._depart_and_wait():
                    log.info('选择同行区域：重试后点了「出发」，已经离开选区域页')
                    return 'departed'
                if self.depart_no_effect:
                    log.warning('选择同行区域：重试时点「出发」画面还是没变化，不再继续重试')
                    return 'click_failed'
            return 'wait'

        # 一张都没点成：退回老办法，把这一页的候选卡挨个点一遍。
        # 同样先看有没有确认框：弹窗盖着的时候点卡会点到「取消」。
        detail = self._all_texts()
        if self._invite_dialog_visible(detail):
            log.warning('选择同行区域：屏幕上有「是否与…一同前往…赴约同行」弹窗，先不点卡片，交给上层点「确认」')
            return 'wait'
        for text, pos in detail:
            if pos.y < 250 or pos.y > 900:
                continue
            if self.TEXT_DESTINATION in text:
                continue
            if not any(self._matches(text, word) for word in self.AREA_CARD_TEXTS):
                continue
            if text in self.selected_cards:
                continue
            self.selected_cards.add(text)
            self.ctx.controller.click(pos)
            time.sleep(0.3)

        detail = self._all_texts()
        if not self._click_text(detail, self.TEXT_DEPART):
            return 'wait'
        if not self._wait_left_area_page():
            log.warning('选择同行区域：按候选卡点完、点了「出发」，但画面还停在选区域页')
            return 'wait'
        log.info('选择同行区域：地点卡片已选 %d 个，点了「出发」', len(self.selected_cards))
        return 'departed'

    def _depart_and_wait(self) -> bool:
        """点一次「出发」，等画面离开「选择同行区域」页；真的离开了才算成功。

        实际流程：点「出发」→ 游戏弹「是否与某某一同前往某某赴约同行？」（左「取消」、右「确认」）
        → 点「确认」→ 直接进地图见面（不会再回这个选区域页）。

        以前的做法是「点完出发等 1.4 秒、只看一眼确认框」，实际确认框要 1 秒多才弹，
        于是没看到 → 回去又点「出发」（被弹窗盖住点不到）→ 第三次连「出发」都没了；
        而且找「确认」用的是模糊匹配，容易点到左边的「取消」，一取消整个流程又重来。

        现在：点完「出发」后最多盯 4 秒，看到确认框就点右边那个「确认」（严格认字）。
        任何情况下都不点「取消」。
        """
        detail = self._all_texts()
        if self._invite_dialog_visible(detail):
            # 上一轮留下的确认框还在：先把它确认掉（只点这一次）
            if self._click_invite_confirm(detail):
                self._confirm_clicked = True
                log.info('选择同行区域：确认框已经弹出，点了右边的「确认」')
                self._hint_meet_now()
                return self._wait_left_area_page(seconds=3.0)
            log.warning('选择同行区域：有「是否与…一同前往…赴约同行」弹窗，但找不到确定的按钮（绝不点取消）')
            return False
        before = self._refresh_screen()
        base_bright = self._screen_brightness(before)
        if not self._click_text(detail, self.TEXT_DEPART):
            return False
        # 点完出发：最多盯 3.5 秒。确认框正常 0.3~1.5 秒就出来（2026-12-12 17:07:26 实测
        # 点卡后 2.8 秒弹出）；真没反应再等也不会变，早点退出交给上层重试，别干等 8 秒。
        started = time.monotonic()
        deadline = started + 3.5
        dark_rounds = 0
        while time.monotonic() < deadline:
            time.sleep(0.2)
            if self._game_stopped():
                log.info('选择同行区域：检测到你按了暂停/停止，不再等「出发」')
                return False
            if self._in_companion_hud_now():
                return True
            detail = self._all_texts()
            image = self._refresh_screen()
            bright = self._screen_brightness(image)
            # 先认确认框：它会把整屏压暗（实测 mean 只有 22 左右），
            # 绝不能因为「画面变黑」就当成已经出发——2026-12-04 22:00 就是这么点到取消的。
            if self._invite_dialog_visible(detail):
                dark_rounds = 0
                if getattr(self, '_confirm_clicked', False):
                    if self._wait_left_area_page(seconds=2.0):
                        return True
                    continue
                if self._click_invite_confirm(detail):
                    self._confirm_clicked = True
                    log.info('选择同行区域：点「出发」后弹出赴约确认框，点了右边的「确认」')
                    self._hint_meet_now()
                    if self._wait_left_area_page(seconds=3.0):
                        return True
                    continue
                log.warning('选择同行区域：弹出了确认框，但找不到「确认」按钮（绝不点取消）')
                return False
            if bright is not None and bright < 15:
                # 真正的加载黑屏几乎是全黑（中间只留一行字）。要连续两帧才算，
                # 避免把「弹窗刚出现那一瞬间」误当成出发。
                dark_rounds += 1
                if dark_rounds >= 2:
                    log.info('选择同行区域：画面全黑（中间有字），已经在加载见面场景')
                    self._hint_meet_now()
                    return True
                continue
            dark_rounds = 0
            if self._still_on_area_page(detail):
                continue
            # 这一帧既不像选区域页、也没读到弹窗：可能正在切画面，等下一帧再判。
            # 绝不在这里判成功——上次就是「读不到字」被当成已出发，结果点到了取消。
            continue
        log.warning('选择同行区域：点了「出发」8 秒内既没离开选区域页、也没认出确认框')
        return False

    def _hint_meet_now(self) -> None:
        """一确认出发就先把「请走到哪儿」的提示弹出来。

        用户反馈：以前要等进了地图、左上角出现「密友同行」才弹，那时候人都开始走了，
        看起来就是「弹幕显示太慢」。这里在点完确认/刚开始加载黑屏时就先弹一次。
        """
        refresh = getattr(self, '_refresh_meet_hint', None)
        if refresh is None:
            return
        try:
            refresh(time.monotonic())
        except Exception as exc:
            log.warning('选择同行区域：提前弹提示失败（%s）', exc)

    def _invite_dialog_visible(self, detail: list[tuple[str, Point]] | None = None) -> bool:
        """当前画面有没有「是否与…一同前往…赴约同行？」这个确认框。

        认三种情况，任何一种成立就算：
        1. 读到「是否与 / 是否向 / 赴约同行」这类标题；
        2. 同一页同时读到「取消」和「确认」（有时标题那行被挡住/认错字，只剩两个按钮）；
        3. 同一页同时读到「取消」和「确定」（这一栏是同一颗按钮，不同版本印的字可能不同）。
        """
        texts = self._all_texts() if detail is None else detail
        if any(any(word in text for word in self.TEXT_INVITE_ASK) for text, _pos in texts):
            return True
        has_cancel = any('取消' in text for text, _pos in texts)
        has_ok = any(
            any(word in text for word in self.TEXT_INVITE_OK)
            for text, _pos in texts
        )
        return has_cancel and has_ok

    def _click_invite_confirm(self, detail: list[tuple[str, Point]] | None = None) -> bool:
        """点确认框右边那个「确认」。

        顺序：
        1. 直接找写着「确认」或「确定」的那段文字点它（排除同时含「取消」的文字）；
        2. 认不出按钮文字时，找左边的「取消」，点它右边 250 像素的位置
           （实测这个框是左右两个按钮：取消在左、确认在右，间距约 250 像素）。
        任何情况下都不点「取消」本身。
        """
        texts = self._all_texts() if detail is None else detail
        for text, pos in texts:
            cleaned = text.strip()
            if self.TEXT_INVITE_CANCEL in cleaned:
                continue
            if not any(word in cleaned for word in self.TEXT_INVITE_OK):
                continue
            self.ctx.controller.click(pos)
            log.info('选择同行区域：点了确认框里的「%s」', cleaned)
            time.sleep(0.4)
            return True
        # 认不出按钮文字时，只在「确认框确实存在」的前提下，按「取消」右边的固定位置点，
        # 并且限定在屏幕中间那条横带上——选区域页自己也有个「取消」，不能误点。
        if not self._invite_dialog_visible(texts):
            return False
        for text, pos in texts:
            if self.TEXT_INVITE_CANCEL not in text:
                continue
            if not (380 <= pos.y <= 820):
                continue
            target = Point(pos.x + 250, pos.y)
            self.ctx.controller.click(target)
            log.info(
                '选择同行区域：没认出「确认」这两个字，按「取消」右边的位置点了 (%d, %d)',
                target.x,
                target.y,
            )
            time.sleep(0.4)
            return True
        return False

    def _still_on_area_page(self, detail: list[tuple[str, Point]] | None = None) -> bool:
        """这一页还是不是「选择同行区域」（中文标题没认出来时靠英文标题和「出发」兜底）。"""
        texts = self._all_texts() if detail is None else detail
        for text, _pos in texts:
            upper = text.upper()
            if self.TEXT_SELECT_AREA in text or self.TEXT_DEPART in text:
                return True
            if 'TRAVEL LOG' in upper or 'MAPS LIST' in upper:
                return True
        return False

    def _wait_left_area_page(self, seconds: float = 3.0) -> bool:
        """点完出发后等画面切走：最多等 seconds 秒，还在「选择同行区域」页就返回 False。

        点完「出发」＋「确认」之后，游戏是先进同行（左上角出现「密友同行 / ACCOMPANY」）、
        再加载地图，不会回到这个选区域页。所以看到那块同行界面也算「已经出发了」。

        2026-12-04 21:05 的教训：确认框盖住页面时，OCR 读不到「选择同行区域」几个字，
        曾被当成「已经出发」，结果跑到对话节点把「取消」点掉。所以这里**先看确认框**：
        确认框在，就一律算「还没出发」，先把「确认」点掉再说。
        """
        deadline = time.monotonic() + seconds
        dark_rounds = 0
        while True:
            time.sleep(0.4)
            detail = self._all_texts()
            image = self._refresh_screen()
            bright = self._screen_brightness(image)
            if self._invite_dialog_visible(detail):
                dark_rounds = 0
                # 已经点过「确认」就别再点了：再点可能点到别的东西。
                if not getattr(self, '_confirm_clicked', False):
                    if self._click_invite_confirm(detail):
                        self._confirm_clicked = True
                        log.info('选择同行区域：确认框还在，点了右边的「确认」')
                    else:
                        log.warning('选择同行区域：确认框在，但找不到「确认」按钮（绝不去点取消）')
            elif self._in_companion_hud_now():
                log.info('选择同行区域：看到「密友同行」界面，说明已经进到同行里了')
                return True
            elif bright is not None and bright < 15:
                # 全黑才是真正的加载画面（弹窗只是压暗到 20 多，不算）
                dark_rounds += 1
                if dark_rounds >= 2:
                    log.info('选择同行区域：画面全黑（中间有字），已经在加载见面场景')
                    self._hint_meet_now()
                    return True
            else:
                # 只要还看得出选区域页（或有字），就继续等；绝不因为「读不到字」判成功。
                dark_rounds = 0
            if time.monotonic() >= deadline:
                return False

    def _in_companion_hud_now(self) -> bool:
        """当前画面是不是已经进了「密友同行」（有那块界面就算）。"""
        checker = getattr(self, 'in_companion_hud', None)
        if checker is None:
            return False
        try:
            return bool(checker())
        except Exception:
            return False

    @staticmethod
    def _normalize_cards(preferred_cards: list[str] | str | None) -> list[str]:
        """把「要点的卡」统一成列表：单个字符串也收，去空去重、保持填的顺序。"""
        if preferred_cards is None:
            return []
        raw = [preferred_cards] if isinstance(preferred_cards, str) else list(preferred_cards)
        cards: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                continue
            text = item.strip()
            if text and text not in cards:
                cards.append(text)
        return cards

    def _pick_card(
        self,
        cards: list[str],
        priority_place: str | list[str] | None = None,
    ) -> bool:
        """找一张要点的地点卡并点下去。

        点哪张卡，按这个顺序：
        0. **设置页「选择目的地」给这个角色指定的地区** —— 用户明确设了就用它，
           跟游戏「心愿目的地」不一致时也听用户的（只在日志里提醒一句）；
        1. 卡片上带粉色地图标的那张 —— 那面小旗子就是游戏标的心愿目的地；
           万一粉色标记算出来的卡跟「心愿目的地」那行字对不上，就以那行字为准
           （标记贴着卡片边，容易认到隔壁卡，写在屏幕上的字更靠谱）；
        2. 「心愿目的地」写的那张卡；
        3. 「同行地点表」里填的地名（按顺序试）；
        4. 都没有就把这一页的候选卡挨个点一遍（老办法）。

        不在这一页就点右箭头翻页，最多翻 6 页。
        """
        for page in range(self.MAX_AREA_PAGES):
            detail = self._all_texts()
            # 先把心愿目的地那一行读出来，提示里要用；顺便记下地名。
            place = self._read_destination_text(detail)
            if place is not None:
                self.dest_place = place
            dest_names = self._destination_card_names(place)

            # ⓪ 用户自己在设置页给这个角色指定的地区，最优先（可以是多个，按顺序找到哪个点哪个）。
            wanted: list[str] = []
            if isinstance(priority_place, (list, tuple)):
                wanted = [str(item).strip() for item in priority_place if str(item).strip()]
            elif priority_place:
                wanted = [str(priority_place).strip()]
            for want in wanted:
                if dest_names and not any(self._matches(want, name) for name in dest_names):
                    log.warning(
                        '选择同行区域：设置页给这个角色指定的地区是「%s」，但游戏这次'
                        '「心愿目的地」写的是「%s」，按你指定的点',
                        want,
                        place or '',
                    )
                self._save_debug_area_shot('选择同行区域_点前')
                if self._click_area_card(detail, want):
                    log.info(
                        '选择同行区域：按设置页「选择目的地」点卡片「%s」（第 %d 页）',
                        want,
                        page + 1,
                    )
                    self.dest_place = want
                    time.sleep(0.4)
                    return True
            if wanted and page == 0:
                log.info(
                    '选择同行区域：这一页没看到「%s」，往右翻页找找', '、'.join(wanted)
                )

            markers = self._pink_marker_centers(self.last_screenshot)
            log.info(
                '选择同行区域：这一页粉色标记 %d 组%s',
                len(markers),
                '' if not markers else '：' + '、'.join(f'({m.x},{m.y})' for m in markers),
            )
            self._log_area_texts()

            # ① 卡片上带粉色标记的那张
            if markers:
                marker = self._marker_on_dest_card(markers, dest_names, detail)
                if marker is None:
                    marker = markers[0]
                    if len(markers) > 1:
                        log.info(
                            '选择同行区域：粉色标记有 %d 组，没有一组落在「心愿目的地」卡上，'
                            '先用最大的那组 (%d, %d)',
                            len(markers),
                            marker.x,
                            marker.y,
                        )
                # 粉色小旗子插在卡片上沿附近。优先按「离标记最近的那张卡的文字」点，
                # 这样点的是卡片本身、不会点到两张卡中间的空隙里。
                near = self._card_text_near(marker, detail)
                if near is not None:
                    card_text, card_pos = near
                    agrees = (not dest_names) or any(
                        self._matches(card_text, name) for name in dest_names
                    )
                    if not agrees:
                        target = dest_names[0]
                        if self._click_area_card(detail, target):
                            log.warning(
                                '选择同行区域：粉色标记算出来是「%s」，但「心愿目的地」写的是「%s」，'
                                '按心愿目的地点卡片「%s」',
                                card_text,
                                place or '',
                                target,
                            )
                            self.dest_place = place or target
                            return True
                    tile = self._card_tile_center(card_pos)
                    log.info(
                        '选择同行区域：离粉色标记最近的是「%s」，点这张卡片的中间 (%d, %d)',
                        card_text,
                        tile.x,
                        tile.y,
                    )
                    self._save_debug_area_shot('选择同行区域_点前')
                    if self.ctx.controller.click(tile):
                        log.info(
                            '选择同行区域：看到粉色地图标(%d, %d)，点了它所在的卡「%s」',
                            marker.x,
                            marker.y,
                            card_text,
                        )
                        time.sleep(0.4)
                        self._confirm_card_chosen(card_text, card_pos)
                        self._save_debug_area_shot('选择同行区域_点后')
                        return True
                point = Point(marker.x, min(marker.y + 110, 760))
                self._save_debug_area_shot('选择同行区域_点前')
                if self.ctx.controller.click(point):
                    log.info('选择同行区域：看到粉色地图标(%d, %d)，点了它所在的那张卡', marker.x, marker.y)
                    time.sleep(0.4)
                    self._confirm_card_chosen(None)
                    self._save_debug_area_shot('选择同行区域_点后')
                    return True

            # ② 「心愿目的地」写的是哪个地区，就点哪张卡。
            for name in dest_names:
                if self._click_area_card(detail, name):
                    log.info('选择同行区域：按「心愿目的地」点卡片「%s」（心愿目的地=%s）', name, place or '')
                    self.dest_place = place or name
                    return True

            # ③ 同行地点表
            for card in cards:
                if self._click_area_card(detail, card):
                    self.dest_place = card
                    log.info('选择同行区域：按同行地点表点卡片「%s」', card)
                    return True

            if page >= self.MAX_AREA_PAGES - 1:
                break
            if not self._turn_area_page(1):
                break
            log.info('选择同行区域：这一页没有要找的地点，点右箭头翻下一页（第 %d 页）', page + 2)
            time.sleep(0.6)
            if not self.area_screen_visible():
                break

        if cards:
            log.warning('选择同行区域：翻了几页也没找到「%s」，退回按页面上的候选卡点', '、'.join(cards))
        return False

    def _destination_card_names(self, place: str | None) -> list[str]:
        """把「心愿目的地」里的地名对上卡名：如「光映广场茶奶店」→「光映广场」。

        对不上就返回空列表（交给后面的粉色标记 / 同行地点表）。
        除「卡名是地名的一部分」，开头至少 DEST_NAME_PREFIX_MIN 个字相同也算同一地区
        （游戏两处印法可能差一个尾巴），这么认的时候打日志，方便事后复核有没有认错。
        """
        if not place:
            return []
        text = place.replace(' ', '')
        names: list[str] = []
        for name in self.AREA_CARD_TEXTS:
            if name in text:
                names.append(name)
                continue
            common = self._common_prefix_len(name, text)
            if common >= self.DEST_NAME_PREFIX_MIN:
                names.append(name)
                log.info(
                    '选择同行区域：「心愿目的地」写的是「%s」，卡片上印的是「%s」，'
                    '开头 %d 个字相同，按同一地区认',
                    place,
                    name,
                    common,
                )
        # 长的优先（「芭莱大厦前」不要被「芭莱大厦」之类短名抢先），再按出现位置排。
        names.sort(key=lambda item: (-len(item), text.find(item) if item in text else len(text)))
        return names

    @staticmethod
    def _common_prefix_len(left: str, right: str) -> int:
        """两个字符串从头开始相同的字数。"""
        count = 0
        for a, b in zip(left, right):
            if a != b:
                break
            count += 1
        return count

    def _turn_area_page(self, direction: int) -> bool:
        """左右翻一页地点卡：direction 1=下一页，-1=上一页。"""
        point = self.NEXT_PAGE_POINT if direction > 0 else self.PREV_PAGE_POINT
        return self.ctx.controller.click(point)

    def _pink_marker_centers(self, screen: MatLike) -> list[Point]:
        """找出卡片上粉色「心愿」标记的中心点，**整块面积最大的排最前**。

        一个粉色地图标会被拆成好几块碎块（针头、针身、尾巴各一块），所以先把
        相距不远的碎块并成一组、按整组面积从大到小排。最大的那组才是真标记；
        边上零星的粉色噪点面积小，排到后面自然选不上。
        """
        if screen is None or screen.size == 0:
            return []
        try:
            hsv = cv2.cvtColor(screen, cv2.COLOR_RGB2HSV)
            mask = cv2.inRange(
                hsv,
                (self.PINK_HUE_MIN, self.PINK_S_MIN, self.PINK_V_MIN),
                (self.PINK_HUE_MAX, 255, 255),
            )
        except Exception as exc:
            log.warning('选择同行区域：找粉色标记失败：%s', exc)
            return []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs: list[tuple[Point, float]] = []
        for contour in contours or []:
            area = float(cv2.contourArea(contour))
            if area < self.PINK_AREA_MIN or area > self.PINK_AREA_MAX:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            # 只认卡片那一带（y 400~900），上面的标题和下面的按钮都可能有点粉色噪点。
            if y < 400 or y > 900:
                continue
            blobs.append((Point(x + width // 2, y + height // 2), area))
        if not blobs:
            return []

        # 把靠得近的碎块并成一组
        groups: list[dict] = []
        for center, area in sorted(blobs, key=lambda item: -item[1]):
            for group in groups:
                anchor: Point = group['center']
                if (
                    abs(anchor.x - center.x) <= self.PINK_CLUSTER_GAP
                    and abs(anchor.y - center.y) <= self.PINK_CLUSTER_GAP
                ):
                    total = group['area'] + area
                    group['center'] = Point(
                        int((anchor.x * group['area'] + center.x * area) / total),
                        int((anchor.y * group['area'] + center.y * area) / total),
                    )
                    group['area'] = total
                    break
            else:
                groups.append({'center': center, 'area': area})

        groups.sort(key=lambda item: -item['area'])
        for group in groups:
            log.info(
                '选择同行区域：粉色碎块成组后 (%d, %d) 面积 %d',
                group['center'].x,
                group['center'].y,
                int(group['area']),
            )
        return [group['center'] for group in groups]

    @staticmethod
    def _card_tile_center(card_pos: Point) -> Point:
        """卡名文字在卡片下沿，真正能点的是上面那块卡片本体，往上挪一点再点。

        2026-12-04 20:29 那次就是直接点卡名那一行（y≈722），点了跟没点一样，
        画面一个像素都没变，结果一路重试到「还没找到出发按钮」。
        """
        return Point(card_pos.x, max(430, card_pos.y - 120))

    def _refresh_screen(self) -> MatLike:
        """重新截一张当前画面（有些调用方不会自动刷新 last_screenshot）。"""
        try:
            shot = self.screenshot()
            return shot if shot is not None else self.last_screenshot
        except Exception:
            return self.last_screenshot

    def _screen_changed(self, before: MatLike, after: MatLike) -> bool:
        """点完之后画面有没有肉眼可见的变化（卡片那一带 y 380~900）。"""
        if before is None or after is None or before.size == 0 or after.size == 0:
            return True
        try:
            h = min(before.shape[0], after.shape[0])
            w = min(before.shape[1], after.shape[1])
            y1, y2 = int(h * 0.35), int(h * 0.83)
            a = cv2.cvtColor(before[y1:y2, 0:w], cv2.COLOR_RGB2GRAY)
            b = cv2.cvtColor(after[y1:y2, 0:w], cv2.COLOR_RGB2GRAY)
            diff = cv2.absdiff(a, b)
            ratio = float((diff > 10).mean())
            return ratio > 0.002
        except Exception:
            return True

    def _screen_brightness(self, image: MatLike) -> float | None:
        """整屏平均亮度（0~255）。弹窗/过场会把整屏压暗，用来兜底判断弹窗有没有出来。"""
        if image is None or image.size == 0:
            return None
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            return float(gray.mean())
        except Exception:
            return None

    def _game_stopped(self) -> bool:
        """用户有没有按暂停/停止（暂停只在节点之间生效，循环里要自己看一眼）。"""
        try:
            run_context = getattr(self.ctx, 'run_context', None)
            return bool(getattr(run_context, 'is_context_stop', False))
        except Exception:
            return False

    def _card_text_near(
        self,
        marker: Point,
        detail: list[tuple[str, Point]] | None = None,
    ) -> tuple[str, Point] | None:
        """找离粉色标记最近的那张地点卡的**卡名文字**（只认已知卡名，避免认到别的字）。"""
        texts = self._all_texts() if detail is None else detail
        best: tuple[str, Point] | None = None
        best_gap = 300
        for text, pos in texts:
            cleaned = text.strip()
            # 只认「卡名原样出现在这段文字里」的，不做模糊匹配——
            # 2026-12-04 那次就是把 OCR 认错的「NEWERIDU <」当成了卡名打进日志。
            hit = next((name for name in self.AREA_CARD_TEXTS if name in cleaned), None)
            if hit is None:
                continue
            # 卡名在每张卡的下沿那一行；上面的标题、下面的按钮都不算。
            if pos.y < 600 or pos.y > 900:
                continue
            if abs(pos.y - marker.y) > 260:
                continue
            gap = abs(pos.x - marker.x)
            if gap < best_gap:
                best_gap = gap
                best = (hit, pos)
        return best

    def _marker_on_dest_card(
        self,
        markers: list[Point],
        dest_names: list[str],
        detail: list[tuple[str, Point]] | None = None,
    ) -> Point | None:
        """一页上不止一组粉色时，挑落在「心愿目的地」那张卡上的那一组。

        实测同一页会有两组粉色：(643,569) 落在「六分街」卡上、(1053,651) 落在「光映广场」卡上，
        而「心愿目的地」写的是「光映广场茶奶店」——这时候只有后者才是这次的标记。
        按面积取最大会把左边那张卡的粉色挑进来（2026-12-03 19:27 就是这么点错的）。
        """
        if not markers or not dest_names:
            return None
        for marker in markers:
            near = self._card_text_near(marker, detail)
            if near is None:
                continue
            card_text, _pos = near
            if any(self._matches(card_text, name) for name in dest_names):
                log.info(
                    '选择同行区域：粉色标记有 %d 组，挑落在「%s」卡上的那组 (%d, %d)',
                    len(markers),
                    card_text,
                    marker.x,
                    marker.y,
                )
                return marker
        return None

    def _log_area_texts(self) -> None:
        """把「选择同行区域」这一页读到的文字和坐标打进日志，排查选错卡时用。"""
        try:
            detail = self._all_texts()
        except Exception as exc:
            log.warning('选择同行区域：读页面文字失败（%s）', exc)
            return
        items = [(text, pos) for text, pos in detail if 250 <= pos.y <= 1000]
        if not items:
            log.info('选择同行区域：这一页没读到任何文字')
            return
        log.info(
            '选择同行区域：这一页的文字（x,y 文字）：%s',
            '；'.join(f'({pos.x},{pos.y}){text}' for text, pos in items),
        )

    def _save_debug_area_shot(self, prefix: str) -> None:
        """把当前画面存一份到现场截图目录，方便对照「点卡前后」到底变没变。"""
        try:
            from ..const import APP_ID
            from ..screenshot import save_screenshot

            data_dir = Path(self.ctx.get_plugin_data_dir(APP_ID))
            path = save_screenshot(data_dir, self.last_screenshot, prefix)
            if path is not None:
                log.info('选择同行区域：调试图（%s）：%s', prefix, path)
        except Exception as exc:
            log.warning('选择同行区域：存调试图失败（%s）', exc)

    def _confirm_card_chosen(self, card_text: str | None, card_pos: Point | None = None) -> None:
        """点完卡片后把「心愿目的地」再读一遍，只记日志、不做判断。

        注意：这一行是这次约会的既定目的地，点别的卡不一定会跟着变，
        所以不能拿它来判断「有没有选上」（以前这么判，会把正确的点卡当成没点上）。
        """
        after = self._read_destination_text(self._all_texts())
        log.info(
            '选择同行区域：点了卡「%s」，心愿目的地现在是「%s」（这一行是既定目的地，仅供参考）',
            card_text or '',
            after or '没读到',
        )
        if after is not None:
            self.dest_place = after
        elif card_text is not None:
            self.dest_place = card_text

    def _read_destination_text(self, detail: list[tuple[str, Point]] | None = None) -> str | None:
        """从「心愿目的地：六分街玩具店「盒」」这行里把地点取出来；读不到返回 None。"""
        texts = self._all_texts() if detail is None else detail
        for text, _ in texts:
            cleaned = text.replace(' ', '')
            if self.TEXT_DESTINATION not in cleaned:
                continue
            for sep in ('：', ':'):
                if sep in cleaned:
                    tail = cleaned.split(sep, 1)[1].strip()
                    if self._is_place_like(tail):
                        return tail
        return None

    def _click_area_card(self, texts: list[tuple[str, Point]], card: str) -> bool:
        """按卡片上的文字点地点卡。

        先找完全一样的文字（「光映广场」和「光映广场HIA俱乐部」要分得开），
        再退回「包含」匹配；「心愿目的地」那一行写着同一个地名，不能点到它。
        """
        # 弹窗（是否与…一同前往…赴约同行）还盖在屏幕上时，点卡会点到弹窗按钮上，
        # 所以先认一下：有弹窗就先不点卡。
        if self._invite_dialog_visible():
            log.warning('选择同行区域：屏幕上有「是否与…一同前往…赴约同行」弹窗，先不点卡片')
            return False
        for text, pos in texts:
            if pos.y < 250 or pos.y > 900:
                continue
            if text.strip() == card:
                self.ctx.controller.click(pos)
                return True
        for text, pos in texts:
            if pos.y < 250 or pos.y > 900:
                continue
            if self.TEXT_DESTINATION in text:
                continue
            if card in text or text in card:
                self.ctx.controller.click(pos)
                return True
        return False

    def read_dest_place(self, anchor: Point) -> str | None:
        """从「心愿目的地: 光映广场HIA俱乐部」这行里取出地名；读不到返回 None。"""
        for text, pos in self._all_texts():
            cleaned = text.replace(' ', '')
            for sep in ('：', ':'):
                if self.TEXT_DESTINATION in cleaned and sep in cleaned:
                    tail = cleaned.split(sep, 1)[1].strip()
                    if self._is_place_like(tail):
                        return tail
            # 地名也可能被识别成同一行右侧的独立文字
            if pos.x <= anchor.x + 40 or abs(pos.y - anchor.y) > 40:
                continue
            if self._matches(text, self.TEXT_DESTINATION):
                continue
            if self._is_place_like(cleaned):
                return cleaned
        return None

    @staticmethod
    def _is_place_like(text: str) -> bool:
        """判断文字像不像地名：2-18 个字、至少含中文。

        地名里可能带英文（如「光映广场HIA俱乐部」），不能一见字母就丢掉，
        否则提示会退化成「请按 M 打开地图看约在哪」。
        """
        if not text or len(text) < 2 or len(text) > 18:
            return False
        return any('\u4e00' <= char <= '\u9fff' for char in text)

    # 下面这几个方法由宿主流程（邀约 / 同行）提供，本 mixin 只调用：
#   _all_texts() -> list[tuple[str, Point]]
#   _matches(text, keyword) -> bool
#   _has_text(texts, keyword) -> bool
#   _click_text(texts, keyword) -> bool
# 注意别在本类里写同名方法：MRO 上 mixin 在前面，会把宿主的实现盖掉。