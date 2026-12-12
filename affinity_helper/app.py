"""好感度助手应用：按运行模式监视好感度对话，或在手机里逐个邀约代理人。"""

from __future__ import annotations

import re
import time
from pathlib import Path

from one_dragon.base.config.notify_config import NotifyDetailMode
from one_dragon.base.geometry.point import Point
from one_dragon.base.operation.operation_base import OperationResult
from one_dragon.base.operation.operation_edge import node_from
from one_dragon.base.operation.operation_node import operation_node
from one_dragon.base.operation.operation_notify import NotifyTiming, node_notify
from one_dragon.base.operation.operation_round_result import OperationRoundResult
from one_dragon.utils.log_utils import get_log_file_path, log
from zzz_od.application.zzz_application import ZApplication

from . import const, screenshot
from .config import AffinityHelperConfig, PhoneModeEnum
from .operation.affinity_dialogue import (
    PHONE_BLANK_POINT,
    AffinityDecision,
    OptionClickGuard,
    OptionItem,
    classify_black_screen,
    clean_old_decisions,
    detect_agent,
    dialog_text_rect,
    find_agent_in_texts,
    has_dialog_text,
    has_phone_ui,
    log_decision,
    now_seconds,
    read_options,
    read_phone_latest_message,
    read_phone_reply_options,
)
from .operation.companion_end import (
    END_CONFIRM,
    classify_end_screen,
    find_text_pos,
)
from .operation.full_trust_check import FullTrustCheckOperation
from .operation.phone_companion import PhoneCompanionOperation
from .operation.phone_invite import PhoneInviteOperation
from .operation.story_mode import StoryModeMixin
from .screen_notice import FONT_LEVELS, OPACITY_LEVELS, configure_notice, hide_notice, warm_up_notice

REASON_MISSING_AREA = '画面配置缺少区域「{area}」，请在 screen_info 中补充「大世界 / {area}」'
REASON_TIMEOUT = (
    '等了 {seconds:.0f} 秒还没进入好感度对话（检查间隔 {interval:.1f} 秒）；'
    '请确认游戏在大世界、人已经走到代理人旁边，好感度对话也点开了'
)


class AffinityHelperApp(StoryModeMixin, ZApplication):
    """手动启动后按设置里的运行模式工作：默认监视对话，切换后跑手机邀约。"""

    MAX_BLACK_CLICKS = 12  # 黑屏连续点这么多次还没变化，就先停手，免得点空
    LOADING_STUCK_ROUNDS = 30  # 连续这么多轮都判成「加载动画」，就打一条醒目提示（多半是卡住了）
    BLACK_CLICK_INTERVAL = 0.35  # 两次黑屏点击之间至少隔这么久（原来 1 秒，用户嫌点得慢）
    DIALOG_AFTER_CLICK_SECONDS = 2.0  # 刚点过对话后这段时间内认不出字，默认还在对话里，继续点

    def __init__(self, ctx, config: AffinityHelperConfig) -> None:
        super().__init__(
            ctx,
            app_id=const.APP_ID,
            op_name=const.APP_NAME,
            need_check_game_win=True,
            run_record=None,
        )
        self.config: AffinityHelperConfig = config
        self._decision: AffinityDecision | None = None
        self._data_dir: Path | None = None
        self._dialog_started_at: float | None = None
        self._wait_anchor: float | None = None  # 「等对话」的计时起点，用于最长等待超时
        self._main_story_click_time: float = 0.0  # 剧情菜单点击后的动画保护起点
        self._option_guard = OptionClickGuard()  # 防重复点击、防同一选项卡死
        self._failed_node: str | None = None  # 出错的步骤名，手机邀约子流程会填更精确的名字
        self._last_visual_state: str = ''  # 上一轮看到的画面类型，只在变化时打日志
        self._story_rounds: int = 0  # 连续判定为剧情画面的轮数，用来兜底退出剧情接管
        self._skip_confirm_attempts: int = 0  # 同一个跳过确认框已经点了几次（超过上限就停手）
        self._last_op: object | None = None  # 最近执行的子流程，失败时要取它「失败那一轮」的截图
        self._black_clicks: int = 0  # 这轮黑屏连续点了几次
        self._loading_rounds: int = 0  # 连续判成「加载动画」的轮数（卡住提醒用）
        self._black_click_at: float = 0.0  # 上一次黑屏点击的时间，用来限速
        self._in_dialogue: bool = False  # 这一轮是否进过好感度对话（用来区分「聊完」和「没进」）
        self._off_dialogue_rounds: int = 0  # 离开对话后连续没对话的轮数
        self._dialog_clicked_at: float = 0.0  # 上一次点对话框的时间（点完之后画面会短暂认不出字）

    def handle_init(self) -> None:
        super().handle_init()
        # 先把提示条的外观（透明度/字号）按设置套上，后面弹提示就用这个样式
        configure_notice(
            opacity_percent=OPACITY_LEVELS[self.config.notice_opacity_level],
            font_size=FONT_LEVELS[self.config.notice_font_level],
            seconds=float(self.config.notice_seconds),
        )
        # 提前把提示窗建好（先藏着），这样第一条提示不会慢半拍（用户反馈「弹幕显示太慢」）。
        warm_up_notice()
        builtin_path = Path(__file__).parent / 'data' / 'affinity_rules.yml'
        self._data_dir = Path(self.ctx.get_plugin_data_dir(const.APP_ID))
        user_path = self._data_dir / 'affinity_rules.user.yml'
        self._decision = AffinityDecision(builtin_path, user_path)
        self._dialog_started_at = None
        self._wait_anchor = now_seconds()
        self._main_story_click_time = 0.0
        self._option_guard = OptionClickGuard()
        self._failed_node = None
        self._last_visual_state = ''
        self._story_rounds = 0
        self._skip_confirm_attempts = 0
        self._last_op = None
        self._black_clicks = 0
        self._black_click_at = 0.0
        self._phone_msg_click_at = 0.0
        self._phone_msg_blank_toggle = False
        self._loading_rounds = 0
        self._in_dialogue = False
        self._off_dialogue_rounds = 0
        self._dialog_clicked_at = 0.0
        # 上一轮如果停在某个地方，红字说明还留在屏幕上；这一轮刚开始先收掉，
        # 免得新旧提示混在一起。
        hide_notice()
        clean_old_decisions(self._data_dir)
        screenshot.prune_screenshots(self._data_dir)
        log.info(
            '好感度助手启动：模式=%s，剧情模式=%s，规则 %d 条，未知选项=%s，检查间隔=%.2fs，最长等待=%ss',
            self.config.run_mode,
            self.config.story_mode,
            len(self._decision.rules),
            self.config.default_option,
            self.config.check_interval,
            self.config.max_wait_seconds,
        )
        if self._decision.load_errors:
            for error in self._decision.load_errors:
                log.warning('好感度助手：规则表加载异常 %s', error)

    @operation_node(name='按模式运行', is_start_node=True)
    def run_by_mode(self) -> OperationRoundResult:
        """唯一入口：按运行模式分发到「对话监视」或「手机模式」。"""
        if self.config.run_mode == 'phone_invite':
            log.info('好感度助手：运行模式=手机模式')
            return self.round_success('to_phone')
        log.info('好感度助手：运行模式=好感度对话')
        return self.round_success('to_dialogue')

    def _dialogue_context_text(
        self, screen, agent: str, options: list[OptionItem],
    ) -> str:
        """读整屏文字，供「小黑受伤别摸摸」和「对话关键词」两类判断用。

        两种情况才多读一次 OCR，其余情况返回空串，避免每轮都多跑一遍全屏识别：
        1. 选项里真出现「摸摸」、且角色是小黑/猫（受伤避让）；
        2. 规则表里有「对话关键词」的规则、且它的选项正在屏幕上（关键词触发）。
        """
        need_hurt_check = (
            any('摸摸' in item.text for item in options)
            and any(name in agent for name in ('小黑', '猫'))
        )
        need_condition_check = (
            self._decision is not None and self._decision.needs_dialogue(agent, options)
        )
        if not need_hurt_check and not need_condition_check:
            return ''
        try:
            items = self.ctx.ocr_service.get_ocr_result_list(image=screen)
        except Exception as exc:
            log.warning('好感度助手：读取对话文字失败，这轮不做对话文字判断：%s', exc)
            return ''
        return ' '.join(str(getattr(item, 'data', '') or '') for item in items)

    @node_from(from_name='按模式运行', status='to_dialogue')
    @node_from(from_name='手机模式', status='to_dialogue')
    @node_from(from_name='监测好感度对话')
    @operation_node(name='监测好感度对话')
    def monitor_dialogue(self) -> OperationRoundResult:
        """节点每轮自动截屏：命中对话就选选项，未命中就等待或按超时结束。"""
        # 区域配置缺失会导致永远识别不到，必须当成明确错误，不能混进「未识别到对话」。
        for area_name in ('好感度标题', '好感度选项'):
            if self.ctx.screen_loader.get_area('大世界', area_name) is None:
                reason = REASON_MISSING_AREA.format(area=area_name)
                log.error('好感度助手停止：%s', reason)
                return self.round_fail(reason)

        screen = self.last_screenshot

        # 好感度对话优先：先认「大世界 / 好感度标题」，认出来就直接按对话逻辑走，
        # 不去点剧情按钮（好感度对话右上角也有「菜单」，抢了会选不到答案）。
        agent = detect_agent(self.ctx, screen)
        options = read_options(self.ctx, screen) if agent is not None else []
        in_dialogue = agent is not None

        # 不是好感度对话时，再按委托助手的判据看剧情：右上角「菜单/跳过/自动」任一出现。
        story = None if in_dialogue else self._find_story_button(screen)
        story_visible = story is not None
        story_result = self._handle_story_mode(screen, story, in_dialogue)
        if story_result is not None:
            return story_result
        # 剧情逻辑主动放弃接管（连续点跳过没进展），就按「不在剧情」往下走，
        # 保证跳完剧情还能继续按好感度答案选。
        story_visible = False
        state = '剧情' if story_visible else ('好感度对话' if agent is not None else '无对话')
        if state != self._last_visual_state:
            self._last_visual_state = state
            log.info('好感度助手：画面=%s%s', state, f'（{agent}）' if agent else '')

        if agent is None:
            return self._handle_off_dialogue(screen)

        # 首次识别到对话时开始计总等待时间；离开对话会重置。
        # 已经在对话里就不该再超时，把「等对话」的计时起点清掉。
        if self._dialog_started_at is None:
            self._dialog_started_at = now_seconds()
        self._wait_anchor = None
        self._black_clicks = 0
        self._in_dialogue = True
        self._off_dialogue_rounds = 0
        self._dialog_clicked_at = 0.0

        if not options:
            # 没有选项时点对话框确认键推进，等待后续画面出现选项。
            self.round_by_click_area('大世界', '对话框确认')
            return self.round_wait('好感度对话：等待选项出现', wait=self.config.check_interval)

        if self._decision is None:
            return self.round_wait('规则未初始化', wait=self.config.check_interval)
        chosen_index, rule_matched = self._decision.choose(
            agent,
            options,
            self.config.use_rule_table,
            self.config.default_option,
            self._dialogue_context_text(screen, agent, options),
        )
        if chosen_index < 0:
            return self.round_wait('没有可点击的选项', wait=self.config.check_interval)

        now = time.time()
        option_set = {item.text for item in options}
        chosen = options[chosen_index]

        # 刚点完的短时间内画面还没切换，再识别到同一批选项：原地再点一下即可。
        if self._option_guard.in_hold(now):
            self.ctx.controller.click(press_time=0.001)
            return self.round_wait('点击保护期：原地继续点击', wait=self.config.check_interval)

        # 同一选项在同一组文字里长时间没变化，说明点了没生效，跳过它换一个。
        if self._option_guard.is_stuck(now, chosen.text, option_set):
            log.info('好感度助手：选项「%s」长时间没反应，跳过换一个', chosen.text)
            self._option_guard.skip(chosen.text, now)
            alternatives = [
                idx for idx, item in enumerate(options)
                if item.text not in self._option_guard.skipped_options
            ]
            if alternatives:
                chosen_index = alternatives[0]
                chosen = options[chosen_index]

        self.ctx.controller.click(chosen.click_pos)
        self._option_guard.record(now, chosen.text, option_set)
        log_decision(
            self._data_dir,
            agent,
            options,
            chosen_index,
            rule_matched,
            self.config.log_decisions,
        )
        source = '规则' if rule_matched else '未知选项'
        log.info('好感度助手：%s 选项「%s」（%s）', agent, chosen.text, source)
        return self.round_wait(
            f'{agent}：{source}选中「{chosen.text}」',
            wait=self.config.check_interval,
        )

    @node_from(from_name='按模式运行', status='to_phone')
    @node_notify(when=NotifyTiming.CURRENT_SUCCESS, detail=True)
    @operation_node(name='手机模式')
    def phone_run(self) -> OperationRoundResult:
        """按设置里左右切换选中的那一边执行：手机邀约 或 密友同行，一次只跑一边。"""
        if self._decision is None:
            return self.round_fail('规则未初始化，无法运行手机模式')

        phone_mode = self.config.phone_mode
        do_invite = phone_mode == PhoneModeEnum.INVITE.value.value
        do_companion = phone_mode == PhoneModeEnum.COMPANION.value.value
        do_skip_full = bool(self.config.skip_full_trust_contacts)
        # 开了「手机橙色表情先判」就不再先跑一遍合作者扫描：邀约时看清橙色直接定，
        # 看不清的那几个再由下面补一趟只查这几人的扫描。
        do_prescan = do_skip_full and not self.config.phone_face_check
        if not do_invite and not do_companion:
            return self.round_fail(f'手机模式没选对（当前是「{phone_mode}」），请在设置里左右切换选一边')
        log.info(
            '好感度助手：手机模式选的是「%s」，这一轮只跑这一边',
            '手机邀约' if do_invite else '密友同行',
        )

        if do_skip_full and self.config.phone_face_check:
            log.info(
                '好感度助手：两个查满开关都开着——整场预扫描已跳过，只按手机卡片橙色表情现场判；'
                '看不清的人再单独去合作者页确认'
            )
        if do_invite and self.config.invite_target != 'all' and not self.config.invite_names.strip():
            log.warning('好感度助手：「邀请对象」选了指定角色，但名单是空的，这一轮按全部联系人处理')

        summaries: list[str] = []
        full_agents: set[str] = set()
        transported = False  # 这一轮里已经传送到录像店-房间：后面的子流程不再重复传送
        invited = 0  # 这一轮手机邀约真正约上的人数（约上 0 个就不切好感度对话）

        if do_prescan and (do_invite or do_companion):
            log.info('好感度助手：开始查满好感')
            op = FullTrustCheckOperation(self.ctx, self.config, full_agents)
            self._last_op = op
            result = op.execute()
            status = result.status or ('查满好感完成' if result.success else '查满好感失败')
            log.info('查满好感子流程结束：%s', status)
            if not result.success:
                current = op.current_node
                if current is not None and current.name:
                    self._failed_node = current.name
                return self.round_fail(status)
            transported = True
            summaries.append(status)

        if do_invite:
            if full_agents:
                log.info('好感度助手：开始手机邀约，已确认好感已满 %d 人（邀约时跳过）', len(full_agents))
            elif self.config.phone_face_check:
                log.info(
                    '好感度助手：开始手机邀约（这一轮没有预查名单：开了「邀约时先看手机橙色表情」，'
                    '按卡片表情现场判满不满，看清了就定、看不清再去合作者页查）'
                )
            else:
                log.info('好感度助手：开始手机邀约（这一轮没查出好感已满的人）')
            op = PhoneInviteOperation(
                self.ctx, self.config, self._decision, full_agents=full_agents,
                skip_first_transport=transported,
            )
            self._last_op = op
            result = op.execute()
            status = result.status or ('手机邀约完成' if result.success else '手机邀约失败')
            log.info('手机邀约子流程结束：%s', status)
            if not result.success:
                current = op.current_node
                if current is not None and current.name:
                    self._failed_node = current.name
                return self.round_fail(status)
            summaries.append(status)
            transported = True
            invited += int(getattr(op, 'success_count', 0) or 0)

            # 第一轮里「橙色表情看不清」的联系人：只查这几个人，再补一轮邀约。
            pending = set(op.pending_agents)
            if pending:
                # 「星辉比利」这类跟本体共用一条信赖度的异格角色，合作者页里只有本体那张卡，
                # 补查时换成本体名去点，不然会找不到人。
                targets = {op.trust_shared_key(name) for name in pending}
                # 异格角色（如 星辉比利）：合作者页只有本体卡，且卡片上的 4 个表情是本体自己的，
                # 不能代表异格角色满没满 → 让查满流程直接开「信赖奖励」看档位。
                force_popup = {
                    op.trust_shared_key(name) for name in pending
                    if op.is_shared_trust_agent(name)
                }
                log.info(
                    '好感度助手：%d 个联系人橙色表情看不清，去合作者页只查这几个人：%s',
                    len(pending), '、'.join(sorted(targets)),
                )
                op_check = FullTrustCheckOperation(
                    self.ctx, self.config, full_agents, only_agents=targets,
                    skip_first_transport=True, force_popup_agents=force_popup,
                )
                self._last_op = op_check
                result = op_check.execute()
                status = result.status or ('查满好感完成' if result.success else '查满好感失败')
                log.info('补查这几人的子流程结束：%s', status)
                if not result.success:
                    current = op_check.current_node
                    if current is not None and current.name:
                        self._failed_node = current.name
                    return self.round_fail(status)
                summaries.append(status)

                remain = {name for name in pending if not op._is_full_trust(name)}
                if remain:
                    log.info('好感度助手：补查完没满的有 %d 人，回头补邀约', len(remain))
                    op2 = PhoneInviteOperation(
                        self.ctx, self.config, self._decision,
                        full_agents=full_agents, only_agents=remain,
                        skip_first_transport=True,
                    )
                    self._last_op = op2
                    result = op2.execute()
                    status = result.status or ('补邀约完成' if result.success else '补邀约失败')
                    log.info('补邀约子流程结束：%s', status)
                    if not result.success:
                        current = op2.current_node
                        if current is not None and current.name:
                            self._failed_node = current.name
                        return self.round_fail(status)
                    summaries.append(status)
                    invited += int(getattr(op2, 'success_count', 0) or 0)

        # 用户 2026-12-12 定的：手机邀约这一整轮跑完，就切到「好感度对话」，
        # 不管这一轮约上了几个人（剩余邀约 0/3、一个都没约上也要切）——
        # 以前写成「约上 >0 才切」，结果 0 人就整轮结束，用户问「怎么没换」。
        if do_invite and not do_companion:
            self._in_dialogue = False
            self._off_dialogue_rounds = 0
            self._dialog_clicked_at = 0.0
            self._dialog_started_at = None
            self._wait_anchor = None
            self._black_clicks = 0
            self._loading_rounds = 0
            log.info(
                '好感度助手：这一轮手机邀约跑完了（约上 %d 人），接着切到好感度对话：'
                '你走过去找人聊，程序点选项，聊完自动收工',
                invited,
            )
            return self.round_success('to_dialogue')

        if do_companion:
            log.info('好感度助手：开始密友同行')
            op = PhoneCompanionOperation(
                self.ctx, self.config, self._decision,
                skip_first_transport=transported,
            )
            self._last_op = op
            result = op.execute()
            status = result.status or ('密友同行完成' if result.success else '密友同行失败')
            log.info('密友同行子流程结束：%s', status)
            if not result.success:
                current = op.current_node
                if current is not None and current.name:
                    self._failed_node = current.name
                return self.round_fail(status)
            summaries.append(status)

        summary = '；'.join(summaries) if summaries else '手机模式完成'
        return self.round_success(summary)

    def after_operation_done(self, result: OperationResult) -> None:
        """失败时存现场截图，写清停在哪一步/原因/图路径/日志路径，再推通知。"""
        # 不管成功失败，收尾都把屏幕上的置顶提示收掉，别让字一直挂在游戏上。
        hide_notice()
        shot_path = None
        if not result.success:
            # 停在哪一步：优先用子流程记录的节点；否则取框架当前节点。
            node_name = self._failed_node
            if not node_name:
                current = self.current_node
                if current is not None and current.name:
                    node_name = current.name
            node_name = node_name or '未知步骤'
            reason = str(result.status) if result.status is not None else '未知原因'
            # 失败原因可能带「；」后的细节，通知正文只取第一段。
            reason_short = re.split('[；;]', reason)[0]

            # 失败现场图：优先用子流程「失败那一轮」的画面。
            # 以前是停止时现拍一张，可用户点「暂停」到点结束之间画面会变（手机被关掉、
            # 人物传送走），存下来的是大世界空画面，反而把人带偏。
            try:
                if self._data_dir is not None:
                    failure_image = getattr(self._last_op, 'last_screenshot', None)
                    source = '失败那一轮'
                    if failure_image is None:
                        self.screenshot()
                        failure_image = self.last_screenshot
                        source = '收尾时补拍'
                    if failure_image is not None:
                        shot_path = screenshot.save_screenshot(self._data_dir, failure_image, node_name)
                        if shot_path is not None:
                            log.info('好感度助手：失败现场截图取自%s', source)
                    screenshot.log_screenshot(shot_path)
            except Exception:
                log.error('保存好感度助手失败现场截图时发生异常', exc_info=True)

            log.error('好感度助手停止：停在「%s」；原因：%s', node_name, reason)
            try:
                log.info('日志文件：%s', Path(get_log_file_path()).resolve())
            except OSError:
                log.info('日志文件：%s', get_log_file_path())
            self._push_failure_notice(node_name, reason_short, shot_path)

        super().after_operation_done(result)

    def _push_failure_notice(self, node_name: str, reason: str, shot_path: Path | None) -> None:
        """按节点通知设置推送失败摘要；手动点停止不推，跟贝果一致。"""
        if self.ctx.run_context.is_context_stop:
            return
        if not self.ctx.notify_config.enable_notify or not self.ctx.run_context.is_app_need_notify(self.app_id):
            return
        mode = self.ctx.notify_config.get_app_detail_mode(self.app_id)
        if mode == NotifyDetailMode.OFF.value.value:
            return
        lines = [
            f'好感度助手失败：停在「{node_name}」',
            f'原因：{reason}',
        ]
        if shot_path is not None:
            lines.append(f'现场截图：{shot_path}')
        lines.append(f'日志：{get_log_file_path()}')
        content = '\n'.join(lines)
        if mode == NotifyDetailMode.MERGE.value.value:
            self.ctx.run_context.notify_pool.add(content=content)
        else:
            self.ctx.push_service.push_async(title=self.ctx.notify_config.title, content=content)

    def _screen_text_list(self, screen) -> list[tuple[str, Point]]:
        """整屏读字，返回（文字, 中心点），只保留有字的段。"""
        try:
            items = self.ctx.ocr_service.get_ocr_result_list(image=screen)
        except Exception as exc:  # noqa: BLE001 - 读不到不该让整个流程停下
            log.warning('好感度助手：整屏读字失败（%s）', exc)
            return []
        result: list[tuple[str, Point]] = []
        for item in items:
            text = str(getattr(item, 'data', '') or '').strip()
            if not text:
                continue
            result.append((text, item.center))
        return result

    def _handle_companion_end(self, screen) -> OperationRoundResult | None:
        """认出「同行结束」那屏就处理掉；不是就返回 None。

        「是否结束与××的同行？」→ 点「确认」，这一轮同行结束（按聊完收工）。
        「退出同行」由玩家自己点：实测游戏里那一栏插件认不到，也不去乱点。

        这屏是暗底画面，会被当成「加载动画」干等到超时，所以必须放在
        判断黑屏/加载之前。
        """
        texts = self._screen_text_list(screen)
        stage = classify_end_screen(texts)
        if stage is None:
            return None
        pos = find_text_pos(texts, '确认')
        if pos is None:
            return self._handle_idle('同行结束：读到结束确认框但点不到「确认」，再等一帧')
        self.ctx.controller.click(pos, press_time=0.001)
        log.info('好感度助手：点了「确认」结束这次同行，这一轮到此为止')
        self._in_dialogue = False
        self._off_dialogue_rounds = 0
        self._dialog_clicked_at = 0.0
        self._dialog_started_at = None
        self._wait_anchor = None
        self._black_clicks = 0
        self._loading_rounds = 0
        return self.round_success('dialogue_done')

    def _click_phone_option(
        self, agent: str | None, options: list[OptionItem]
    ) -> OperationRoundResult:
        """手机聊天里读到了选项：交给同一个规则表选一个点掉。"""
        if self._decision is None:
            return self.round_wait('规则未初始化', wait=self.config.check_interval)
        chosen_index, rule_matched = self._decision.choose(
            agent,
            options,
            self.config.use_rule_table,
            self.config.default_option,
            '',
        )
        if chosen_index < 0:
            return self.round_wait('手机聊天：没有可点击的选项', wait=self.config.check_interval)
        now = time.time()
        chosen = options[chosen_index]
        option_set = {item.text for item in options}
        if self._option_guard.in_hold(now):
            return self.round_wait('手机聊天：刚点过，等画面变', wait=self.config.check_interval)
        self.ctx.controller.click(chosen.click_pos)
        self._option_guard.record(now, chosen.text, option_set)
        log_decision(
            self._data_dir,
            agent or '手机聊天',
            options,
            chosen_index,
            rule_matched,
            self.config.log_decisions,
        )
        source = '规则' if rule_matched else '未知选项'
        log.info('好感度助手：%s 选项「%s」（%s）', agent or '手机聊天', chosen.text, source)
        return self.round_wait(
            f'手机聊天里出现选项，点了「{chosen.text}」',
            wait=self.config.check_interval,
        )

    def _handle_off_dialogue(self, screen) -> OperationRoundResult:
        """没认出好感度对话时：黑屏过场点一下，加载动画只等，其它按空闲等待。

        黑屏和加载动画都是「暗画面」，区别在屏幕上有没有画东西：
        - 几乎全黑 → 是过场黑屏，点一下让它继续（限速 + 封顶，防止乱点）；
        - 暗但有成片亮内容（加载图标、进度条、文字）→ 是加载动画，等它自己过去；
        - 其它 → 原来的「等对话 / 超时」。
        """
        # 先认「同行结束」那两屏（「邀约同行/退出同行」→「是否结束与××的同行？」）。
        # 它们都是暗底画面，放到下面会被当成「加载动画」一直干等。
        end_result = self._handle_companion_end(screen)
        if end_result is not None:
            return end_result

        # 手机聊天里的选项也是要点的：手机界面的选项是白底长条（不是右侧白字），
        # 用 read_phone_reply_options 单独读，读到就按规则点，读不到才原地等。
        phone_texts = self._screen_text_list(screen)

        # 地图/任务追踪面板：界面底色暗、中间又有大段任务说明文字，会被下面的
        # 「黑屏过场点一下」和「点对话框继续」各点中一次，在地图上乱点（点中
        # 任务面板的「前往」就带出导航）。看到地图/任务面板的字就一律不点、只等。
        map_words = ('区域信息', '区域切换', '快捷导航', '停止追踪')
        if any(word in text for text in phone_texts for word in map_words):
            return self._handle_idle('画面是地图/任务追踪面板，先不点（等你关掉地图再继续）')

        if has_phone_ui(phone_texts):
            phone_options = read_phone_reply_options(self.ctx, screen)
            if phone_options:
                return self._click_phone_option(find_agent_in_texts(phone_texts), phone_options)
            # 没有选项面板时，点最新一条消息让对话继续（用户 2026-12-12 明确要求）。
            # 消息和空白处轮流点：只点消息会一直点在同一个气泡上，空白处那次用来让对话加速。
            # 只点消息气泡/空白，不当选项、不进规则表；0.9 秒内只点一次，避免连点把话跳过。
            latest = read_phone_latest_message(screen)
            now = now_seconds()
            if now - self._phone_msg_click_at >= 0.9:
                if latest is not None and not self._phone_msg_blank_toggle:
                    self.ctx.controller.click(latest)
                    self._phone_msg_click_at = now
                    self._phone_msg_blank_toggle = True
                    return self._handle_idle('好感度助手：手机聊天没有选项，点最新一条消息让对话继续')
                self.ctx.controller.click(PHONE_BLANK_POINT)
                self._phone_msg_click_at = now
                self._phone_msg_blank_toggle = False
                return self._handle_idle('好感度助手：手机聊天没有选项，点一下空白处加速对话')
            return self._handle_idle('好感度助手：手机聊天刚点过，等它往下走')

        kind = classify_black_screen(screen)
        now = now_seconds()
        if kind == 'black':
            self._loading_rounds = 0
            if self._black_clicks >= self.MAX_BLACK_CLICKS:
                return self._handle_idle(
                    f'黑屏已经点了 {self._black_clicks} 次还是这样，先不再点，等画面变化'
                )
            if now - self._black_click_at < self.BLACK_CLICK_INTERVAL:
                return self._handle_idle('黑屏过场：刚点过，等画面变化')
            height, width = screen.shape[0], screen.shape[1]
            self.ctx.controller.click(Point(width // 2, height // 2))
            self._black_click_at = now
            self._black_clicks += 1
            return self._handle_idle(f'黑屏过场：点一下屏幕让它继续（第 {self._black_clicks} 次）')
        if kind == 'loading':
            self._black_clicks = 0
            self._loading_rounds += 1
            if self._loading_rounds == self.LOADING_STUCK_ROUNDS:
                seconds = int(self._loading_rounds * max(self.config.check_interval, 0.5))
                log.warning(
                    '好感度助手：画面已经连续 %d 轮（约 %d 秒）都是「加载动画」，一直没变化，'
                    '很可能卡住了 —— 看看游戏是不是弹了别的窗口、或者网络断了',
                    self._loading_rounds,
                    seconds,
                )
            return self._handle_idle('画面是加载动画，等它播完（不点）')
        self._black_clicks = 0
        self._loading_rounds = 0

        # 剧情/无代理人时也可能弹出右侧选项（比如「你们想干什么？」「不许动手!」）。
        # 这种画面光点字幕是不动的，得先点选项——和委托助手「先点右侧选项」一个顺序。
        story_options = read_options(self.ctx, screen)
        if story_options:
            chosen = story_options[0]
            # 这里必须用 time.time()：选项防抖（OptionClickGuard）在正常对话分支里是按
            # time.time() 记时间的，而本函数的 now 是单调时钟 now_seconds()。两者相减是
            # 一个很大的负数，in_hold 永远为真 → 剧情选项每轮都在「原地再点」，永远不真正
            # 点选项、也永远不前进（2026-12-10 的「剧情选项：点击保护期」死循环）。
            now2 = time.time()
            if self._option_guard.in_hold(now2):
                self.ctx.controller.click(press_time=0.001)
                return self.round_wait('剧情选项：点击保护期，原地再点', wait=self.config.check_interval)
            if self._option_guard.is_stuck(now2, chosen.text, {item.text for item in story_options}):
                self._option_guard.skip(chosen.text, now2)
                rest = [item for item in story_options if item.text not in self._option_guard.skipped_options]
                if rest:
                    chosen = rest[0]
            self.ctx.controller.click(chosen.click_pos, press_time=0.001)
            self._option_guard.record(now2, chosen.text, {item.text for item in story_options})
            return self.round_wait(f'好感度助手：剧情里出现选项，点了「{chosen.text}」', wait=self.config.check_interval)

        # 底部有对话正文（字幕）就说明正处在对话里（多半是剧情对话：NPC 在说话、
        # 没有选项、右上角也没有跳过按钮）。这种画面原来只会干等，剧情一动不动；
        # 现在点一下对话框让它继续往下走。
        if has_dialog_text(self.ctx, screen):
            rect = dialog_text_rect(self.ctx)
            if rect is not None:
                self.ctx.controller.click(rect.center, press_time=0.001)
                self._dialog_clicked_at = now
                return self.round_wait(
                    '好感度助手：画面中间有对话正文，点一下对话框让它继续',
                    wait=self.config.check_interval,
                )

        # 委托助手的做法：刚点过对话、紧接着画面换成「……」或者短暂空白时，
        # 那几帧是认不出字的，但其实还在对话里。这段时间继续点（0.2 秒一次），
        # 别把它当成「聊完了」而提前收工。
        if self._dialog_clicked_at > 0 and now - self._dialog_clicked_at <= self.DIALOG_AFTER_CLICK_SECONDS:
            self.ctx.controller.click(press_time=0.001)
            return self.round_wait('好感度助手：对话后画面还没稳，再点一下继续', wait=0.2)

        # 用户 2026-12-12 定的：玩家可能传送到别的地方接着聊，画面短暂没有对话不能算聊完。
        # 这里**不自动结束**，一直等你回来接着聊、或你自己点停止；
        # 只有设置里「最长等待」不是 0 时才会按它超时报错（0 = 一直等）。
        if self._in_dialogue:
            if self._off_dialogue_rounds == 0:
                log.info('好感度助手：画面暂时没有对话，等你继续（不会自动结束）')
            self._off_dialogue_rounds += 1
            return self._handle_idle('好感度对话：等你继续（不会自动结束）')
        return self._handle_idle('好感度对话：还没进对话，等你靠近代理人')

    def _handle_idle(self, hint: str = '未识别到好感度对话，继续等待') -> OperationRoundResult:
        """未识别到对话：等待；超过配置的最长等待时间则结束，避免空挂。"""
        now = now_seconds()
        # 计时起点单独维护：原来每轮 idle 都把 _dialog_started_at 清成 None，
        # 于是「一直没出现对话」这种最该超时的情况反而永远等下去。
        if self._wait_anchor is None:
            self._wait_anchor = now
        limit = self.config.max_wait_seconds
        if 0 < limit <= now - self._wait_anchor:
            waited = now - self._wait_anchor
            reason = REASON_TIMEOUT.format(seconds=waited, interval=self.config.check_interval)
            log.info('好感度助手停止：%s', reason)
            return self.round_fail(reason)
        # 离开对话后重新开始计时，下一次进入对话仍可完整等待。
        if self._dialog_started_at is not None:
            self._dialog_started_at = None
        return self.round_wait(hint, wait=self.config.check_interval)
