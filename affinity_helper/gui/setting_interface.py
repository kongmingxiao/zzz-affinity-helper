"""好感度助手设置页：按运行模式切换，只显示当前模式用的设置。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from one_dragon.base.config.config_item import ConfigItem
from one_dragon.utils.log_utils import log
from one_dragon_qt.services.app_setting.app_setting_provider import GroupIdMixin
from one_dragon_qt.utils.config_utils import get_prop_adapter
from one_dragon_qt.widgets.setting_card.combo_box_setting_card import ComboBoxSettingCard
from one_dragon_qt.widgets.setting_card.expand_setting_card_group import ExpandSettingCardGroup
from one_dragon_qt.widgets.setting_card.push_setting_card import PushSettingCard
from one_dragon_qt.widgets.setting_card.setting_card_base import SettingCardBase
from one_dragon_qt.widgets.setting_card.slider_setting_card import SliderSettingCard
from one_dragon_qt.widgets.setting_card.spin_box_setting_card import (
    DoubleSpinBoxSettingCard,
    SpinBoxSettingCard,
)
from one_dragon_qt.widgets.setting_card.switch_setting_card import SwitchSettingCard
from one_dragon_qt.widgets.setting_card.text_setting_card import TextSettingCard
from one_dragon_qt.widgets.vertical_scroll_interface import VerticalScrollInterface
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import (
    CaptionLabel,
    CheckBox,
    FluentIcon,
    MessageBoxBase,
    SegmentedWidget,
    SettingCardGroup,
    SubtitleLabel,
)
from zzz_od.game_data.agent import AgentEnum

from ..config import (
    DefaultOptionEnum,
    InviteTargetEnum,
    InviteTimeSlotEnum,
    PhoneModeEnum,
    RunModeEnum,
    StoryModeEnum,
)
from ..const import APP_ID
from ..operation.meet_place import DESTINATION_AREAS
from ..screen_notice import FONT_LEVELS as SETTABLE_FONT_LEVELS
from ..screen_notice import OPACITY_LEVELS as SETTABLE_OPACITY_LEVELS
from ..screen_notice import configure_notice
from ..screen_notice import show_notice

# 手机模式左右切换的两边，以及切到这边时卡片上显示的说明
PHONE_MODE_TEXTS = {
    PhoneModeEnum.INVITE.value.value: '手机邀约',
    PhoneModeEnum.COMPANION.value.value: '密友同行',
}
PHONE_MODE_CONTENTS = {
    PhoneModeEnum.INVITE.value.value:
        '只跑手机邀约：逐个联系人发邀约，有的角色选时段加入日程（点「联系人」页签回来接着约下一个），'
        '有的角色点「开始邀约同行」去见面（你走过去、按 Y 退出后程序点确认）；只有剩 0/3 才关手机',
    PhoneModeEnum.COMPANION.value.value:
        '只跑密友同行：找带「密友同行」按钮的联系人，点「开始同行」后选地点出发；'
        '地点只做提示，走路交给你，到了自动选对话',
}

# 说明文字一行最多这么宽（和一条龙基础卡片一致），超出就加省略号
CONTENT_MAX_WIDTH = 500

# 有规则表的角色才可选；灰色项只作提示，不会写进名单
# 角色文件夹现在放在 plugin_data 里（插件升级不会覆盖用户改的内容），具体位置由 meet_place 决定


def all_character_folders() -> list[str]:
    """`data/characters` 下现有的角色文件夹名（含还没写规则的新角色）。"""
    from ..operation.meet_place import characters_dir

    folder = characters_dir()
    if not folder.is_dir():
        return []
    return sorted(path.name for path in folder.iterdir() if path.is_dir())


def extra_characters() -> list[str]:
    """自己新建、但不在一条龙角色表里的角色（下拉里要额外补上）。"""
    known = {agent.value.agent_name for agent in AgentEnum}
    return [name for name in all_character_folders() if name not in known]


def supported_characters() -> set[str]:
    """现在已经有内容（规则表里填了选项规则，或填了同行地点）的角色名。

    每次现扫，不在导入时定死：在「选项规则表」里给新角色加一条规则并保存后，
    「添加可选角色」下拉里对应那一项要立刻从灰色变可选。
    只建了文件夹、什么都没填的角色算「还没适配」，仍显示灰色。
    """
    from ..operation.meet_place import characters_dir, read_meet_places
    from .rule_table_dialog import read_rule_file

    folder = characters_dir()
    if not folder.is_dir():
        return set()
    result: set[str] = set()
    for path in folder.iterdir():
        if not path.is_dir():
            continue
        rules_file = path / 'rules.yml'
        if rules_file.is_file() and read_rule_file(rules_file):
            result.add(path.name)
            continue
        if read_meet_places(folder, path.name):
            result.add(path.name)
    return result

if TYPE_CHECKING:
    from zzz_od.context.zzz_context import ZContext

    from ..config import AffinityHelperConfig


class AffinityHelperSettingInterface(VerticalScrollInterface, GroupIdMixin):
    """独立应用的设置页；配置按当前账号和应用组即时保存。"""

    def __init__(self, ctx: ZContext, parent: QWidget | None = None) -> None:
        super().__init__(
            content_widget=None,
            object_name='affinity_helper_setting_interface',
            nav_text_cn='好感度助手设置',
            parent=parent,
        )
        self.ctx: ZContext = ctx
        self.config: AffinityHelperConfig | None = None
        self.run_mode_opt: ComboBoxSettingCard | None = None
        self.rule_table_opt: PushSettingCard | None = None
        self.use_rule_table_opt: SwitchSettingCard | None = None
        self.default_option_opt: ComboBoxSettingCard | None = None
        self.story_mode_opt: ComboBoxSettingCard | None = None
        self.check_interval_opt: DoubleSpinBoxSettingCard | None = None
        self.max_wait_seconds_opt: DoubleSpinBoxSettingCard | None = None
        self.log_decisions_opt: SwitchSettingCard | None = None
        self.phone_mode_opt: SettingCardBase | None = None
        self.phone_mode_segment: SegmentedWidget | None = None
        self.trust_check_opt: ExpandSettingCardGroup | None = None
        self.skip_full_trust_opt: SwitchSettingCard | None = None
        self.phone_face_check_opt: SwitchSettingCard | None = None
        self.meet_screen_hint_opt: SwitchSettingCard | None = None
        self.phone_check_interval_opt: DoubleSpinBoxSettingCard | None = None
        self.invite_target_opt: ComboBoxSettingCard | None = None
        self.invite_agent_pick_opt: ComboBoxSettingCard | None = None
        self.invite_names_opt: TextSettingCard | None = None
        self.destination_place_opt: PushSettingCard | None = None
        self.invite_max_attempts_opt: SpinBoxSettingCard | None = None
        self.companion_max_people_opt: SpinBoxSettingCard | None = None
        self.invite_full_trust_opt: SwitchSettingCard | None = None
        self.invite_time_slot_opt: PushSettingCard | None = None
        # 两块分组根据运行模式联动显示，避免一屏塞满所有卡片
        self._dialogue_group: SettingCardGroup | None = None
        self._phone_group: SettingCardGroup | None = None

    def get_content_widget(self) -> QWidget:
        widget = QWidget(self)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        layout.addWidget(SubtitleLabel('好感度助手', widget))
        layout.addWidget(CaptionLabel(
            '切换「运行模式」后，下面只显示当前模式用的设置。', widget
        ))

        # 运行模式永远显示，是两块设置的切换开关
        self.run_mode_opt = ComboBoxSettingCard(
            icon=FluentIcon.PLAY,
            title='运行模式',
            content='默认好感度对话；手机模式会按开关执行查满好感/邀约/密友同行，需先传送到录像店',
            options_enum=RunModeEnum,
            parent=widget,
        )
        layout.addWidget(self.run_mode_opt)

        # 规则表入口：不跟运行模式切换，两种模式都会用到同一份标准答案
        self.rule_table_opt = PushSettingCard(
            icon=FluentIcon.DOCUMENT,
            title='选项规则表',
            text='打开',
            content='按角色查看/增删「出现哪些选项时点哪个」的标准答案和任务地点，保存后直接写回这个角色文件夹里的规则文件',
            parent=widget,
        )
        self.rule_table_opt.clicked.connect(self._on_rule_table_clicked)
        layout.addWidget(self.rule_table_opt)

        # 好感度对话分组
        dialogue_group = SettingCardGroup('好感度对话')
        self.use_rule_table_opt = SwitchSettingCard(
            icon=FluentIcon.CHAT,
            title='使用规则表',
            content='关闭后一律按「未知选项」点击',
        )
        dialogue_group.addSettingCard(self.use_rule_table_opt)

        self.default_option_opt = ComboBoxSettingCard(
            icon=FluentIcon.ACCEPT,
            title='未知选项',
            content='没有规则命中时点击的选项；手机邀约对话也用它',
            options_enum=DefaultOptionEnum,
        )
        dialogue_group.addSettingCard(self.default_option_opt)

        self.story_mode_opt = ComboBoxSettingCard(
            icon=FluentIcon.CHAT,
            title='剧情模式',
            content='判据和委托助手一样：游戏右上角出现「菜单」「跳过」「自动」任意一个就算剧情；'
                    '认出好感度对话时不判剧情。自动点击=完全不插手剧情；等剧情自动播放=只把自动播放打开；'
                    '跳过剧情=点「跳过」和确认框，跳完回到好感度对话继续按规则表选答案',
            options_enum=StoryModeEnum,
        )
        dialogue_group.addSettingCard(self.story_mode_opt)

        self.check_interval_opt = DoubleSpinBoxSettingCard(
            icon=FluentIcon.DATE_TIME,
            title='检测间隔(秒)',
            content='每轮画面检测的等待时间',
            step=0.1,
            minimum=0.1,
            maximum=10.0,
        )
        dialogue_group.addSettingCard(self.check_interval_opt)

        self.max_wait_seconds_opt = DoubleSpinBoxSettingCard(
            icon=FluentIcon.DATE_TIME,
            title='最长等待(秒)',
            content='0 表示不限制；等待超时后自动结束，避免空挂',
            step=10.0,
            minimum=0.0,
            maximum=100000.0,
        )
        dialogue_group.addSettingCard(self.max_wait_seconds_opt)

        self.log_decisions_opt = SwitchSettingCard(
            icon=FluentIcon.SAVE,
            title='记录决策',
            content='把每次选择写入插件数据目录的 decisions.log',
        )
        dialogue_group.addSettingCard(self.log_decisions_opt)
        layout.addWidget(dialogue_group)
        self._dialogue_group = dialogue_group

        # 手机邀约分组
        phone_group = SettingCardGroup('手机模式')
        self.invite_target_opt = ComboBoxSettingCard(
            icon=FluentIcon.PEOPLE,
            title='邀约对象',
            content='所有联系人从上到下，或只邀约指定角色',
            options_enum=InviteTargetEnum,
        )
        phone_group.addSettingCard(self.invite_target_opt)

        # 手机模式：左右切换，一次只跑选中的那一边（不会再两边连着跑）
        self.phone_mode_opt = SettingCardBase(
            icon=FluentIcon.PHONE,
            title='手机模式',
            content=PHONE_MODE_CONTENTS[PhoneModeEnum.INVITE.value.value],
        )
        self.phone_mode_segment = SegmentedWidget(self.phone_mode_opt)
        for mode, text in PHONE_MODE_TEXTS.items():
            # 分段控件的 onClick 接的是 itemClicked(Signal(bool))，点击时会带一个 True；
            # 写成 lambda m=mode 会被 True 顶掉 m，这里把信号实参单独收下丢掉。
            self.phone_mode_segment.addItem(
                mode, text, onClick=lambda _checked=False, m=mode: self._on_phone_mode_changed(m)
            )
        self.phone_mode_opt.hBoxLayout.addWidget(self.phone_mode_segment, 0, Qt.AlignRight)
        self.phone_mode_opt.hBoxLayout.addSpacing(16)
        phone_group.addSettingCard(self.phone_mode_opt)

        # 可展开卡片：点右边的 ▾ 才展开，下面两个开关属于同一套
        self.trust_check_opt = ExpandSettingCardGroup(
            icon=FluentIcon.ACCEPT,
            title='先查满好感再邀约',
            content='展开后是这一套的两个开关：上面「先查满好感再邀约」会先去合作者逐个角色看 4 个表情'
                    '（读不准再看信赖奖励弹窗）；下面「邀约时先看手机橙色表情」打开后，就先看手机卡片表情——'
                    '看清了直接定（橙=满，跳过），看不清才去合作者看 4 个表情、还看不清再看信赖奖励，查完回来接着邀约',
            content_wrap=True,
        )
        self.skip_full_trust_opt = SwitchSettingCard(
            icon=FluentIcon.ACCEPT,
            title='先查满好感再邀约',
            content='打开后，手机模式先跑一趟合作者查满好感；关掉就不先查',
        )
        self.trust_check_opt.addSettingCard(self.skip_full_trust_opt)
        self.phone_face_check_opt = SwitchSettingCard(
            icon=FluentIcon.PEOPLE,
            title='邀约时先看手机橙色表情',
            content='打开后，邀约点进联系人先看卡片表情：橙=满直接跳过；看不清再去合作者看 4 个表情和信赖奖励',
        )
        self.trust_check_opt.addSettingCard(self.phone_face_check_opt)
        phone_group.addSettingCard(self.trust_check_opt)

        self.meet_screen_hint_opt = SwitchSettingCard(
            icon=FluentIcon.MESSAGE,
            title='密友同行：在屏幕上提示地点',
            content='只在密友同行里用：点完「开始同行/出发」会在游戏画面最上层显示「走到哪、跟谁对话」，你自己走过去，对话一出现提示自动收起；浮窗不挡鼠标，游戏里看不到或嫌挡时可关掉。手机邀约用不到这个设置',
        )
        phone_group.addSettingCard(self.meet_screen_hint_opt)

        self.phone_check_interval_opt = DoubleSpinBoxSettingCard(
            icon=FluentIcon.DATE_TIME,
            title='手机模式：检查间隔(秒)',
            content='手机邀约/密友同行每步的等待时间（默认 0.5 秒）；调小跑得快，太小可能点空',
            step=0.1,
            minimum=0.1,
            maximum=3.0,
        )
        phone_group.addSettingCard(self.phone_check_interval_opt)

        # 屏幕上那行提示（弹幕）的外观 + 停留时间：两条滑条 + 一个数字框，改完即生效
        self.notice_group = ExpandSettingCardGroup(
            icon=FluentIcon.FONT,
            title='弹幕提示',
            content='展开后是：透明度（滑条，越往左越透明）、字号（滑条，越往右字越大）、'
                    '提示时间（秒，自己填，默认 300 秒 = 5 分钟，到点自己消失）。'
                    '改完就生效，下次弹提示按新样式显示，不用重开',
            content_wrap=True,
        )
        self.notice_opacity_opt = SliderSettingCard(
            icon=FluentIcon.MESSAGE,
            title='提示透明度',
            content='越往左越透明，100% 是不透明',
            levels=len(SETTABLE_OPACITY_LEVELS),
            level_names=[f'{value}%' for value in SETTABLE_OPACITY_LEVELS],
        )
        self.notice_group.addSettingCard(self.notice_opacity_opt)
        self.notice_font_opt = SliderSettingCard(
            icon=FluentIcon.FONT,
            title='提示字号',
            content='越往右字越大',
            levels=len(SETTABLE_FONT_LEVELS),
            level_names=[str(value) for value in SETTABLE_FONT_LEVELS],
        )
        self.notice_group.addSettingCard(self.notice_font_opt)
        self.notice_seconds_opt = SpinBoxSettingCard(
            icon=FluentIcon.STOP_WATCH,
            title='提示时间（秒）',
            content='自己填多少秒，到点自己消失；默认 300 秒（5 分钟），最大 3600 秒',
            step=5,
            minimum=1,
            maximum=3600,
        )
        self.notice_group.addSettingCard(self.notice_seconds_opt)
        phone_group.addSettingCard(self.notice_group)

        # 角色下拉：选中后把名字追加到下面的「指定角色」输入框，也可以自己写名字
        # 有攻略表适配的角色正常可选，其余置灰；灰色项仍可在下方输入框手动写名字
        agent_options = [ConfigItem('选择角色后追加…', value='')]
        # 手机邀约只能约 AgentEnum 里的联系人。小黑虽有攻略规则、但只能在世界里当面邀约，
        # 手机里没有这个联系人，因此不放进手机邀约的下拉。
        agent_options.extend(ConfigItem(agent.value.agent_name) for agent in AgentEnum)
        # 自己在「选项规则表」文件夹里新建的角色（一条龙角色表里还没有的）也补进来
        agent_options.extend(ConfigItem(name) for name in extra_characters())
        self.invite_agent_pick_opt = ComboBoxSettingCard(
            icon=FluentIcon.PEOPLE,
            title='添加可选角色',
            content='选一个角色追加到名单；灰色=规则表里还没填规则，仍可在下方手动写名字',
            options_list=agent_options,
        )
        supported = supported_characters()
        for idx, item in enumerate(agent_options):
            # 第 0 项是占位提示，不置灰；其余按「现在有没有 rules.yml」决定
            if idx > 0 and item.value not in supported:
                self.invite_agent_pick_opt.combo_box.setItemEnabled(idx, False)
        self.invite_agent_pick_opt.value_changed.connect(self._on_agent_picked)
        phone_group.addSettingCard(self.invite_agent_pick_opt)

        self.invite_names_opt = TextSettingCard(
            icon=FluentIcon.PEOPLE,
            title='指定角色',
            content='选「指定角色」时生效，多个名字用逗号分隔；可下拉选角色，也可自己写名字',
            input_placeholder='例如：安比, 妮可, 柳',
        )
        phone_group.addSettingCard(self.invite_names_opt)
        self.invite_names_opt.line_edit.editingFinished.connect(self._refresh_destination_summary)

        # 选择目的地：按「指定角色」里的角色分别勾地区，勾好按顺序一个个做。
        self.destination_place_opt = PushSettingCard(
            icon=FluentIcon.PIN,
            title='选择目的地',
            content='按上面「指定角色」里的角色分别勾地区（可以各勾多个），勾好按顺序一个个做；'
                    '不勾就照旧看游戏里的粉色标记和「心愿目的地」',
            text='选择地区…',
        )
        self.destination_place_opt.clicked.connect(self._on_pick_destinations)
        phone_group.addSettingCard(self.destination_place_opt)

        self.invite_max_attempts_opt = SpinBoxSettingCard(
            icon=FluentIcon.PLAY,
            title='尝试邀约次数',
            content='手机邀约：一天最多向几个角色发出邀请；点进去没约成也算一次，到上限就收工',
            step=1,
            minimum=1,
            maximum=99,
        )
        phone_group.addSettingCard(self.invite_max_attempts_opt)

        self.companion_max_people_opt = SpinBoxSettingCard(
            icon=FluentIcon.PEOPLE,
            title='同行最多做几个人',
            content='密友同行：这一轮最多做完几个人（一个角色勾了多个地区也只算 1 个人），到上限就收工',
            step=1,
            minimum=1,
            maximum=99,
        )
        phone_group.addSettingCard(self.companion_max_people_opt)

        self.invite_full_trust_opt = SwitchSettingCard(
            icon=FluentIcon.CHAT,
            title='信赖满后继续邀约',
            content='关闭=信赖满弹窗点取消换人；开启=点确认继续（不再涨信赖，但流程能走完）',
        )
        phone_group.addSettingCard(self.invite_full_trust_opt)

        self.invite_time_slot_opt = PushSettingCard(
            icon=FluentIcon.DATE_TIME,
            title='邀约时段',
            content='',
            text='选择时段…',
        )
        self.invite_time_slot_opt.clicked.connect(self._on_pick_slots)
        self._refresh_slot_content()
        phone_group.addSettingCard(self.invite_time_slot_opt)
        layout.addWidget(phone_group)
        self._phone_group = phone_group

        # 运行模式变化时切换显示哪一块设置
        self.run_mode_opt.value_changed.connect(self._on_run_mode_changed)
        # 邀约对象变化时决定「指定角色」那两张卡片是否可用
        self.invite_target_opt.value_changed.connect(self._on_invite_target_changed)
        self._elide_long_contents()
        layout.addStretch(1)
        return widget

    def _elide_long_contents(self) -> None:
        """把长说明统一成「省略号 + 鼠标悬停看全文」。

        一条龙的基础卡片说明只有一行、最宽 500 像素，窗口窄一点或文字长一点就会被
        直接切掉（有的卡片连省略号都没有）。这里先记下每个说明标签的完整文字，等
        布局算完再用实际宽度算省略号（`elidedText`），并把全文挂到标签和卡片本体上，
        鼠标移过去就能看到完整内容；窗口宽度变化时重新算一次。

        可展开卡片（`ExpandSettingCardGroup`）内部还装着子卡片，只改说明文字、不压
        卡片高度，免得把子卡片裁掉。
        """
        cards: list[QWidget] = []
        for label in self.findChildren(QLabel):
            if label.objectName() != 'contentLabel':
                continue
            card = label.parentWidget()
            # 被省略号裁过的标签：全文在 toolTip 里；被硬切掉的标签：text() 本身就是全文
            full_text: str = label.toolTip() or label.text()
            if not full_text:
                continue
            label.setProperty('full_text', full_text)
            label.setWordWrap(False)
            label.setMaximumWidth(CONTENT_MAX_WIDTH)
            label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            set_content = getattr(card, 'setContent', None)
            if callable(set_content):
                set_content(full_text)
            if card is not None:
                cards.append(card)
        for card in cards:
            if not isinstance(card, ExpandSettingCardGroup):
                card.setFixedHeight(50)
            card.setProperty('elide_card', True)
            card.installEventFilter(self)
        # 布局还没算完时卡片宽度是 100，等事件循环跑两轮再算
        QTimer.singleShot(0, self._apply_content_elide)
        QTimer.singleShot(150, self._apply_content_elide)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """窗口宽度变化时重新算省略号。"""
        if event.type() == QEvent.Type.Resize and watched.property('elide_card'):
            self._apply_content_elide()
        return super().eventFilter(watched, event)

    def _apply_content_elide(self) -> None:
        """按卡片实际宽度给说明文字加省略号，并把全文挂到 toolTip 上。"""
        for label in self.findChildren(QLabel):
            if label.objectName() != 'contentLabel':
                continue
            full_text = label.property('full_text')
            if not full_text:
                continue
            card = label.parentWidget()
            if card is None:
                continue
            # 卡片左侧是图标 + 间距 + 边距，大约占 100 像素；没有图标的卡片少占一些
            chrome = 100 if getattr(card, 'iconLabel', None) is not None else 40
            available = card.width() - chrome
            if available < 120:
                continue
            available = min(available, CONTENT_MAX_WIDTH)
            label.setFixedWidth(available)
            font_metrics = label.fontMetrics()
            elided_text = font_metrics.elidedText(
                full_text, Qt.TextElideMode.ElideRight, available
            )
            if label.text() != elided_text:
                label.setText(elided_text)
            if elided_text != full_text:
                label.setToolTip(full_text)
                card.setToolTip(full_text)
            else:
                label.setToolTip('')
                card.setToolTip('')

    def on_interface_shown(self) -> None:
        super().on_interface_shown()
        self.init_config()

    def init_config(self) -> None:
        self.config = self.ctx.run_context.get_config(
            app_id=APP_ID,
            instance_idx=self.ctx.current_instance_idx,
            group_id=self.group_id,
        )
        cards = [
            (self.run_mode_opt, 'run_mode'),
            (self.use_rule_table_opt, 'use_rule_table'),
            (self.default_option_opt, 'default_option'),
            (self.story_mode_opt, 'story_mode'),
            (self.check_interval_opt, 'check_interval'),
            (self.max_wait_seconds_opt, 'max_wait_seconds'),
            (self.log_decisions_opt, 'log_decisions'),
            (self.skip_full_trust_opt, 'skip_full_trust_contacts'),
            (self.phone_face_check_opt, 'phone_face_check'),
            (self.meet_screen_hint_opt, 'meet_screen_hint'),
            (self.phone_check_interval_opt, 'phone_check_interval'),
            (self.notice_opacity_opt, 'notice_opacity_level'),
            (self.notice_font_opt, 'notice_font_level'),
            (self.notice_seconds_opt, 'notice_seconds'),
            (self.invite_target_opt, 'invite_target'),
            (self.invite_names_opt, 'invite_names'),
            (self.invite_max_attempts_opt, 'invite_max_attempts'),
            (self.companion_max_people_opt, 'companion_max_people'),
            (self.invite_full_trust_opt, 'invite_full_trust'),
        ]
        for card, prop in cards:
            assert card is not None
            card.init_with_adapter(get_prop_adapter(self.config, prop))

        # 弹幕外观：拖动滑条就立刻按新样式显示（下次弹提示即可见）
        # 只在第一次绑，避免每次打开设置页都再连一次（连多次会一次拖动触发好几遍）。
        if not getattr(self, '_notice_style_bound', False):
            self.notice_opacity_opt.value_changed.connect(self._apply_notice_style)
            self.notice_font_opt.value_changed.connect(self._apply_notice_style)
            self.notice_seconds_opt.value_changed.connect(self._apply_notice_style)
            self._notice_style_bound = True
        self._apply_notice_style(preview=False)

        # 查满好感那张可展开卡里的两个开关已按普通卡片绑好配置，这里不再单独处理。

        # 手机模式左右切换：按存好的 phone_mode 摆到对应那一边（老配置会在这里自动迁移过来）
        self._apply_phone_mode(self.config.phone_mode)

        # 角色下拉只是辅助工具，不绑定配置；每次显示时回到「选择角色后追加…」
        if self.invite_agent_pick_opt is not None:
            self.invite_agent_pick_opt.setValue('', emit_signal=False)

        # 打开设置页时按当前模式同步显示。
        # 卡片的值是 init_with_adapter 用 QTimer.singleShot(0, ...) 异步套进来的，
        # 而且套值时屏蔽了信号：这里若立刻读 getValue()，读到的永远是下拉框默认的
        # 「好感度对话」，页面就会一直停在对话那一组（存储是手机模式时也对不上）。
        # 所以推迟到事件循环之后再同步，另加一次延时兜底。
        QTimer.singleShot(0, self._sync_loaded_visibility)
        QTimer.singleShot(150, self._sync_loaded_visibility)
        QTimer.singleShot(400, self._sync_loaded_visibility)

        # 配置读进来之后，把「邀约时段」「选择目的地」两句说明按真实值刷新一遍
        # （第一次排版时 config 还是 None，那时只能先写占位文字）。
        self._refresh_slot_content()
        self._refresh_destination_summary()

    def _on_run_mode_changed(self, index: int, value: object) -> None:
        """运行模式变化：显示对应那一块设置。"""
        self._sync_mode_visibility(value)

    def _apply_phone_mode(self, mode: str) -> None:
        """把左右切换摆到指定那一边，并把卡片说明换成那一边的介绍。"""
        mode = mode if mode in PHONE_MODE_CONTENTS else PhoneModeEnum.INVITE.value.value
        if self.phone_mode_segment is not None:
            self.phone_mode_segment.setCurrentItem(mode)
        if self.phone_mode_opt is None:
            return
        text = PHONE_MODE_CONTENTS[mode]
        self.phone_mode_opt.setContent(text)
        # 设置页统一按标签上的「全文」重算省略号（_apply_content_elide）；
        # 切换时不同步这个「全文」，一重排就会退回上一次的说明文字。
        label = getattr(self.phone_mode_opt, 'contentLabel', None)
        if label is not None:
            label.setProperty('full_text', text)
            label.setToolTip(text)
        self.phone_mode_opt.setToolTip(text)
        QTimer.singleShot(0, self._apply_content_elide)

    def _on_phone_mode_changed(self, mode: str) -> None:
        """点了左边或右边：记住选择，换成那一边的介绍。"""
        if not isinstance(mode, str) or mode not in PHONE_MODE_CONTENTS:
            log.warning('好感度助手：手机模式收到不认识的值 %r，忽略这次切换', mode)
            return
        if self.config is not None:
            self.config.phone_mode = mode
        self._apply_phone_mode(mode)

    def _apply_notice_style(self, *_args, preview: bool = True) -> None:
        """按设置页当前档位，把透明度和字号立刻套到屏幕上那行提示（下次弹提示就按新样式）。"""
        if self.config is None:
            return
        opacity_level = self.config.notice_opacity_level
        font_level = self.config.notice_font_level
        configure_notice(
            opacity_percent=SETTABLE_OPACITY_LEVELS[opacity_level],
            font_size=SETTABLE_FONT_LEVELS[font_level],
            seconds=float(self.config.notice_seconds),
        )
        if not preview:
            return
        # 拖动滑条时弹一条样例提示，让人当场就看到大小和透明度（6 秒后自己消失）。
        # 用单次定时器压一下，避免拖动过程中一路狂弹。
        timer = getattr(self, '_notice_preview_timer', None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._show_notice_preview)
            self._notice_preview_timer = timer
        timer.start(350)

    def _show_notice_preview(self) -> None:
        """在屏幕上方弹一条样例提示，用来预览透明度和字号的效果。

        样例固定只显示 3 秒（方便连着调）；「提示时间（秒）」里填的那个数字
        是真正玩游戏时提示停留多久，两者是分开的。
        """
        show_notice(
            '这是提示的样子：请走到「光映广场」的「HIA俱乐部」，跟 安比 对话',
            seconds=3.0,
        )

    def _sync_mode_visibility(self, value: object) -> None:
        """按运行模式只显示对应那一块设置。"""
        is_dialogue = value == 'dialogue'
        is_phone = value == 'phone_invite'
        if self._dialogue_group is not None:
            self._dialogue_group.setVisible(is_dialogue)
        if self._phone_group is not None:
            self._phone_group.setVisible(is_phone)

    def _sync_loaded_visibility(self) -> None:
        """按配置文件里的运行模式刷新一次显示，别依赖卡片异步套进来的值。

        init_with_adapter 是异步套值且屏蔽信号的，页面刚打开时卡片可能还是默认的
        第一项（好感度对话）；所以这里直接读 self.config.run_mode 这个真值，顺手把
        卡片摆正（屏蔽信号，免得把默认值又写回配置）。
        """
        mode = None
        if self.config is not None:
            mode = self.config.run_mode
        if mode and self.run_mode_opt is not None:
            if self.run_mode_opt.getValue() != mode:
                self.run_mode_opt.setValue(mode, emit_signal=False)
        if mode is None and self.run_mode_opt is not None:
            mode = self.run_mode_opt.getValue()
        self._sync_mode_visibility(mode)
        if self.invite_target_opt is not None:
            self._sync_invite_names_enabled(self.invite_target_opt.getValue())
        # 每次打开设置页都按当前 data/characters 重建角色下拉：
        # 用户在文件夹里手动新建的角色，不用重启程序、只要重进这一页就能选到。
        QTimer.singleShot(0, self._refresh_agent_options_enabled)

    def showEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt 重写
        """切回这一页（含插件退出再进来）时，按配置重新同步一次显示和角色下拉。

        以前这里只刷新角色下拉，所以「运行模式」会一直停在默认那一组。
        """
        super().showEvent(event)
        QTimer.singleShot(0, self._sync_loaded_visibility)
        QTimer.singleShot(250, self._sync_loaded_visibility)

    def _on_invite_target_changed(self, index: int, value: object) -> None:
        """邀约对象变化：只有选「指定角色」时才启用名单相关卡片。"""
        self._sync_invite_names_enabled(value)

    def _sync_invite_names_enabled(self, value: object) -> None:
        """不是「指定角色」时，把角色下拉、名单输入框和「选择目的地」一起置灰（灰了就点不动）。"""
        enabled = value == 'custom'
        for card in (self.invite_agent_pick_opt, self.invite_names_opt, self.destination_place_opt):
            if card is not None:
                card.setEnabled(enabled)
        if self.destination_place_opt is not None:
            if enabled:
                self.destination_place_opt.setContent(
                    '按上面「指定角色」里的角色分别勾地区（可以各勾多个），勾好按顺序一个个做；'
                    '不勾就照旧看游戏里的粉色标记和「心愿目的地」'
                )
            else:
                self.destination_place_opt.setContent(
                    '要先在上面把「邀约对象」选成「指定角色」，这里才能设置'
                )
                try:
                    self.destination_place_opt.setToolTip('')
                except Exception:
                    pass
        if enabled:
            try:
                self._refresh_destination_summary()
            except Exception:
                log.warning('刷新「选择目的地」摘要失败', exc_info=True)

    def _on_rule_table_clicked(self) -> None:
        """打开「选项规则表」弹窗；保存逻辑在弹窗里，关掉后要刷新「添加可选角色」的灰/可选。"""
        from ..operation.meet_place import characters_dir
        from .rule_table_dialog import RuleTableDialog

        dialog = RuleTableDialog(characters_dir(), self.window())
        dialog.exec()
        self._refresh_agent_options_enabled()

    def _refresh_agent_options_enabled(self) -> None:
        """按最新的 data/characters 目录，重建「添加可选角色」下拉并决定哪些项可选。

        重建而不是只改灰/可选：用户在规则表里新建的角色原来根本不在下拉里，
        只在老选项上改颜色是补不出这一项的。
        """
        if self.invite_agent_pick_opt is None:
            return
        card = self.invite_agent_pick_opt
        current = card.combo_box.currentData()
        options = [ConfigItem('选择角色后追加…', value='')]
        options.extend(ConfigItem(agent.value.agent_name) for agent in AgentEnum)
        options.extend(ConfigItem(name) for name in extra_characters())
        supported = supported_characters()
        card.set_options_by_list(options)
        combo = card.combo_box
        for idx in range(combo.count()):
            if idx == 0:  # 第 0 项是「选择角色后追加…」占位
                continue
            combo.setItemEnabled(idx, str(combo.itemData(idx)) in supported)
        if current:
            card.setValue(current, emit_signal=False)

    def _on_agent_picked(self, index: int, value: object) -> None:
        """把下拉选中的角色名追加到「指定角色」，不重复添加。"""
        if self.invite_names_opt is None or not isinstance(value, str) or not value:
            return
        current = self.invite_names_opt.getValue() or ''
        names = [item.strip() for item in current.replace('，', ',').replace('\n', ',').split(',')]
        names = [item for item in names if item]
        if value in names:
            return
        names.append(value)
        joined = ', '.join(names)
        self.invite_names_opt.setValue(joined)
        self.invite_names_opt.line_edit.editingFinished.emit()

    def _destination_dir(self):
        """目的地配置所在的 characters 文件夹（读/写 destinations.yml 用）。"""
        from ..operation.meet_place import characters_dir
        return characters_dir()

    def _invite_name_list(self) -> list[str]:
        """把「指定角色」那一格拆成角色名列表（逗号/顿号/分号/换行都认）。"""
        if self.invite_names_opt is None:
            return []
        text = self.invite_names_opt.getValue() or ''
        if not isinstance(text, str):
            return []
        names: list[str] = []
        for piece in re.split(r'[,，、;；\n\r]+', text):
            name = piece.strip()
            if name and name not in names:
                names.append(name)
        return names

    def _refresh_slot_content(self) -> None:
        """把「现在勾了哪些时段」写到卡片上。

        注意：界面第一次排版（get_content_widget）比 init_config() 早，
        这时候 self.config 还是 None，不判断会直接抛 AttributeError，
        整个设置页就打不开了。
        """
        if self.invite_time_slot_opt is None:
            return
        config = getattr(self, 'config', None)
        if config is None:
            self.invite_time_slot_opt.setContent('现在勾的是：下午（等设置页加载完可以改）')
            return
        slots = config.invite_slots_list
        self.invite_time_slot_opt.setContent(
            f'现在勾的是：{"、".join(slots)}（可以勾多个，按这个顺序轮着用；一个角色一天只用一个时段）'
        )

    def _on_pick_slots(self) -> None:
        """打开「选择时段」小窗：勾多个时段。"""
        if getattr(self, 'config', None) is None:
            if self.invite_time_slot_opt is not None:
                self.invite_time_slot_opt.setContent('设置还没加载完，稍等一下再点')
            return
        try:
            dialog = SlotPickerDialog(self.config.invite_slots_list, self.window())
            if not dialog.exec():
                return
            chosen = dialog.chosen()
            if not chosen:
                if self.invite_time_slot_opt is not None:
                    self.invite_time_slot_opt.setContent('至少要勾一个时段（现在没勾，先按「下午」算）')
                return
            self.config.save_invite_slots(chosen)
            self._refresh_slot_content()
        except Exception as exc:  # noqa: BLE001 - 界面上要能看到原因
            log.error('打开「选择时段」窗口失败', exc_info=True)
            if self.invite_time_slot_opt is not None:
                self.invite_time_slot_opt.setContent(f'打不开「选择时段」窗口：{exc}')

    def _on_pick_destinations(self) -> None:
        """点「选择地区…」的入口：出错时把原因写到卡片上，不要静默没反应。"""
        try:
            self._pick_destinations_impl()
        except Exception as exc:  # noqa: BLE001 - 界面上要能看到原因
            log.error('打开「选择地区」窗口失败', exc_info=True)
            if self.destination_place_opt is not None:
                self.destination_place_opt.setContent(f'打不开「选择地区」窗口：{exc}')

    def _show_destination_summary(self, detail: list[str], failed: list[str] | None = None) -> None:
        """把「谁去哪儿」写短一点放在卡片上，完整内容放悬停提示里（长了会把卡片挤乱）。"""
        if self.destination_place_opt is None:
            return
        failed = list(failed or [])
        if failed:
            short = f'有 {len(failed)} 个角色没保存成功（{("、".join(failed[:2]))}），点右边重试'
        elif not detail:
            short = '还没设置（跟着游戏里的粉色标记走）'
        else:
            head = '；'.join(detail[:2])
            more = '' if len(detail) <= 2 else f' 等 {len(detail)} 个角色'
            short = f'已设置：{head}{more}'
        self.destination_place_opt.setContent(short)
        try:
            self.destination_place_opt.setToolTip('\n'.join(detail) if detail else '')
        except Exception:
            pass

    def _refresh_destination_summary(self) -> None:
        """按「指定角色」里的角色，重新算一句摘要（打开页面、改完名单时调用）。"""
        from ..operation.meet_place import read_destination_list
        if self.destination_place_opt is None:
            return
        detail: list[str] = []
        for agent in self._invite_name_list()[:20]:
            try:
                places = read_destination_list(self._destination_dir(), agent)
            except Exception:
                continue
            if places:
                detail.append(f'{agent}：{"、".join(places)}')
        self._show_destination_summary(detail)

    def _pick_destinations_impl(self) -> None:
        """按指定角色里的每个角色，分别勾要去的地区。"""
        from ..operation.meet_place import (
            DESTINATION_AREAS,
            read_destination_list,
            read_meet_places,
            read_rule_places,
            write_destinations,
        )
        if self.destination_place_opt is None:
            return
        names = self._invite_name_list()
        if not names:
            self.destination_place_opt.setContent(
                '先在「指定角色」里填上角色名（多个用逗号分隔），再点这里勾地区'
            )
            return
        groups: list[tuple[str, list[str], list[str], list[str]]] = []
        for agent in names:
            own: list[str] = []
            try:
                for place, _spots in read_meet_places(self._destination_dir(), agent):
                    if place and place not in own:
                        own.append(place)
            except Exception:
                log.warning('读取「%s」的同行区域失败', agent, exc_info=True)
            try:
                for place in read_rule_places(self._destination_dir(), agent):
                    if place not in own:
                        own.append(place)
            except Exception:
                log.warning('读取「%s」规则表里的地点失败', agent, exc_info=True)
            options = list(own)
            for place in DESTINATION_AREAS:
                if place not in options:
                    options.append(place)
            try:
                selected = read_destination_list(self._destination_dir(), agent)
            except Exception:
                log.warning('读取「%s」的目的地失败', agent, exc_info=True)
                selected = []
            groups.append((agent, options, own, selected))
        dialog = DestinationGroupDialog(groups, self)
        if not dialog.exec():
            return
        saved = dialog.chosen()
        detail: list[str] = []
        failed: list[str] = []
        for agent, places in saved.items():
            try:
                write_destinations(self._destination_dir(), agent, places)
            except Exception:
                log.error('保存「%s」的目的地失败', agent, exc_info=True)
                failed.append(agent)
                continue
            if places:
                detail.append(f'{agent}：{"、".join(places)}')
            else:
                detail.append(f'{agent}：没勾')
        self._show_destination_summary(detail, failed)


class SlotPickerDialog(MessageBoxBase):
    """「选择时段」小窗：勾多个邀约时段（上午/下午/夜晚/凌晨）。"""

    SLOT_NAMES = ('上午', '下午', '夜晚', '凌晨')

    def __init__(self, selected: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.titleLabel = SubtitleLabel('邀约时段（可以勾多个）', self)
        self.viewLayout.addWidget(self.titleLabel)
        self.hintLabel = CaptionLabel(
            '勾几个就按这个顺序轮着用；一个角色一天只用其中一个时段。', self,
        )
        self.hintLabel.setWordWrap(True)
        self.viewLayout.addWidget(self.hintLabel)
        self._boxes: list[tuple[str, CheckBox]] = []
        for name in self.SLOT_NAMES:
            box = CheckBox(name, self)
            box.setChecked(name in selected)
            self.viewLayout.addWidget(box)
            self._boxes.append((name, box))
        self.yesButton.setText('确定')
        self.cancelButton.setText('取消')
        self.widget.setMinimumWidth(360)

    def chosen(self) -> list[str]:
        return [name for name, box in self._boxes if box.isChecked()]


class DestinationGroupDialog(MessageBoxBase):
    """「选择目的地」小窗：按指定角色里的角色分组，只列这个角色自己有的地区。

    角色多时超出窗口，所以勾选项放进可滚动区域，往下滚就行。
    """

    def __init__(
        self,
        groups: list[tuple[str, list[str], list[str], list[str]]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.titleLabel = SubtitleLabel('每个角色要去的地区（可以各勾多个）', self)
        self.titleLabel.setWordWrap(True)
        self.viewLayout.addWidget(self.titleLabel)
        self.hintLabel = CaptionLabel(
            '下面只列这个角色自己有的地区（同行地点表 + 规则表里写过的）；勾几个就按顺序一个个做。',
            self,
        )
        self.hintLabel.setWordWrap(True)
        self.viewLayout.addWidget(self.hintLabel)

        self._boxes: list[tuple[str, str, CheckBox]] = []

        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.setContentsMargins(0, 0, 8, 0)
        inner_layout.setSpacing(6)

        for agent, _options, own, selected in groups:
            inner_layout.addWidget(SubtitleLabel(f'「{agent}」', inner))
            # 自己的地区照原样列；以前存过、但现在不在「自己的地区」里的（比如早期用的是通用地区）
            # 也列出来，免得存着却取消不掉。
            shown = list(own) + [x for x in selected if x not in own]
            if shown:
                for name in shown:
                    suffix = '（这个角色有）' if name in own else '（之前选的）'
                    box = CheckBox(f'{name}{suffix}', inner)
                    box.setChecked(name in selected)
                    inner_layout.addWidget(box)
                    self._boxes.append((agent, name, box))
            else:
                inner_layout.addWidget(
                    CaptionLabel('（这个角色还没有自己的同行地点，先去规则表给他填个地点）', inner)
                )
            inner_layout.addSpacing(6)
        inner_layout.addStretch(1)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        scroll.setMinimumHeight(320)
        scroll.setMaximumHeight(420)
        self.viewLayout.addWidget(scroll)

        self.yesButton.setText('确定')
        self.cancelButton.setText('取消')
        self.widget.setFixedWidth(560)

    def chosen(self) -> dict[str, list[str]]:
        """返回 {角色名: [勾选的地区...]}（顺序跟界面上一致）。"""
        result: dict[str, list[str]] = {}
        for agent, name, box in self._boxes:
            result.setdefault(agent, [])
            if box.isChecked():
                result[agent].append(name)
        return result
