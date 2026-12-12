from __future__ import annotations

from enum import Enum

from one_dragon.base.config.config_item import ConfigItem
from one_dragon.base.operation.application.application_config import ApplicationConfig

from .const import APP_ID


class DefaultOptionEnum(Enum):
    """规则没有命中时的未知选项。"""

    FIRST = ConfigItem('第一个', value='first')
    LAST = ConfigItem('最后一个', value='last')


class RunModeEnum(Enum):
    """应用的运行模式：默认监视好感度对话，切换后跑手机那一套。"""

    DIALOGUE = ConfigItem('好感度对话', value='dialogue')
    PHONE_INVITE = ConfigItem('手机模式', value='phone_invite')


class InviteTargetEnum(Enum):
    """手机邀约的对象范围。"""

    ALL_CONTACTS = ConfigItem('所有联系人', value='all')
    CUSTOM = ConfigItem('指定角色', value='custom')


class InviteTimeSlotEnum(Enum):
    """邀约加入日程的时段，默认下午。"""

    MORNING = ConfigItem('上午', value='上午')
    AFTERNOON = ConfigItem('下午', value='下午')
    NIGHT = ConfigItem('夜晚', value='夜晚')
    DAWN = ConfigItem('凌晨', value='凌晨')


class PhoneModeEnum(Enum):
    """手机模式里跑哪一边：手机邀约还是密友同行。左右切换，一次只跑一边。"""

    INVITE = ConfigItem('手机邀约', value='invite')
    COMPANION = ConfigItem('密友同行', value='companion')


class StoryModeEnum(Enum):
    """好感度对话模式下遇到剧情画面时的处理方式，默认按规则点选项。

    判据是游戏右上角有没有「跳过」按钮；跳过剧情只是点跳过/确认，跳完仍然按规则表
    选好感度答案。
    """

    CLICK = ConfigItem('自动点击', value='click')
    AUTO = ConfigItem('等剧情自动播放', value='auto')
    SKIP = ConfigItem('跳过剧情', value='skip')


DEFAULT_OPTIONS = [item.value.value for item in DefaultOptionEnum]
RUN_MODES = [item.value.value for item in RunModeEnum]
INVITE_TARGETS = [item.value.value for item in InviteTargetEnum]
INVITE_TIME_SLOTS = [item.value.value for item in InviteTimeSlotEnum]
PHONE_MODES = [item.value.value for item in PhoneModeEnum]
STORY_MODES = [item.value.value for item in StoryModeEnum]


class AffinityHelperConfig(ApplicationConfig):
    """好感度助手设置；按账号和应用组隔离。"""

    def __init__(self, instance_idx: int, group_id: str) -> None:
        """加载当前账号和应用组的配置。"""
        super().__init__(APP_ID, instance_idx, group_id)

    @property
    def default_option(self) -> str:
        """规则未命中时点击的选项，first 第一个、last 最后一个。"""
        value = self.get('default_option', DefaultOptionEnum.FIRST.value.value)
        if value not in DEFAULT_OPTIONS:
            return DefaultOptionEnum.FIRST.value.value
        return value

    @default_option.setter
    def default_option(self, value: str) -> None:
        """保存未知选项。"""
        if value not in DEFAULT_OPTIONS:
            raise ValueError(f'default_option 只能是 {"、".join(DEFAULT_OPTIONS)}')
        self.update('default_option', value)

    @property
    def story_mode(self) -> str:
        """遇到剧情画面时的处理方式：click 点选项、auto 等自动播放、skip 跳过剧情。"""
        value = self.get('story_mode', StoryModeEnum.CLICK.value.value)
        if value not in STORY_MODES:
            return StoryModeEnum.CLICK.value.value
        return value

    @story_mode.setter
    def story_mode(self, value: str) -> None:
        """保存剧情模式。"""
        if value not in STORY_MODES:
            raise ValueError(f'story_mode 只能是 {"、".join(STORY_MODES)}')
        self.update('story_mode', value)

    @property
    def check_interval(self) -> float:
        """未检测到好感度对话时的检查间隔秒，最小 0.1 秒。"""
        value = self.get('check_interval', 0.5)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.5
        return max(0.1, number)

    @check_interval.setter
    def check_interval(self, value: float) -> None:
        """保存检查间隔。"""
        number = float(value)
        if number < 0.1:
            raise ValueError('check_interval 不能小于 0.1 秒')
        self.update('check_interval', number)

    @property
    def phone_check_interval(self) -> float:
        """手机模式（邀约/密友同行）每一步的等待时间，最小 0.1 秒，默认 0.5 秒。"""
        value = self.get('phone_check_interval', 0.5)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.5
        return max(0.1, number)

    @phone_check_interval.setter
    def phone_check_interval(self, value: float) -> None:
        """设置手机模式的等待时间。"""
        number = float(value)
        if number < 0.1:
            raise ValueError('phone_check_interval 不能小于 0.1 秒')
        self.update('phone_check_interval', number)

    @property
    def max_wait_seconds(self) -> float:
        """最长等待好感度对话的时间秒，0 表示不限时。"""
        value = self.get('max_wait_seconds', 0.0)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, number)

    @max_wait_seconds.setter
    def max_wait_seconds(self, value: float) -> None:
        """保存最长等待时间。"""
        number = float(value)
        if number < 0:
            raise ValueError('max_wait_seconds 不能为负数')
        self.update('max_wait_seconds', number)

    # 屏幕上那行提示（弹幕）的外观：存的是「档位下标」，
    # 真实数值的换算表在 screen_notice.py 的 OPACITY_LEVELS / FONT_LEVELS 里。
    @property
    def notice_opacity_level(self) -> int:
        """提示条透明度档位下标：0 最透、越大越不透明（默认 5 = 90%）。"""
        value = self.get('notice_opacity_level', 5)
        try:
            number = int(value)
        except (TypeError, ValueError):
            return 5
        return min(6, max(0, number))

    @notice_opacity_level.setter
    def notice_opacity_level(self, value: int) -> None:
        """保存提示条透明度档位。"""
        number = int(value)
        if not 0 <= number <= 6:
            raise ValueError('notice_opacity_level 只能是 0~6')
        self.update('notice_opacity_level', number)

    @property
    def notice_font_level(self) -> int:
        """提示条字号档位下标（默认 2 = 22 号字）。"""
        value = self.get('notice_font_level', 2)
        try:
            number = int(value)
        except (TypeError, ValueError):
            return 2
        return min(7, max(0, number))

    @notice_font_level.setter
    def notice_font_level(self, value: int) -> None:
        """保存提示条字号档位。"""
        number = int(value)
        if not 0 <= number <= 7:
            raise ValueError('notice_font_level 只能是 0~7')
        self.update('notice_font_level', number)

    @property
    def notice_seconds(self) -> int:
        """提示条停留多少秒后自己消失（默认 300 秒 = 5 分钟，玩家自己填）。"""
        value = self.get('notice_seconds', 300)
        try:
            number = int(value)
        except (TypeError, ValueError):
            return 300
        return min(3600, max(1, number))

    @notice_seconds.setter
    def notice_seconds(self, value: int) -> None:
        """保存提示条停留秒数。"""
        number = int(value)
        if not 1 <= number <= 3600:
            raise ValueError('notice_seconds 只能是 1~3600')
        self.update('notice_seconds', number)

    @property
    def use_rule_table(self) -> bool:
        """是否使用规则表选最优选项。"""
        return bool(self.get('use_rule_table', True))

    @use_rule_table.setter
    def use_rule_table(self, value: bool) -> None:
        """保存是否使用规则表。"""
        self.update('use_rule_table', bool(value))

    @property
    def log_decisions(self) -> bool:
        """是否把每次选项决策写入本地日志。"""
        return bool(self.get('log_decisions', True))

    @log_decisions.setter
    def log_decisions(self, value: bool) -> None:
        """保存是否记录决策。"""
        self.update('log_decisions', bool(value))

    @property
    def run_mode(self) -> str:
        """运行模式：dialogue 监视对话，phone_invite 进入手机那一套（邀约 / 密友同行）。"""
        value = self.get('run_mode', RunModeEnum.DIALOGUE.value.value)
        if value not in RUN_MODES:
            return RunModeEnum.DIALOGUE.value.value
        return value

    @run_mode.setter
    def run_mode(self, value: str) -> None:
        """保存运行模式。"""
        if value not in RUN_MODES:
            raise ValueError(f'run_mode 只能是 {"、".join(RUN_MODES)}')
        self.update('run_mode', value)

    @property
    def phone_invite_enabled(self) -> bool:
        """旧开关：手机模式里是否做「邀约」。现在由 phone_mode 决定，这里只留着读老配置。"""
        return bool(self.get('phone_invite_enabled', True))

    @phone_invite_enabled.setter
    def phone_invite_enabled(self, value: bool) -> None:
        """保存旧开关（只为兼容老配置）。"""
        self.update('phone_invite_enabled', bool(value))

    @property
    def phone_companion_enabled(self) -> bool:
        """旧开关：手机模式里是否做「密友同行」。现在由 phone_mode 决定，这里只留着读老配置。"""
        return bool(self.get('phone_companion_enabled', False))

    @phone_companion_enabled.setter
    def phone_companion_enabled(self, value: bool) -> None:
        """保存旧开关（只为兼容老配置）。"""
        self.update('phone_companion_enabled', bool(value))

    @property
    def phone_mode(self) -> str:
        """手机模式跑哪一边：invite 手机邀约 / companion 密友同行；一次只跑一边。

        老配置里没有这个值时，按旧习惯迁移：以前「密友同行」开着就跑同行，否则跑邀约。
        """
        value = self.get('phone_mode')
        if value in PHONE_MODES:
            return value
        if bool(self.get('phone_companion_enabled', False)):
            return PhoneModeEnum.COMPANION.value.value
        return PhoneModeEnum.INVITE.value.value

    @phone_mode.setter
    def phone_mode(self, value: str) -> None:
        """保存手机模式跑哪一边（左右切换）。"""
        if value not in PHONE_MODES:
            raise ValueError(f'phone_mode 只能是 {"、".join(PHONE_MODES)}')
        self.update('phone_mode', value)

    @property
    def skip_full_trust_contacts(self) -> bool:
        """邀约前先去合作者界面查好感已满的人，并跳过他们；默认开。"""
        return bool(self.get('skip_full_trust_contacts', True))

    @skip_full_trust_contacts.setter
    def skip_full_trust_contacts(self, value: bool) -> None:
        """保存「先查满好感再邀约」开关。"""
        self.update('skip_full_trust_contacts', bool(value))

    @property
    def phone_face_check(self) -> bool:
        """邀约时看手机联系人卡片上有没有橙色表情；有就再去合作者页确认一次；默认开。"""
        return bool(self.get('phone_face_check', True))

    @phone_face_check.setter
    def phone_face_check(self, value: bool) -> None:
        """保存「按手机橙色表情查满」开关。"""
        self.update('phone_face_check', bool(value))

    @property
    def meet_screen_hint(self) -> bool:
        """赴约时在游戏画面之上显示「走到哪」的提示条；默认开。"""
        return bool(self.get('meet_screen_hint', True))

    @meet_screen_hint.setter
    def meet_screen_hint(self, value: bool) -> None:
        """保存「赴约时在屏幕上显示地点提示」开关。"""
        self.update('meet_screen_hint', bool(value))

    @property
    def invite_target(self) -> str:
        """邀约对象：all 从上到下走所有联系人，custom 只邀约指定角色。"""
        value = self.get('invite_target', InviteTargetEnum.ALL_CONTACTS.value.value)
        if value not in INVITE_TARGETS:
            return InviteTargetEnum.ALL_CONTACTS.value.value
        return value

    @invite_target.setter
    def invite_target(self, value: str) -> None:
        """保存邀约对象范围。"""
        if value not in INVITE_TARGETS:
            raise ValueError(f'invite_target 只能是 {"、".join(INVITE_TARGETS)}')
        self.update('invite_target', value)

    @property
    def invite_names(self) -> str:
        """指定角色：每行一个联系人名，支持模糊匹配。"""
        value = self.get('invite_names', '')
        return value if isinstance(value, str) else ''

    @invite_names.setter
    def invite_names(self, value: str) -> None:
        """保存指定角色。"""
        self.update('invite_names', str(value))

    @property
    def invite_max_attempts(self) -> int:
        """手机邀约里一天最多发出几次邀请；点进去没约成也算一次，到上限就收工。"""
        value = self.get('invite_max_attempts', 3)
        try:
            number = int(value)
        except (TypeError, ValueError):
            return 3
        return max(1, number)

    @invite_max_attempts.setter
    def invite_max_attempts(self, value: int) -> None:
        """保存尝试邀约次数。"""
        number = int(value)
        if number < 1:
            raise ValueError('invite_max_attempts 至少为 1')
        self.update('invite_max_attempts', number)

    @property
    def companion_max_people(self) -> int:
        """一轮密友同行最多做完几个人（一个角色勾多个地区也只算 1 个人）。"""
        value = self.get('companion_max_people', 3)
        try:
            number = int(value)
        except (TypeError, ValueError):
            return 3
        return max(1, number)

    @companion_max_people.setter
    def companion_max_people(self, value: int) -> None:
        """保存同行最多做几个人。"""
        number = int(value)
        if number < 1:
            raise ValueError('companion_max_people 至少为 1')
        self.update('companion_max_people', number)

    @property
    def invite_full_trust(self) -> bool:
        """信赖已满的弹窗是否点确认继续邀约；关闭则点取消换人。"""
        return bool(self.get('invite_full_trust', False))

    @invite_full_trust.setter
    def invite_full_trust(self, value: bool) -> None:
        """保存信赖已满时的动作。"""
        self.update('invite_full_trust', bool(value))

    @property
    def invite_time_slot(self) -> str:
        """加入日程的时段：上午/下午/夜晚/凌晨，默认下午。"""
        value = self.get('invite_time_slot', InviteTimeSlotEnum.AFTERNOON.value.value)
        if value not in INVITE_TIME_SLOTS:
            return InviteTimeSlotEnum.AFTERNOON.value.value
        return value

    @invite_time_slot.setter
    def invite_time_slot(self, value: str) -> None:
        """保存邀约时段。"""
        if value not in INVITE_TIME_SLOTS:
            raise ValueError(f'invite_time_slot 只能是 {"、".join(INVITE_TIME_SLOTS)}')
        self.update('invite_time_slot', value)

    @property
    def invite_slots_list(self) -> list[str]:
        """邀约时段（可以勾多个）：按勾选顺序返回；一个都没勾就退回「下午」。"""
        raw = self.get('invite_slots', InviteTimeSlotEnum.AFTERNOON.value.value)
        items = [item.strip() for item in str(raw).replace('，', ',').split(',') if item.strip()]
        valid = [item for item in items if item in INVITE_TIME_SLOTS]
        if not valid:
            return [InviteTimeSlotEnum.AFTERNOON.value.value]
        return valid

    def save_invite_slots(self, slots: list[str]) -> None:
        """保存勾选的邀约时段（按勾选顺序写成一串，逗号分隔）。"""
        keep = [item for item in slots if item in INVITE_TIME_SLOTS]
        self.update('invite_slots', ','.join(keep))
