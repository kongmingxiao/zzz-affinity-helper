"""好感度助手的独立设置入口。"""

from one_dragon_qt.services.app_setting.app_setting_provider import (
    AppSettingProvider,
    SettingType,
)

from .const import APP_ID


class AffinityHelperAppSetting(AppSettingProvider):
    """独立应用设置入口。"""

    app_id: str = APP_ID
    setting_type: SettingType = SettingType.INTERFACE

    @staticmethod
    def get_setting_cls() -> type:
        """延迟加载 Qt 设置组件。"""
        from .gui.setting_interface import AffinityHelperSettingInterface

        return AffinityHelperSettingInterface
