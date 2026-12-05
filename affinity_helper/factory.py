"""插件发现入口：注册好感度助手应用工厂。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from one_dragon.base.operation.application.application_factory import ApplicationFactory

from . import const
from .app import AffinityHelperApp
from .config import AffinityHelperConfig

if TYPE_CHECKING:
    from zzz_od.context.zzz_context import ZContext


class AffinityHelperFactory(ApplicationFactory):
    """默认进入一条龙应用组，也可从独立入口单独运行；两者是同一个应用、同一份配置。"""

    def __init__(self, ctx: ZContext) -> None:
        super().__init__(const)
        self.ctx: ZContext = ctx

    def create_application(self, instance_idx: int, group_id: str) -> AffinityHelperApp:
        """使用调用者指定的账号和应用组。"""
        return AffinityHelperApp(
            self.ctx,
            self.get_config(instance_idx, group_id),
        )

    def create_config(self, instance_idx: int, group_id: str) -> AffinityHelperConfig:
        """创建独立应用配置。"""
        return AffinityHelperConfig(instance_idx, group_id)
