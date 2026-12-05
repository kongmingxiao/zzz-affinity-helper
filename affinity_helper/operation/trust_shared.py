"""异格角色：跟本体共用同一条信赖度的角色，自动从角色表里认出来。

现在游戏里只有两个异格：`星辉比利 ↔ 比利`、`零号安比 ↔ 安比`。
它们的共同点是「异格的名字里完整带着本体的名字」，所以这里直接从角色表推：
名字 B 里完整包含另一个角色名 A（A 至少两个字、B 比 A 长）→ B 就是 A 的异格。

以后出了新的异格，只要名字里带着本体名，不用改代码就能自动认出来。
万一某个异格的名字跟本体完全不沾边（比如叫「霜·比利」这种中间隔了字的），
在下面的 `MANUAL_OVERRIDES` 里加一行「异格名: 本体名」即可（这张表现在是空的）。

为什么需要认这个：异格和本体共用一条信赖度，而合作者页里只有本体那一张卡、
卡片上那 4 个表情也只代表本体，所以遇到异格必须直接打开「信赖奖励」看档位，
不能拿本体的表情当它的结果。
"""

from __future__ import annotations

from one_dragon.utils.log_utils import log
from zzz_od.game_data.agent import AgentEnum

# 手工补充表：自动规则认不出的异格写这里（异格名: 本体名）。现在一个都不需要。
MANUAL_OVERRIDES: dict[str, str] = {}

_CACHE: dict[str, str] | None = None


def _agent_short_names() -> list[str]:
    """一条龙角色表里的短名（安比、比利、莱卡恩…）。"""
    return [agent.value.agent_name for agent in AgentEnum]


def _build_map() -> dict[str, str]:
    names = _agent_short_names()
    result: dict[str, str] = {}
    for name in names:
        if len(name) < 2:
            continue
        bodies = [
            other
            for other in names
            if other != name and len(other) >= 2 and other in name
        ]
        if not bodies:
            continue
        # 取最长的本体名，避免短的抢走长的：「零号安比」里同时有「安比」，
        # 只认最长的那个才算本体。
        body = max(bodies, key=len)
        if body != name:
            result[name] = body
    for variant, body in MANUAL_OVERRIDES.items():
        result[variant] = body
    return result


def shared_map() -> dict[str, str]:
    """异格名 → 本体名。自动认出的结果只在第一次算，并打一条日志方便核对。"""
    global _CACHE
    if _CACHE is None:
        _CACHE = _build_map()
        if _CACHE:
            pairs = '、'.join(f'{variant}→{body}' for variant, body in _CACHE.items())
            log.info('好感度助手：自动认出的异格角色 %s（跟本体共用一条信赖度）', pairs)
        else:
            log.info('好感度助手：角色表里没有认出任何异格角色')
    return _CACHE


def trust_shared_key(name: str) -> str:
    """把一个已经归一成角色表短名的名字，换成共用信赖度的那个本体名。"""
    return shared_map().get(name, name)


def popup_only_names() -> set[str]:
    """必须直接看「信赖奖励」档位的名字：所有异格 + 它们的本体。"""
    mapping = shared_map()
    return set(mapping.keys()) | set(mapping.values())
