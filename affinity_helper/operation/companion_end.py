"""同行结束时那屏「游戏内弹窗」的识别。

实际流程（用户确认）：走到地点、按 Y 互动 → 对话走完 → **玩家自己点「退出同行」**
→ 游戏弹「是否结束与××的同行邀约?」（取消 / 确认）→ **这一屏由插件点「确认」**。

注意：插件不再去点「退出同行」——实测游戏里那一栏并不出现（或认不到），
插件只负责认「是否结束与…的同行邀约」并点「确认」。

这屏是暗底画面，以前会被 `classify_black_screen` 当成「加载动画」一直干等
（日志里连续几十轮「画面是加载动画，等它播完（不点）」就是这么来的），
所以必须在判断黑屏/加载**之前**先认出来。
"""

from __future__ import annotations

from one_dragon.base.geometry.point import Point

TEXT_QUIT_COMPANION = '退出同行'
TEXT_COMPANION_LOG = 'ACCOMPANY LOG'
TEXT_INVITE_COMPANION = '邀约同行'
TEXT_COMPANION_FOLLOW = '代理人是否跟随'
TEXT_END_ASK = '是否结束与'
TEXT_CONFIRM = '确认'

# 保留旧代号，避免老代码引用处报错；现在只会返回 END_CONFIRM。
END_QUIT = 'quit'  # 已不再使用（玩家自己点「退出同行」）
END_CONFIRM = 'confirm'  # 「是否结束与××的同行邀约?」，要点「确认」


def classify_end_screen(texts: list[tuple[str, Point]]) -> str | None:
    """认出「是否结束与××的同行邀约?」这一屏；不是就返回 None。"""
    joined = ' '.join(text for text, _ in texts)
    if TEXT_END_ASK in joined:
        return END_CONFIRM
    return None


def find_text_pos(texts: list[tuple[str, Point]], keyword: str) -> Point | None:
    """找包含关键词那一段文字的中心点；有多段就取最长的一段（最像标题/按钮的那段）。"""
    hits = [(text, pos) for text, pos in texts if keyword in text]
    if not hits:
        return None
    hits.sort(key=lambda item: len(item[0]), reverse=True)
    return hits[0][1]
