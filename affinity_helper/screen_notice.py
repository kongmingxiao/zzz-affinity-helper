"""在游戏画面之上显示一行临时提示（置顶、鼠标穿透、不抢焦点）。

为什么不用 Qt：一条龙的界面跑在 Qt 主线程，操作线程不能直接创建 Qt 窗口
（PySide6 6.11 的 ``QMetaObject.invokeMethod`` 没有「传一个函数」的重载，实测会报
TypeError），而 tkinter 可以在自己的线程里单独开一个窗口，和一条龙的界面互不干扰。
窗口再用 Windows API 补成「置顶 + 鼠标穿透 + 不进任务栏 + 不抢焦点」，
这样游戏全屏（无边框窗口）时也能看见提示，而且点击会直接落到游戏里。

用法（任意线程都能调）::

    ScreenNotice.get().show('请自己走到「热望角」')
    ScreenNotice.get().hide()

``show`` 返回 False 表示这台机器上开不出置顶窗（例如没装 tkinter），调用方可以退回
一条龙窗口内的提醒。普通提示最多留 5 分钟；下一次开始运行时会被收起。
"""

from __future__ import annotations

import ctypes
import queue
import threading
import time

from one_dragon.utils.log_utils import log

# Windows 窗口样式常量，取值来自 winuser.h
_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_HWND_TOPMOST = -1
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010

# 提示条外观
_TITLE = '好感度助手'
_FONT_FAMILY = 'Microsoft YaHei'
_FONT_SIZE = 22
_FG_COLOR = '#ffe08a'
_BG_COLOR = '#141414'
_AUTO_HIDE_SECONDS = 300.0  # 兜底：普通提示最多留 5 分钟
_PUMP_MS = 120  # 队列轮询间隔，毫秒
_TOP_MARGIN = 90  # 距屏幕顶部的像素数
_WRAP_RATIO = 0.8  # 一行最多占屏幕宽度的比例，超了就换行（防止长提示撑出屏幕）

# 设置页「屏幕上提示」两条滑条的档位表：界面按「第几档」显示，运行时按这里的真实数值生效。
# 界面和运行都用这两张表，改档位只要改这里，两边一起变。
OPACITY_LEVELS = (40, 50, 60, 70, 80, 90, 100)  # 透明度百分比，越大越不透明
FONT_LEVELS = (14, 18, 22, 26, 30, 34, 38, 42)  # 提示字号
_DEFAULT_OPACITY_LEVEL = 5  # 默认 90%
_DEFAULT_FONT_LEVEL = 2  # 默认 22 号字
_DEFAULT_SECONDS = 300.0  # 提示默认停 300 秒（5 分钟），设置页可以自己填

# 当前生效的样式：configure_notice() 改这几个值，提示窗线程照着画
_opacity_percent: int = OPACITY_LEVELS[_DEFAULT_OPACITY_LEVEL]
_font_size: int = FONT_LEVELS[_DEFAULT_FONT_LEVEL]
_default_seconds: float = _DEFAULT_SECONDS


class ScreenNotice:
    """全局唯一的置顶提示条；所有方法都可以从任意线程调用。"""

    _instance: ScreenNotice | None = None

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[str, str | None, float | None]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._broken = False
        self._lock = threading.Lock()
        # 下面这些只在 tkinter 线程里访问
        self._root = None
        self._label = None
        self._shown_at = 0.0
        self._keep_seconds = 0.0
        self._styled = False
        self._visible = False

    @classmethod
    def get(cls) -> ScreenNotice:
        """取全局实例，第一次调用时创建对象（不启动线程）。"""
        if cls._instance is None:
            cls._instance = ScreenNotice()
        return cls._instance

    # ---------- 外部接口 ----------

    def show(self, text: str, seconds: float | None = None) -> bool:
        """显示（或更新）提示文字；返回 False 表示这台机器开不出置顶窗。"""
        return self._enqueue('show', text, seconds)

    def _enqueue(self, action: str, text: str, seconds: float | None = None) -> bool:
        """把显示指令塞进队列，由 tkinter 线程去开窗/改文字。"""
        if not text:
            return False
        if self._broken:
            return False
        if not self._ensure_thread():
            return False
        self._queue.put((action, text, seconds))
        return True

    def hide(self) -> None:
        """收起提示条；没开过或已经坏了就什么都不做。"""
        if self._broken:
            return
        self._queue.put(('hide', None, None))

    def enqueue_restyle(self) -> None:
        """让提示窗按最新的透明度/字号重画；窗口还没开过就什么都不做。"""
        if self._broken:
            return
        if self._thread is None or not self._thread.is_alive():
            return
        self._queue.put(('restyle', None, None))

    def shutdown(self) -> None:
        """退出提示线程，流程结束时调用（进程退出也会自动结束）。"""
        if self._broken or self._thread is None:
            return
        self._queue.put(('quit', None, None))
        self._thread.join(timeout=2.0)
        self._thread = None

    # ---------- 线程与窗口 ----------

    def _ensure_thread(self) -> bool:
        """保证提示线程在跑；启动失败返回 False。"""
        with self._lock:
            if self._broken:
                return False
            if self._thread is not None and self._thread.is_alive():
                return True
            self._thread = threading.Thread(
                target=self._run,
                name='affinity-screen-notice',
                daemon=True,
            )
            self._thread.start()
        return True

    def _run(self) -> None:
        """提示线程主体：建一个 tkinter 窗口，然后按队列指令显示/隐藏。"""
        try:
            import tkinter as tk
        except Exception as exc:  # 没装 tk 或者环境不支持
            self._broken = True
            log.warning('好感度助手：这台机器用不了置顶提示窗（%s），改用普通提醒', exc)
            return
        try:
            root = tk.Tk()
            root.withdraw()
            root.overrideredirect(True)
            root.attributes('-topmost', True)
            root.attributes('-alpha', max(0.2, min(1.0, _opacity_percent / 100.0)))
            root.configure(bg=_BG_COLOR)
            label = tk.Label(
                root,
                text='',
                font=(_FONT_FAMILY, _font_size),
                fg=_FG_COLOR,
                bg=_BG_COLOR,
                padx=24,
                pady=14,
                justify='left',
                anchor='w',
            )
            label.pack()
            self._root = root
            self._label = label
            root.after(_PUMP_MS, self._pump)
            root.mainloop()
        except Exception as exc:
            self._broken = True
            log.warning('好感度助手：置顶提示窗创建失败（%s），改用普通提醒', exc)
        finally:
            self._root = None
            self._label = None

    def _pump(self) -> None:
        """在 tkinter 线程里轮询队列，处理显示、隐藏、退出和超时。"""
        root = self._root
        if root is None:
            return
        try:
            while True:
                # 取队列必须在循环里单独接「空了」这个异常。
                # 以前把 get_nowait 直接放在外层 try 里，队列一空就跳到外层 except，
                # 下面那段「到点自动收起」永远执行不到 —— 提示就再也不消失了。
                try:
                    action, text, seconds = self._queue.get_nowait()
                except queue.Empty:
                    break
                if action == 'quit':
                    root.destroy()
                    return
                if action == 'show' and text:
                    self._apply_text(text, seconds=seconds)
                elif action == 'restyle':
                    # 设置页改了透明度/字号：立刻照新样式重画（正在显示就重新排版）
                    self._apply_style()
                elif action == 'hide':
                    root.withdraw()
                    self._visible = False
                    self._shown_at = 0.0
            keep_seconds = self._keep_seconds or _AUTO_HIDE_SECONDS
            if self._shown_at > 0 and time.monotonic() - self._shown_at > keep_seconds:
                root.withdraw()
                self._visible = False
                self._shown_at = 0.0
        except Exception as exc:  # 窗口被系统回收之类，别再反复刷日志
            self._broken = True
            log.warning('好感度助手：置顶提示窗异常（%s），已停用', exc)
            return
        if not self._broken:
            root.after(_PUMP_MS, self._pump)

    def _apply_text(self, text: str, seconds: float | None = None) -> None:
        """改文字、按内容调整大小、摆到屏幕上方中间，并补上置顶样式。"""
        root = self._root
        label = self._label
        if root is None or label is None:
            return
        # 没指定停留时间（或指定成 0）就用设置页「提示时间」那档
        if seconds is not None and seconds > 0:
            self._keep_seconds = float(seconds)
        else:
            self._keep_seconds = _default_seconds
        label.configure(text=text, fg=_FG_COLOR, bg=_BG_COLOR)
        root.configure(bg=_BG_COLOR)
        self._relayout()
        self._shown_at = time.monotonic()

    def _apply_style(self) -> None:
        """按当前的透明度/字号重画提示窗；没在显示就只记下，等下次显示时用。"""
        root = self._root
        label = self._label
        if root is None or label is None:
            return
        try:
            root.attributes('-alpha', max(0.2, min(1.0, _opacity_percent / 100.0)))
            label.configure(font=(_FONT_FAMILY, _font_size))
            if self._visible:
                self._relayout()
        except Exception as exc:
            log.warning('好感度助手：调整提示窗外观失败（%s）', exc)

    def _relayout(self) -> None:
        """按当前文字和字号重新算窗口大小，摆到屏幕上方中间。"""
        root = self._root
        label = self._label
        if root is None or label is None:
            return
        screen_width = root.winfo_screenwidth()
        # 长提示（比如「光映广场：豪宅广告、喵吉；厄匹斯港：灯塔一楼门口」这种）
        # 一行放不下会撑出屏幕，这里限制宽度、自动换行。
        wrap = max(320, int(screen_width * _WRAP_RATIO))
        label.configure(wraplength=wrap)
        root.update_idletasks()
        # 窗口一直是 withdraw 状态，winfo_width() 会返回 1，
        # 那样算出来的窗口只有 1 像素宽、字被裁掉。必须用「需要多大」(reqwidth)。
        width = min(root.winfo_reqwidth(), int(screen_width * 0.92))
        height = root.winfo_reqheight()
        pos_x = max(0, (screen_width - width) // 2)
        root.geometry(f'{width}x{height}+{pos_x}+{_TOP_MARGIN}')
        root.deiconify()
        root.update_idletasks()
        self._apply_topmost_style()
        root.lift()
        self._visible = True

    def _apply_topmost_style(self) -> None:
        """给窗口加置顶、鼠标穿透、不进任务栏、不抢焦点。失败只记一次。"""
        if self._styled:
            return
        try:
            root = self._root
            hwnd = int(root.wm_frame(), 16)
            if not hwnd:
                return
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
            user32.SetWindowLongW(
                hwnd,
                _GWL_EXSTYLE,
                style | _WS_EX_TOPMOST | _WS_EX_TRANSPARENT | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE,
            )
            user32.SetWindowPos(
                hwnd,
                _HWND_TOPMOST,
                0,
                0,
                0,
                0,
                _SWP_NOSIZE | _SWP_NOMOVE | _SWP_NOACTIVATE,
            )
            self._styled = True
        except Exception as exc:
            self._styled = True  # 只尝试一次，避免每轮都报错
            log.warning('好感度助手：提示窗置顶样式设置失败（%s），提示可能被游戏挡住', exc)

    def describe(self) -> str:
        """给日志用的一句话状态说明。"""
        if self._broken:
            return '置顶提示窗不可用'
        if self._thread is not None and self._thread.is_alive():
            return '置顶提示窗已启动'
        return '置顶提示窗未启动'


def hide_notice() -> None:
    """收起提示条的简写，节点里少写一层。"""
    ScreenNotice.get().hide()


def show_notice(text: str, seconds: float | None = None) -> bool:
    """显示提示条的简写；返回 False 表示置顶窗用不了。"""
    return ScreenNotice.get().show(text, seconds=seconds)


def warm_up_notice() -> bool:
    """提前把提示窗的线程和窗口建好（先藏着不显示），第一条提示才不会慢半拍。"""
    return ScreenNotice.get()._ensure_thread()


def configure_notice(
    opacity_percent: int | None = None,
    font_size: int | None = None,
    seconds: float | None = None,
) -> None:
    """改提示条外观和停留时间（透明度百分比 / 字号 / 几秒后消失），已经开着的话马上重画。"""
    global _opacity_percent, _font_size, _default_seconds
    if opacity_percent is not None:
        _opacity_percent = min(100, max(20, int(opacity_percent)))
    if font_size is not None:
        _font_size = min(60, max(10, int(font_size)))
    if seconds is not None:
        _default_seconds = min(3600.0, max(1.0, float(seconds)))
    ScreenNotice.get().enqueue_restyle()