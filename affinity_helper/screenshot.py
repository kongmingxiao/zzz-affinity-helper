"""好感度助手失败现场截图：写到插件数据目录，方便报错时定位问题。

失败时单独存一张当时的画面，并在日志/通知里写明路径，
这样不用去主程序混在一起的 .debug 图片里翻找。
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
from cv2.typing import MatLike
from one_dragon.utils.log_utils import log

RETENTION_DAYS: int = 3
"""现场截图保留天数；跟主程序日志的轮转周期大致同步，超期的图也对不上日志了。"""

MAX_TOTAL_BYTES: int = 500 * 1024 * 1024
"""现场截图总大小上限；失败集中时保留期内也可能超限，超限从最旧的开始删。"""

_NAME_PATTERN: re.Pattern[str] = re.compile(r'.+_(\d+)\.png')
"""程序写入的文件名，分组 1 是毫秒时间戳；不匹配的文件不动，避免误删用户放的图。"""


def screenshot_dir(data_dir: Path) -> Path:
    """现场截图目录，就在插件数据目录下的 screenshots。

    Args:
        data_dir: 插件数据目录，即 plugin_data/affinity_helper。

    Returns:
        现场截图目录路径。
    """
    return data_dir / 'screenshots'


def save_screenshot(data_dir: Path, image: MatLike | None, prefix: str) -> Path | None:
    """把现场截图写到插件数据目录。

    Args:
        data_dir: 插件数据目录。
        image: RGB 截图；None 表示没有可保存的画面。
        prefix: 文件名前缀，通常取出错的节点名。

    Returns:
        保存的文件路径；没有截图或写入失败时返回 None。
    """
    if image is None:
        return None
    directory = screenshot_dir(data_dir)
    path = directory / f'{prefix}_{round(time.time() * 1000)}.png'
    try:
        directory.mkdir(parents=True, exist_ok=True)
        # 文件名带中文节点名，cv2.imwrite 在 Windows 下写不了非 ASCII 路径，
        # 改成先编码到内存再交给 pathlib 写字节，中文文件名就能正常保存。
        ok, encoded = cv2.imencode('.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not ok:
            log.warning('保存好感度助手现场截图失败（编码）：%s', path)
            return None
        path.write_bytes(encoded.tobytes())
    except (OSError, cv2.error):
        log.warning('保存好感度助手现场截图失败', exc_info=True)
        return None
    return path


def prune_screenshots(data_dir: Path, now: float | None = None) -> None:
    """删除超过保留期的现场截图；总大小仍超限时继续从最旧的开始删。

    Args:
        data_dir: 插件数据目录。
        now: 当前时间戳（秒）；None 表示本机当前时间。
    """
    try:
        directory = screenshot_dir(data_dir)
        if not directory.is_dir():
            return
        shots: list[tuple[int, int, Path]] = []
        for path in directory.iterdir():
            match = _NAME_PATTERN.fullmatch(path.name)
            if match is not None and path.is_file():
                shots.append((int(match.group(1)), path.stat().st_size, path))
    except OSError:
        log.warning('读取好感度助手现场截图目录失败，本次不清理', exc_info=True)
        return

    shots.sort(key=lambda shot: shot[0])
    current = time.time() if now is None else now
    cutoff_ms = (current - RETENTION_DAYS * 86400) * 1000
    total = sum(size for _, size, _ in shots)
    removed = 0
    for taken_ms, size, path in shots:
        if taken_ms >= cutoff_ms and total <= MAX_TOTAL_BYTES:
            break
        try:
            path.unlink()
        except OSError:
            # 图片可能正被看图软件占用，跳过，下次启动再删。
            log.warning('删除好感度助手现场截图失败：%s', path, exc_info=True)
            continue
        total -= size
        removed += 1
    if removed > 0:
        log.info('好感度助手现场截图：删除 %s 张过期或超限的截图', removed)


def log_screenshot(path: Path | None) -> None:
    """只在确实存下图片时打印完整路径。

    Args:
        path: save_screenshot 返回的路径。
    """
    try:
        if path is not None and path.is_file() and path.stat().st_size > 0:
            log.info('失败现场截图：%s', path.resolve())
            return
    except OSError:
        log.warning('无法核实现场截图文件。', exc_info=True)
    log.warning('本次未确认保存现场截图，请查看日志。')
