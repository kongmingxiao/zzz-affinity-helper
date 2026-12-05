"""头像认人：把游戏里的圆形头像裁下来存档，名字读不准时靠头像认人。

为什么要有这个：手机联系人列表、密友同行界面左上角都只有一个圆形头像，
名字有时候会被挡住、截断、认错（历史上出过「安比／安东」认混）。头像是最稳的特征。

不要求主人手工准备 62 张图：平时只要读到名字，就顺手把旁边那个头像存进库（自学习）。
存的位置：`plugin_data/affinity_helper/data/avatars/<角色名>.png`（64×64）。
认人时：裁头像 → 跟库里逐个比 → 最像且够像才认，不够像就不猜（返回 None）。
"""

from __future__ import annotations

import os
import shutil

import cv2
import numpy as np

from one_dragon.utils.log_utils import log

from ..const import APP_ID

AVATAR_SIZE = 64  # 库里统一存成这么大，比对时也不用再管原图多大
MIN_MATCH_SCORE = 0.90  # 低于这个分数就当没认出来，宁可不用也不硬塞一个错名字
MIN_MATCH_MARGIN = 0.05  # 第一名和第二名差不到这么多，就算是「分不清」，不认
_SCORE_CORR_WEIGHT = 0.6  # 颜色分布占六成
_SCORE_GRAY_WEIGHT = 0.4  # 灰度轮廓占四成
_FEATURE_MASK_RATIO = 0.40  # 只比头像中间这块圆形区域；四周是深色卡片背景，比重越大越容易把不同的人认成同一个


class AvatarBook:
    """头像库：按角色名存 64×64 的小图，并提供「这张头像最像谁」的查询。"""

    def __init__(self, data_dir: str) -> None:
        self.avatar_dir = os.path.join(data_dir, 'data', 'avatars')

    # ---------- 存档 ----------

    def _ensure_dir(self) -> bool:
        try:
            os.makedirs(self.avatar_dir, exist_ok=True)
            return True
        except Exception:
            log.warning('头像库：建目录失败 %s', self.avatar_dir, exc_info=True)
            return False

    def path_of(self, name: str) -> str:
        safe = str(name).replace('\\', '_').replace('/', '_').strip()
        return os.path.join(self.avatar_dir, f'{safe}.png')

    def has(self, name: str) -> bool:
        return os.path.exists(self.path_of(name))

    def learn(self, name: str, image: np.ndarray | None, rect: tuple[int, int, int, int]) -> bool:
        """把 image 上 rect 那块头像存成 name 的模板；已经有了就不覆盖。"""
        if not name or image is None:
            return False
        if self.has(name):
            return True
        crop = self._crop(image, rect)
        if crop is None:
            return False
        # 防互相污染：这块头像如果已经很像库里的「别人」（≥0.90），说明这一行很可能读错人了，
        # 先不存，免得把别人的脸存成这个名字、以后越认越错。
        names, feats = self._load_all()
        if names:
            hist, gray, mask = self._feature(crop)
            for other_name, (h, g, m) in zip(names, feats):
                if other_name == name:
                    continue
                corr = float(cv2.compareHist(hist, h, cv2.HISTCMP_CORREL))
                mae = float(np.mean(np.abs(gray[mask] - g[m]))) / 255.0
                score = _SCORE_CORR_WEIGHT * corr + _SCORE_GRAY_WEIGHT * (1.0 - mae)
                if score >= 0.90:
                    log.info('头像库：这块头像已经很像「%s」（%.2f），这次先不存成「%s」',
                             other_name, score, name)
                    return False
        if not self._ensure_dir():
            return False
        try:
            # cv2.imwrite 写不了中文路径（角色名是中文），所以自己编码再写字节。
            ok, buf = cv2.imencode('.png', crop)
            if not ok:
                return False
            buf.tofile(self.path_of(name))
            log.info('头像库：第一次见到「%s」，把它的头像存下来了', name)
            return True
        except Exception:
            log.warning('头像库：存「%s」的头像失败', name, exc_info=True)
            return False

    # ---------- 认人 ----------

    def match(
        self,
        image: np.ndarray | None,
        rect: tuple[int, int, int, int],
    ) -> tuple[str, float] | None:
        """rect 这块头像最像库里的谁；没库、没裁到、都不够像就返回 None。"""
        crop = self._crop(image, rect)
        if crop is None:
            return None
        names, feats = self._load_all()
        if not names:
            return None
        hist, gray, mask = self._feature(crop)
        best_name, best_score = '', -1.0
        second_score = -1.0
        for name, (h, g, m) in zip(names, feats):
            corr = float(cv2.compareHist(hist, h, cv2.HISTCMP_CORREL))
            mae = float(np.mean(np.abs(gray[mask] - g[m]))) / 255.0
            score = _SCORE_CORR_WEIGHT * corr + _SCORE_GRAY_WEIGHT * (1.0 - mae)
            if score > best_score:
                best_name, second_score = name, best_score
                best_score = score
            elif score > second_score:
                second_score = score
        if best_score < MIN_MATCH_SCORE:
            log.info('头像库：这块头像最像「%s」，但只有 %.2f（不够像），先不认', best_name, best_score)
            return None
        # 两个角色长得像时，宁可说「分不清」也不要乱认：第一名和第二名差得太近就不认。
        if second_score >= 0 and best_score - second_score < MIN_MATCH_MARGIN:
            log.info('头像库：像「%s」（%.2f）也像别人（%.2f），分不清，先不认',
                     best_name, best_score, second_score)
            return None
        log.info('头像库：靠头像认出是「%s」（%.2f）', best_name, best_score)
        return best_name, best_score

    # ---------- 内部 ----------

    def _load_all(self) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        names: list[str] = []
        feats: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if not os.path.isdir(self.avatar_dir):
            return names, feats
        for fn in sorted(os.listdir(self.avatar_dir)):
            if not fn.lower().endswith('.png'):
                continue
            img = cv2.imdecode(np.fromfile(os.path.join(self.avatar_dir, fn), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            names.append(os.path.splitext(fn)[0])
            feats.append(self._feature(img))
        return names, feats

    @staticmethod
    def _crop(image: np.ndarray | None, rect: tuple[int, int, int, int]) -> np.ndarray | None:
        if image is None:
            return None
        # 框架截图是 RGB 顺序，统一转成 BGR 再存（读回来 imdecode 也是 BGR），这样存档和比对是同一种颜色顺序。
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in rect]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = image[y1:y2, x1:x2]
        return cv2.resize(crop, (AVATAR_SIZE, AVATAR_SIZE), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _feature(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 只算中间那块圆：头像四周是深色卡片底，一旦算进去，不同角色之间也会很像（实测 0.94~0.96），
        # 容易被判成「分不清」、还会拦住新头像入库。只看中间圆之后，同一个人 1.00、别人 ≤0.87。
        small = cv2.resize(img_bgr, (32, 32), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        yy, xx = np.ogrid[:32, :32]
        mask = (((xx - 15.5) ** 2 + (yy - 15.5) ** 2) <= (32 * _FEATURE_MASK_RATIO) ** 2).astype(np.uint8) * 255
        hist = cv2.calcHist([hsv], [0, 1], mask, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype('float32')
        return hist.flatten().astype('float32'), gray, mask.astype(bool)


def _builtin_avatar_dir() -> str:
    """插件自带的那几张头像（随包发布，作为「出厂模板」）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), 'data', 'avatars')


def seed_avatars(target_dir: str) -> int:
    """把插件自带的头像补进用户的头像库（同名的不覆盖，用户自己学到的优先）。"""
    src_dir = _builtin_avatar_dir()
    if not os.path.isdir(src_dir):
        return 0
    try:
        os.makedirs(target_dir, exist_ok=True)
    except Exception:
        return 0
    copied = 0
    for name in sorted(os.listdir(src_dir)):
        if not name.lower().endswith('.png'):
            continue
        dst = os.path.join(target_dir, name)
        if os.path.exists(dst):
            continue
        try:
            shutil.copy2(os.path.join(src_dir, name), dst)
            copied += 1
        except Exception:
            log.warning('头像库：预置头像 %s 复制失败', name, exc_info=True)
    if copied:
        log.info('头像库：从插件自带的模板补了 %d 张头像', copied)
    return copied


def build_book(plugin_data_dir: str) -> AvatarBook:
    seed_avatars(os.path.join(plugin_data_dir, 'data', 'avatars'))
    return AvatarBook(plugin_data_dir)


__all__ = ['AvatarBook', 'AVATAR_SIZE', 'MIN_MATCH_SCORE', 'build_book', 'seed_avatars']
