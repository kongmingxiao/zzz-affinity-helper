"""每个角色「出发时点哪张地点卡、到了之后去哪」的配置。

存在 `data/characters/<角色名>/meet.yml`。一个角色可能有好几个区域，
按顺序写在 `places` 下面（程序按这个顺序找卡）：

    places:
      - place: 光映广场      # 游戏「选择同行区域」页面上那张卡的文字（点哪张卡）
        spot:                # 到了以后具体去哪（只用来写屏幕提示，可以填多个）
          - 豪宅广告
          - 喵吉
      - place: 厄匹斯港
        spot: 灯塔一楼门口

老格式（只有一个区域）也照样能读：

    place: 光映广场
    spot: HIA俱乐部

只有一个去处时写成 `spot: HIA俱乐部` 也行。设置页的「选项规则表」里可以按角色改；
空值等于「不填，照旧走原来的逻辑」。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from one_dragon.utils import yaml_utils
from one_dragon.utils.log_utils import log

from ..const import APP_ID

MEET_FILE_NAME = 'meet.yml'
PLACE_KEY = 'place'
SPOT_KEY = 'spot'
PLACES_KEY = 'places'
# 设置页「选择目的地」按角色指定「这一趟去哪个地区」。
# 单独存一个文件（data/destinations.yml），不往 meet.yml 里混：
# meet.yml 里的是攻略表整理出来的同行地点，和玩家手设的「我要去哪」分开，互不覆盖。
DESTINATIONS_FILE_NAME = 'destinations.yml'
# 设置页「选择目的地」能选的地区名，和 `companion_area.CompanionAreaMixin.AREA_CARD_TEXTS`
# 里的真实卡名保持一致（EMPTY / UNKNOWN 这些占位卡名不算）。
DESTINATION_AREAS: tuple[str, ...] = (
    '六分街',
    '光映广场',
    '芭莱大厦前',
    '野火镇',
    '热望角',
    '治安局办事处',
    '厄匹斯港',
    '澄辉坪',
    '绮梦度假村',
    '布亚斯特',
    '斯科特哨站',
    '黑雁工地旧址',
    '维尔乌姆',
)
_EMPTY_FILE_TEXT = (
    '# 这个角色的同行地点：place=出发时点哪张卡，spot=到了以后具体去哪（写在屏幕提示里，可多个）；'
    '留空表示不指定（在设置页的「选项规则表」里填）\n'
)


_BUILTIN_CHARACTERS_DIR = Path(__file__).resolve().parents[1] / 'data' / 'characters'
# 第一次算出来的用户目录缓存，避免每次调用都扫一遍文件
_user_characters_dir: Path | None = None


def builtin_characters_dir() -> Path:
    """插件包里自带的角色文件夹（只读；插件升级时会被整包替换，所以只当出厂模板用）。"""
    return _BUILTIN_CHARACTERS_DIR


def user_characters_dir() -> Path:
    """用户在 plugin_data 里的角色文件夹（可写；插件升级不会动这里）。"""
    # 本文件在 plugins/affinity_helper/operation/ 下，再往上三层才是仓库根目录
    return Path(__file__).resolve().parents[3] / 'plugin_data' / APP_ID / 'data' / 'characters'


def shipped_snapshot_dir() -> Path:
    """记录每个文件「上一次随插件发出去的样子」，用来判断用户有没有改过这个文件。"""
    return user_characters_dir().parent / '_shipped'


def _write_bytes(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())


def sync_characters_from_builtin() -> Path:
    """把用户目录准备出来：缺的补上，用户改过的一律不覆盖。

    规则：
    - 用户目录里没有这个文件 → 从包里复制过来（第一次运行、或者新版新增的角色/地点）。
    - 用户目录里有、且内容和「上次随插件发布的样子」一样 → 说明用户没改过，
      用新版内容覆盖（这样新版修正的表格能送到用户手上）。
    - 用户目录里有、内容和「上次发布的样子」不一样 → 用户改过，保留不动。
    - 用户目录里有、但没有记录过发布版本（老版本升级上来）→ 没法判断改没改，
      保守起见不动它，只把当前内容记成基线。
    """
    builtin = builtin_characters_dir()
    user = user_characters_dir()
    shipped = shipped_snapshot_dir()
    user.mkdir(parents=True, exist_ok=True)
    if not builtin.is_dir():
        return user
    # 包里有的角色文件夹，用户目录里也建一个同名的（哪怕里面还没文件）：
    # 这样「在插件包里新建一个角色文件夹」也能被认出来，不会因为目录不存在就看不见。
    for src_dir in sorted(builtin.iterdir()):
        if src_dir.is_dir():
            (user / src_dir.name).mkdir(parents=True, exist_ok=True)
    for src in sorted(builtin.rglob('*.yml')):
        rel = src.relative_to(builtin)
        dst = user / rel
        snap = shipped / rel
        if not dst.is_file():
            _write_bytes(src, dst)
            _write_bytes(src, snap)
            continue
        if snap.is_file():
            if dst.read_bytes() == snap.read_bytes():
                if dst.read_bytes() != src.read_bytes():
                    dst.write_bytes(src.read_bytes())
                snap.write_bytes(src.read_bytes())
        else:
            _write_bytes(dst, snap)
    return user


def characters_dir() -> Path:
    """角色文件夹：优先用 plugin_data 里的用户目录，第一次调用时用包里那份铺底。"""
    global _user_characters_dir
    if _user_characters_dir is not None:
        return _user_characters_dir
    try:
        _user_characters_dir = sync_characters_from_builtin()
    except OSError as exc:
        log.warning('好感度助手：用户数据目录准备失败（%s），先退回插件内置的 data/characters', exc)
        _user_characters_dir = builtin_characters_dir()
    return _user_characters_dir


_NAME_STRIP_CHARS = ' \u3000·・•．.、'


def drop_generic_form_names(names: list[str], extras: list[str]) -> list[str]:
    """去掉多形态共用的「光杆名字」。

    同一个角色有多个形态时，游戏里用的是完整名字（德蕾琪娜·挽昼 / 林德薇恩·挽昼 / 艾尔妲·挽昼），
    而角色表里还留着一个光杆名字「挽昼」。这个光杆名字分不清是哪一个形态，选中它没法对应
    到具体的角色文件夹，所以在列表里去掉它 —— 只要有两个以上的角色文件夹以它结尾，就认为它
    是多形态的共用名。`extras` 是 `data/characters` 下的文件夹名。
    """
    def plain(text: str) -> str:
        for ch in _NAME_STRIP_CHARS:
            text = text.replace(ch, '')
        return text

    plain_extras = [plain(item) for item in extras]
    result: list[str] = []
    for name in names:
        base = plain(name)
        forms = [
            item for item in plain_extras
            if item != base and item.endswith(base) and len(item) >= len(base) + 2
        ]
        if name not in extras and len(forms) >= 2:
            continue
        result.append(name)
    return result


def resolve_character_name(characters_dir: Path, agent: str) -> str:
    """把写出来的角色名对到已有的角色文件夹名。

    角色文件夹名里可能带间隔号（「德蕾琪娜·挽昼」），用户在设置页手打时常常不打那个点。
    直接按名字拼路径会另建一个空文件夹、规则看着像丢了，所以先按去掉间隔号的名字找一遍
    已有的文件夹；找不到就原样返回（当作新角色）。
    """
    name = (agent or '').strip()
    if not name or not characters_dir.is_dir():
        return name
    if (characters_dir / name).is_dir():
        return name

    def plain(text: str) -> str:
        for ch in _NAME_STRIP_CHARS:
            text = text.replace(ch, '')
        return text

    target = plain(name)
    if not target:
        return name
    for path in characters_dir.iterdir():
        if path.is_dir() and plain(path.name) == target:
            return path.name
    return name


def meet_file_path(characters_dir: Path, agent: str) -> Path | None:
    """角色名对应的 meet.yml 路径；角色名为空返回 None。"""
    name = resolve_character_name(characters_dir, agent)
    if not name or '/' in name or '\\' in name:
        return None
    return characters_dir / name / MEET_FILE_NAME


def _read_meet_data(characters_dir: Path, agent: str) -> dict:
    path = meet_file_path(characters_dir, agent)
    if path is None or not path.is_file():
        return {}
    try:
        with path.open('r', encoding='utf-8') as file:
            data = yaml_utils.safe_load(file)
    except Exception as exc:
        log.warning('好感度助手：同行地点配置 %s 读取失败，已忽略：%s', path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def _clean(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _clean_list(value: object) -> list[str]:
    """把配置里的 spot 统一成字符串列表：单个字符串算一项，列表逐项去空去重。"""
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        result: list[str] = []
        for item in value:
            if not isinstance(item, str):
                continue
            text = item.strip()
            if text and text not in result:
                result.append(text)
        return result
    return []


def _clean_pairs(value: object) -> list[tuple[str, list[str]]]:
    """把 `places` 列表统一成 [(地点, [去处…]), …]：去空、同地点合并、顺序不变。"""
    if not isinstance(value, (list, tuple)):
        return []
    result: list[tuple[str, list[str]]] = []
    for item in value:
        if isinstance(item, dict):
            place = _clean(item.get(PLACE_KEY)) or ''
            spots = _clean_list(item.get(SPOT_KEY))
        elif isinstance(item, str):
            place = item.strip()
            spots = []
        else:
            continue
        if not place and not spots:
            continue
        for index, (old_place, old_spots) in enumerate(result):
            if old_place == place:
                merged = list(old_spots)
                for spot in spots:
                    if spot not in merged:
                        merged.append(spot)
                result[index] = (place, merged)
                break
        else:
            result.append((place, spots))
    return result


def read_meet_places(characters_dir: Path, agent: str) -> list[tuple[str, list[str]]]:
    """读出这个角色的全部同行区域（点哪张卡 + 到了去哪）；没配置返回空列表。

    新格式读 `places`；老格式（只有 `place` / `spot`）也认，当成只有一个区域。
    """
    data = _read_meet_data(characters_dir, agent)
    pairs = _clean_pairs(data.get(PLACES_KEY))
    if pairs:
        return pairs
    place = _clean(data.get(PLACE_KEY)) or ''
    spots = _clean_list(data.get(SPOT_KEY))
    if place or spots:
        return [(place, spots)]
    return []


def read_meet_place(characters_dir: Path, agent: str) -> str | None:
    """读出这个角色的第一个同行地点（点哪张卡）；没配置或读失败返回 None。"""
    pairs = read_meet_places(characters_dir, agent)
    if not pairs:
        return None
    return _clean(pairs[0][0])


def read_meet_spot(characters_dir: Path, agent: str) -> list[str]:
    """读出这个角色第一个区域的具体去处（可能多个，写在提示里）；没配置返回空列表。"""
    pairs = read_meet_places(characters_dir, agent)
    if not pairs:
        return []
    return list(pairs[0][1])


def collect_meet_places(
    characters_dir: Path,
    known_places: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """列出可选的区域名：已知的卡片文字排在前面，再把 meet.yml 里出现过的补在后面。

    设置页「选项规则表」的「同行地点」下拉用这个填候选，玩家也可以直接手打。
    """
    result: list[str] = []
    for name in known_places:
        text = (name or '').strip()
        if text and text not in result:
            result.append(text)
    if not characters_dir.is_dir():
        return result
    for child in sorted(characters_dir.iterdir()):
        if not child.is_dir():
            continue
        for place, _ in read_meet_places(characters_dir, child.name):
            text = (place or '').strip()
            if text and text not in result:
                result.append(text)
    return result


def collect_meet_spots(characters_dir: Path) -> dict[str, list[str]]:
    """统计每个区域下出现过的去处：{区域: [去处…]}，按出现顺序、同区域去重。

    设置页「选项规则表」的「具体去哪」下拉用这个填候选。
    """
    result: dict[str, list[str]] = {}
    if not characters_dir.is_dir():
        return result
    for child in sorted(characters_dir.iterdir()):
        if not child.is_dir():
            continue
        for place, spots in read_meet_places(characters_dir, child.name):
            text = (place or '').strip()
            if not text:
                continue
            bucket = result.setdefault(text, [])
            for spot in spots:
                item = (spot or '').strip()
                if item and item not in bucket:
                    bucket.append(item)
    return result


def write_meet_place(
    characters_dir: Path,
    agent: str,
    place: str | None,
    spot: str | list[str] | None = None,
) -> None:
    """把同行地点写回角色文件夹；两个都为空时只留一行注释，不留空项。

    spot 可以是一句地名，也可以是多个（列表）；多个会一行一个写在 `spot:` 下面。
    """
    path = meet_file_path(characters_dir, agent)
    if path is None:
        raise ValueError('角色名为空，无法保存同行地点')
    path.parent.mkdir(parents=True, exist_ok=True)
    place_text = (place or '').strip()
    spots = _clean_list(spot)
    if not place_text and not spots:
        path.write_text(_EMPTY_FILE_TEXT, encoding='utf-8')
        return
    lines: list[str] = []
    if place_text:
        lines.append(f'place: {place_text}')
    if len(spots) == 1:
        lines.append(f'spot: {json.dumps(spots[0], ensure_ascii=False)}')
    elif spots:
        lines.append('spot:')
        for item in spots:
            lines.append(f'  - {json.dumps(item, ensure_ascii=False)}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_meet_places(
    characters_dir: Path,
    agent: str,
    entries: list[tuple[str, list[str]]],
) -> None:
    """把多个同行区域写回角色文件夹（`places` 列表）；全都为空时只留一行注释。"""
    path = meet_file_path(characters_dir, agent)
    if path is None:
        raise ValueError('角色名为空，无法保存同行地点')
    cleaned = _clean_pairs([
        {PLACE_KEY: place, SPOT_KEY: spots} for place, spots in entries
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cleaned:
        path.write_text(_EMPTY_FILE_TEXT, encoding='utf-8')
        return
    lines: list[str] = ['places:']
    for place, spots in cleaned:
        lines.append(f'  - place: {json.dumps(place, ensure_ascii=False)}')
        if len(spots) == 1:
            lines.append(f'    spot: {json.dumps(spots[0], ensure_ascii=False)}')
        elif spots:
            lines.append('    spot:')
            for item in spots:
                lines.append(f'      - {json.dumps(item, ensure_ascii=False)}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def destinations_file(characters_dir: Path) -> Path:
    """`destinations.yml` 的位置：和 characters 文件夹平级，放在 data 目录下。"""
    return characters_dir.parent / DESTINATIONS_FILE_NAME


def read_rule_places(characters_dir: Path, agent: str) -> list[str]:
    """把规则表里写的地点归到地区：只看它属于哪个已知地区（六分街/光映广场…）。"""
    path = characters_dir / resolve_character_name(characters_dir, agent) / 'rules.yml'
    if not (agent or '').strip() or not path.is_file():
        return []
    try:
        with path.open('r', encoding='utf-8') as file:
            data = yaml_utils.safe_load(file)
    except Exception as exc:
        log.warning('好感度助手：规则表 %s 读取失败，已忽略：%s', path, exc)
        return []
    if not isinstance(data, list):
        return []
    known = collect_known_areas(characters_dir)
    result: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        raw = item.get(PLACE_KEY)
        if not isinstance(raw, str):
            continue
        text = raw.strip()
        if not text:
            continue
        hit = ''
        for area in known:
            if area and area in text and len(area) > len(hit):
                hit = area
        if hit and hit not in result:
            result.append(hit)
    return result


def read_rule_spots(characters_dir: Path, agent: str, area: str) -> list[str]:
    """规则表里属于这个地区的地点名（去掉地区前缀），用来在弹幕上告诉玩家具体走哪。

    例如安比的规则表写「六分街报刊亭」，area=六分街时返回 ['报刊亭']。
    规则表里没有这个地区的地点就返回空 —— 不拿同行地点表去猜（用户 m20262）。
    """
    name = resolve_character_name(characters_dir, agent)
    target = (area or '').strip()
    path = characters_dir / name / 'rules.yml'
    if not name or not target or not path.is_file():
        return []
    try:
        with path.open('r', encoding='utf-8') as file:
            data = yaml_utils.safe_load(file)
    except Exception as exc:
        log.warning('好感度助手：规则表 %s 读取失败，已忽略：%s', path, exc)
        return []
    if not isinstance(data, list):
        return []
    result: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        raw = item.get(PLACE_KEY)
        if not isinstance(raw, str):
            continue
        text = raw.strip()
        if target not in text:
            continue
        spot = text.replace(target, '', 1).strip(' 　·、-—:：')
        # 「邀约·录像店」「偶遇·报刊亭」这种前缀去掉，只留地点名。
        for prefix in ('邀约·', '偶遇·', '邀约', '偶遇'):
            if spot.startswith(prefix):
                spot = spot[len(prefix):].strip(' 　·、-—:：')
                break
        # 「进入报刊亭退出」「靠近玩具店门口」这类是操作的备注，不是能走到的地点名，跳过。
        if any(word in spot for word in ('进入', '退出', '靠近', '出来')):
            continue
        if spot and spot not in result:
            result.append(spot)
    return result


def collect_known_areas(characters_dir: Path) -> list[str]:
    """所有角色同行地点里出现过的地区名 + 固定地区表，长的排前面（避免「六分街」抢掉更长的名字）。"""
    areas: list[str] = []
    for name in DESTINATION_AREAS:
        if name not in areas:
            areas.append(name)
    try:
        for folder in characters_dir.iterdir():
            if not folder.is_dir():
                continue
            for place, _spots in read_meet_places(characters_dir, folder.name):
                if place and place not in areas:
                    areas.append(place)
    except Exception as exc:
        log.warning('好感度助手：汇总同行地区失败：%s', exc)
    return sorted(areas, key=len, reverse=True)


def read_destinations(characters_dir: Path) -> dict[str, list[str]]:
    """读出全部「角色 → 地区列表」；文件不存在或读坏了都返回空字典。

    旧版每个角色只存一个地区（字符串），这里一并兼容：字符串会当成只有一个的列表。
    """
    path = destinations_file(characters_dir)
    if not path.is_file():
        return {}
    try:
        data = yaml_utils.safe_load(path.read_text(encoding='utf-8'))
    except Exception:
        log.warning('读取 destinations.yml 失败，按没有设置处理', exc_info=True)
        return {}
    if not isinstance(data, dict):
        return {}
    result: dict[str, list[str]] = {}
    for name, value in data.items():
        agent = str(name).strip()
        if not agent:
            continue
        if isinstance(value, (list, tuple)):
            places = [str(item).strip() for item in value if str(item).strip()]
        else:
            text = str(value or '').strip()
            places = [text] if text else []
        if places:
            result[agent] = places
    return result


def read_destination_list(characters_dir: Path, agent: str) -> list[str]:
    """读出这个角色设的全部同行地区；没设返回空列表。"""
    name = resolve_character_name(characters_dir, agent)
    if not name:
        return []
    return read_destinations(characters_dir).get(name, [])


def read_destination(characters_dir: Path, agent: str) -> str | None:
    """读出这个角色设的第一个同行地区（旧接口，给只认单个地区的地方用）。"""
    places = read_destination_list(characters_dir, agent)
    return places[0] if places else None


def write_destinations(characters_dir: Path, agent: str, places: list[str] | None) -> None:
    """保存某个角色的同行地区列表；传空列表/None 就是删掉这个角色的设置。"""
    name = (agent or '').strip()
    if not name:
        raise ValueError('角色名为空，无法保存目的地')
    data = read_destinations(characters_dir)
    cleaned: list[str] = []
    for item in places or []:
        text = str(item or '').strip()
        if text and text not in cleaned:
            cleaned.append(text)
    if cleaned:
        data[name] = cleaned
    else:
        data.pop(name, None)
    path = destinations_file(characters_dir)
    if not data:
        if path.is_file():
            path.write_text('# 设置页「选择目的地」：每个角色一行，可以写多个地区（YAML 列表）\n', encoding='utf-8')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ['# 设置页「选择目的地」：每个角色一行，可以写多个地区（YAML 列表）']
    for key in sorted(data):
        lines.append(f'{key}:')
        for place in data[key]:
            lines.append(f'  - {json.dumps(place, ensure_ascii=False)}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_destination(characters_dir: Path, agent: str, place: str | None) -> None:
    """保存某个角色唯一的同行地区（旧接口）；place 传空就是删掉这个角色的设置。"""
    text = (place or '').strip()
    write_destinations(characters_dir, agent, [text] if text else [])
