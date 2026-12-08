"""选项决策引擎：纯函数，方便单独测试，不依赖游戏画面或 OCR。"""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from one_dragon.utils import yaml_utils
from one_dragon.utils.log_utils import log

DEFAULT_OPTION_FIRST = 'first'
DEFAULT_OPTION_LAST = 'last'

RULE_AGENT_ALL = '*'

_AGENT_MATCH_CUTOFF = 0.6
_NO_RULE_ORDER = 10 ** 6

# 「别乱摸」避让：小黑的对话里只要提到受伤、疼之类，就绝不选「摸摸」类选项。
PET_OPTION_WORDS = ('摸摸',)
PET_BLOCK_AGENTS = ('小黑', '猫')
HURT_WORDS = ('受伤', '伤口', '包扎', '敷药', '疼', '瘀', '淤')


_AGENT_STRIP_CHARS = ' \u3000·・•．.、●○◆◇▲△「」『』《》〈〉（）()[]【】'


def _plain_agent(name: str) -> str:
    """去掉名字里的间隔号和括号，两边都归一化再比。

    规则文件里可以写带间隔号的全名（「德蕾琪娜·挽昼」），画面上读到的名字不带，
    不归一化就会全等和模糊匹配都落空，规则永远用不上。
    """
    for ch in _AGENT_STRIP_CHARS:
        name = name.replace(ch, '')
    return name


def _agent_matches(rule_agent: str, agent: str) -> bool:
    """判断规则里的角色名是否匹配当前角色：通配符、全等或模糊匹配。"""
    if not rule_agent or not agent:
        return False
    if rule_agent == RULE_AGENT_ALL:
        return True
    plain_rule = _plain_agent(rule_agent)
    plain_agent = _plain_agent(agent)
    if plain_rule == plain_agent:
        return True
    return difflib.SequenceMatcher(None, plain_rule, plain_agent).ratio() >= _AGENT_MATCH_CUTOFF


def _rule_score(option: str, rule: dict[str, Any]) -> float:
    """计算单个选项在一条规则下的得分。关键词越靠前，加权越高。"""
    priority = rule.get('option_priority') or []
    if not isinstance(priority, list):
        return 0.0
    try:
        base = float(rule.get('score', 1.0))
    except (TypeError, ValueError):
        base = 1.0
    total = 0.0
    for index, keyword in enumerate(priority):
        if keyword and isinstance(keyword, str) and keyword in option:
            total += base * (len(priority) - index)
    return total


def _pet_blocked(agent: str, option: str, dialogue_text: str) -> bool:
    """小黑受伤时不许摸：带「摸摸」的选项，且这一屏文字里提到受伤/疼，就避让。"""
    if not option or not any(word in option for word in PET_OPTION_WORDS):
        return False
    if not any(name in agent for name in PET_BLOCK_AGENTS):
        return False
    return any(word in dialogue_text for word in HURT_WORDS)


def rule_dialogue_keywords(rule: dict[str, Any]) -> list[str]:
    """取出规则里填的「对话关键词」（前置条件）；支持字符串或列表。"""
    raw = rule.get('condition')
    if isinstance(raw, str):
        text = raw
    elif isinstance(raw, list):
        text = '、'.join(str(item) for item in raw)
    else:
        return []
    keywords: list[str] = []
    for piece in text.replace('，', '、').replace(',', '、').split('、'):
        word = piece.strip()
        if word and word not in keywords:
            keywords.append(word)
    return keywords


def _rule_triggered(rule: dict[str, Any], dialogue_text: str) -> bool:
    """规则里填了对话关键词、且这一屏对话里出现了，就算「触发」。"""
    keywords = rule_dialogue_keywords(rule)
    if not keywords or not dialogue_text:
        return False
    return any(word in dialogue_text for word in keywords)


def rule_is_negative(rule: dict[str, Any]) -> bool:
    """分数为负数的规则：这条规则命中哪个选项，哪个选项就不选。"""
    try:
        return float(rule.get('score', 1.0)) < 0
    except (TypeError, ValueError):
        return False


def _rule_blocks(rule: dict[str, Any], option: str, dialogue_text: str) -> bool:
    """负数规则是否把某个选项排除掉。

    填了「对话关键词」的负数规则，只有这一屏对话里出现该词时才生效；
    没填关键词的负数规则，对上了就一直生效。
    """
    if not rule_is_negative(rule):
        return False
    if _rule_score(option, rule) >= 0:
        return False
    if rule_dialogue_keywords(rule) and not _rule_triggered(rule, dialogue_text):
        return False
    return True


def needs_dialogue(
    agent: str,
    options: list[str],
    rules: list[dict[str, Any]],
) -> bool:
    """这一轮要不要额外读整屏对话文字：只有「带对话关键词、且它的选项真出现在屏幕上」的规则才需要。"""
    for rule in rules:
        if not rule.get('enabled', False):
            continue
        if not _agent_matches(str(rule.get('agent', '')), agent):
            continue
        if not rule_dialogue_keywords(rule):
            continue
        if any(_rule_score(option, rule) != 0 for option in options):
            return True
    return False


def choose_option(
    agent: str,
    options: list[str],
    rules: list[dict[str, Any]],
    default_option: str,
    dialogue_text: str = '',
) -> int:
    """选出最优选项的下标；没有选项返回 -1。

    打分规则：对每个选项，累加所有「角色匹配且启用」的规则得分；
    得分相同时按「命中的最早规则顺序 → 屏幕位置（靠上优先）」打破平局。
    所有选项都没有命中规则时，按 default_option 取第一个或最后一个。

    两件事会额外用到 dialogue_text（这一屏识别到的全部文字）：
    1. 「别乱摸」避让：小黑的对话里提到受伤/疼，就绝不选带「摸摸」的选项；
    2. 「对话关键词」触发：规则里填了关键词（如「饿」），这一屏对话里出现该词，
       这条规则就算触发——触发的那条规则对上的选项，优先于其它所有选项。
    3. 分数为负数的规则：对上的选项直接排除（等于「不要选这个选项」）。
    """
    if not options:
        return -1

    blocked = {
        position
        for position, option in enumerate(options)
        if _pet_blocked(agent, option, dialogue_text)
    }
    for position in sorted(blocked):
        log.info(
            '好感度助手：%s 的对话里提到受伤，跳过「摸摸」类选项「%s」',
            agent, options[position],
        )

    # 负数规则：命中哪个选项就排除哪个（分数 -3~3，负数表示不要选）
    for position, option in enumerate(options):
        for rule in rules:
            if not rule.get('enabled', False):
                continue
            if not _agent_matches(str(rule.get('agent', '')), agent):
                continue
            if not _rule_blocks(rule, option, dialogue_text):
                continue
            blocked.add(position)
            log.info(
                '好感度助手：规则「%s」的分数是 %s（负数），不选它命中的选项「%s」',
                rule.get('id', ''), rule.get('score', 0.0), option,
            )
            break

    triggered_order: dict[str, int] = {}
    for order, rule in enumerate(rules):
        if not rule.get('enabled', False):
            continue
        if not _agent_matches(str(rule.get('agent', '')), agent):
            continue
        if _rule_triggered(rule, dialogue_text):
            triggered_order[str(rule.get('id', order))] = order
            log.info(
                '好感度助手：对话里出现「%s」，优先按规则「%s」选选项',
                '/'.join(rule_dialogue_keywords(rule)), rule.get('id', ''),
            )

    best_index = 0
    best_key: tuple[int, float, float, int, int] | None = None
    any_matched = False

    for position, option in enumerate(options):
        if position in blocked:
            continue
        total_score = 0.0
        trigger_score = 0.0
        triggered = False
        earliest_order = _NO_RULE_ORDER
        for order, rule in enumerate(rules):
            if not rule.get('enabled', False):
                continue
            if not _agent_matches(str(rule.get('agent', '')), agent):
                continue
            score = _rule_score(option, rule)
            if score > 0:
                total_score += score
                any_matched = True
                earliest_order = min(earliest_order, order)
                if str(rule.get('id', order)) in triggered_order:
                    triggered = True
                    trigger_score += score

        # 先看「对话关键词触发了没有」，再看得分、最早命中的规则顺序、靠上的位置
        key = (1 if triggered else 0, trigger_score, total_score, -earliest_order, -position)
        if best_key is None or key > best_key:
            best_key = key
            best_index = position

    if best_key is None:
        # 所有选项都被避让掉了：退回默认选项（第一个或最后一个）。
        return len(options) - 1 if default_option == DEFAULT_OPTION_LAST else 0
    if not any_matched:
        # 没有命中规则：默认选项若被避让就取剩下的第一个/最后一个。
        fallback = len(options) - 1 if default_option == DEFAULT_OPTION_LAST else 0
        if fallback not in blocked:
            return fallback
        available = [index for index in range(len(options)) if index not in blocked]
        return available[0] if available else fallback

    return best_index


def _normalize_rule(raw: Any) -> dict[str, Any] | None:
    """把一条原始规则整理成标准结构；格式不对返回 None。"""
    if not isinstance(raw, dict):
        return None
    rule_id = raw.get('id')
    agent = raw.get('agent')
    if not isinstance(rule_id, str) or not rule_id or not isinstance(agent, str) or not agent:
        return None
    priority = raw.get('option_priority') or []
    if not isinstance(priority, list):
        priority = []
    try:
        score = float(raw.get('score', 1.0))
    except (TypeError, ValueError):
        score = 1.0
    place = raw.get('place') or ''
    if not isinstance(place, str):
        place = ''
    # 任务时间：上午/下午/夜晚/凌晨/任意，只作说明，不参与打分
    task_time = raw.get('time') or ''
    if not isinstance(task_time, str):
        task_time = ''
    # 对话关键词（前置条件）：这一屏对话里出现这些词，这条规则就优先
    condition = raw.get('condition') or ''
    if not isinstance(condition, str):
        condition = '、'.join(str(item) for item in condition) if isinstance(condition, list) else ''
    return {
        'id': rule_id,
        'agent': agent,
        'option_priority': [str(k) for k in priority if k],
        'score': score,
        'enabled': bool(raw.get('enabled', False)),
        'place': place.strip(),
        'time': task_time.strip(),
        'condition': condition.strip(),
    }


def _read_yaml(path: Path) -> list[Any]:
    """读取规则 YAML；文件不存在或内容不是列表时返回空列表。"""
    if not path.is_file():
        return []
    try:
        with path.open('r', encoding='utf-8') as file:
            data = yaml_utils.safe_load(file)
    except Exception as exc:
        log.warning('好感度助手：规则表 %s 读取失败，已忽略：%s', path, exc)
        return []
    if not isinstance(data, list):
        log.warning('好感度助手：规则表 %s 内容不是列表，已忽略', path)
        return []
    return data


def iter_builtin_rule_files(
    builtin_path: Path,
    characters_dir: Path | None = None,
) -> list[Path]:
    """列出内置规则文件：主表 + 每个角色文件夹下的 rules.yml。"""
    paths: list[Path] = []
    if builtin_path.is_file():
        paths.append(builtin_path)
    if characters_dir is not None and characters_dir.is_dir():
        for child in sorted(characters_dir.iterdir()):
            if not child.is_dir():
                continue
            rule_file = child / 'rules.yml'
            if rule_file.is_file():
                paths.append(rule_file)
        # 兼容直接放在角色目录根层的 yml
        for rule_file in sorted(characters_dir.glob('*.yml')):
            paths.append(rule_file)
    return paths


def load_rules(
    builtin_path: Path,
    user_path: Path | None = None,
    characters_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """加载规则表：内置主表 + 各角色文件夹打底，用户表按 id 覆盖或追加。"""
    merged: dict[str, dict[str, Any]] = {}
    for path in iter_builtin_rule_files(builtin_path, characters_dir):
        for raw in _read_yaml(path):
            rule = _normalize_rule(raw)
            if rule is not None:
                merged[rule['id']] = rule

    if user_path is not None:
        for raw in _read_yaml(user_path):
            rule = _normalize_rule(raw)
            if rule is not None:
                merged[rule['id']] = rule

    return list(merged.values())
