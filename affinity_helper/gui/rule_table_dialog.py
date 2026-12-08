"""选项规则表弹窗：按角色增删「好感度选项」并直接写回角色文件夹的 rules.yml。"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from dataclasses import dataclass
from typing import Any

from one_dragon.utils import yaml_utils
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QPlainTextEdit,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    EditableComboBox,
    FluentIcon,
    LineEdit,
    MessageBoxBase,
    PushButton,
    SubtitleLabel,
    TableWidget,
)

from zzz_od.game_data.agent import AgentEnum

from ..operation.meet_place import (
    collect_meet_places,
    collect_meet_spots,
    drop_generic_form_names,
    read_meet_places,
    resolve_character_name,
    write_meet_places,
)
SCORE_MIN = -3.0
SCORE_MAX = 3.0
MAX_KEYWORD_LENGTH = 20
MAX_KEYWORD_COUNT = 10
MAX_TEXT_LENGTH = 40


@dataclass
class _RuleIssue:
    """表格里的一处问题：index 是行号（0 起），field 用来跳到对应列。"""

    index: int
    field: str
    message: str

    def label(self) -> str:
        return f'第 {self.index + 1} 条「{self.field}」：{self.message}'


def _check_rule_row(raw: dict[str, Any], index: int, seen_keys: dict[str, int]) -> list[_RuleIssue]:
    """表格一行的本地校验（分数 -3~3、关键词非空、文字长度、重复）。"""
    issues: list[_RuleIssue] = []
    keywords = list(raw.get('option_priority') or [])
    if not keywords:
        issues.append(_RuleIssue(index, 'option_priority', '选项关键词不能为空'))
    if len(keywords) > MAX_KEYWORD_COUNT:
        issues.append(_RuleIssue(index, 'option_priority', f'关键词最多 {MAX_KEYWORD_COUNT} 个'))
    for word in keywords:
        if len(word) > MAX_KEYWORD_LENGTH:
            issues.append(_RuleIssue(index, 'option_priority', f'关键词「{word}」太长（最多 {MAX_KEYWORD_LENGTH} 字）'))
    score = raw.get('score')
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        issues.append(_RuleIssue(index, 'score', f'得分要填数字：{score}'))
    elif not SCORE_MIN <= float(score) <= SCORE_MAX:
        issues.append(
            _RuleIssue(
                index,
                'score',
                f'得分 {score} 超出范围：只能 {SCORE_MIN:g} ~ {SCORE_MAX:g}（负数表示不要选这个选项）',
            )
        )
    for field, label in (('condition', '对话关键词'), ('time', '时间'), ('place', '地点')):
        value = str(raw.get(field) or '')
        if len(value) > MAX_TEXT_LENGTH:
            issues.append(_RuleIssue(index, field, f'{label}太长（最多 {MAX_TEXT_LENGTH} 字）'))
    key = '|'.join(sorted(keywords))
    if keywords and key in seen_keys:
        issues.append(_RuleIssue(index, 'option_priority', f'和第 {seen_keys[key] + 1} 条的关键词完全一样'))
    elif keywords:
        seen_keys[key] = index
    return issues

# 表格的六列：顺序改了记得同步 _collect_rules
COLUMN_KEYWORDS = 0
COLUMN_CONDITION = 1
COLUMN_SCORE = 2
COLUMN_TIME = 3
COLUMN_PLACE = 4
COLUMN_ENABLED = 5

KEYWORD_SEPARATORS = ('、', ',', '，', '/', '／')
DEFAULT_SCORE = 1.0

# 「同行地点」下拉里先放已知的卡片文字；地图上新出现的地方可以直接手打
KNOWN_MEET_PLACES = (
    '六分街', '光映广场', '芭莱大厦前', '野火镇', '热望角',
    '厄匹斯港', '澄辉坪', '绮梦度假村', '布亚斯特', '斯科特哨站',
    '黑雁工地旧址', '治安局办事处',
    # 维尔乌姆是 3.0 的新区域，卡片文字还没在实机截图里确认过，先放进来待校准
    '维尔乌姆',
)

# 弹窗宽度：够放「选项关键词 + 时间 + 地点」三列文本
DIALOG_WIDTH = 900
TABLE_HEIGHT = 340


def rule_file_path(characters_dir: Path, agent: str) -> Path:
    """角色规则文件路径：data/characters/<角色>/rules.yml。

    角色名先对到已有的文件夹名：文件夹可能带间隔号（「德蕾琪娜·挽昼」），
    用户手打时常常不打那个点，直接按名字拼路径会另建一个空文件夹。
    """
    return characters_dir / resolve_character_name(characters_dir, agent) / 'rules.yml'


def read_rule_file(path: Path) -> list[dict[str, Any]]:
    """读 rules.yml；文件不存在或格式不对返回空列表。"""
    if not path.is_file():
        return []
    data = yaml_utils.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        return []
    rules: list[dict[str, Any]] = []
    for raw in data:
        if not isinstance(raw, dict):
            continue
        rule_id = raw.get('id')
        if not isinstance(rule_id, str) or not rule_id:
            continue
        keywords = raw.get('option_priority') or []
        if not isinstance(keywords, list):
            keywords = []
        try:
            score = float(raw.get('score', DEFAULT_SCORE))
        except (TypeError, ValueError):
            score = DEFAULT_SCORE
        rules.append({
            'id': rule_id,
            'option_priority': [str(item) for item in keywords if item],
            'score': score,
            'condition': str(raw.get('condition') or '').strip(),
            'place': str(raw.get('place') or '').strip(),
            'time': str(raw.get('time') or '').strip(),
            'enabled': bool(raw.get('enabled', True)),
        })
    return rules


def read_header_comments(path: Path) -> list[str]:
    """取文件开头的注释和空行，写回时原样保留。"""
    if not path.is_file():
        return []
    header: list[str] = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('#') or (not line.strip() and header is not None):
            if not line.strip() and not header:
                continue
            header.append(line)
            continue
        break
    return header


def _quote(text: str) -> str:
    """YAML 双引号字符串。"""
    return json.dumps(text, ensure_ascii=False)


def dump_rule_text(agent: str, header: list[str], rules: list[dict[str, Any]]) -> str:
    """把规则写成 rules.yml 的文本（保留原文件头注释）。"""
    lines: list[str] = list(header)
    if lines and lines[-1].strip():
        lines.append('')
    for rule in rules:
        lines.append(f"- id: {rule['id']}")
        lines.append(f"  agent: {agent}")
        keywords = ', '.join(_quote(str(item)) for item in rule['option_priority'])
        lines.append(f"  option_priority: [{keywords}]")
        lines.append(f"  score: {float(rule['score'])}")
        lines.append(f"  enabled: {'true' if rule['enabled'] else 'false'}")
        # 对话关键词（前置条件）：对话里出现这个词就优先选这条；空就不写这一行
        condition = str(rule.get('condition') or '').strip()
        if condition:
            lines.append(f"  condition: {_quote(condition)}")
        place = str(rule.get('place') or '').strip()
        if place:
            lines.append(f"  place: {_quote(place)}")
        # 任务时间只作说明；空就不写这一行，免得文件里多一行空值
        rule_time = str(rule.get('time') or '').strip()
        if rule_time:
            lines.append(f"  time: {_quote(rule_time)}")
    return '\n'.join(lines) + '\n'


class RuleTableDialog(MessageBoxBase):
    """按角色显示/编辑选项规则；保存时写回 data/characters/<角色>/rules.yml。"""

    def __init__(self, characters_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.characters_dir: Path = characters_dir
        self._rules: list[dict[str, Any]] = []
        self._header: list[str] = []
        self._meet_pairs: list[tuple[str, list[str]]] = []  # 同行区域：[(地点, [去处…]), …]
        self._last_issues: list[Any] = []
        self._loaded_agent: str = ''  # 现在表格里显示的是哪个角色的规则
        self._all_agents: list[str] = []  # 全部角色名，输入框里打字时拿它筛（清空后要还原）
        self._filtering_agents: bool = False  # 正在按输入内容重建下拉，别再递归

        self.widget.setFixedWidth(DIALOG_WIDTH)

        self.viewLayout.addWidget(SubtitleLabel('选项规则表', self))
        # 介绍只显示一行，放不下就用省略号；全文挂在悬停提示里（跟设置页一个风格）
        self._intro_full = (
            '这里是「对话里出现哪些选项时该点哪个」的标准答案，表格按角色保存。'
            '角色下拉列了全部角色：已经有攻略答案的排在前面，还没建档的也能选，加一条规则再保存就会给这个角色新建文件。'
            '表格里双击单元格就能改；「选项关键词」用「、」分隔，「对话关键词」填了以后只要这一屏对话里出现这个词就优先按这条选（例如小黑的「喂罐头」填「饿」）；'
            '「得分」越大越优先；「时间」「地点」只是攻略里写的说明，不参与判断；「启用」不勾这条就不生效。'
            '下面的「同行地点」可以给一个角色填好几个区域：先在左边选或填出发时点哪张卡，再在右边填到了以后去哪，点「添加」；'
            '同一个地点再加一条去处，会自动并到这个区域里（例如「光映广场 → 豪宅广告、喵吉」）；换一个地点再点「添加」就是另一个区域（例如「厄匹斯港 → 灯塔一楼门口」）。'
            '程序出发时按填的顺序找卡片，屏幕提示会把每个区域的地点都列出来。保存后写进这个角色文件夹里的 rules.yml 和 meet.yml。'
        )
        self._intro_label = BodyLabel('', self)
        self._intro_label.setWordWrap(False)
        self._intro_label.setToolTip(self._intro_full)
        self.viewLayout.addWidget(self._intro_label)
        self._apply_intro_elide()
        self.installEventFilter(self)

        # 角色下拉：既能选，也能直接打一个新角色名（新角色会新建 data/characters/<名字>/）
        self.agent_combo = EditableComboBox(self)
        self.agent_combo.setMinimumWidth(240)
        self.agent_combo.setPlaceholderText('选角色，或直接输入一个新角色名')
        self.viewLayout.addWidget(self.agent_combo)

        # 「已选」那一行放在上面，而且可以直接改：多个区域用「；」分开，每个写成「地点 → 去处、去处」
        spot_row = QHBoxLayout()
        spot_row.addWidget(BodyLabel('已选', self))
        self.meet_selected_edit = LineEdit(self)
        self.meet_selected_edit.setMinimumWidth(420)
        self.meet_selected_edit.setClearButtonEnabled(True)
        self.meet_selected_edit.setPlaceholderText(
            '还没添加。格式：光映广场 → 豪宅广告、喵吉；厄匹斯港 → 灯塔一楼门口'
        )
        spot_row.addWidget(self.meet_selected_edit, 1)
        self.meet_spot_del_btn = PushButton('删掉最后一个', self)
        self.meet_spot_del_btn.clicked.connect(self._on_remove_last_spot)
        spot_row.addWidget(self.meet_spot_del_btn)

        # 下面这一行是「往里加」的输入框：先选地点、再填去处，点「添加」
        meet_row = QHBoxLayout()
        meet_row.addWidget(BodyLabel('同行地点', self))
        self.meet_combo = EditableComboBox(self)
        self.meet_combo.setMinimumWidth(180)
        self.meet_combo.addItems(list(KNOWN_MEET_PLACES))
        self.meet_combo.setPlaceholderText('例如：光映广场')
        meet_row.addWidget(self.meet_combo)
        meet_row.addWidget(BodyLabel('具体去哪', self))
        self.meet_spot_combo = EditableComboBox(self)
        self.meet_spot_combo.setMinimumWidth(200)
        self.meet_spot_combo.setPlaceholderText('例如：HIA俱乐部，填好点「添加」')
        meet_row.addWidget(self.meet_spot_combo)
        self.meet_spot_add_btn = PushButton('添加', self)
        self.meet_spot_add_btn.clicked.connect(self._on_add_spot)
        meet_row.addWidget(self.meet_spot_add_btn)
        self.meet_spot_clear_btn = PushButton('清空', self)
        self.meet_spot_clear_btn.clicked.connect(self._on_clear_spots)
        meet_row.addWidget(self.meet_spot_clear_btn)
        meet_row.addStretch(1)

        hint_row = QHBoxLayout()
        hint_row.addWidget(BodyLabel(
            '先选地点、再填去处、点「添加」，可以换地点继续加；上面「已选」那行也能直接改；都留空就照旧',
            self,
        ))
        hint_row.addStretch(1)

        meet_box = QVBoxLayout()
        meet_box.addLayout(spot_row)
        meet_box.addLayout(meet_row)
        meet_box.addLayout(hint_row)
        meet_widget = QWidget(self)
        meet_widget.setLayout(meet_box)
        self.viewLayout.addWidget(meet_widget)

        self._reload_meet_candidates()
        self.meet_combo.textChanged.connect(self._on_meet_place_changed)

        self.table = TableWidget(self)
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(
            ['选项关键词', '对话关键词', '得分', '时间', '地点', '启用']
        )
        self.table.verticalHeader().hide()
        self.table.setBorderVisible(True)
        self.table.setWordWrap(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.SelectedClicked
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(COLUMN_KEYWORDS, QHeaderView.Stretch)
        header.setSectionResizeMode(COLUMN_CONDITION, QHeaderView.Stretch)
        header.setSectionResizeMode(COLUMN_SCORE, QHeaderView.Fixed)
        header.setSectionResizeMode(COLUMN_TIME, QHeaderView.Fixed)
        header.setSectionResizeMode(COLUMN_PLACE, QHeaderView.Stretch)
        header.setSectionResizeMode(COLUMN_ENABLED, QHeaderView.Fixed)
        self.table.setColumnWidth(COLUMN_SCORE, 70)
        self.table.setColumnWidth(COLUMN_TIME, 90)
        self.table.setColumnWidth(COLUMN_ENABLED, 60)
        score_header = self.table.horizontalHeaderItem(COLUMN_SCORE)
        if score_header is not None:
            score_header.setToolTip(
                f'得分范围 {SCORE_MIN:g}~{SCORE_MAX:g}；负数表示「不要选这个选项」'
            )
        self.table.setFixedHeight(TABLE_HEIGHT)
        self.viewLayout.addWidget(self.table)

        button_row = QHBoxLayout()
        self.add_button = PushButton(FluentIcon.ADD, '新增一行', self)
        self.remove_button = PushButton(FluentIcon.DELETE, '删除选中', self)
        button_row.addWidget(self.add_button)
        button_row.addWidget(self.remove_button)
        button_row.addStretch(1)
        button_widget = QWidget(self)
        button_widget.setLayout(button_row)
        self.viewLayout.addWidget(button_widget)

        self.errorLabel = BodyLabel('', self)
        self.errorLabel.setTextColor('#c42b1c', '#c42b1c')
        self.errorLabel.setVisible(False)
        self.viewLayout.addWidget(self.errorLabel)

        # 一次列全：多条问题时用这个只读框逐条显示（最多 20 条）
        self.errorBox = QPlainTextEdit(self)
        self.errorBox.setReadOnly(True)
        self.errorBox.setFixedHeight(98)
        self.errorBox.setVisible(False)
        self.errorBox.setStyleSheet('QPlainTextEdit { color: #c42b1c; }')
        self.viewLayout.addWidget(self.errorBox)

        self.yesButton.setText('保存')
        self.cancelButton.setText('取消')

        self.add_button.clicked.connect(self._on_add_row)
        self.remove_button.clicked.connect(self._on_remove_rows)
        self.agent_combo.currentIndexChanged.connect(self._on_agent_changed)
        # 手打一个新角色名、光标离开输入框时，按新名字重新读一遍（新名字没有规则就是空表）
        self.agent_combo.editingFinished.connect(self._on_agent_typed)
        # 打字的时候按「名字里带这几个字」筛下拉列表；找不到同名的就还原全部，方便接着改字或回车新建
        self.agent_combo.textEdited.connect(self._on_agent_search)

        self._load_agents()

    # ---- 数据加载 ----

    def _load_agents(self) -> None:
        """列出所有可编辑的角色：先列 characters 文件夹（含还没写规则的新角色），再补上 AgentEnum 角色。"""
        agents: list[str] = []
        extras: list[str] = []
        if self.characters_dir.is_dir():
            for child in sorted(self.characters_dir.iterdir()):
                if child.is_dir():
                    agents.append(child.name)
                    extras.append(child.name)
        existing = set(agents)
        # 攻略表只整理了一部分角色；剩下的也从 AgentEnum 列出来，
        # 选中后加一条规则再保存，就会在这个角色名下新建 rules.yml。
        for agent_enum in AgentEnum:
            name = agent_enum.value.agent_name
            if name and name not in existing:
                agents.append(name)
        # 多形态角色（挽昼 → 德蕾琪娜·挽昼 / 林德薇恩·挽昼 / 艾尔妲·挽昼）不再单列光杆名字。
        agents = drop_generic_form_names(agents, extras)
        self.agent_combo.blockSignals(True)
        self.agent_combo.clear()
        if agents:
            self.agent_combo.addItems(agents)
        self.agent_combo.blockSignals(False)
        self._all_agents = list(agents)
        if agents:
            self.agent_combo.setCurrentIndex(0)
            self._load_rules(agents[0])
        else:
            self._rules = []
            self._header = []
            self._fill_table()
            self.meet_combo.setText('')
            self.meet_spot_combo.setText('')
            self._set_pairs([])

    def _apply_intro_elide(self) -> None:
        """介绍只显示一行：按弹窗实际宽度截断，全文挂在 tooltip 上。"""
        width = max(self.widget.width() - 48, 320)
        text = self._intro_label.fontMetrics().elidedText(
            self._intro_full, Qt.TextElideMode.ElideRight, width,
        )
        self._intro_label.setText(text)

    def eventFilter(self, obj, event) -> bool:  # noqa: ANN001, N802 - Qt 重写
        if obj is self and event.type() == QEvent.Resize:
            self._apply_intro_elide()
            self._refresh_spot_label()
        return super().eventFilter(obj, event)

    def _current_agent(self) -> str:
        return str(self.agent_combo.currentText() or '')

    def _load_rules(self, agent: str) -> None:
        self._loaded_agent = agent
        path = rule_file_path(self.characters_dir, agent)
        self._header = read_header_comments(path)
        if not self._header and not path.is_file():
            # 新角色第一次打开：给文件写一行说明，免得保存后是个没有注释的裸文件
            self._header = [f'# {agent} 的选项规则（在设置页「选项规则表」里编辑）']
        self._rules = read_rule_file(path)
        self._fill_table()
        pairs = read_meet_places(self.characters_dir, agent)
        self.meet_combo.setText(pairs[0][0] if pairs else '')
        self._set_pairs(pairs)
        self.meet_spot_combo.setText('')

    def _on_agent_changed(self, index: int) -> None:
        agent = self._current_agent()
        if agent:
            self._load_rules(agent)

    def _on_agent_typed(self) -> None:
        """手打了一个新角色名、光标离开输入框时，按这个新名字重读规则（没有规则就是空表）。"""
        agent = self._current_agent()
        if agent and agent != self._loaded_agent:
            self._load_rules(agent)

    def _on_agent_search(self, text: str) -> None:
        """在角色框里打字就搜索：下拉列表只留下「名字里带这几个字」的角色。

        一个同名的都没有时（多半是想新建角色）还原成全部列表：不然框里就成了
        一片空白，用户既看不到还能选谁、也不确定自己到底有没有打成错别字。
        输入的文字始终保留在框里，回车或失焦就按这个名字读规则 / 新建。
        """
        if self._filtering_agents:
            return
        key = (text or '').strip()
        if key:
            matched = [name for name in self._all_agents if key in name]
        else:
            matched = list(self._all_agents)
        if not matched:
            matched = list(self._all_agents)
        self._filtering_agents = True
        try:
            self.agent_combo.blockSignals(True)
            self.agent_combo.clear()
            if matched:
                self.agent_combo.addItems(matched)
            self.agent_combo.blockSignals(False)
            self.agent_combo.setText(text)
            self.agent_combo.setCursorPosition(len(text))
        finally:
            self._filtering_agents = False

    # ---- 同行的「地点 + 具体去哪」：一个角色可以填好几个区域，保存时一起写 meet.yml ----

    @staticmethod
    def _merged_pairs(
        pairs: list[tuple[str, list[str]]], place: str, spot: str,
    ) -> list[tuple[str, list[str]]]:
        """返回「并入一条（地点, 去处）」之后的新列表，不改传进来的列表。"""
        result: list[tuple[str, list[str]]] = [
            (old_place, list(spots)) for old_place, spots in pairs
        ]
        place_text = (place or '').strip()
        spot_text = (spot or '').strip()
        if not place_text:
            return result
        for index, (old_place, spots) in enumerate(result):
            if old_place != place_text:
                continue
            if spot_text and spot_text not in spots:
                spots.append(spot_text)
            return result
        result.append((place_text, [spot_text] if spot_text else []))
        return result

    def _merge_pair(self, place: str, spot: str) -> None:
        """把一条去处并进对应地点：同一个地点已存在就追加（去重），没有就新增一块区域。"""
        self._meet_pairs = self._merged_pairs(self._meet_pairs, place, spot)
        self._refresh_spot_label()

    def _set_pairs(self, pairs: list[tuple[str, list[str]]]) -> None:
        """把读到的区域列表放进弹窗：去空、同地点合并、顺序不变。"""
        result: list[tuple[str, list[str]]] = []
        for place, spots in pairs or []:
            place_text = (place or '').strip()
            cleaned: list[str] = []
            for item in spots or []:
                text = str(item).strip()
                if text and text not in cleaned:
                    cleaned.append(text)
            if not place_text and not cleaned:
                continue
            for index, (old_place, old_spots) in enumerate(result):
                if old_place == place_text:
                    merged = list(old_spots)
                    for text in cleaned:
                        if text not in merged:
                            merged.append(text)
                    result[index] = (place_text, merged)
                    break
            else:
                result.append((place_text, cleaned))
        self._meet_pairs = result
        self._refresh_spot_label()

    def _format_pairs(self) -> str:
        """把区域列表拼成「地点 → 去处、去处；另一地点 → …」这一行字；空列表返回空串。"""
        parts: list[str] = []
        for place, spots in self._meet_pairs:
            if spots:
                parts.append(f'{place} → {"、".join(spots)}')
            else:
                parts.append(place)
        return '；'.join(parts)

    @staticmethod
    def _parse_selected_text(text: str) -> list[tuple[str, list[str]]] | None:
        """把「已选」那行字解析回 [(地点, [去处…]), …]；格式看不懂返回 None。

        多个区域用「；」或「;」分隔；每个区域写「地点 → 去处、去处」（箭头也认 `->`）；
        只写地点不写去处也行。同一个地点写了两遍会合并。
        """
        raw = (text or '').strip()
        if not raw:
            return []
        result: list[tuple[str, list[str]]] = []
        for block in raw.replace(';', '；').split('；'):
            block = block.strip()
            if not block:
                continue
            if '→' in block:
                place_text, spot_text = block.split('→', 1)
            elif '->' in block:
                place_text, spot_text = block.split('->', 1)
            else:
                place_text, spot_text = block, ''
            place_text = place_text.strip()
            spots: list[str] = []
            for item in spot_text.replace(',', '、').replace('，', '、').split('、'):
                text_item = item.strip()
                if text_item and text_item not in spots:
                    spots.append(text_item)
            if not place_text:
                if not spots:
                    continue
                return None
            merged = False
            for index, (old_place, old_spots) in enumerate(result):
                if old_place == place_text:
                    for text_item in spots:
                        if text_item not in old_spots:
                            old_spots.append(text_item)
                    merged = True
                    break
            if not merged:
                result.append((place_text, spots))
        return result

    def _sync_pairs_from_text(self) -> bool:
        """把「已选」框里手动改过的内容读回 `self._meet_pairs`；格式不对返回 False。"""
        pairs = self._parse_selected_text(self.meet_selected_edit.text())
        if pairs is None:
            return False
        self._meet_pairs = pairs
        return True

    def _refresh_spot_label(self) -> None:
        """刷新「已选」那一行；用户正在框里打字时不动，免得把输入顶掉。"""
        edit = getattr(self, 'meet_selected_edit', None)
        if edit is None:
            return
        full = self._format_pairs()
        edit.setToolTip(full or '（还没添加同行地点）')
        if edit.hasFocus():
            return
        edit.setText(full)

    def _reload_meet_candidates(self) -> None:
        """把「同行地点」「具体去哪」两个下拉的候选补全（已知卡名 + 数据里出现过的）。"""
        places = collect_meet_places(
            self.characters_dir,
            list(KNOWN_MEET_PLACES),
        )
        self._meet_place_candidates = places
        current_place = self.meet_combo.currentText().strip()
        self.meet_combo.blockSignals(True)
        self.meet_combo.clear()
        self.meet_combo.addItems(places)
        if current_place:
            self.meet_combo.setText(current_place)
        self.meet_combo.blockSignals(False)
        self._meet_spot_candidates = collect_meet_spots(self.characters_dir)
        self._fill_spot_candidates(current_place)

    def _fill_spot_candidates(self, place: str) -> None:
        """「具体去哪」的候选：选了地点就只列这个地点的去处；没选地点才按区域分段全列出来。"""
        place_text = (place or '').strip()
        groups = self._meet_spot_candidates or {}
        current_spot = self.meet_spot_combo.text().strip()
        combo = self.meet_spot_combo
        combo.blockSignals(True)
        combo.clear()

        if place_text and place_text in groups:
            # 用户已经选了地点：只出现这个地点的去处，不再混别的区域
            for spot in [item for item in groups[place_text] if item]:
                combo.addItem(spot)
        else:
            # 还没选地点：按区域分段列全部，方便先看看有哪些
            for name, spot_list in groups.items():
                spots = [spot for spot in spot_list if spot]
                if not spots:
                    continue
                # 分组标题只用来分隔，不能被选中（置灰）
                combo.addItem(f'── {name} ──')
                combo.setItemEnabled(combo.count() - 1, False)
                for spot in spots:
                    combo.addItem(spot)

        combo.setText(current_spot)
        combo.blockSignals(False)

    def _on_meet_place_changed(self, _text: str) -> None:
        """换了「同行地点」：把「具体去哪」的候选换成这个地点的（只在没输入时填充）。"""
        if not self.meet_spot_combo.currentText().strip():
            self._fill_spot_candidates(self.meet_combo.currentText())

    def _on_add_spot(self) -> None:
        """把「地点 + 去处」加进列表：同一个地点合并去处，新地点就是新区域。"""
        place = self.meet_combo.text().strip()
        spot = self.meet_spot_combo.text().strip()
        if not place:
            self._show_error('先在左边选或填「同行地点」，再填右边的去处、点「添加」。')
            return
        if not self._sync_pairs_from_text():
            self._show_error('上面「已选」那行看不懂，先照「光映广场 → 豪宅广告、喵吉；厄匹斯港 → 灯塔一楼门口」改好，再点「添加」。')
            return
        self.errorLabel.setVisible(False)
        self._merge_pair(place, spot)
        self._refresh_spot_label()
        self.meet_spot_combo.setText('')

    def _on_remove_last_spot(self) -> None:
        """删掉最后加的那一块区域（点错一条不用清空重来）。"""
        if not self._sync_pairs_from_text():
            self._show_error('上面「已选」那行看不懂，先照「光映广场 → 豪宅广告、喵吉」的格式改好，再删。')
            return
        if self._meet_pairs:
            self._meet_pairs.pop()
            self._refresh_spot_label()

    def _on_clear_spots(self) -> None:
        self._set_pairs([])

    # ---- 表格 ----

    def _fill_table(self) -> None:
        self.table.setRowCount(len(self._rules))
        for row, rule in enumerate(self._rules):
            keywords = '、'.join(rule.get('option_priority') or [])
            self.table.setItem(row, COLUMN_KEYWORDS, QTableWidgetItem(keywords))

            self.table.setItem(
                row, COLUMN_CONDITION, QTableWidgetItem(str(rule.get('condition') or '')),
            )

            score_item = QTableWidgetItem(str(rule.get('score', DEFAULT_SCORE)))
            score_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, COLUMN_SCORE, score_item)

            self.table.setItem(row, COLUMN_TIME, QTableWidgetItem(str(rule.get('time') or '')))

            self.table.setItem(row, COLUMN_PLACE, QTableWidgetItem(str(rule.get('place') or '')))

            enabled_item = QTableWidgetItem()
            enabled_item.setFlags(
                (enabled_item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable
            )
            enabled_item.setCheckState(
                Qt.CheckState.Checked if rule.get('enabled', True) else Qt.CheckState.Unchecked
            )
            enabled_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, COLUMN_ENABLED, enabled_item)

    def _on_add_row(self) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, COLUMN_KEYWORDS, QTableWidgetItem(''))
        self.table.setItem(row, COLUMN_CONDITION, QTableWidgetItem(''))
        score_item = QTableWidgetItem(str(DEFAULT_SCORE))
        score_item.setTextAlignment(Qt.AlignCenter)
        self.table.setItem(row, COLUMN_SCORE, score_item)
        self.table.setItem(row, COLUMN_TIME, QTableWidgetItem(''))
        self.table.setItem(row, COLUMN_PLACE, QTableWidgetItem(''))
        enabled_item = QTableWidgetItem()
        enabled_item.setFlags(
            (enabled_item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable
        )
        enabled_item.setCheckState(Qt.CheckState.Checked)
        enabled_item.setTextAlignment(Qt.AlignCenter)
        self.table.setItem(row, COLUMN_ENABLED, enabled_item)
        self.table.scrollToBottom()

    def _on_remove_rows(self) -> None:
        rows = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)

    # ---- 保存 ----

    def _show_error(self, message: str) -> None:
        self.errorBox.setVisible(False)
        self.errorLabel.setTextColor('#c42b1c', '#c42b1c')
        self.errorLabel.setText(message)
        self.errorLabel.setVisible(True)

    def _show_info(self, message: str) -> None:
        """普通提示（不标红）。"""
        self.errorBox.setVisible(False)
        self.errorLabel.setTextColor('#0f7b0f', '#0f7b0f')
        self.errorLabel.setText(message)
        self.errorLabel.setVisible(True)

    def _show_errors(self, messages: list[str]) -> None:
        """一次列全：超过 20 条就只列前 20 条，再写「共 N 处」。"""
        self.errorLabel.setVisible(False)
        if not messages:
            self.errorBox.setVisible(False)
            return
        shown = messages[:20]
        if len(messages) > 20:
            shown.append(f'……还有 {len(messages) - 20} 处没列出来，改完再点一次「保存」')
        self.errorBox.setPlainText('\n'.join(shown))
        self.errorBox.setVisible(True)

    _FIELD_COLUMNS = {
        'option_priority': COLUMN_KEYWORDS,
        'condition': COLUMN_CONDITION,
        'score': COLUMN_SCORE,
        'time': COLUMN_TIME,
        'place': COLUMN_PLACE,
        'enabled': COLUMN_ENABLED,
    }

    def _highlight_issue(self, issues: list[Any]) -> None:
        """把第一个有问题的格子选中，省得玩家自己找。"""
        for issue in issues:
            column = self._FIELD_COLUMNS.get(issue.field)
            if column is None or issue.index < 0:
                continue
            if 0 <= issue.index < self.table.rowCount():
                self.table.setCurrentCell(issue.index, column)
                return

    def _collect_rules(self) -> list[dict[str, Any]] | None:
        """把表格读回规则列表；有问题返回 None，问题存在 self._last_issues。"""
        agent = self._current_agent()
        rules: list[dict[str, Any]] = []
        issues: list[Any] = []
        old_ids = {rule['id'] for rule in self._rules}
        seen_keys: dict[str, int] = {}
        for row in range(self.table.rowCount()):
            keyword_item = self.table.item(row, COLUMN_KEYWORDS)
            keywords_raw = keyword_item.text().strip() if keyword_item is not None else ''
            keywords = [
                part.strip()
                for part in _split_keywords(keywords_raw)
                if part.strip()
            ]

            score_item = self.table.item(row, COLUMN_SCORE)
            score_text = score_item.text().strip() if score_item is not None else ''
            score_value: float | str = DEFAULT_SCORE
            if score_text:
                try:
                    score_value = float(score_text)
                except ValueError:
                    score_value = score_text

            condition_item = self.table.item(row, COLUMN_CONDITION)
            condition = condition_item.text().strip() if condition_item is not None else ''

            time_item = self.table.item(row, COLUMN_TIME)
            rule_time = time_item.text().strip() if time_item is not None else ''

            place_item = self.table.item(row, COLUMN_PLACE)
            place = place_item.text().strip() if place_item is not None else ''

            enabled_item = self.table.item(row, COLUMN_ENABLED)
            enabled = (
                enabled_item is not None
                and enabled_item.checkState() == Qt.CheckState.Checked
            )

            raw = {
                'agent': agent,
                'option_priority': keywords,
                'score': score_value,
                'condition': condition,
                'time': rule_time,
                'place': place,
                'enabled': enabled,
            }
            row_issues = _check_rule_row(raw, row, seen_keys)
            issues.extend(row_issues)
            if row_issues:
                continue
            rule_id = self._match_rule_id(agent, keywords, old_ids)
            rules.append({
                'id': rule_id,
                'option_priority': keywords,
                'score': float(score_value),
                'condition': condition,
                'time': rule_time,
                'place': place,
                'enabled': enabled,
            })
        self._last_issues = issues
        if issues:
            return None
        return rules

    def _match_rule_id(self, agent: str, keywords: list[str], old_ids: set[str]) -> str:
        """尽量沿用原来的 id：关键词对得上的那一行沿用旧 id，新行生成新 id。"""
        normalized = [item.strip() for item in keywords]
        for rule in self._rules:
            old_keywords = [str(item).strip() for item in rule.get('option_priority') or []]
            if old_keywords == normalized and rule['id'] in old_ids:
                old_ids.discard(rule['id'])
                return rule['id']
        return f'custom_{uuid.uuid4().hex[:8]}'

    def validate(self) -> bool:
        """点「保存」时先校验并写盘；写失败就不关窗。"""
        self.errorLabel.setVisible(False)
        self.errorBox.setVisible(False)
        agent = self._current_agent()
        if not agent:
            self._show_error('没有可保存的角色。')
            return False

        rules = self._collect_rules()
        if rules is None:
            self._show_errors([issue.label() for issue in self._last_issues])
            self._highlight_issue(self._last_issues)
            return False

        # 「已选」那行是唯一的数据源：用户手动改过就按改后的算
        parsed = self._parse_selected_text(self.meet_selected_edit.text())
        if parsed is None:
            self._show_error(
                '「已选」那行看不懂，照着「光映广场 → 豪宅广告、喵吉；厄匹斯港 → 灯塔一楼门口」写，'
                '或者点「清空」重来。'
            )
            return False
        meet_pairs = list(parsed)
        # 下面输入框里「去处」填了还没点「添加」的，保存时也算上，免得白填；
        # 只选了地点、没填去处的，不算——免得只点了一下下拉就凭空多出一个区域
        typed = self.meet_spot_combo.text().strip()
        place_text = self.meet_combo.text().strip()
        if typed and place_text:
            meet_pairs = self._merged_pairs(meet_pairs, place_text, typed)
        path = rule_file_path(self.characters_dir, agent)
        # 这个角色以前没有规则文件时，一次空保存会建出一个空文件夹、顺手把「添加可选角色」点亮，
        # 所以必须先有内容才允许新建。
        if not path.is_file() and not rules and not meet_pairs:
            self._show_error(f'「{agent}」还没有规则：先点「新增一行」填一条，或填同行地点/具体去哪，再保存。')
            return False
        text = dump_rule_text(agent, self._header, rules)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8')
            write_meet_places(self.characters_dir, agent, meet_pairs)
        except OSError as exc:
            self._show_error(f'写入失败：{exc}')
            return False
        return True


def _split_keywords(text: str) -> list[str]:
    """按中英文顿号/逗号/斜杠拆关键词。"""
    result: list[str] = []
    current = ''
    for char in text:
        if char in KEYWORD_SEPARATORS:
            if current.strip():
                result.append(current.strip())
            current = ''
        else:
            current += char
    if current.strip():
        result.append(current.strip())
    return result
