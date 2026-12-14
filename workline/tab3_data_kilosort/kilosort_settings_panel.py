# -*- coding: utf-8 -*-
"""Kilosort 高级参数设置面板（尖峰分类页签）。

提供：
- KILOSORT_DEFAULTS：默认参数（20 kHz 采样率 / 100 um 电极间距 MEA 推荐值）
- KilosortSettingsPanel：可折叠参数面板（默认收起）
- load_project_settings / save_project_settings：项目级参数持久化
"""

import json
import math
import os

from PySide6 import QtCore, QtWidgets

from util.i18n import manager, tr

KILOSORT_SETTINGS_FILENAME = "kilosort_settings.json"

KILOSORT_DEFAULTS = {
    "do_CAR": True,
    "highpass_cutoff": 300,
    "whitening_range": 16,
    "artifact_threshold": None,      # 留空 = 不启用
    "nt": 61,
    "nblocks": 0,
    "dmin": 100,
    "dminx": 100,
    "min_template_size": 40,
    "Th_universal": 9,
    "Th_learned": 8,
    "nearest_chans": 8,
    "nearest_templates": 16,
    "max_channel_distance": 125,
    "x_centers": None,           # 留空 = Kilosort 自动估计；2D 阵列建议设为阵列列数
    "n_pcs": 8,
    "templates_from_data": True,
    "duplicate_spike_ms": 0.25,
    "acg_threshold": 0.2,
    "ccg_threshold": 0.25,
    "tmin": 0,
    "tmax": float("inf"),
}

# 按数据格式的推荐高级参数（仅列与默认不同的键；其余沿用 KILOSORT_DEFAULTS）。
# 依据硬件规格（电极间距 / 阵列列数 / 采样率），作为切换布局时的推荐默认，
# 用户仍可在面板中手动修改；set_settings 会与 KILOSORT_DEFAULTS 合并。
KILOSORT_FORMAT_PRESETS = {
    # 16×16，100 μm 间距，20 kHz —— 与默认 MEA 推荐一致，仅补阵列列数
    "BGI_16x16_100um": {
        "x_centers": 16,
    },
    # MaxOne 系，1024 通道 —— 仅补阵列列数（间距/采样率沿用默认）
    "MaxWell_1024_100um": {
        "x_centers": 32,
    },
    # 8×8，100 μm 间距，20 kHz —— 仅补阵列列数
    "MCS_8x8_100um": {
        "x_centers": 8,
    },
    # 3Brain CorePlate 1W 27/42：64×64，42 μm 间距，10443 Hz。
    # 间距更小 → 模板间距/邻域距离按 pitch 缩放；低采样率 → 模板长度保持 ~3ms 物理时长。
    "3Brain_CorePlate1W_27_42": {
        "x_centers": 64,
        "dmin": 42,          # = 1 个 pitch
        "dminx": 42,         # = 1 个 pitch
        "max_channel_distance": 84,   # = 2 个 pitch
        "nt": 31,            # ≈ 3.0 ms @10443Hz（默认 61@20kHz ≈ 3.05ms 的物理等价）
    },
}

# 分组与字段定义: (分组名, [(key, 标签, 类型, 提示), ...])
# 类型: int / float / tmax(接受 inf) / opt_float(可留空) / bool
_GROUPS = [
    ("预处理", [
        ("do_CAR", "公共平均参考", "bool", None),
        ("highpass_cutoff", "高通滤波截止 (Hz)", "float", None),
        ("whitening_range", "白化范围 (通道数)", "int", "避免全局过度白化"),
        ("artifact_threshold", "伪迹阈值 (可选)", "opt_float", "有刺激伪迹时设置，如 50"),
    ]),
    ("模板与漂移校正", [
        ("nt", "模板长度 (采样点，需为奇数)", "int", None),
        ("nblocks", "漂移校正块数 (0 = 关闭)", "int", None),
        ("dmin", "最小模板间距 (μm)", "float", None),
        ("dminx", "横向最小间距 (μm)", "float", None),
        ("min_template_size", "最小模板尺寸 (μm)", "float", None),
    ]),
    ("检测与聚类", [
        ("Th_universal", "通用检测阈值", "float", None),
        ("Th_learned", "学习检测阈值", "float", None),
        ("nearest_chans", "邻近通道数", "int", None),
        ("nearest_templates", "邻近模板数", "int", None),
        ("max_channel_distance", "通道最大距离 (μm)", "float", "Kilosort 默认 32 针对 Neuropixels，100 μm MEA 建议 125 左右"),
        ("x_centers", "x方向聚类中心数", "opt_int", "2D 阵列设为阵列列数：BGI 16 / MaxWell 32 / MCS 8；留空 = 自动估计"),
        ("n_pcs", "主成分数", "int", None),
        ("templates_from_data", "从数据学习模板", "bool", None),
    ]),
    ("后处理与范围", [
        ("duplicate_spike_ms", "重复尖峰剔除窗口 (ms)", "float", None),
        ("acg_threshold", "ACG 污染阈值", "float", None),
        ("ccg_threshold", "CCG 污染阈值", "float", None),
        ("tmin", "起始时间 (s)", "float", None),
        ("tmax", "结束时间 (s)", "tmax", "inf = 到数据末尾"),
    ]),
]

# 只读的自动推导参数: (标签, 键名, 说明)
_READONLY_FIELDS = [
    ("通道数", "n_chan_bin", "由探针文件决定"),
    ("采样率", "fs", "= 原始数据页设置的采样率"),
    ("批大小", "batch_size", "≈ 2 秒数据/批（自动）"),
]

_INPUT_QSS = """
    QLineEdit {
        padding: 0 12px;
        border: 1.5px solid #e5e7eb;
        border-radius: 8px;
        background-color: #ffffff;
        font-size: 10.5pt;
        color: #374151;
    }
    QLineEdit:focus { border-color: #19c5ab; }
    QLineEdit:hover { border-color: #d1d5db; }
    QLineEdit:disabled { background-color: #f3f4f6; color: #9ca3af; }
"""

_TOGGLE_QSS = """
    QCheckBox { spacing: 8px; font-size: 10.5pt; color: #374151; background: transparent; }
    QCheckBox::indicator {
        width: 36px; height: 20px; border-radius: 10px;
        background-color: #d1d5db; border: none;
    }
    QCheckBox::indicator:checked { background-color: #19c5ab; }
    QCheckBox::indicator:hover { border: 1.5px solid #19c5ab; }
"""


APP_SETTINGS_DIR = os.path.join(os.path.expanduser("~"), ".brainiverse")
APP_SETTINGS_FILENAME = "kilosort_batch_settings.json"


def _settings_path(project_dir):
    return os.path.join(str(project_dir), KILOSORT_SETTINGS_FILENAME)


def _app_settings_path():
    return os.path.join(APP_SETTINGS_DIR, APP_SETTINGS_FILENAME)


def _serialize_settings(settings):
    """inf 序列化为字符串 'inf'，保证 JSON 可移植。"""
    data = {}
    for key, value in settings.items():
        if isinstance(value, float) and math.isinf(value):
            data[key] = "inf"
        else:
            data[key] = value
    return data


def _merge_known_keys(data):
    settings = dict(KILOSORT_DEFAULTS)
    for key, value in (data or {}).items():
        if key in settings:
            settings[key] = value
    return settings


def load_app_settings():
    """读取应用级全局 Kilosort 参数（批处理界面使用）；缺失或损坏时回退默认值。"""
    try:
        with open(_app_settings_path(), "r", encoding="utf-8") as f:
            return _merge_known_keys(json.load(f))
    except Exception:
        return dict(KILOSORT_DEFAULTS)


def save_app_settings(settings):
    """把 Kilosort 参数保存为应用级全局配置（批处理界面使用）。"""
    try:
        os.makedirs(APP_SETTINGS_DIR, exist_ok=True)
        with open(_app_settings_path(), "w", encoding="utf-8") as f:
            json.dump(_serialize_settings(settings), f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def load_project_settings(project_dir):
    """读取项目保存的 Kilosort 参数；缺失或损坏时回退默认值。"""
    try:
        with open(_settings_path(project_dir), "r", encoding="utf-8") as f:
            return _merge_known_keys(json.load(f))
    except Exception:
        return dict(KILOSORT_DEFAULTS)


def save_project_settings(project_dir, settings):
    """把 Kilosort 参数保存到项目目录（inf 序列化为字符串 'inf'）。"""
    try:
        with open(_settings_path(project_dir), "w", encoding="utf-8") as f:
            json.dump(_serialize_settings(settings), f, ensure_ascii=False, indent=2)
    except Exception:
        pass


class KilosortSettingsPanel(QtWidgets.QWidget):
    """可折叠的 Kilosort 高级参数面板（默认收起）。"""

    def __init__(self, parent=None, scope_badge=None):
        super().__init__(parent)
        self.setObjectName("kilosort_settings_panel")
        self.setStyleSheet("background: transparent; border: none;")
        self._expanded = False
        self._edits = {}     # key -> (QLineEdit, kind)
        self._toggles = {}   # key -> QCheckBox
        self._readonly_specs = []  # (QLineEdit, 中文说明) 自动推导只读行

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        frame = QtWidgets.QFrame()
        frame.setStyleSheet("""
            QFrame {
                background: #fbfbfc;
                border: 1.5px solid #e5e7eb;
                border-radius: 12px;
            }
        """)
        outer.addWidget(frame)
        frame_layout = QtWidgets.QVBoxLayout(frame)
        frame_layout.setContentsMargins(0, 0, 0, 0)
        frame_layout.setSpacing(0)

        # 标题栏（点击展开/收起）
        self._header = QtWidgets.QWidget()
        self._header.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self._header.setStyleSheet("""
            QWidget { background: #ffffff; border-radius: 12px; }
            QWidget:hover { background: #f6fafa; }
        """)
        header_layout = QtWidgets.QHBoxLayout(self._header)
        header_layout.setContentsMargins(18, 12, 18, 12)
        header_layout.setSpacing(10)

        gear_label = QtWidgets.QLabel("⚙")
        gear_label.setStyleSheet("color: #0d9484; font-size: 12pt; background: transparent; border: none;")
        title_label = QtWidgets.QLabel("高级参数（Kilosort）")
        title_label.setStyleSheet("font-size: 11.5pt; font-weight: 700; color: #374151; background: transparent; border: none;")
        badge_label = QtWidgets.QLabel("已按 MEA 优化")
        badge_label.setStyleSheet("""
            font-size: 8.5pt; color: #0d9484; background: #e0f7f4;
            border-radius: 8px; padding: 2px 8px; border: none;
        """)

        self._reset_btn = QtWidgets.QPushButton("恢复默认")
        self._reset_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self._reset_btn.setStyleSheet("""
            QPushButton {
                font-size: 9pt; color: #6b7280; background: #ffffff;
                border: 1px solid #e5e7eb; border-radius: 8px; padding: 4px 12px;
            }
            QPushButton:hover { color: #0d9484; border-color: #19c5ab; }
        """)
        self._reset_btn.clicked.connect(self.reset_defaults)

        self._caret_label = QtWidgets.QLabel("▼")
        self._caret_label.setStyleSheet("color: #9ca3af; font-size: 9pt; background: transparent; border: none;")

        header_layout.addWidget(gear_label)
        header_layout.addWidget(title_label)
        header_layout.addWidget(badge_label)
        if scope_badge:
            scope_label = QtWidgets.QLabel(scope_badge)
            scope_label.setStyleSheet("""
                font-size: 8.5pt; color: #92400e; background: #fef3c7;
                border-radius: 8px; padding: 2px 8px; border: none;
            """)
            header_layout.addWidget(scope_label)
        header_layout.addStretch(1)
        header_layout.addWidget(self._reset_btn)
        header_layout.addWidget(self._caret_label)
        self._header.mousePressEvent = self._on_header_clicked
        frame_layout.addWidget(self._header)

        # 参数主体（默认隐藏）
        self._body = QtWidgets.QWidget()
        self._body.setStyleSheet("background: transparent; border: none;")
        self._body.setVisible(False)
        body_layout = QtWidgets.QVBoxLayout(self._body)
        body_layout.setContentsMargins(18, 4, 18, 18)
        body_layout.setSpacing(12)

        for group_name, fields in _GROUPS:
            body_layout.addWidget(self._build_group(group_name, fields))

        body_layout.addWidget(self._build_readonly_group())
        frame_layout.addWidget(self._body)

        self.reset_defaults()

        # QLineEdit.text 不在事件过滤器自动翻译范围内（可编辑框内是用户输入，
        # 不可翻译），三个只读说明行需在语言切换时手动重译。
        manager().language_changed.connect(self._retranslate_readonly)

    def _build_group(self, group_name, fields):
        container = QtWidgets.QWidget()
        container.setStyleSheet("background: transparent; border: none;")
        vbox = QtWidgets.QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(8)

        name_label = QtWidgets.QLabel(group_name)
        name_label.setStyleSheet("""
            font-size: 9.5pt; font-weight: 700; color: #0d9484;
            background: transparent; border: none;
            border-bottom: 1px solid #e5e7eb; padding-bottom: 4px;
        """)
        vbox.addWidget(name_label)

        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)
        for index, (key, label, kind, hint) in enumerate(fields):
            field_widget = self._build_field(key, label, kind, hint)
            grid.addWidget(field_widget, index // 2, index % 2)
        vbox.addLayout(grid)
        return container

    def _build_field(self, key, label, kind, hint):
        container = QtWidgets.QWidget()
        container.setStyleSheet("background: transparent; border: none;")
        vbox = QtWidgets.QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(4)

        vbox.addLayout(self._make_caption(label, key))

        if kind == "bool":
            toggle = QtWidgets.QCheckBox("启用" if key == "templates_from_data" else "启用 CAR")
            toggle.setStyleSheet(_TOGGLE_QSS)
            toggle.setFixedHeight(36)
            self._toggles[key] = toggle
            vbox.addWidget(toggle)
        else:
            edit = QtWidgets.QLineEdit()
            edit.setFixedHeight(36)
            edit.setStyleSheet(_INPUT_QSS)
            if kind == "opt_float":
                edit.setPlaceholderText("留空 = 不启用")
            elif kind == "opt_int":
                edit.setPlaceholderText("留空 = 自动估计")
            self._edits[key] = (edit, kind)
            vbox.addWidget(edit)

        if hint:
            hint_label = QtWidgets.QLabel(hint)
            hint_label.setStyleSheet("font-size: 8.5pt; color: #9ca3af; background: transparent; border: none;")
            vbox.addWidget(hint_label)
        return container

    def _build_readonly_group(self):
        container = QtWidgets.QWidget()
        container.setStyleSheet("background: transparent; border: none;")
        vbox = QtWidgets.QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(8)

        name_label = QtWidgets.QLabel("自动推导（只读）")
        name_label.setStyleSheet("""
            font-size: 9.5pt; font-weight: 700; color: #0d9484;
            background: transparent; border: none;
            border-bottom: 1px solid #e5e7eb; padding-bottom: 4px;
        """)
        vbox.addWidget(name_label)

        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)
        for index, (label, key, value_text) in enumerate(_READONLY_FIELDS):
            field = QtWidgets.QWidget()
            field.setStyleSheet("background: transparent; border: none;")
            fv = QtWidgets.QVBoxLayout(field)
            fv.setContentsMargins(0, 0, 0, 0)
            fv.setSpacing(4)
            edit = QtWidgets.QLineEdit(tr(value_text))
            edit.setFixedHeight(36)
            edit.setEnabled(False)
            edit.setStyleSheet(_INPUT_QSS)
            self._readonly_specs.append((edit, value_text))
            fv.addLayout(self._make_caption(label, key))
            fv.addWidget(edit)
            grid.addWidget(field, index // 2, index % 2)
        vbox.addLayout(grid)
        return container

    def _retranslate_readonly(self):
        """语言切换时刷新自动推导只读说明（事件过滤器不翻译 QLineEdit.text）。"""
        for edit, value_text in self._readonly_specs:
            edit.setText(tr(value_text))

    @staticmethod
    def _make_caption(label, key):
        """名称（可翻译中文）+ 灰色等宽英文键名（不翻译）的双标签标题行。"""
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        name_label = QtWidgets.QLabel(label)
        name_label.setStyleSheet("font-size: 9.5pt; color: #4b5563; background: transparent; border: none;")
        key_label = QtWidgets.QLabel(key)
        key_label.setStyleSheet("font-size: 8.5pt; color: #9ca3af; font-family: Consolas, monospace; background: transparent; border: none;")
        row.addWidget(name_label)
        row.addWidget(key_label)
        row.addStretch(1)
        return row

    def _on_header_clicked(self, event):
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded):
        self._expanded = expanded
        self._body.setVisible(expanded)
        self._caret_label.setText("▲" if expanded else "▼")

    def reset_defaults(self):
        self.set_settings(KILOSORT_DEFAULTS)

    def apply_format_preset(self, data_format):
        """按数据格式填充一组推荐高级参数（覆盖当前显示，用户仍可手动改）。

        仅当切换电极布局时由 UI 调用；预设见 KILOSORT_FORMAT_PRESETS，
        未收录的格式不动作。
        """
        fmt = str(data_format or "")
        preset = KILOSORT_FORMAT_PRESETS.get(fmt)
        if not preset:
            return
        merged = dict(KILOSORT_DEFAULTS)
        merged.update(preset)
        self.set_settings(merged)

    def set_settings(self, settings):
        merged = dict(KILOSORT_DEFAULTS)
        for key, value in (settings or {}).items():
            if key in merged:
                merged[key] = value
        for key, value in merged.items():
            if key in self._toggles:
                self._toggles[key].setChecked(bool(value))
            elif key in self._edits:
                edit, _kind = self._edits[key]
                if value is None:
                    edit.setText("")
                elif isinstance(value, float) and math.isinf(value):
                    edit.setText("inf")
                else:
                    edit.setText(str(value))

    def get_settings(self):
        """收集并校验参数，返回 dict；非法输入抛出带中文说明的 ValueError。"""
        settings = {}
        for key, toggle in self._toggles.items():
            settings[key] = bool(toggle.isChecked())
        for key, (edit, kind) in self._edits.items():
            text = edit.text().strip()
            if kind == "opt_float":
                if not text:
                    continue   # 留空 = 不启用（不传递该键）
                settings[key] = self._parse_float(text, key)
            elif kind == "opt_int":
                if not text:
                    continue   # 留空 = Kilosort 自动估计（不传递该键）
                try:
                    settings[key] = int(text)
                except ValueError:
                    raise ValueError(f"高级参数 {key} 需要整数，当前为 “{text}”。")
            elif kind == "int":
                try:
                    settings[key] = int(text)
                except ValueError:
                    raise ValueError(f"高级参数 {key} 需要整数，当前为 “{text}”。")
            elif kind == "tmax":
                if text.lower() in ("inf", "infinity", "∞", ""):
                    settings[key] = float("inf")
                else:
                    settings[key] = self._parse_float(text, key)
            else:
                settings[key] = self._parse_float(text, key)
        return settings

    @staticmethod
    def _parse_float(text, label):
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"高级参数 {label} 需要数字，当前为 “{text}”。")