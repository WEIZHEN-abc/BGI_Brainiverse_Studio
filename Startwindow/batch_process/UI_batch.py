from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QLineEdit, QPushButton, QFileDialog, QSplitter)
from PySide6.QtCore import QThread, Signal
from pathlib import Path
import os
import re
import sys
import subprocess
import shutil
import time
import datetime

# 确保项目根目录在 sys.path 中
_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import help_information.UI_copyright as UI_copyright
from util.i18n import tr, SettingsDialog
from Startwindow.batch_process import data_conversion_all
import json as _json
from workline.tab3_data_kilosort.run_sorting_cli import show_info, show_warning, show_error, show_success, ask_yes_no
from workline.tab3_data_kilosort.kilosort_settings_panel import (
    KilosortSettingsPanel, load_app_settings, save_app_settings,
)
from Startwindow.batch_process.task_monitor import BatchTaskMonitor


# ---------------------------------------------------------------------------
# Batch task helpers
# ---------------------------------------------------------------------------

from util.resource_path import pic_path as _pic_path


def _make_log_file(config_path: str, task_type: str) -> Path:
    """为任务创建日志文件路径。"""
    log_dir = Path(config_path).parent / ".logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return log_dir / f"{task_type}_{timestamp}.log"


# ---------------------------------------------------------------------------
# Sidebar helpers (same visual language as other pages)
# ---------------------------------------------------------------------------

def _input_style() -> str:
    return """
        QLineEdit {
            padding: 0 12px;
            border: 1.5px solid #dde1e7;
            border-radius: 8px;
            background-color: #ffffff;
            font-size: 10pt;
            color: #333333;
        }
        QLineEdit:focus { border-color: #19c5ab; }
        QLineEdit::placeholder { color: #b0b8c4; }
    """


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class Ui_BatchWindow(QMainWindow):

    def __init__(self, start_window=None):
        super().__init__()
        self.start_window = start_window
        self._task_monitor = None
        self._child_windows = []  # 持有已打开子窗口的引用，避免被垃圾回收
        self.setupUi()

    def _go_to_start_window(self):
        """点击左侧 logo 返回启动窗口"""
        if self.start_window:
            self.start_window.show()
        self.close()

    def closeEvent(self, event):
        if self.start_window:
            self.start_window.show()
        event.accept()

    def _center_on_parent(self, child, dx: int = 0, dy: int = 0):
        """将子窗口移动到当前窗口中心，确保在同一显示器上显示。

        dx/dy 为正时向右下偏移，便于看到下方未被隐藏的父窗口。
        """
        child_geo = child.frameGeometry()
        parent_geo = self.frameGeometry()
        child_geo.moveCenter(parent_geo.center())
        top_left = child_geo.topLeft() + QtCore.QPoint(dx, dy)
        # 保证不超出屏幕可视区域
        screen_geo = QtWidgets.QApplication.primaryScreen().availableGeometry()
        if not screen_geo.contains(QtCore.QRect(top_left, child_geo.size())):
            top_left = child_geo.topLeft()
        child.move(top_left)

    def setupUi(self):
        self.setWindowTitle("BGI Brainiverse Studio")
        self.setWindowIcon(QtGui.QIcon(_pic_path("新图标_256.png")))
        self.resize(960, 720)
        self.setMinimumSize(800, 520)

        geo = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.move((geo.width() - 960) // 2, (geo.height() - 720) // 2)

        # ── root widget (horizontal split) ────────────────────────────────
        root = QWidget()
        root_hbox = QHBoxLayout(root)
        root_hbox.setContentsMargins(0, 0, 0, 0)
        root_hbox.setSpacing(0)
        self.setCentralWidget(root)

        # ── dark sidebar ───────────────────────────────────────────────────
        sidebar = QWidget()
        sidebar.setFixedWidth(82)
        sidebar.setStyleSheet("background-color: #1a2035;")
        sb_vbox = QVBoxLayout(sidebar)
        sb_vbox.setContentsMargins(0, 0, 0, 0)
        sb_vbox.setSpacing(0)
        sb_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)

        # logo
        logo_container = QWidget()
        logo_container.setFixedHeight(82)
        logo_container.setStyleSheet("background: transparent;")
        lc_vbox = QVBoxLayout(logo_container)
        lc_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lc_vbox.setContentsMargins(0, 0, 0, 0)
        _logo_pix = QtGui.QPixmap(_pic_path("白色图标.png"))
        self._logo_lbl = QtWidgets.QLabel()
        self._logo_lbl.setFixedSize(54, 54)
        self._logo_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._logo_lbl.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        if not _logo_pix.isNull():
            self._logo_lbl.setPixmap(_logo_pix.scaled(
                36, 36,
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation))
        self._logo_lbl.setStyleSheet(
            "background-color: #19c5ab; border-radius: 12px;")
        self._logo_lbl.mousePressEvent = lambda event: self._go_to_start_window()
        lc_vbox.addWidget(self._logo_lbl, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        sb_vbox.addWidget(logo_container)
        sb_vbox.addSpacing(20)

        # file button
        file_sec = QWidget()
        file_vbox = QVBoxLayout(file_sec)
        file_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        file_vbox.setContentsMargins(0, 8, 0, 8)

        self.sidebar_file_btn = QPushButton("文件")
        self.sidebar_file_btn.setFixedSize(60, 60)
        self.sidebar_file_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                color: #e5e7eb;
                font-size: 11pt;
                font-weight: 500;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.1);
            }
        """)
        file_vbox.addWidget(self.sidebar_file_btn, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        sb_vbox.addWidget(file_sec)

        # 连接文件按钮点击事件
        self.sidebar_file_btn.clicked.connect(self.show_file_menu)

        # help button
        help_sec = QWidget()
        help_vbox = QVBoxLayout(help_sec)
        help_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        help_vbox.setContentsMargins(0, 8, 0, 8)
        
        self.sidebar_help_btn = QPushButton("帮助")
        self.sidebar_help_btn.setFixedSize(60, 60)
        self.sidebar_help_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                color: #e5e7eb;
                font-size: 11pt;
                font-weight: 500;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.1);
            }
        """)
        help_vbox.addWidget(self.sidebar_help_btn, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        sb_vbox.addWidget(help_sec)

        # settings button
        settings_sec = QWidget()
        settings_vbox = QVBoxLayout(settings_sec)
        settings_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        settings_vbox.setContentsMargins(0, 8, 0, 8)

        self.sidebar_settings_btn = QPushButton("设置")
        self.sidebar_settings_btn.setFixedSize(60, 60)
        self.sidebar_settings_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                color: #e5e7eb;
                font-size: 11pt;
                font-weight: 500;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.1);
            }
            QPushButton:pressed {
                background-color: rgba(255, 255, 255, 0.15);
            }
        """)
        settings_vbox.addWidget(self.sidebar_settings_btn, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        sb_vbox.addWidget(settings_sec)

        # 连接设置按钮点击事件
        self.sidebar_settings_btn.clicked.connect(self.show_settings_dialog)

        # 连接帮助按钮点击事件
        self.sidebar_help_btn.clicked.connect(self.show_help_menu)
        sb_vbox.addStretch()

        root_hbox.addWidget(sidebar)

        # ── main splitter: config panel | task monitor ─────────────────────
        main_splitter = QSplitter(QtCore.Qt.Orientation.Horizontal)
        main_splitter.setHandleWidth(8)
        main_splitter.setOpaqueResize(True)
        main_splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #e2e8f0;
                border-radius: 2px;
            }
            QSplitter::handle:hover {
                background-color: #cbd5e0;
            }
            QSplitter::handle:pressed {
                background-color: #19c5ab;
            }
        """)

        # ── left: config panel ─────────────────────────────────────────────
        left_panel = QWidget()
        left_panel.setMinimumWidth(400)
        left_panel.setStyleSheet("background-color: #f0f2f5;")
        left_vbox = QVBoxLayout(left_panel)
        left_vbox.setContentsMargins(40, 28, 40, 28)
        left_vbox.setSpacing(0)

        page_title = QLabel("BGI Brainiverse Studio")
        page_title.setStyleSheet(
            "font-size: 16pt; font-weight: bold; color: #1a2035; background: transparent;"
        )
        left_vbox.addWidget(page_title)
        left_vbox.addSpacing(24)

        # centre the card
        card_hbox = QHBoxLayout()
        card_hbox.addStretch()

        # ── form card ──────────────────────────────────────────────────────
        card = QtWidgets.QFrame()
        card.setFixedWidth(580)
        card.setStyleSheet("""
            QFrame {
                background-color: #ffffff;
                border-radius: 12px;
                border: 1px solid #e8eaed;
            }
        """)
        card_vbox = QVBoxLayout(card)
        card_vbox.setContentsMargins(40, 36, 40, 36)
        card_vbox.setSpacing(0)

        # card title
        card_title = QLabel("批量处理项目")
        card_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        card_title.setStyleSheet(
            "font-size: 17pt; font-weight: bold; color: #1a2035;"
            "border: none; background: transparent;"
        )
        card_vbox.addWidget(card_title)
        card_vbox.addSpacing(28)

        # ── section 0: 数据切片 ─────────────────────────────────────────────
        lbl0 = QLabel('批量数据切片配置文件（任意 .txt 文件，如 clip_order.txt）的绝对路径')
        lbl0.setStyleSheet(
            "font-size: 9pt; color: #4a5568; border: none; background: transparent;"
        )
        lbl0.setWordWrap(True)
        card_vbox.addWidget(lbl0)
        card_vbox.addSpacing(6)

        row0 = QHBoxLayout()
        row0.setSpacing(10)

        self.edit_slice = QLineEdit()
        self.edit_slice.setFixedHeight(42)
        self.edit_slice.setPlaceholderText("任意 .txt 配置文件路径，如 clip_order.txt")
        self.edit_slice.setStyleSheet(_input_style())

        self.run_slice_btn = QPushButton("数据切片")
        self.run_slice_btn.setFixedSize(88, 42)
        self.run_slice_btn.setStyleSheet("""
            QPushButton {
                background-color: #252b3b;
                color: white;
                border: none;
                border-radius: 8px;
                font-size: 10pt;
                font-weight: 600;
            }
            QPushButton:hover  { background-color: #19c5ab; }
            QPushButton:pressed { background-color: #15b09a; }
        """)
        self.run_slice_btn.clicked.connect(self.run_batch_slice)

        row0.addWidget(self.edit_slice)
        row0.addWidget(self._make_browse_btn(self.edit_slice, "clip_order.txt"))
        row0.addWidget(self.run_slice_btn)
        card_vbox.addLayout(row0)
        card_vbox.addSpacing(24)

        # ── section 1: 数据转换 ────────────────────────────────────────────
        lbl1 = QLabel('批量数据转换配置文件（任意 .txt 文件，如 conversion_order.txt）的绝对路径')
        lbl1.setStyleSheet(
            "font-size: 9pt; color: #4a5568; border: none; background: transparent;"
        )
        lbl1.setWordWrap(True)
        card_vbox.addWidget(lbl1)
        card_vbox.addSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(10)

        self.edit_convert = QLineEdit()
        self.edit_convert.setFixedHeight(42)
        self.edit_convert.setPlaceholderText("任意 .txt 配置文件路径，如 conversion_order.txt")
        self.edit_convert.setStyleSheet(_input_style())

        self.run_convert_btn = QPushButton("数据转换")
        self.run_convert_btn.setFixedSize(88, 42)
        self.run_convert_btn.setStyleSheet("""
            QPushButton {
                background-color: #252b3b;
                color: white;
                border: none;
                border-radius: 8px;
                font-size: 10pt;
                font-weight: 600;
            }
            QPushButton:hover  { background-color: #19c5ab; }
            QPushButton:pressed { background-color: #15b09a; }
        """)
        self.run_convert_btn.clicked.connect(self.run_batch_convert)

        row1.addWidget(self.edit_convert)
        row1.addWidget(self._make_browse_btn(self.edit_convert, "conversion_order.txt"))
        row1.addWidget(self.run_convert_btn)
        card_vbox.addLayout(row1)
        card_vbox.addSpacing(24)

        # ── section 1.5: 伪迹去除 ─────────────────────────────────────────
        lbl15 = QLabel('批量伪迹去除配置文件（任意 .txt 文件，如 artifact_removal.txt）的绝对路径')
        lbl15.setStyleSheet(
            "font-size: 9pt; color: #4a5568; border: none; background: transparent;"
        )
        lbl15.setWordWrap(True)
        card_vbox.addWidget(lbl15)
        card_vbox.addSpacing(6)

        row15 = QHBoxLayout()
        row15.setSpacing(10)

        self.edit_artifact = QLineEdit()
        self.edit_artifact.setFixedHeight(42)
        self.edit_artifact.setPlaceholderText("任意 .txt 配置文件路径，如 artifact_removal.txt")
        self.edit_artifact.setStyleSheet(_input_style())

        self.run_artifact_btn = QPushButton("伪迹去除")
        self.run_artifact_btn.setFixedSize(88, 42)
        self.run_artifact_btn.setStyleSheet("""
            QPushButton {
                background-color: #252b3b;
                color: white;
                border: none;
                border-radius: 8px;
                font-size: 10pt;
                font-weight: 600;
            }
            QPushButton:hover  { background-color: #19c5ab; }
            QPushButton:pressed { background-color: #15b09a; }
        """)
        self.run_artifact_btn.clicked.connect(self.run_batch_artifact)

        row15.addWidget(self.edit_artifact)
        row15.addWidget(self._make_browse_btn(self.edit_artifact, "artifact_removal.txt"))
        row15.addWidget(self.run_artifact_btn)
        card_vbox.addLayout(row15)
        card_vbox.addSpacing(24)

        # ── section 2: Kilosort ────────────────────────────────────────────
        lbl2 = QLabel('尖峰分类配置文件（任意 .txt 文件，如 kilosort_order.txt）的绝对路径')
        lbl2.setStyleSheet(
            "font-size: 9pt; color: #4a5568; border: none; background: transparent;"
        )
        lbl2.setWordWrap(True)
        card_vbox.addWidget(lbl2)
        card_vbox.addSpacing(6)

        row2 = QHBoxLayout()
        row2.setSpacing(10)

        self.edit_sorting = QLineEdit()
        self.edit_sorting.setFixedHeight(42)
        self.edit_sorting.setPlaceholderText("任意 .txt 配置文件路径，如 kilosort_order.txt")
        self.edit_sorting.setStyleSheet(_input_style())

        self.run_sorting_btn = QPushButton("尖峰分类")
        self.run_sorting_btn.setFixedSize(88, 42)
        self.run_sorting_btn.setStyleSheet("""
            QPushButton {
                background-color: #252b3b;
                color: white;
                border: none;
                border-radius: 8px;
                font-size: 10pt;
                font-weight: 600;
            }
            QPushButton:hover  { background-color: #19c5ab; }
            QPushButton:pressed { background-color: #15b09a; }
        """)
        self.run_sorting_btn.clicked.connect(self.run_batch_sorting)

        row2.addWidget(self.edit_sorting)
        row2.addWidget(self._make_browse_btn(self.edit_sorting, "kilosort_order.txt"))
        row2.addWidget(self.run_sorting_btn)
        card_vbox.addLayout(row2)
        card_vbox.addSpacing(14)   # 与上方输入行拉开间距，避免紧贴

        # 数据格式选择：切换到具体格式时自动填充高级参数推荐值（同尖峰分类页）。
        # 默认选中"（全局 — 不按格式）"以保留应用级全局配置，仅用户主动选择具体格式才填充。
        # 样式与卡片内其它输入控件一致（QLineEdit _input_style 同款视觉语言 + 青绿主题）。
        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(10)
        fmt_label = QLabel('数据格式：')
        fmt_label.setStyleSheet(
            "font-size: 9pt; color: #4a5568; border: none; background: transparent;"
        )
        fmt_row.addWidget(fmt_label)
        self.batch_format_combo = QtWidgets.QComboBox()
        self.batch_format_combo.setStyleSheet("""
            QComboBox {
                padding: 0 12px;
                border: 1.5px solid #dde1e7;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #333333;
                min-height: 36px;
            }
            QComboBox:hover { border-color: #d1d5db; }
            QComboBox:focus { border-color: #19c5ab; }
            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 28px;
                border: none;
                background: transparent;
            }
            QComboBox QAbstractItemView {
                background-color: #ffffff;
                border: 1px solid #e5e7eb;
                border-radius: 8px;
                selection-background-color: #e0f7f4;
                selection-color: #333333;
                outline: none;
                padding: 4px;
            }
        """)
        self.batch_format_combo.addItem("（全局 — 不按格式）", "")
        for _f in ("BGI_16x16_100um", "MaxWell_1024_100um",
                   "MCS_8x8_100um", "3Brain_CorePlate1W_27_42"):
            self.batch_format_combo.addItem(_f, _f)
        self.batch_format_combo.setCurrentIndex(0)   # 连接信号前设置，初始化不触发填充
        self.batch_format_combo.setFixedWidth(300)
        self.batch_format_combo.currentIndexChanged.connect(self._on_batch_format_changed)
        fmt_row.addWidget(self.batch_format_combo)
        fmt_row.addStretch(1)
        card_vbox.addLayout(fmt_row)
        card_vbox.addSpacing(6)

        # Kilosort 高级参数面板（可折叠，默认收起，应用级全局配置）
        self.kilosort_settings_panel = KilosortSettingsPanel(scope_badge="全局生效")
        card_vbox.addSpacing(8)
        card_vbox.addWidget(self.kilosort_settings_panel)
        self.kilosort_settings_panel.set_settings(load_app_settings())

        card_hbox.addWidget(card)
        card_hbox.addStretch()
        left_vbox.addLayout(card_hbox)
        left_vbox.addStretch()

        # 左侧卡片放入滚动区（参考尖峰分类页签）：窗口过矮或高级参数面板展开
        # 超高时出现竖向滚动条，保证所有内容可完整访问
        _left_scroll = QtWidgets.QScrollArea()
        _left_scroll.setWidgetResizable(True)
        _left_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        _left_scroll.setStyleSheet("""
            QScrollArea {
                background: transparent;
                border: none;
            }

            QScrollBar:vertical {
                background: #f5f6f8;
                width: 6px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical {
                background: #c1c1c1;
                min-height: 30px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical:hover {
                background: #a1a1a1;
            }
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical,
            QScrollBar::sub-page:vertical {
                background: none;
            }
        """)
        _left_scroll.setWidget(left_panel)
        main_splitter.addWidget(_left_scroll)

        # ── right: task monitor ────────────────────────────────────────────
        self._task_monitor = BatchTaskMonitor(self)
        self._task_monitor.setMinimumWidth(400)
        self._task_monitor.task_finished_signal.connect(self._on_task_finished)
        main_splitter.addWidget(self._task_monitor)
        main_splitter.setSizes([560, 540])
        main_splitter.setChildrenCollapsible(False)

        root_hbox.addWidget(main_splitter)

    def _on_batch_format_changed(self, index):
        """批处理界面切换数据格式时，按格式自动填充高级参数推荐值。"""
        fmt = self.batch_format_combo.itemData(index) or ""
        self.kilosort_settings_panel.apply_format_preset(fmt)

    # ── file browsing ──────────────────────────────────────────────────────

    def _make_browse_btn(self, line_edit: QLineEdit, suggested_name: str = "") -> QPushButton:
        """创建“浏览”按钮，点击后弹出文件选择框并把路径填入对应输入框。

        suggested_name：在文件对话框中预填的建议文件名（仅作提示，不强制）。
        """
        btn = QPushButton("浏览")
        btn.setFixedSize(56, 42)
        btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            "QPushButton {"
            " background-color: #ffffff; color: #252b3b;"
            " border: 1.5px solid #dde1e7; border-radius: 8px; font-size: 10pt;"
            "}"
            "QPushButton:hover { border-color: #19c5ab; color: #19c5ab; }"
            "QPushButton:pressed { background-color: #e6f7f4; }"
        )
        btn.clicked.connect(lambda: self._browse(line_edit, suggested_name))
        return btn

    def _browse(self, line_edit: QLineEdit, suggested_name: str = ""):
        # 起始目录：优先用输入框里已有路径的目录，否则用空（系统默认）
        start_dir = ""
        existing = line_edit.text().strip()
        if existing:
            start_dir = existing if os.path.isdir(existing) else os.path.dirname(existing)
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("选择 .txt 配置文件（文件名不限）"),
            start_dir or suggested_name,
            tr("Text Files (*.txt);;All Files (*)"),
        )
        if path:
            line_edit.setText(path)

    # ── business logic ───────────────────────────────────────────────────

    def _start_batch_task(self, script_type: str, txt_path: str, task_name: str, extra_cli_args: list = None) -> None:
        # 防止误触：同一配置文件已有任务在运行时，需用户确认才允许重复提交
        if self._task_monitor.has_running_config(txt_path):
            if not ask_yes_no(
                self,
                title="重复提交确认",
                message=f"配置文件已在运行中：\n{txt_path}\n\n确定要再提交一个相同任务吗？",
                yes_text="仍然提交",
                no_text="取消",
            ):
                return
        log_file = _make_log_file(txt_path, script_type)
        self._task_monitor.start_task(script_type, txt_path, task_name, log_file, extra_cli_args=extra_cli_args)

    def _on_task_finished(self, task_id: str, success: bool, message: str):
        if success:
            show_success(self, "任务完成", message)
        elif "取消" in message:
            show_warning(self, "已取消", message)
        else:
            show_error(self, "任务失败", f"运行出错：\n{message}")

    def run_batch_convert(self):
        txt_path = self.edit_convert.text().strip()
        if not txt_path:
            show_warning(self, "提示", "请先输入或选择 .txt 文件路径！")
            return
        if not os.path.isfile(txt_path):
            show_warning(self, "提示", f"文件不存在：\n{txt_path}")
            return
        self._start_batch_task("conversion", txt_path, "批量数据转换")

    def run_batch_sorting(self):
        txt_path = self.edit_sorting.text().strip()
        if not txt_path:
            show_warning(self, "提示", "请先输入或选择 .txt 文件路径！")
            return
        if not os.path.isfile(txt_path):
            show_warning(self, "提示", f"文件不存在：\n{txt_path}")
            return
        # 收集并校验 Kilosort 高级参数，合法则保存为全局配置
        try:
            kilosort_settings = self.kilosort_settings_panel.get_settings()
        except ValueError as exc:
            show_warning(self, "参数错误", str(exc))
            return
        save_app_settings(kilosort_settings)
        extra_args = ["--kilosort_settings", _json.dumps(kilosort_settings)]
        self._start_batch_task("kilosort", txt_path, "批量尖峰分类", extra_cli_args=extra_args)

    def run_batch_artifact(self):
        txt_path = self.edit_artifact.text().strip()
        if not txt_path:
            show_warning(self, "提示", "请先输入或选择 .txt 文件路径！")
            return
        if not os.path.isfile(txt_path):
            show_warning(self, "提示", f"文件不存在：\n{txt_path}")
            return
        self._start_batch_task("artifact", txt_path, "批量伪迹去除")

    def run_batch_slice(self):
        txt_path = self.edit_slice.text().strip()
        if not txt_path:
            show_warning(self, "提示", "请先输入或选择 .txt 文件路径！")
            return
        if not os.path.isfile(txt_path):
            show_warning(self, "提示", f"文件不存在：\n{txt_path}")
            return
        self._start_batch_task("clip", txt_path, "批量数据切片")

    def menu_click(self, m):
        """处理菜单点击事件（按 userData 判断，兼容语言切换）"""
        key = m.data() if m.data() is not None else m.text()
        if key == "版权信息":
            self.copyright = UI_copyright.Ui_Copyright()
            self.copyright.show()
            self._center_on_parent(self.copyright)

    def show_help_menu(self):
        """显示帮助菜单"""
        # 创建临时菜单
        help_menu = QtWidgets.QMenu(self)
        help_menu.setStyleSheet("""
            QMenu {
                background-color: white;
                border: 1px solid #d1d5db;
                border-radius: 8px;
                padding: 8px 0px;
            }
            QMenu::item {
                padding: 8px 24px;
                font-size: 10pt;
                color: #374151;
            }
            QMenu::item:selected {
                background-color: #f3f4f6;
            }
            QMenu::separator {
                height: 1px;
                background: #e5e7eb;
                margin: 4px 8px;
            }
        """)
            
        # 添加菜单项
        copyright_action = help_menu.addAction(tr("版权信息"))
        copyright_action.setData("版权信息")
            
        # 在按钮下方显示菜单
        pos = self.sidebar_help_btn.mapToGlobal(
            QtCore.QPoint(0, self.sidebar_help_btn.height()))
        action = help_menu.exec(pos)
            
        # 处理菜单选择
        if action:
            self.menu_click(action)

    def show_settings_dialog(self):
        """打开设置对话框（语言切换等）"""
        dialog = SettingsDialog(self)
        dialog.exec()

    def show_file_menu(self):
        """显示文件菜单"""
        file_menu = QtWidgets.QMenu(self)
        file_menu.setStyleSheet("""
            QMenu {
                background-color: white;
                border: 1px solid #d1d5db;
                border-radius: 8px;
                padding: 8px 0px;
            }
            QMenu::item {
                padding: 8px 24px;
                font-size: 10pt;
                color: #374151;
            }
            QMenu::item:selected {
                background-color: #f3f4f6;
            }
            QMenu::separator {
                height: 1px;
                background: #e5e7eb;
                margin: 4px 8px;
            }
        """)

        # 添加菜单项
        new_action = file_menu.addAction(tr("新建项目"))
        file_menu.addSeparator()
        open_action = file_menu.addAction(tr("打开项目"))
        file_menu.addSeparator()
        batch_action = file_menu.addAction(tr("批量处理"))

        # 在按钮下方显示菜单
        pos = self.sidebar_file_btn.mapToGlobal(
            QtCore.QPoint(0, self.sidebar_file_btn.height()))
        action = file_menu.exec(pos)

        # 处理菜单选择
        if action == new_action:
            self._open_new_project()
        elif action == open_action:
            self._open_load_project()
        elif action == batch_action:
            self._open_new_batch()

    def _open_new_project(self):
        """打开新建项目界面（不隐藏当前批处理窗口）"""
        import Startwindow.UI_CreateNewProject as UI_CreateNewProject
        self.new_project_window = UI_CreateNewProject.Ui_CreateNewProject(
            start_window=self.start_window)
        self._child_windows.append(self.new_project_window)
        self.new_project_window.show()
        self._center_on_parent(self.new_project_window, dx=40, dy=40)

    def _open_load_project(self):
        """打开打开项目界面（不隐藏当前批处理窗口）"""
        import Startwindow.UI_loadProject as UI_loadProject
        self.load_project_window = UI_loadProject.Ui_LoadProject(
            start_window=self.start_window)
        self._child_windows.append(self.load_project_window)
        self.load_project_window.show()
        self._center_on_parent(self.load_project_window, dx=40, dy=40)

    def _open_new_batch(self):
        """打开新的批量处理界面（不隐藏当前批处理窗口）"""
        self.new_batch_window = Ui_BatchWindow(start_window=self.start_window)
        self._child_windows.append(self.new_batch_window)
        self.new_batch_window.show()
        self._center_on_parent(self.new_batch_window, dx=40, dy=40)
