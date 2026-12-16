

import os
import glob
import shutil
import subprocess
from typing import Optional
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QWidget,
                            QScrollArea, QCheckBox, QGroupBox,
                            QLabel, QTabWidget, QTextEdit, QFrame, QGridLayout,
                            QRubberBand, QSplitter)

from PySide6.QtCore import Qt, QDateTime, QTimer, QSize
from PySide6.QtGui import QFont
import sys
import re   
import json
import pickle
from workline.tab1_data_conversion import BGI_convert_data
from workline.tab1_data_conversion import MaxWell_convert_data
from workline.tab1_data_conversion import MCS_convert_data
from workline.tab1_data_conversion import BRW_convert_data
from workline.tab1_data_conversion.chunked_binary_writer import ConversionCancelledError
from workline.tab2_data_display import data_display

import numpy as np
from workline.tab3_data_kilosort.run_sorting_cli import start_kilosort, InfoDialog, CustomProgressDialog, ask_yes_no
from util.log_panel import LogPanel
from util.i18n import tr, SettingsDialog
from util.env_utils import build_child_env, resolve_conda_env_python, resolve_conda_exe
from util.resource_path import pic_path
import datetime
from decimal import Decimal, ROUND_HALF_UP


# ============================================================
# 电极布局 → 推荐默认参数（切换布局时自动填充采样率与数据精度）
# ------------------------------------------------------------
# 注意：采样率/精度本质保存在各厂商数据文件内（BGI: Readme.json,
# MaxWell/MCS: HDF5, 3Brain: .brw 头部）。此表仅作为"选择布局时"
# 的推荐默认值，方便自动填充；数据导入前请按实际录制参数核对。
#   - 3Brain: 10443Hz / int16 为实测 brw 采样率与 ADC 精度
#   - MaxWell: 20000Hz / int16（MaxOne 官方规格 20 kHz/channel，demo 默认 int16）
#   - MCS / BGI: 沿用软件现有默认 20000Hz / float32
# ============================================================
DATA_FORMAT_PRESETS = {
    "BGI_16x16_100um":            {"sampling_rate": 20000, "data_accuracy": "float32"},
    "MaxWell_1024_100um":         {"sampling_rate": 20000, "data_accuracy": "int16"},
    "MCS_8x8_100um":              {"sampling_rate": 20000, "data_accuracy": "float32"},
    "3Brain_CorePlate1W_27_42":   {"sampling_rate": 10443, "data_accuracy": "int16"},
}


# matplotlib 导入
os.environ.setdefault('QT_API', 'pyside6')  # force matplotlib to use PySide6 binding
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import spikeinterface.widgets as sw
import Startwindow.UI_CreateNewProject as UI_CreateNewProject
import Startwindow.UI_loadProject as UI_loadProject
import Startwindow.batch_process.UI_batch as UI_batch
import help_information.UI_copyright as UI_copyright
from workline.tab3_data_kilosort.run_sorting_cli import show_info, show_warning, show_error, show_success
from workline.tab3_data_kilosort.kilosort_settings_panel import (
    KilosortSettingsPanel, load_project_settings, save_project_settings,
)


class ManualExportThread(QtCore.QThread):
    """Background thread that exports curated Phy results to NWB."""

    output_signal = QtCore.Signal(str)
    finished_signal = QtCore.Signal(int, str)
    progress_signal = QtCore.Signal(str)
    progress_percent_signal = QtCore.Signal(int)

    def __init__(self, command: list[str], conda_env: str):
        super().__init__()
        self.command = command
        self.conda_env = conda_env
        self.process = None
        self._should_stop = False

    def run(self):
        import platform

        self.progress_signal.emit("正在启动导出任务...")
        self.progress_percent_signal.emit(0)

        # 冻结环境下会剥离打包内部目录，避免污染 conda/python 子进程
        env = build_child_env()

        popen_kwargs = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            # 跟随子进程实际输出编码（Windows 为 GBK，Linux/macOS 为 UTF-8）；
            # errors=replace 防止个别异常字节中断读取
            "encoding": "gbk" if platform.system() == "Windows" else "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "universal_newlines": True,
            "env": env,
        }

        if platform.system() == "Windows":
            try:
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            except AttributeError:
                pass

        # 优先直接定位环境内的 python（不依赖 PATH 中的 conda 命令）；
        # 定位失败时退回 conda run 探测。
        python_path = resolve_conda_env_python(self.conda_env)
        if python_path is None:
            try:
                result = subprocess.run(
                    ["conda", "run", "-n", self.conda_env, "python", "-c", "import sys; print(sys.executable)"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if result.returncode == 0:
                    python_path = result.stdout.strip()
            except Exception:
                pass

        if python_path:
            export_command = [python_path] + self.command[5:]
        else:
            export_command = self.command

        output_lines = []
        returncode = -1

        try:
            self.progress_signal.emit("正在导出选中数据类型...")
            self.progress_percent_signal.emit(30)
            self.process = subprocess.Popen(export_command, shell=False, **popen_kwargs)

            if self.process.stdout:
                for line in self.process.stdout:
                    if self._should_stop:
                        self.stop()
                        break
                    line = line.rstrip()
                    if line:
                        output_lines.append(line)
                        self.output_signal.emit(line + "\n")
                        if "PhySortingInterface" in line:
                            self.progress_signal.emit("正在初始化 Phy 数据...")
                            self.progress_percent_signal.emit(45)
                        elif "NWB" in line or "conversion" in line.lower():
                            self.progress_signal.emit("正在写入 NWB 文件...")
                            self.progress_percent_signal.emit(75)
                        elif "SUCCESS" in line or "完成" in line:
                            self.progress_signal.emit("导出完成")
                            self.progress_percent_signal.emit(100)

            if self.process:
                returncode = self.process.wait()
        except FileNotFoundError as exc:
            self.finished_signal.emit(-1, f"无法找到 conda 命令或 Python 解释器：\n{exc}")
            return
        except Exception as exc:
            self.finished_signal.emit(-1, f"导出过程中出错：\n{exc}")
            return

        all_output = "\n".join(output_lines)

        if self._should_stop:
            self.finished_signal.emit(-1, "导出任务已取消")
            return

        if returncode == 0:
            self.progress_signal.emit("导出完成")
            self.progress_percent_signal.emit(100)
            self.finished_signal.emit(0, all_output)
            return

        error_msg = tr("导出失败，返回码：{}").format(returncode)
        if all_output:
            error_msg += "\n\n" + tr("最后输出:") + "\n" + "\n".join(output_lines[-10:])
        self.finished_signal.emit(returncode, error_msg)

    def stop(self):
        """请求取消导出，立即返回，不阻塞 GUI 主线程。"""
        self._should_stop = True
        if self.process and self.process.poll() is None:
            try:
                self.process.terminate()
            except Exception:
                pass


class ChannelGridButton(QtWidgets.QPushButton):
    def __init__(self, channel_id, display_label=None):
        super().__init__()
        self.channel_id = channel_id
        self.display_label = display_label if display_label is not None else str(channel_id)
        self.is_selected = False
        self.is_enabled = True

        font_size = "7pt"

        self.normal_style = f"""
            QPushButton {{
                background-color: #ffffff;
                border: 1px solid #bdc3c7;
                border-radius: 4px;
                font-size: {font_size};
                color: #e74c3c;
                font-weight: bold;
                text-align: center;
                padding: 0px;
                margin: 0px;
                min-width: 25px;
                min-height: 25px;
            }}
            QPushButton:hover {{
                background-color: #f1c40f;
                color: #e74c3c;
            }}
        """

        self.selected_style = f"""
            QPushButton {{
                background-color: #bdc3c7;
                border: 1px solid #95a5a6;
                border-radius: 4px;
                font-size: {font_size};
                color: #e74c3c;
                font-weight: bold;
                text-align: center;
                padding: 0px;
                margin: 0px;
                min-width: 25px;
                min-height: 25px;
            }}
            QPushButton:hover {{
                background-color: #bdc3c7;
                color: #e74c3c;
            }}
        """

        self.disabled_style = f"""
            QPushButton {{
                background-color: #dddddd;
                border: 1px solid #bbbbbb;
                border-radius: 4px;
                font-size: {font_size};
                color: #aaaaaa;
                font-weight: bold;
                text-align: center;
                padding: 0px;
                margin: 0px;
                min-width: 25px;
                min-height: 25px;
            }}
        """

        self.setStyleSheet(self.normal_style)
        self.setText("")
        self.clicked.connect(self.toggle_selection)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def sizeHint(self):
        return QSize(32, 32)

    def minimumSizeHint(self):
        return QSize(18, 18)

    def enterEvent(self, event):
        if self.is_enabled and not self.is_selected:
            self.setText(self.display_label)

    def leaveEvent(self, event):
        if not self.is_selected and self.is_enabled:
            self.setText("")

    def toggle_selection(self):
        if not self.is_enabled:
            return
        self.is_selected = not self.is_selected
        if self.is_selected:
            self.setStyleSheet(self.selected_style)
            self.setText(self.display_label)
        else:
            self.setStyleSheet(self.normal_style)
            self.setText("")

    def set_selected(self, selected):
        """直接设置选中状态（不触发 clicked 信号，用于批量操作）"""
        if not self.is_enabled:
            return
        self.is_selected = selected
        if self.is_selected:
            self.setStyleSheet(self.selected_style)
            self.setText(self.display_label)
        else:
            self.setStyleSheet(self.normal_style)
            self.setText("")

    def set_channel_enabled(self, enabled):
        self.is_enabled = enabled
        if not enabled:
            self.setEnabled(False)
            self.setStyleSheet(self.disabled_style)
            self.setText("")
        else:
            self.setEnabled(True)
            self.setStyleSheet(self.normal_style)


class _FullHitCheckBox(QtWidgets.QCheckBox):
    """QCheckBox whose entire bounding rect is clickable."""
    def hitButton(self, pos):
        return self.rect().contains(pos)


class Ui_workline(QMainWindow):

    def __init__(self, src_data_path, sub_new_project_name, output_path, NewProject_name, start_window=None):
        super(Ui_workline, self).__init__()
        self.start_window = start_window
        self.src_data_path = src_data_path
        self.sub_new_project_name = sub_new_project_name

        self.NewProject_name = NewProject_name
        self.output_path = os.path.join(output_path, self.NewProject_name)
        

        self.setupUi(self)
        
        # 添加一个新的属性来跟踪动态下拉框
        self.dynamic_comboboxes = []

        # 伪迹去除相关属性
        self.artifact_removal_rows = []  # [(time_pre_us, time_lag_us, combobox), ...]
        self.artifact_removal_enabled = False

    def _on_kilosort_output(self, line: str):
        """把 Kilosort 子进程输出追加到日志面板。"""
        text = line.rstrip()
        if text:
            self.log_panel.append(text)

    def _hide_log_panel(self):
        """隐藏底部日志面板，并在状态栏显示恢复按钮。"""
        self.log_panel.setVisible(False)
        if hasattr(self, "_show_log_btn"):
            self._show_log_btn.setVisible(True)

    def _show_log_panel(self):
        """恢复显示底部日志面板。"""
        self.log_panel.setVisible(True)
        if hasattr(self, "_show_log_btn"):
            self._show_log_btn.setVisible(False)
        # 给 splitter 一个默认高度
        self.main_splitter.setSizes([self.main_splitter.height() - 180, 180])

    def setupUi(self, workline):
        workline.setObjectName("workline")

        workline.resize(960, 720)
        workline.setMinimumSize(800, 520)

        geo = QtWidgets.QApplication.primaryScreen().availableGeometry()
        workline.move((geo.width() - 960) // 2, (geo.height() - 720) // 2)

        workline.setWindowIcon(QtGui.QIcon(pic_path("新图标_256.png")))
        self.centralwidget = QtWidgets.QWidget(parent=workline)
        self.centralwidget.setObjectName("centralwidget")
        self.horizontalLayout = QtWidgets.QHBoxLayout(self.centralwidget)
        self.horizontalLayout.setObjectName("horizontalLayout")
        self.horizontalLayout.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout.setSpacing(0)

        # ── dark sidebar ──────────────────────────────────────────────────
        _sidebar = QtWidgets.QWidget(parent=self.centralwidget)
        _sidebar.setFixedWidth(82)
        _sidebar.setStyleSheet("background-color: #1a2035;")
        _sb_vbox = QtWidgets.QVBoxLayout(_sidebar)
        _sb_vbox.setContentsMargins(0, 0, 0, 0)
        _sb_vbox.setSpacing(0)
        _sb_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        # logo container
        _logo_ctn = QtWidgets.QWidget()
        _logo_ctn.setFixedHeight(82)
        _logo_ctn.setStyleSheet("background: transparent;")
        _lc_vb = QtWidgets.QVBoxLayout(_logo_ctn)
        _lc_vb.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        _lc_vb.setContentsMargins(0, 0, 0, 0)
        _logo_pix = QtGui.QPixmap(pic_path("白色图标.png"))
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
        _lc_vb.addWidget(self._logo_lbl, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        _sb_vbox.addWidget(_logo_ctn)
        
        # 文件和帮助按钮容器
        _menu_container = QtWidgets.QWidget()
        _menu_container.setStyleSheet("background: transparent;")
        _menu_vbox = QtWidgets.QVBoxLayout(_menu_container)
        _menu_vbox.setContentsMargins(0, 16, 0, 16)
        _menu_vbox.setSpacing(12)
        
        # 文件按钮
        self.sidebar_file_btn = QtWidgets.QPushButton("文件")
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
            QPushButton:pressed {
                background-color: rgba(255, 255, 255, 0.15);
            }
        """)
        
        # 帮助按钮
        self.sidebar_help_btn = QtWidgets.QPushButton("帮助")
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
            QPushButton:pressed {
                background-color: rgba(255, 255, 255, 0.15);
            }
        """)
        
        _menu_vbox.addWidget(self.sidebar_file_btn, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)
        _menu_vbox.addWidget(self.sidebar_help_btn, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)

        # 设置按钮
        self.sidebar_settings_btn = QtWidgets.QPushButton("设置")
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
        _menu_vbox.addWidget(self.sidebar_settings_btn, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)

        _sb_vbox.addWidget(_menu_container)
        
        _sb_vbox.addStretch()
        self.horizontalLayout.addWidget(_sidebar)
        # ─────────────────────────────────────────────────────────────────
        self.tabWidget = QtWidgets.QTabWidget(parent=self.centralwidget)
        font = QtGui.QFont()
        font.setPointSize(10)
        self.tabWidget.setFont(font)
        self.tabWidget.setObjectName("tabWidget")
        self.tabWidget.setStyleSheet("""
            QTabWidget::pane {
                border: none;
                background: transparent;
            }

            QTabWidget::tab-bar {
                alignment: left;
            }

            QTabBar {
                background: #e8ecf0;
                border-radius: 12px;
                padding: 5px;
            }

            QTabBar::tab {
                background: transparent;
                border: none;
                min-width: 150px;
                padding: 10px 0px;
                margin: 2px;
                font-size: 15px;
                font-weight: 700;
                color: #000000;
                border-radius: 9px;
            }

            QTabBar::tab:selected {
                background: #ffffff;
                color: #19c5ab;
                font-weight: 700;
            }

            QTabBar::tab:hover:!selected {
                background: rgba(255, 255, 255, 0.55);
                color: #19c5ab;
            }
        """)

        # ── 底部日志面板 ───────────────────────────────────────────────────
        self.log_panel = LogPanel(parent=self.centralwidget)
        self.log_panel.setMinimumHeight(120)

        self.tabWidget.setMinimumHeight(120)

        # ── 主分割器：tab 页面 | 日志面板 ──────────────────────────────────
        self.main_splitter = QSplitter(Qt.Orientation.Vertical, parent=self.centralwidget)
        self.main_splitter.setHandleWidth(8)
        self.main_splitter.setOpaqueResize(True)
        self.main_splitter.setStyleSheet("""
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
        self.main_splitter.addWidget(self.tabWidget)
        self.main_splitter.addWidget(self.log_panel)
        self.main_splitter.setSizes([620, 160])
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 0)
        self.log_panel.hide_requested.connect(self._hide_log_panel)

        self.tab_setting = QtWidgets.QWidget()


        # ======================= 原始数据页面 =======================
        self.tab_setting.setObjectName("tab_setting")
        self.tab_setting.setStyleSheet("background-color: #f0f2f5;")
        self.horizontalLayout_2 = QtWidgets.QHBoxLayout(self.tab_setting)
        self.horizontalLayout_2.setObjectName("horizontalLayout_2")
        self.horizontalLayout_3 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_3.setContentsMargins(24, 24, 24, 24)
        self.horizontalLayout_3.setSpacing(20)
        self.horizontalLayout_3.setObjectName("horizontalLayout_3")
        self.verticalLayout_2 = QtWidgets.QVBoxLayout()
        self.verticalLayout_2.setObjectName("verticalLayout_2")
        self.verticalLayout_2.setContentsMargins(20, 20, 20, 20)
        self.verticalLayout_2.setSpacing(16)
        
        # 参数设置标题
        self.label_src_1 = QtWidgets.QLabel(parent=self.tab_setting)
        self.label_src_1.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        self.label_src_1.setObjectName("label_src_1")
        self.label_src_1.setStyleSheet(
            "font-size: 16pt; font-weight: bold; color: #1a2035; border: none; background: transparent; padding-bottom: 10px;"
        )
        self.verticalLayout_2.addWidget(self.label_src_1)
        
        # 采样率区域 - 标签在上，输入框在下
        self.label_src_2 = QtWidgets.QLabel(parent=self.tab_setting)
        self.label_src_2.setLayoutDirection(QtCore.Qt.LayoutDirection.LeftToRight)
        self.label_src_2.setObjectName("label_src_2")
        self.label_src_2.setStyleSheet("font-size: 12pt; font-weight: 500; color: #6b7280; border: none; background: transparent; padding-bottom: 10px;")
        self.verticalLayout_2.addWidget(self.label_src_2)
        
        self.lineEdit_src_1 = QtWidgets.QLineEdit(parent=self.tab_setting)
        self.lineEdit_src_1.setFixedHeight(48)
        self.lineEdit_src_1.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        self.lineEdit_src_1.setObjectName("lineEdit_src_1")
        self.lineEdit_src_1.setStyleSheet("""
            QLineEdit {
                padding: 16 16px;
                border: 1px solid #e5e7eb;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QLineEdit:focus { 
                border-color: #19c5ab;
                outline: none;
            }
            QLineEdit:hover {
                border-color: #19c5ab;
            }
            QLineEdit::placeholder { color: #9ca3af; }
        """)
        self.verticalLayout_2.addWidget(self.lineEdit_src_1)
        
        # 电极布局区域 - 标签在上，下拉框在下
        self.label_src_4 = QtWidgets.QLabel(parent=self.tab_setting)
        self.label_src_4.setObjectName("label_src_4")
        self.label_src_4.setStyleSheet("font-size: 12pt; font-weight: 500; color: #6b7280; border: none; background: transparent; padding-bottom: 10px;")
        self.verticalLayout_2.addWidget(self.label_src_4)
        
        self.comboBox_src_1 = QtWidgets.QComboBox(parent=self.tab_setting)
        self.comboBox_src_1.setObjectName("comboBox_src_1")
        self.comboBox_src_1.addItem("")
        self.comboBox_src_1.addItem("")
        self.comboBox_src_1.addItem("")
        self.comboBox_src_1.addItem("")
        self.comboBox_src_1.setFixedHeight(48)
        self.comboBox_src_1.setStyleSheet("""
            QComboBox {
                padding: 16 16px;
                border: 1px solid #e5e7eb;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover { 
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus { 
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                border: none;
                width: 16px;
                height: 16px;
                margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb;
                background-color: #ffffff;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 8px 12px;
                min-height: 30px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #e0f7f4;
                color: #0d9484;
            }
        """)
        self.verticalLayout_2.addWidget(self.comboBox_src_1)
        
        # 数据精度区域 - 标签在上，下拉框在下
        self.label_src_5 = QtWidgets.QLabel(parent=self.tab_setting)
        self.label_src_5.setObjectName("label_src_5")
        self.label_src_5.setStyleSheet("font-size: 12pt; font-weight: 500; color: #6b7280; border: none; background: transparent; padding-bottom: 10px;")
        self.verticalLayout_2.addWidget(self.label_src_5)
        
        self.comboBox_src_2 = QtWidgets.QComboBox(parent=self.tab_setting)
        self.comboBox_src_2.setLayoutDirection(QtCore.Qt.LayoutDirection.LeftToRight)
        self.comboBox_src_2.setAutoFillBackground(False)
        self.comboBox_src_2.setMinimumContentsLength(0)
        self.comboBox_src_2.setObjectName("comboBox_src_2")
        self.comboBox_src_2.addItem("")
        self.comboBox_src_2.addItem("")
        self.comboBox_src_2.addItem("")
        self.comboBox_src_2.addItem("")
        self.comboBox_src_2.addItem("")
        self.comboBox_src_2.setFixedHeight(48)
        self.comboBox_src_2.setStyleSheet("""
            QComboBox {
                padding: 16 16px;
                border: 1px solid #e5e7eb;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover { 
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus { 
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                border: none;
                width: 16px;
                height: 16px;
                margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb;
                background-color: #ffffff;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 8px 12px;
                min-height: 30px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #e0f7f4;
                color: #0d9484;
            }
        """)
        self.verticalLayout_2.addWidget(self.comboBox_src_2)
        
        # 数据导入按钮
        self.pushButton_src_convert = QtWidgets.QPushButton(parent=self.tab_setting)
        self.pushButton_src_convert.setObjectName("pushButton_src_convert")
        self.pushButton_src_convert.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                border: none;
                color: white;
                padding: 6px 24px;
                text-align: center;
                font-size: 13pt;
                font-weight: 600;
                border-radius: 8px;
                min-height: 32px;
            }
            QPushButton:hover { 
                background-color: #15b09a;
            }
            QPushButton:pressed { 
                background-color: #119e8a;
            }
            QPushButton:disabled {
                background-color: #a0a0a0;
                color: #666666;
                border: 1px solid #808080;
            }
        """)
        self.verticalLayout_2.addItem(QtWidgets.QSpacerItem(20, 16, QtWidgets.QSizePolicy.Policy.Minimum, QtWidgets.QSizePolicy.Policy.Fixed))
        self.verticalLayout_2.addWidget(self.pushButton_src_convert)
        self.pushButton_src_convert.clicked.connect(self.src_convert)

        spacerItem = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Policy.Minimum, QtWidgets.QSizePolicy.Policy.Expanding)
        self.verticalLayout_2.addItem(spacerItem)
        self.label = QtWidgets.QLabel(parent=self.tab_setting)
        self.label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.label.setObjectName("label")
        self.label.setStyleSheet("color: #19c5ab; font-weight: bold; font-size: 10pt; padding: 10px; background: transparent;")
        self.verticalLayout_2.addWidget(self.label)
        spacerItem1 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Policy.Minimum, QtWidgets.QSizePolicy.Policy.Expanding)
        self.verticalLayout_2.addItem(spacerItem1)
        self._left_card = QtWidgets.QFrame(parent=self.tab_setting)
        self._left_card.setObjectName("_left_card")
        self._left_card.setMaximumWidth(500)
        self._left_card.setMinimumWidth(200)
        self._left_card.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Preferred)
        self._left_card.setMinimumHeight(500)
        self._left_card.setStyleSheet("""
            QFrame#_left_card {
                background-color: #ffffff;
                border-radius: 12px;
                border: 1px solid #e8eaed;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
            }
            QFrame#_left_card QScrollArea {
                border: 0px;
                background-color: transparent;
            }
            QFrame#_left_card QScrollBar:vertical {
                background: #f5f6f8;
                width: 6px;
                border-radius: 3px;
            }
            QFrame#_left_card QScrollBar::handle:vertical {
                background: #c1c1c1;
                min-height: 30px;
                border-radius: 3px;
            }
            QFrame#_left_card QScrollBar::handle:vertical:hover { background: #a1a1a1; }
            QFrame#_left_card QScrollBar::add-line:vertical, QFrame#_left_card QScrollBar::sub-line:vertical { height: 0px; }
            QFrame#_left_card QScrollBar::add-page:vertical, QFrame#_left_card QScrollBar::sub-page:vertical { background: none; }
            QFrame#_left_card QScrollBar:horizontal {
                background: #f5f6f8;
                height: 6px;
                border-radius: 3px;
            }
            QFrame#_left_card QScrollBar::handle:horizontal {
                background: #c1c1c1;
                min-width: 30px;
                border-radius: 3px;
            }
            QFrame#_left_card QScrollBar::handle:horizontal:hover { background: #a1a1a1; }
            QFrame#_left_card QScrollBar::add-line:horizontal, QFrame#_left_card QScrollBar::sub-line:horizontal { width: 0px; }
            QFrame#_left_card QScrollBar::add-page:horizontal, QFrame#_left_card QScrollBar::sub-page:horizontal { background: none; }
        """)
        _lc_vbox = QtWidgets.QVBoxLayout(self._left_card)
        _lc_vbox.setContentsMargins(24, 24, 24, 24)
        _lc_vbox.setSpacing(12)
        _lc_vbox.addLayout(self.verticalLayout_2)
        self.horizontalLayout_3.addWidget(self._left_card)
       
       
        # 添加readme区域
        self.textEdit_readme = QtWidgets.QWidget()
        self.textEdit_readme.setObjectName("tab_preprocess")

        # 创建主垂直布局 - 用于上下布局
        self.textEdit_readme_Layout = QtWidgets.QVBoxLayout(self.textEdit_readme)

        # 创建顶部容器用于放置下拉框（右上角）
        self.top_container = QtWidgets.QWidget()
        self.top_container_layout = QtWidgets.QHBoxLayout(self.top_container)
        self.top_container_layout.setContentsMargins(0, 0, 16, 12)  # 右侧和底部间距
        self.top_container_layout.setSpacing(8)

        # 添加弹簧推到左侧，使下拉框容器靠右对齐
        self.top_container_layout.addStretch()

        # 创建下拉框容器，包含标签和下拉框
        self.dropdown_container = QtWidgets.QWidget()
        self.dropdown_layout = QtWidgets.QHBoxLayout(self.dropdown_container)
        self.dropdown_layout.setContentsMargins(0, 0, 0, 0)  # 移除内部边距
        self.dropdown_layout.setSpacing(5)  # 设置标签和下拉框之间的间距

        # 添加下拉框标签
        self.combo_label = QtWidgets.QLabel("当前项目:")
        self.combo_label.setStyleSheet("""
            font-size: 14pt;
            font-weight: 600;
            color: #4a5568;
            padding-right: 8px;
        """)
        self.dropdown_layout.addWidget(self.combo_label)

        # 添加下拉框
        self.project_combo = QtWidgets.QComboBox()
        self.project_combo.setObjectName("project_combo")
        self.project_combo.setMinimumWidth(200)
        self.project_combo.setFixedHeight(48)
        self.project_combo.setStyleSheet("""
            QComboBox {
                padding: 16 16px;
                border: 1px solid #e5e7eb;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover { 
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus { 
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                border: none;
                width: 16px;
                height: 16px;
                margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb;
                background-color: #ffffff;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 8px 12px;
                min-height: 30px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #e0f7f4;
                color: #0d9484;
            }
        """)
        self.dropdown_layout.addWidget(self.project_combo)
        
        # 连接下拉框的信号

       
        self.project_combo.currentTextChanged.connect(self.on_project_selected)

        # 将下拉框容器添加到顶部布局
        self.top_container_layout.addWidget(self.dropdown_container)

        # 将顶部容器添加到主垂直布局的上部
        self.textEdit_readme_Layout.addWidget(self.top_container)

        # 创建底部容器用于放置主要内容区域
        self.bottom_container = QtWidgets.QWidget()
        self.bottom_container_layout = QtWidgets.QVBoxLayout(self.bottom_container)
        self.bottom_container_layout.setContentsMargins(0, 0, 0, 0)

        # 设置底部容器为可伸缩
        self.bottom_container.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding
        )
        self.bottom_container.setStyleSheet("background: transparent;")

        # 添加主要内容区域
        self.content_area = QtWidgets.QWidget()
        self.content_area.setStyleSheet("""
            QWidget {
                background-color: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
        """)

        # 将内容区域添加到底部容器
        self.bottom_container_layout.addWidget(self.content_area)

        # 将底部容器添加到主垂直布局的下部
        self.textEdit_readme_Layout.addWidget(self.bottom_container)

        # 设置主垂直布局的拉伸比例（顶部固定高度，底部可伸缩）
        self.textEdit_readme_Layout.setStretch(0, 0)  # 顶部固定高度
        self.textEdit_readme_Layout.setStretch(1, 1)  # 底部可伸缩

        # ── right card ────────────────────────────────────────────────────
        self._right_card = QtWidgets.QFrame(parent=self.tab_setting)
        self._right_card.setObjectName("_right_card")
        self._right_card.setMinimumHeight(500)
        self._right_card.setStyleSheet("""
            QFrame#_right_card {
                background-color: #ffffff;
                border-radius: 12px;
                border: 1px solid #e8eaed;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
            }
            QFrame#_right_card QScrollArea {
                border: 0px;
                background-color: transparent;
            }
            QFrame#_right_card QScrollBar:vertical {
                background: #f5f6f8;
                width: 6px;
                border-radius: 3px;
            }
            QFrame#_right_card QScrollBar::handle:vertical {
                background: #c1c1c1;
                min-height: 30px;
                border-radius: 3px;
            }
            QFrame#_right_card QScrollBar::handle:vertical:hover { background: #a1a1a1; }
            QFrame#_right_card QScrollBar::add-line:vertical, QFrame#_right_card QScrollBar::sub-line:vertical { height: 0px; }
            QFrame#_right_card QScrollBar::add-page:vertical, QFrame#_right_card QScrollBar::sub-page:vertical { background: none; }
            QFrame#_right_card QScrollBar:horizontal {
                background: #f5f6f8;
                height: 6px;
                border-radius: 3px;
            }
            QFrame#_right_card QScrollBar::handle:horizontal {
                background: #c1c1c1;
                min-width: 30px;
                border-radius: 3px;
            }
            QFrame#_right_card QScrollBar::handle:horizontal:hover { background: #a1a1a1; }
            QFrame#_right_card QScrollBar::add-line:horizontal, QFrame#_right_card QScrollBar::sub-line:horizontal { width: 0px; }
            QFrame#_right_card QScrollBar::add-page:horizontal, QFrame#_right_card QScrollBar::sub-page:horizontal { background: none; }
        """)
        _rc_vbox = QtWidgets.QVBoxLayout(self._right_card)
        _rc_vbox.setContentsMargins(0, 0, 0, 0)
        _rc_vbox.setSpacing(0)
        _rc_vbox.addWidget(self.textEdit_readme)
        self.horizontalLayout_3.addWidget(self._right_card)
        self.horizontalLayout_3.setStretch(0, 2)
        self.horizontalLayout_3.setStretch(1, 3)
        self.horizontalLayout_2.addLayout(self.horizontalLayout_3)
        self.tabWidget.addTab(self.tab_setting, "")
        # 初始化下拉框
        self.update_project_combo()
        
        
        
        
    
        # =======================数据预处理界面
        self.tab_preprocess = QtWidgets.QWidget()
        self.tab_preprocess.setObjectName("tab_preprocess")
        self.horizontalLayout_19 = QtWidgets.QHBoxLayout(self.tab_preprocess)
        self.horizontalLayout_19.setObjectName("horizontalLayout_19")

        # 创建主垂直布局
        self.main_vertical_layout = QtWidgets.QVBoxLayout()
        self.main_vertical_layout.setObjectName("main_vertical_layout")

        # 上方Widget - 包含数据选择标签、下拉文本框和按钮，全部居左
        self.top_widget = QtWidgets.QWidget()
        self.top_widget.setObjectName("top_widget")
        self.top_layout = QtWidgets.QHBoxLayout(self.top_widget)
        self.top_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)  # 居左对齐
        self.top_layout.setContentsMargins(30, 30, 10, 10)  # 设置边距
        self.top_layout.setSpacing(10)  # 设置控件间距

        # 数据选择标签
        self.data_label = QtWidgets.QLabel("数据选择：")
        self.data_label.setObjectName("data_label")
        self.data_label.setStyleSheet("""
            font-size: 14px;
            font-weight: bold;
            color: #555;
        """)

        # 数据选择下拉框
        self.data_selector_pre = QtWidgets.QComboBox()
        self.data_selector_pre.setObjectName("data_selector_pre")
        self.data_selector_pre.setMinimumWidth(180)
        self.data_selector_pre.setStyleSheet("""
            QComboBox {
                padding: 16 16px;
                border: 1px solid #e5e7eb;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover { 
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus { 
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                border: none;
                width: 16px;
                height: 16px;
                margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb;
                background-color: #ffffff;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 8px 12px;
                min-height: 30px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #e0f7f4;
                color: #0d9484;
            }
        """)
        # 按钮
        self.pushButton_preprocess = QtWidgets.QPushButton("加载数据")
        self.pushButton_preprocess.setObjectName("pushButton_preprocess")
        self.pushButton_preprocess.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                border: none;
                color: white;
                padding: 8px 16px;
                text-align: center;
                font-size: 14px;
                border-radius: 4px;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #15b09a;
            }
            QPushButton:pressed {
                background-color: #119e8a;
            }
            QPushButton:disabled {  /* 添加禁用状态的样式 */
                background-color: #a0a0a0;  /* 灰色背景 */
                color: #666666;             /* 灰色文字 */
                border: 1px solid #808080;  /* 可选的边框 */
            }
        """)
        
        # 将控件添加到上方布局
        self.top_layout.addWidget(self.data_label)
        self.top_layout.addWidget(self.data_selector_pre)
        self.top_layout.addWidget(self.pushButton_preprocess)

        # 添加弹簧，将内容推到左边
        self.top_layout.addStretch()

        # 下方Widget - 用于显示数据内容
        self.bottom_widget = QtWidgets.QWidget()
        self.bottom_widget.setObjectName("bottom_widget")
        self.bottom_layout = QtWidgets.QVBoxLayout(self.bottom_widget)
        self.bottom_layout.setContentsMargins(10, 10, 10, 10)

        # 将上下Widget添加到主布局
        self.main_vertical_layout.addWidget(self.top_widget)
        self.main_vertical_layout.addWidget(self.bottom_widget, stretch=1)  # 底部区域可伸缩

        # 将主布局应用到tab
        self.horizontalLayout_19.addLayout(self.main_vertical_layout)
        self.tabWidget.addTab(self.tab_preprocess, "")
        
        self.update_display_combo()
        
        # 数据转换与合并
        self.pushButton_preprocess.clicked.connect(self.data_display)
        
        

        # =======================尖峰分类界面
        
        self.tab_sorting = QtWidgets.QWidget()
        self.tab_sorting.setObjectName("tab_sorting")
        self.tab_sorting.setStyleSheet("background-color: #f0f2f5;")
        self.horizontalLayout_6 = QtWidgets.QHBoxLayout(self.tab_sorting)
        self.horizontalLayout_6.setContentsMargins(24, 24, 24, 24)
        self.horizontalLayout_6.setObjectName("horizontalLayout_6")

        # ── 整体白色卡片 ──────────────────────────────────────────────
        _sort_card = QtWidgets.QFrame()
        _sort_card.setStyleSheet("""
            QFrame {
                background: #ffffff;
                border-radius: 16px;
                border: 1px solid #e8eaed;
            }
        """)
        _sort_card_vbox = QtWidgets.QVBoxLayout(_sort_card)
        _sort_card_vbox.setContentsMargins(0, 40, 0, 40)
        _sort_card_vbox.setSpacing(0)
        _sort_card_vbox.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        # ── 内容区域（固定宽度居中）───────────────────────────────────
        _content_w = QtWidgets.QWidget()
        _content_w.setFixedWidth(680)
        _content_w.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed,
                                  QtWidgets.QSizePolicy.Policy.Expanding)
        _content_w.setStyleSheet("background: transparent; border: none;")
        _sort_card_vbox.addWidget(_content_w, 1, Qt.AlignmentFlag.AlignHCenter)

        # verticalLayout_6 挂在 content_w 上（供 add_merge_order_combobox 使用）
        self.verticalLayout_6 = QtWidgets.QVBoxLayout(_content_w)
        self.verticalLayout_6.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_6.setSpacing(20)
        self.verticalLayout_6.setObjectName("verticalLayout_6")

        # Kilosort 高级参数面板（可折叠，位于排除通道号上方，默认收起）
        self.kilosort_settings_panel = KilosortSettingsPanel(parent=self.tab_sorting)
        self.verticalLayout_6.addWidget(self.kilosort_settings_panel)
        self.kilosort_settings_panel.set_settings(load_project_settings(self.output_path))

        # ── 排除的通道号 ──────────────────────────────────────────────
        self.label_sorting_2 = QtWidgets.QLabel(parent=self.tab_sorting)
        self.label_sorting_2.setObjectName("label_sorting_2")
        self.label_sorting_2.setStyleSheet("""
            font-size: 12pt; font-weight: 700; color: #374151;
            background: transparent; border: none; padding-bottom: 6px;
        """)
        self.verticalLayout_6.addWidget(self.label_sorting_2)

        self.lineEdit_sorting_1 = QtWidgets.QLineEdit(parent=self.tab_sorting)
        self.lineEdit_sorting_1.setObjectName("lineEdit_sorting_1")
        self.lineEdit_sorting_1.setPlaceholderText(tr("BGI 格式默认排除 36 个刺激电极（每3行×每3列）；填 none 保留全部；或填自定义通道列表"))
        self.lineEdit_sorting_1.setFixedHeight(48)
        self.lineEdit_sorting_1.setStyleSheet("""
            QLineEdit {
                padding: 0 16px;
                border: 1.5px solid #e5e7eb;
                border-radius: 10px;
                background-color: #ffffff;
                font-size: 11pt;
                color: #374151;
            }
            QLineEdit:focus { border-color: #19c5ab; outline: none; }
            QLineEdit:hover { border-color: #d1d5db; }
        """)
        self.verticalLayout_6.addWidget(self.lineEdit_sorting_1)
        self.verticalLayout_6.addSpacing(4)

        # ── 伪迹去除 ──────────────────────────────────────────────────
        self.hbox_artifact_removal = QtWidgets.QHBoxLayout()
        self.hbox_artifact_removal.setSpacing(12)

        self.label_artifact_removal = QtWidgets.QLabel(parent=self.tab_sorting)
        self.label_artifact_removal.setObjectName("label_artifact_removal")
        self.label_artifact_removal.setText("伪迹去除：")
        self.label_artifact_removal.setStyleSheet("""
            font-size: 12pt; font-weight: 700; color: #374151;
            background: transparent; border: none;
        """)

        self.comboBox_artifact_removal = QtWidgets.QComboBox(parent=self.tab_sorting)
        self.comboBox_artifact_removal.setObjectName("comboBox_artifact_removal")
        self.comboBox_artifact_removal.addItem(tr("否"), "no")
        self.comboBox_artifact_removal.addItem(tr("是"), "yes")
        self.comboBox_artifact_removal.setFixedHeight(48)
        self.comboBox_artifact_removal.setMinimumWidth(120)
        self.comboBox_artifact_removal.setStyleSheet("""
            QComboBox {
                padding: 0 16px;
                border: 1.5px solid #e5e7eb;
                border-radius: 10px;
                background-color: #ffffff;
                font-size: 11pt;
                color: #374151;
            }
            QComboBox:hover { border-color: #19c5ab; }
            QComboBox:focus { border-color: #19c5ab; outline: none; }
            QComboBox::drop-down { border: none; width: 30px; }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                width: 16px; height: 16px; margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb; background: white;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484; border-radius: 4px; outline: none;
            }
            QComboBox QAbstractItemView::item { padding: 8px 12px; min-height: 32px; }
            QComboBox QAbstractItemView::item:hover { background: #f0f0f0; }
            QComboBox QAbstractItemView::item:selected { background: #e0f7f4; color: #0d9484; }
        """)

        self.pushButton_add_artifact = QtWidgets.QPushButton(parent=self.tab_sorting)
        self.pushButton_add_artifact.setObjectName("pushButton_add_artifact")
        self.pushButton_add_artifact.setText("+ 添加数据")
        self.pushButton_add_artifact.setFixedHeight(48)
        self.pushButton_add_artifact.setMinimumWidth(120)
        self.pushButton_add_artifact.setStyleSheet("""
            QPushButton {
                background-color: #f0f2f5;
                border: 1.5px solid #dde1e7;
                color: #374151;
                font-size: 11pt;
                font-weight: 600;
                border-radius: 10px;
                padding: 0 16px;
            }
            QPushButton:hover  { background-color: #e5e7eb; border-color: #c4c9d4; }
            QPushButton:pressed { background-color: #d1d5db; }
            QPushButton:disabled { color: #9ca3af; background-color: #f5f6f8; border-color: #e5e7eb; }
        """)
        self.pushButton_add_artifact.setEnabled(False)

        self.hbox_artifact_removal.addWidget(self.label_artifact_removal)
        self.hbox_artifact_removal.addWidget(self.comboBox_artifact_removal)
        self.hbox_artifact_removal.addWidget(self.pushButton_add_artifact)
        self.hbox_artifact_removal.addStretch(1)
        self.verticalLayout_6.addLayout(self.hbox_artifact_removal)

        # ── 伪迹去除数据容器（平铺）───────────────────────────────────
        self._artifact_container = QtWidgets.QWidget()
        self._artifact_container.setObjectName("artifact_container")
        self._artifact_container.setVisible(False)
        self._artifact_container.setStyleSheet("background: transparent; border: none;")
        self.artifact_container_layout = QtWidgets.QVBoxLayout(self._artifact_container)
        self.artifact_container_layout.setContentsMargins(0, 6, 0, 6)
        self.artifact_container_layout.setSpacing(8)
        self.artifact_container_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.verticalLayout_6.addWidget(self._artifact_container)
        self.verticalLayout_6.addSpacing(12)

        # 连接信号
        self.comboBox_artifact_removal.currentTextChanged.connect(self.on_artifact_removal_mode_changed)
        self.pushButton_add_artifact.clicked.connect(self.add_artifact_removal_row)

        # ── 分类模式 ──────────────────────────────────────────────────
        self.label_processing_mode = QtWidgets.QLabel(parent=self.tab_sorting)
        self.label_processing_mode.setObjectName("label_processing_mode")
        self.label_processing_mode.setText("分类模式：")
        self.label_processing_mode.setStyleSheet("""
            font-size: 12pt; font-weight: 700; color: #374151;
            background: transparent; border: none;
        """)

        self.comboBox_processing_mode = QtWidgets.QComboBox(parent=self.tab_sorting)
        self.comboBox_processing_mode.setObjectName("comboBox_processing_mode")
        self.comboBox_processing_mode.addItem(tr("独立"), "independent")
        self.comboBox_processing_mode.addItem(tr("合并"), "merged")
        self.comboBox_processing_mode.setFixedHeight(48)
        self.comboBox_processing_mode.setMinimumWidth(160)
        self.comboBox_processing_mode.setStyleSheet("""
            QComboBox {
                padding: 0 16px;
                border: 1.5px solid #e5e7eb;
                border-radius: 10px;
                background-color: #ffffff;
                font-size: 11pt;
                color: #374151;
            }
            QComboBox:hover { border-color: #19c5ab; }
            QComboBox:focus { border-color: #19c5ab; outline: none; }
            QComboBox::drop-down { border: none; width: 30px; }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                width: 16px; height: 16px; margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb; background: white;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484; border-radius: 4px; outline: none;
            }
            QComboBox QAbstractItemView::item { padding: 8px 12px; min-height: 32px; }
            QComboBox QAbstractItemView::item:hover { background: #f0f0f0; }
            QComboBox QAbstractItemView::item:selected { background: #e0f7f4; color: #0d9484; }
        """)

        self.pushButton_merge_order = QtWidgets.QPushButton(parent=self.tab_sorting)
        self.pushButton_merge_order.setObjectName("pushButton_merge_order")
        self.pushButton_merge_order.setText("+ 添加数据")
        self.pushButton_merge_order.setFixedHeight(48)
        self.pushButton_merge_order.setMinimumWidth(120)
        self.pushButton_merge_order.setStyleSheet("""
            QPushButton {
                background-color: #f0f2f5;
                border: 1.5px solid #dde1e7;
                color: #374151;
                font-size: 11pt;
                font-weight: 600;
                border-radius: 10px;
                padding: 0 16px;
            }
            QPushButton:hover  { background-color: #e5e7eb; border-color: #c4c9d4; }
            QPushButton:pressed { background-color: #d1d5db; }
            QPushButton:disabled { color: #9ca3af; background-color: #f5f6f8; border-color: #e5e7eb; }
        """)
        self.pushButton_merge_order.setEnabled(True)  # 单独/合并模式下均可手动添加数据

        self.hbox_processing_controls = QtWidgets.QHBoxLayout()
        self.hbox_processing_controls.setSpacing(12)
        self.hbox_processing_controls.addWidget(self.label_processing_mode)
        self.hbox_processing_controls.addWidget(self.comboBox_processing_mode)
        self.hbox_processing_controls.addWidget(self.pushButton_merge_order)
        self.hbox_processing_controls.addStretch(1)
        self.verticalLayout_6.addLayout(self.hbox_processing_controls)

        # ── 合并数据容器（平铺，初始隐藏，添加数据后显示）──────────────
        self._merge_container = QtWidgets.QWidget()
        self._merge_container.setObjectName("merge_container")
        self._merge_container.setVisible(False)
        self._merge_container.setStyleSheet("background: transparent; border: none;")
        self.merge_container_layout = QtWidgets.QVBoxLayout(self._merge_container)
        self.merge_container_layout.setContentsMargins(0, 6, 0, 6)
        self.merge_container_layout.setSpacing(8)
        self.merge_container_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.verticalLayout_6.addWidget(self._merge_container, 3)
        self.verticalLayout_6.addSpacing(24)

        # 连接信号
        self.comboBox_processing_mode.currentTextChanged.connect(self.on_processing_mode_changed)
        self.pushButton_merge_order.clicked.connect(self.add_merge_order_combobox)

        # ── 开始自动分类按钮（horizontalLayout_7 保留供插入用）────────
        self.horizontalLayout_7 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_7.setObjectName("horizontalLayout_7")
        self.horizontalLayout_7.setContentsMargins(0, 0, 0, 0)

        self.pushButton_sorting_sorting = QtWidgets.QPushButton(parent=self.tab_sorting)
        self.pushButton_sorting_sorting.setObjectName("pushButton_sorting_sorting")
        self.pushButton_sorting_sorting.setFixedHeight(56)
        self.pushButton_sorting_sorting.setMinimumWidth(360)
        self.pushButton_sorting_sorting.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                border: none;
                color: white;
                font-size: 15pt;
                font-weight: 700;
                border-radius: 10px;
            }
            QPushButton:hover  { background-color: #15b09a; }
            QPushButton:pressed { background-color: #119e8a; }
            QPushButton:disabled { background-color: #c8d0da; color: #8892a4; }
        """)
        self.pushButton_sorting_sorting.clicked.connect(self.kilosort_data)
        self.horizontalLayout_7.addWidget(self.pushButton_sorting_sorting)
        self.verticalLayout_6.addLayout(self.horizontalLayout_7)

        # ── 预计耗时提示 ──────────────────────────────────────────────
        _time_hint = QtWidgets.QLabel("尖峰分类耗时较长，请耐心等待")
        _time_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _time_hint.setStyleSheet("""
            font-size: 10pt; color: #9ca3af;
            background: transparent; border: none;
        """)
        self.verticalLayout_6.addSpacing(8)
        self.verticalLayout_6.addWidget(_time_hint)

        # ── 状态标签（隐藏，运行时使用）──────────────────────────────
        self.label_preprocess_2 = QtWidgets.QLabel(parent=self.tab_sorting)
        self.label_preprocess_2.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.label_preprocess_2.setObjectName("label_preprocess_2")
        self.label_preprocess_2.setVisible(False)
        self.verticalLayout_6.addWidget(self.label_preprocess_2)

        self.verticalLayout_6.addStretch(1)

        # 保留 formLayout_2 引用（供外部兼容，不加入布局）
        self.formLayout_2 = QtWidgets.QFormLayout()
        self.formLayout_2.setObjectName("formLayout_2")
        self.horizontalLayout_20 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_20.setObjectName("horizontalLayout_20")

        # ── 将卡片放入滚动区域（参考 UI_CreateNewProject）───────────────
        # 添加多行数据后卡片高度可能超过窗口，滚动条确保内容可访问
        _sort_scroll = QtWidgets.QScrollArea()
        _sort_scroll.setWidgetResizable(True)
        _sort_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        _sort_scroll.setStyleSheet("""
            QScrollArea {
                background: transparent;
                border: none;
            }
            QScrollArea > QWidget > QWidget {
                background: transparent;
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
        _sort_scroll.setWidget(_sort_card)
        self.horizontalLayout_6.addWidget(_sort_scroll)
        self.tabWidget.addTab(self.tab_sorting, "")



                
        
        # ======================= 人工校验界面
        self.tab_sorting_check = QtWidgets.QWidget()
        self.tab_sorting_check.setObjectName("tab_sorting_check")
        self.tab_sorting_check.setStyleSheet("background-color: #f0f2f5;")
        self.horizontalLayout_8 = QtWidgets.QHBoxLayout(self.tab_sorting_check)
        self.horizontalLayout_8.setContentsMargins(24, 24, 24, 24)
        self.horizontalLayout_8.setObjectName("horizontalLayout_8")

        # 整体白色卡片
        _check_card = QtWidgets.QFrame()
        _check_card.setStyleSheet("""
            QFrame {
                background: #ffffff;
                border-radius: 16px;
                border: 1px solid #e8eaed;
            }
        """)
        _card_hbox = QtWidgets.QHBoxLayout(_check_card)
        _card_hbox.setContentsMargins(48, 48, 48, 48)
        _card_hbox.setSpacing(48)

        # ── LEFT SECTION ──────────────────────────────────────────────
        _left_vbox = QtWidgets.QVBoxLayout()
        _left_vbox.setSpacing(0)
        _left_vbox.setAlignment(Qt.AlignmentFlag.AlignTop)

        # 数据选择标题（与右侧"数据过滤"同高度，无背景）
        self.data_selection_label = QtWidgets.QLabel("数据选择")
        self.data_selection_label.setObjectName("data_selection_label")
        self.data_selection_label.setStyleSheet("""
            font-size: 12pt;
            font-weight: 700;
            color: #374151;
            background: transparent;
            border: none;
            padding-bottom: 4px;
        """)
        _left_vbox.addWidget(self.data_selection_label)
        _left_vbox.addSpacing(16)   # 标题 → 下拉框（与右侧数据过滤→按钮网格间距一致）

        # 下拉框（在标题下方）
        self.data_selector_check = QtWidgets.QComboBox()
        self.data_selector_check.setObjectName("data_selector_check")
        self.data_selector_check.setMinimumWidth(160)
        self.data_selector_check.setFixedHeight(48)
        self.data_selector_check.setStyleSheet("""
            QComboBox {
                padding: 0 12px;
                border: 1.5px solid #dde1e7;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover { border-color: #19c5ab; }
            QComboBox:focus { border-color: #19c5ab; outline: none; }
            QComboBox::drop-down { border: none; width: 28px; }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                width: 14px; height: 14px; margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #dde1e7;
                background: white;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item { padding: 6px 12px; min-height: 28px; }
            QComboBox QAbstractItemView::item:hover { background: #f0f0f0; }
            QComboBox QAbstractItemView::item:selected { background: #e0f7f4; color: #0d9484; }
        """)
        self.update_project_combo_check()
        _left_vbox.addWidget(self.data_selector_check)
        _left_vbox.addSpacing(32)   # 下拉框 → 开始按钮

        # 开始人工矫正按钮
        self.pushButton_2 = QtWidgets.QPushButton(parent=self.tab_sorting_check)
        self.pushButton_2.setObjectName("pushButton_2")
        self.pushButton_2.setFixedHeight(56)
        self.pushButton_2.setMinimumWidth(260)
        self.pushButton_2.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                border: none;
                color: white;
                font-size: 15pt;
                font-weight: 700;
                border-radius: 10px;
            }
            QPushButton:hover  { background-color: #15b09a; }
            QPushButton:pressed { background-color: #119e8a; }
            QPushButton:disabled { background-color: #c8d0da; color: #8892a4; }
        """)
        self.pushButton_2.clicked.connect(self.phy_show)
        _left_vbox.addWidget(self.pushButton_2)
        _left_vbox.addSpacing(12)   # 按钮 → 提示文字

        # 提示文字
        _hint_lbl = QtWidgets.QLabel("准备数据并开启交互式修正界面")
        _hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _hint_lbl.setStyleSheet("""
            font-size: 10pt;
            color: #9ca3af;
            background: transparent;
            border: none;
        """)
        _left_vbox.addWidget(_hint_lbl)
        _left_vbox.addStretch()
        _card_hbox.addLayout(_left_vbox, 1)

        # ── 竖向分隔线 ─────────────────────────────────────────────────
        _vline = QtWidgets.QFrame()
        _vline.setFrameShape(QtWidgets.QFrame.Shape.VLine)
        _vline.setStyleSheet("background: #e8eaed; border: none; max-width: 1px;")
        _card_hbox.addWidget(_vline)

        # ── RIGHT SECTION ──────────────────────────────────────────────
        _right_vbox = QtWidgets.QVBoxLayout()
        _right_vbox.setSpacing(16)
        _right_vbox.setAlignment(Qt.AlignmentFlag.AlignTop)

        _filter_title = QtWidgets.QLabel("数据过滤")
        _filter_title.setStyleSheet("""
            font-size: 12pt;
            font-weight: 700;
            color: #374151;
            background: transparent;
            border: none;
            padding-bottom: 4px;
        """)
        _right_vbox.addWidget(_filter_title)

        # 复选框卡片样式生成函数
        def _make_cb_style(bg_off, border_off, dot_off, dot_on, text, bg_on, border_on):
            # 未选中: 中性灰边框 + 浅色指示器 → 低调
            # 选中:   彩色背景 + 彩色粗边框 + 实心指示器 → 醒目
            # hover:  背景变色 + 边框变色 → 明显反馈
            return f"""
                QCheckBox {{
                    background: {bg_off};
                    border: 2px solid {border_off};
                    border-radius: 12px;
                    padding: 12px 20px;
                    spacing: 12px;
                    font-size: 13pt;
                    font-weight: 600;
                    color: {text};
                    min-width: 140px;
                    min-height: 48px;
                }}
                QCheckBox::indicator {{
                    width: 22px;
                    height: 22px;
                    border-radius: 11px;
                    background: {dot_off};
                    border: 1px solid {border_off};
                }}
                QCheckBox::indicator:checked {{
                    background: {dot_on};
                    border: 2px solid {dot_on};
                }}
                QCheckBox:checked {{
                    background: {bg_on};
                    border: 3px solid {border_on};
                }}
                QCheckBox:hover {{
                    background: {bg_on};
                    border: 3px solid {border_on};
                }}
                QCheckBox:hover:checked {{
                    border: 3px solid {border_on};
                }}
            """

        self.checkBox_1 = _FullHitCheckBox(parent=self.tab_sorting_check)
        self.checkBox_1.setObjectName("checkBox_1")
        self.checkBox_1.setMinimumSize(140, 48)
        self.checkBox_1.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        self.checkBox_1.setStyleSheet(_make_cb_style(
            bg_off="#f0fdf4", border_off="#bbf7d0", dot_off="#bbf7d0", dot_on="#16a34a",
            text="#15803d", bg_on="#dcfce7", border_on="#16a34a"))

        self.checkBox_2 = _FullHitCheckBox(parent=self.tab_sorting_check)
        self.checkBox_2.setObjectName("checkBox_2")
        self.checkBox_2.setMinimumSize(140, 48)
        self.checkBox_2.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        self.checkBox_2.setStyleSheet(_make_cb_style(
            bg_off="#eff6ff", border_off="#bfdbfe", dot_off="#bfdbfe", dot_on="#2563eb",
            text="#1d4ed8", bg_on="#dbeafe", border_on="#2563eb"))

        self.checkBox_3 = _FullHitCheckBox(parent=self.tab_sorting_check)
        self.checkBox_3.setObjectName("checkBox_3")
        self.checkBox_3.setMinimumSize(140, 48)
        self.checkBox_3.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        self.checkBox_3.setStyleSheet(_make_cb_style(
            bg_off="#fff7ed", border_off="#fed7aa", dot_off="#fed7aa", dot_on="#ea580c",
            text="#c2410c", bg_on="#ffedd5", border_on="#ea580c"))

        self.checkBox_4 = _FullHitCheckBox(parent=self.tab_sorting_check)
        self.checkBox_4.setObjectName("checkBox_4")
        self.checkBox_4.setMinimumSize(140, 48)
        self.checkBox_4.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        self.checkBox_4.setStyleSheet(_make_cb_style(
            bg_off="#fef2f2", border_off="#fecaca", dot_off="#fecaca", dot_on="#dc2626",
            text="#b91c1c", bg_on="#fee2e2", border_on="#dc2626"))

        _filter_grid = QtWidgets.QGridLayout()
        _filter_grid.setHorizontalSpacing(16)
        _filter_grid.setVerticalSpacing(16)
        _filter_grid.addWidget(self.checkBox_1, 0, 0)
        _filter_grid.addWidget(self.checkBox_2, 0, 1)
        _filter_grid.addWidget(self.checkBox_3, 1, 0)
        _filter_grid.addWidget(self.checkBox_4, 1, 1)
        _right_vbox.addLayout(_filter_grid)

        # 导出按钮
        self.pushButton_manual_confirm = QtWidgets.QPushButton(parent=self.tab_sorting_check)
        self.pushButton_manual_confirm.setObjectName("pushButton_manual_confirm")
        self.pushButton_manual_confirm.setFixedHeight(50)
        self.pushButton_manual_confirm.setStyleSheet("""
            QPushButton {
                background-color: #f0f2f5;
                border: 1.5px solid #dde1e7;
                color: #374151;
                font-size: 12pt;
                font-weight: 600;
                border-radius: 10px;
                text-align: center;
            }
            QPushButton:hover  { background-color: #e5e7eb; border-color: #c4c9d4; }
            QPushButton:pressed { background-color: #d1d5db; }
            QPushButton:disabled { color: #9ca3af; background-color: #f5f6f8; }
        """)
        # 用 QPainter 绘制深灰圆形 + 白色对勾图标
        _ck_pix = QtGui.QPixmap(22, 22)
        _ck_pix.fill(QtCore.Qt.GlobalColor.transparent)
        _ck_p = QtGui.QPainter(_ck_pix)
        _ck_p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        _ck_p.setBrush(QtGui.QBrush(QtGui.QColor("#374151")))
        _ck_p.setPen(QtCore.Qt.PenStyle.NoPen)
        _ck_p.drawEllipse(0, 0, 22, 22)
        _ck_pen = QtGui.QPen(QtGui.QColor("white"), 2.2,
                             QtCore.Qt.PenStyle.SolidLine,
                             QtCore.Qt.PenCapStyle.RoundCap,
                             QtCore.Qt.PenJoinStyle.RoundJoin)
        _ck_p.setPen(_ck_pen)
        _ck_p.drawPolyline(QtGui.QPolygon([
            QtCore.QPoint(5, 11), QtCore.QPoint(9, 16), QtCore.QPoint(17, 6)
        ]))
        _ck_p.end()
        self.pushButton_manual_confirm.setIcon(QtGui.QIcon(_ck_pix))
        self.pushButton_manual_confirm.setIconSize(QSize(20, 20))
        self.pushButton_manual_confirm.clicked.connect(self.manual_correct)
        _right_vbox.addWidget(self.pushButton_manual_confirm)
        _right_vbox.addStretch()
        _card_hbox.addLayout(_right_vbox, 1)
        _card_hbox.addStretch(1)   # 吸收窗口放大时的多余水平空间

        self.horizontalLayout_8.addWidget(_check_card)

        # label_preprocess_3 保留（运行时状态显示用）
        self.label_preprocess_3 = QtWidgets.QLabel(parent=self.tab_sorting_check)
        self.label_preprocess_3.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.label_preprocess_3.setObjectName("label_preprocess_3")
        self.label_preprocess_3.setVisible(False)

        self.tabWidget.addTab(self.tab_sorting_check, "")










# =======================数据可视化界面======================
        self.tab_postprocess = QtWidgets.QWidget()
        self.tab_postprocess.setObjectName("tab_postprocess")
        self.verticalLayout_3 = QtWidgets.QVBoxLayout(self.tab_postprocess)
        self.verticalLayout_3.setObjectName("verticalLayout_3")

        # 数据选择标签（将被移到左侧栏底部）
        self.data_selection_label_post = QtWidgets.QLabel("数据选择：")
        self.data_selection_label_post.setObjectName("data_selection_label_post")
        self.data_selection_label_post.setStyleSheet("""
            font-size: 13px;
            font-weight: 600;
            color: #5a6478;
            background: transparent;
            border: none;
        """)

        # 数据选择下拉框（将被移到左侧栏底部）
        self.data_selector_postprocess = QtWidgets.QComboBox()
        self.data_selector_postprocess.setObjectName("data_selector_postprocess")
        self.data_selector_postprocess.setMinimumWidth(150)
        self.data_selector_postprocess.setMaximumWidth(220)
        self.data_selector_postprocess.setFixedHeight(42)
        self.data_selector_postprocess.setStyleSheet("""
            QComboBox {
                padding: 0 12px;
                border: 1.5px solid #dde1e7;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover {
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus {
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 28px;
            }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                border: none;
                width: 16px;
                height: 16px;
                margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #dde1e7;
                background-color: #ffffff;
                selection-background-color: #edfaf8;
                selection-color: #19c5ab;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 6px 12px;
                font-size: 10pt;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #edfaf8;
                color: #19c5ab;
            }
        """)

        # 加载数据按钮（将被移到左侧栏底部）
        self.load_postprocess_data_btn = QtWidgets.QPushButton("加载数据")
        self.load_postprocess_data_btn.setObjectName("load_postprocess_data_btn")
        self.load_postprocess_data_btn.setFixedHeight(40)
        self.load_postprocess_data_btn.setFixedWidth(300)
        self.load_postprocess_data_btn.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                border: none;
                color: white;
                text-align: center;
                font-size: 10pt;
                font-weight: 600;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #15b09a;
            }
            QPushButton:pressed {
                background-color: #119e8a;
            }
            QPushButton:disabled {
                background-color: #c8d0da;
                color: #8892a4;
            }
        """)

        # 连接加载数据按钮事件
        self.load_postprocess_data_btn.clicked.connect(self.load_postprocess_data)

        try:
            from .tab5_data_analysis.ui import UI_postprocessing
            self.postprocessing_window = UI_postprocessing.MainWindow()
            self.postprocessing_window.setStyleSheet("background-color: white;")

            # 创建一个容器 widget 来容纳 postprocessing 界面
            self.postprocessing_container = QtWidgets.QWidget()
            self.postprocessing_layout = QtWidgets.QVBoxLayout(self.postprocessing_container)

            # QMainWindow 需要使用 setCentralWidget 的方式嵌入，或者使用其 centralWidget
            postprocessing_central_widget = self.postprocessing_window.centralWidget()
            if postprocessing_central_widget:
                self.postprocessing_layout.addWidget(postprocessing_central_widget)
            else:
                # 如果没有 centralWidget，直接将 window 作为 widget 添加（兼容旧代码）
                self.postprocessing_layout.addWidget(self.postprocessing_window)

            self.postprocessing_layout.setContentsMargins(0, 0, 0, 0)

            # 将 postprocessing 界面添加到 tab_postprocess 中
            self.verticalLayout_3.addWidget(self.postprocessing_container)

            # 自动加载项目目录下 output 文件夹中的 data.nwb 文件
            if hasattr(self, 'postprocessing_window') and self.postprocessing_window:
                self.auto_load_nwb_file()
            else:
                print("警告：postprocessing_window 未成功初始化，跳过自动加载")

            # 更新顶部数据选择下拉框
            self.update_postprocess_combo()

            # 将数据选择控件添加到左侧栏，在标题之后、描述信息框之前
            # 标签与下拉框左右布局
            _data_sel_row = QtWidgets.QHBoxLayout()
            _data_sel_row.setSpacing(8)
            _data_sel_row.addWidget(self.data_selection_label_post)
            _data_sel_row.addWidget(self.data_selector_postprocess)
            # 插入到索引 1（标题之后）
            self.postprocessing_window.lp_vbox.insertLayout(1, _data_sel_row)
            self.postprocessing_window.lp_vbox.insertWidget(2, self.load_postprocess_data_btn, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)
            # 分隔线放在加载数据按钮下方
            _sep = QtWidgets.QFrame()
            _sep.setFrameShape(QtWidgets.QFrame.Shape.HLine)
            _sep.setStyleSheet("color: #e8eaed; background-color: #e8eaed; border: none; max-height: 1px;")
            self.postprocessing_window.lp_vbox.insertWidget(3, _sep)

        except Exception as e:
            # 显示错误信息以便调试
            print(f"导入 postprocessing 模块时发生错误：{str(e)}")
            import traceback
            traceback.print_exc()

        self.tabWidget.addTab(self.tab_postprocess, "")
        self.horizontalLayout.addWidget(self.main_splitter)


        workline.setCentralWidget(self.centralwidget)

        # =======================添加状态栏
        self.statusBar = QtWidgets.QStatusBar(parent=workline)
        self.statusBar.setObjectName("statusBar")
        workline.setStatusBar(self.statusBar)
        self.label_status = QtWidgets.QLabel(parent=workline)
        self.label_status.setText(tr(f"项目名称：{self.NewProject_name}\t路径：{self.output_path}"))
        font = QtGui.QFont()
        font.setPointSize(10)
        self.label_status.setFont(font)
        self.statusBar.addWidget(self.label_status)

        self._show_log_btn = QtWidgets.QPushButton("显示日志")
        self._show_log_btn.setFixedHeight(24)
        self._show_log_btn.setStyleSheet("""
            QPushButton {
                background-color: #252b3b;
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 9pt;
                padding: 0 12px;
            }
            QPushButton:hover { background-color: #19c5ab; }
        """)
        self._show_log_btn.clicked.connect(self._show_log_panel)
        self._show_log_btn.setVisible(False)
        self.statusBar.addPermanentWidget(self._show_log_btn)

        # 侧边栏按钮点击事件
        self.sidebar_file_btn.clicked.connect(self.show_file_menu)
        self.sidebar_help_btn.clicked.connect(self.show_help_menu)
        self.sidebar_settings_btn.clicked.connect(self.show_settings_dialog)
        
        self.tabWidget.currentChanged.connect(self.tab_changed)

        # 切换电极布局时，自动填充对应的采样率与数据精度
        self.comboBox_src_1.currentIndexChanged.connect(self._apply_format_preset)

        self.retranslateUi(workline)
        self.tabWidget.setCurrentIndex(0)
        QtCore.QMetaObject.connectSlotsByName(workline)

    def retranslateUi(self, workline):
        _translate = QtCore.QCoreApplication.translate
        workline.setWindowTitle(_translate("workline", "BGI Brainiverse Studio"))
        self.label_src_1.setText(_translate("workline", "参数设置"))
        self.label_src_2.setText(_translate("workline", "采样率 (Hz)"))
        self.lineEdit_src_1.setText(_translate("workline", "20000"))
        self.label_src_4.setText(_translate("workline", "电极布局"))
        self.comboBox_src_1.setItemText(0, _translate("workline", "BGI_16x16_100um"))
        self.comboBox_src_1.setItemText(1, _translate("workline", "MaxWell_1024_100um"))
        self.comboBox_src_1.setItemText(2, _translate("workline", "MCS_8x8_100um"))
        self.comboBox_src_1.setItemText(3, _translate("workline", "3Brain_CorePlate1W_27_42"))
        self.label_src_5.setText(_translate("workline", "数据精度"))
        self.comboBox_src_2.setCurrentText(_translate("workline", "float32"))
        self.comboBox_src_2.setItemText(0, _translate("workline", "float32"))
        self.comboBox_src_2.setItemText(1, _translate("workline", "float16"))
        self.comboBox_src_2.setItemText(2, _translate("workline", "float64"))
        self.comboBox_src_2.setItemText(3, _translate("workline", "int16"))
        self.comboBox_src_2.setItemText(4, _translate("workline", "int32"))
        self.pushButton_src_convert.setText(_translate("workline", "数据导入"))
        self.label.setText(_translate("workline", ""))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab_setting), _translate("workline", "原始数据"))
        self.pushButton_preprocess.setText(_translate("workline", "预览"))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab_preprocess), _translate("workline", "数据预览"))
        self.label_sorting_2.setText(_translate("workline", "排除的通道号："))
        self.pushButton_sorting_sorting.setText(_translate("workline", "自动分类"))
        self.label_preprocess_2.setText(_translate("workline", ""))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab_sorting), _translate("workline", "尖峰分类"))
        self.pushButton_2.setText(_translate("workline", "开始人工矫正"))
        self.checkBox_1.setText(_translate("workline", "good"))
        self.checkBox_2.setText(_translate("workline", "mua"))
        self.checkBox_3.setText(_translate("workline", "noise"))
        self.checkBox_4.setText(_translate("workline", "unsorted"))
        self.pushButton_manual_confirm.setText(_translate("workline", "导出选中数据类型"))
        self.label_preprocess_3.setText(_translate("workline", ""))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab_sorting_check), _translate("workline", "人工矫正"))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab_postprocess), _translate("workline", "数据可视化"))
    
    
    
    
    def _apply_format_preset(self):
        """切换电极布局时，自动填充对应的采样率与数据精度。

        仅当用户主动切换布局（comboBox_src_1 的 currentIndexChanged）时触发；
        预设值来自 DATA_FORMAT_PRESETS，作为推荐默认，用户仍可手动修改。
        """
        fmt = self.comboBox_src_1.currentText()
        preset = DATA_FORMAT_PRESETS.get(fmt)
        if not preset:
            return
        if preset.get("sampling_rate"):
            self.lineEdit_src_1.setText(str(preset["sampling_rate"]))
        if preset.get("data_accuracy"):
            # 精度必须存在于下拉框选项内，否则静默跳过（保留当前值）
            idx = self.comboBox_src_2.findText(preset["data_accuracy"])
            if idx >= 0:
                self.comboBox_src_2.setCurrentIndex(idx)
        # 同步按数据格式填充尖峰分类页的高级参数推荐值（用户仍可在面板中手动改）
        if hasattr(self, "kilosort_settings_panel"):
            self.kilosort_settings_panel.apply_format_preset(fmt)

    def update_sub_projects(self):
        """更新子项目列表以反映output_path目录下的实际内容"""
        if hasattr(self, 'output_path') and os.path.exists(self.output_path):
            # 获取output_path下的所有子目录
            actual_sub_dirs = []
            sub_and_merge_dirs = []
            
            for item in os.listdir(self.output_path):
                item_path = os.path.join(self.output_path, item)
                if os.path.isdir(item_path) and item != "sort_merged":  # 排除 sort_merged 子目录
                    actual_sub_dirs.append(item)
                
                if os.path.isdir(item_path):  # 不排除 sort_merged 子目录
                    sub_and_merge_dirs.append(item)
            
            # 创建新列表，保持actual_sub_dirs的顺序
            new_list = []
            # 先保留两个列表中都有的元素（按actual_sub_dirs的顺序）
            for item in actual_sub_dirs:
                if item in self.sub_new_project_name:
                    new_list.append(item)
            
            # 移除需要删除的元素
            to_remove = []
            for item in self.sub_new_project_name:
                if item not in actual_sub_dirs:
                    to_remove.append(item)

            # 更新列表
            for item in to_remove:
                if item in self.sub_new_project_name:
                    self.sub_new_project_name.remove(item)

            # 更新self.sub_and_merge_dirs
            self.sub_and_merge_dirs = sub_and_merge_dirs

            
        else:
            self.sub_new_project_name = []
            self.sub_and_merge_dirs = []
        

        
    
    def tab_changed(self, index):
        """标签页切换事件处理"""
        self.update_sub_projects()
        self.update_project_combo()
        self.update_display_combo()
        self.update_project_combo_check()
        self.update_postprocess_combo()

    def _center_on_parent(self, child):
        """将子窗口移动到当前窗口中心，确保在同一显示器上显示。"""
        child_geo = child.frameGeometry()
        parent_geo = self.frameGeometry()
        child_geo.moveCenter(parent_geo.center())
        child.move(child_geo.topLeft())

    def menu_click(self,m):
        key = m.data() if m.data() is not None else m.text()
        if key == "新建项目":
            self.CreateNewProject = UI_CreateNewProject.Ui_CreateNewProject()
            self.CreateNewProject.show()
            self._center_on_parent(self.CreateNewProject)

        elif key == "打开项目":
            self.loadProject = UI_loadProject.Ui_LoadProject()
            self.loadProject.show()
            self._center_on_parent(self.loadProject)

        elif key == "批量处理":
            self.batchWindow = UI_batch.Ui_BatchWindow(start_window=self)
            self.batchWindow.show()
            self._center_on_parent(self.batchWindow)

        elif key == "版权信息":
            self.copyright = UI_copyright.Ui_Copyright()
            self.copyright.show()
            self._center_on_parent(self.copyright)

    def show_settings_dialog(self):
        """打开设置对话框（语言切换等）"""
        dialog = SettingsDialog(self)
        dialog.exec()


    def show_file_menu(self):
        """显示文件菜单"""
        # 创建临时菜单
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
        new_action.setData("新建项目")
        file_menu.addSeparator()
        open_action = file_menu.addAction(tr("打开项目"))
        open_action.setData("打开项目")
        file_menu.addSeparator()
        batch_action = file_menu.addAction(tr("批量处理"))
        batch_action.setData("批量处理")

        # 在按钮下方显示菜单
        pos = self.sidebar_file_btn.mapToGlobal(
            QtCore.QPoint(0, self.sidebar_file_btn.height()))
        action = file_menu.exec(pos)
        
        # 处理菜单选择
        if action:
            self.menu_click(action)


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


    # ================================数据可视化功能函数================================


    def auto_load_nwb_file(self):
        """不再自动加载项目目录下 output 文件夹中的 NWB 文件，改为显示提示信息"""
        try:
            # 检查 postprocessing_window 是否存在并且有 instruction_label
            if not hasattr(self, 'postprocessing_window') or not self.postprocessing_window:
                print("警告：postprocessing_window 未初始化")
                return
                    
            if not hasattr(self.postprocessing_window, 'instruction_label'):
                print("警告：postprocessing_window.instruction_label 不存在")
                return
                    
            # 直接显示提示信息，不进行任何自动检测
            self.postprocessing_window.instruction_label.setText(
                tr("请选择需要分析的数据文件夹")
            )
        except Exception as e:
            # 出现异常时显示错误信息
            print(f"auto_load_nwb_file 发生错误：{str(e)}")
            import traceback
            traceback.print_exc()

    def update_postprocess_combo(self):
        """更新数据可视化下拉框的选项"""
        # 清空现有选项
        self.data_selector_postprocess.clear()

        self.update_sub_projects()

        # 如果有子项目路径列表，添加到下拉框
        if hasattr(self, 'sub_and_merge_dirs') and self.sub_and_merge_dirs:
            # 添加路径的基名称作为显示文本
            for sub_project in self.sub_and_merge_dirs:

                sub_project_path = os.path.join(self.output_path, sub_project)
                # 获取路径的基名称，如果路径为空则使用默认名称
                if sub_project_path and os.path.exists(sub_project_path):
                    display_name = os.path.basename(sub_project_path.rstrip('/\\'))
                else:
                    display_name = tr("未知项目")

                # 将完整路径作为数据存储，显示名称作为文本
                self.data_selector_postprocess.addItem(display_name, sub_project_path)
        else:
            # 如果没有数据，添加一个默认选项
            self.data_selector_postprocess.addItem(tr("暂无项目"), "")
            self.data_selector_postprocess.setEnabled(False)  # 禁用下拉框

        # 可以选择设置默认选中第一个项目
        if self.data_selector_postprocess.count() > 0:
            self.data_selector_postprocess.setCurrentIndex(0)

    def load_postprocess_data(self):
        """加载选定项目的数据进行可视化"""
        # “暂无项目”占位项的 userData 为空字符串
        if not self.data_selector_postprocess.currentData():
            show_warning(self, "警告", "当前项目中没有可用的数据文件夹")
            return

        # 获取当前选中的完整路径
        index = self.data_selector_postprocess.currentIndex()
        if index >= 0:
            project_path = self.data_selector_postprocess.itemData(index)

            # 在所选项目路径下查找output文件夹
            output_path = os.path.join(project_path, "output")
            if not os.path.exists(output_path):
                show_warning(self, "警告", f"在所选项目中未找到 'output' 文件夹: {output_path}")
                return

            # 在output文件夹中查找所有nwb文件
            nwb_files = []
            for file in os.listdir(output_path):
                if file.lower().endswith('.nwb'):
                    nwb_files.append(os.path.join(output_path, file))

            if not nwb_files:
                show_info(self, "提示", f"'output' 文件夹中未找到NWB文件: {output_path}")
                return

            # 加载第一个找到的NWB文件
            selected_nwb_file = nwb_files[0]

            # 调用postprocessing_window的load_nwb_file_auto方法加载文件
            self.postprocessing_window.load_nwb_file_auto(selected_nwb_file)

            # 启用分析按钮
            self.postprocessing_window.enable_auto_analysis()

            # 更新提示信息
            self.postprocessing_window.instruction_label.setText(
                tr("已加载NWB文件: {}，请选择需要分析的通道").format(os.path.basename(selected_nwb_file))
            )

    def load_nwb_from_selected_folder(self):
        """允许用户选择一个项目文件夹并加载其中的NWB文件"""
        from PySide6.QtWidgets import QFileDialog

        # 打开文件夹选择对话框
        folder_path = QFileDialog.getExistingDirectory(
            self,
            tr("选择项目文件夹"),
            self.output_path,
            QFileDialog.Option.ShowDirsOnly
        )

        if folder_path:
            # 在所选项目路径下查找output文件夹
            output_path = os.path.join(folder_path, "output")
            if not os.path.exists(output_path):
                show_warning(self, "警告", f"在所选项目中未找到 'output' 文件夹: {output_path}")
                return

            # 在output文件夹中查找所有nwb文件
            nwb_files = []
            for file in os.listdir(output_path):
                if file.lower().endswith('.nwb'):
                    nwb_files.append(os.path.join(output_path, file))

            if not nwb_files:
                show_info(self, "提示", f"'output' 文件夹中未找到NWB文件: {output_path}")
                return

            # 加载第一个找到的NWB文件
            selected_nwb_file = nwb_files[0]

            # 调用postprocessing_window的load_nwb_file_auto方法加载文件
            self.postprocessing_window.load_nwb_file_auto(selected_nwb_file)

            # 启用分析按钮
            self.postprocessing_window.enable_auto_analysis()

            # 更新提示信息
            self.postprocessing_window.instruction_label.setText(
                tr("已加载NWB文件: {}，请选择需要分析的通道").format(os.path.basename(selected_nwb_file))
            )
    
    # ====================加载 readme 文件====================
    def update_project_combo(self):
        """更新下拉框的选项"""
        # 清空现有选项
        self.project_combo.clear()

        self.update_sub_projects()
        
        # 如果有子项目路径列表，添加到下拉框
        if hasattr(self, 'sub_new_project_name') and self.sub_new_project_name:
            # 添加路径的基名称作为显示文本
            for sub_project in self.sub_new_project_name:
                
                sub_project_path = os.path.join(self.output_path, sub_project)
                # 获取路径的基名称，如果路径为空则使用默认名称
                if sub_project_path and os.path.exists(sub_project_path):
                    display_name = os.path.basename(sub_project_path.rstrip('/\\'))
                else:
                    display_name = tr("未知项目")
                
                # 将完整路径作为数据存储，显示名称作为文本
                self.project_combo.addItem(display_name, sub_project_path)
        else:
            # 如果没有数据，添加一个默认选项
            self.project_combo.addItem(tr("暂无项目"), "")
            self.project_combo.setEnabled(False)  # 禁用下拉框
        
        # 可以选择设置默认选中第一个项目
        if self.project_combo.count() > 0:
            self.project_combo.setCurrentIndex(0)
            current_text = self.project_combo.currentText()
            self.on_project_selected(current_text)
            
            
    def on_project_selected(self, text):
        """当下拉框选择变化时的处理函数"""

        # “暂无项目”占位项的 userData 为空字符串
        if not self.project_combo.currentData():
            return
        
        # 获取当前选中的完整路径
        index = self.project_combo.currentIndex()
        if index >= 0:
            project_path = self.project_combo.itemData(index)
            print(f"选中的项目: {text}")
            print(f"项目路径: {project_path}")
            
            # 在这里可以根据选择的项目更新界面内容
            self._load_readme_content(project_path)
            



    def _load_readme_content(self, sub_project_path):
        """读取并显示Readme.json内容的封装方法"""
        # 确保setting_tab_layout已正确设置
        if not hasattr(self, 'setting_tab_layout'):
            self.setting_tab_layout = self.bottom_container_layout

        try:
            # 构建完整的文件路径
            readme_candidates = ["Readme.json", "README.json", "readme.json"]
            readme_file = None
            for candidate in readme_candidates:
                candidate_path = os.path.join(sub_project_path, "raw", candidate)
                if os.path.isfile(candidate_path):
                    readme_file = candidate_path
                    break
            
            if readme_file is None:
                # 部分格式（如 3Brain .brw）不生成 Readme.json，属正常情况；
                # 降级为不显示元数据，而非抛致命异常
                print("[INFO] 未找到 Readme.json，跳过元数据显示（该格式无需 Readme）")
                return

            # 读取JSON文件
            with open(readme_file, 'r', encoding='utf-8') as f:
                readme_data = json.load(f)
                
            # 获取项目名称用于后续匹配
            project_name_for_match = os.path.basename(sub_project_path)    
            DATA_information_path = os.path.join(self.output_path, "DATA_information.txt")
            source_info_list = self.read_source_paths_with_regex(DATA_information_path)
            matched_items = self.extract_time_by_comparison_detailed(project_name_for_match, source_info_list)
            
            # 从matched_items中提取source_path并更新readme_data
            if matched_items:
                # 提取第一个匹配项的source_path
                src_path = matched_items[0].get('source_path', '') if isinstance(matched_items, list) and len(matched_items) > 0 else ''
                
                # 更新readme_data，将source_path添加在开头
                if isinstance(readme_data, dict):
                    # 创建一个新的字典，将source_path放在最前面，然后添加原有的键值对
                    updated_readme_data = {'source_path': src_path}
                    updated_readme_data.update(readme_data)
                    readme_data = updated_readme_data
                else:
                    # 如果readme_data不是字典，创建一个新的字典
                    readme_data = {'source_path': src_path, 'original_data': readme_data}
            # 显示JSON内容
            self._display_json_content(readme_data)

        except FileNotFoundError as e:
            self._display_error_message(f"错误: 文件未找到 - {str(e)}")
        except json.JSONDecodeError as e:
            self._display_error_message(f"错误: JSON格式无效 - {str(e)}")
        except Exception as e:
            self._display_error_message(f"错误: 无法读取文件 - {str(e)}")

    def _display_json_content(self, data):
        """在设置选项卡中显示JSON内容(私有方法) - 简洁版"""
        # 清除现有内容
        while self.setting_tab_layout.count():
            item = self.setting_tab_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

        # 创建一个滚动区域
        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_content = QtWidgets.QWidget()
        scroll_layout = QtWidgets.QVBoxLayout(scroll_content)
        scroll_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        scroll_layout.setSpacing(0)
        scroll_layout.setContentsMargins(0, 0, 0, 0)

        # 主内容容器
        content_container = QtWidgets.QWidget()
        content_container.setFixedWidth(700)  # 固定宽度实现居中效果
        content_layout = QtWidgets.QVBoxLayout(content_container)
        content_layout.setContentsMargins(20, 20, 20, 20)
        content_layout.setSpacing(3)

        # 初始化展开状态管理
        if not hasattr(self, 'expanded_states'):
            self.expanded_states = {}
        self.current_json_data = data

        # 创建主布局容器
        main_container = QtWidgets.QWidget()
        main_layout = QtWidgets.QVBoxLayout(main_container)
        main_layout.setSpacing(2)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # 递归显示JSON内容
        self._recursive_display_clean(data, main_layout, level=0, parent_key="")

        content_layout.addWidget(main_container)
        content_layout.addStretch(1)

        scroll_layout.addWidget(content_container)
        scroll_area.setWidget(scroll_content)
        self.setting_tab_layout.addWidget(scroll_area)

    def _recursive_display_clean(self, data, layout, level=0, parent_key=""):
        """简洁版分层展示JSON内容，仅用字体颜色区分层级"""
        indent_size = level * 20  # 每级20像素缩进
        
        if isinstance(data, dict):
            for key, value in data.items():
                current_key = f"{parent_key}.{key}" if parent_key else key
                
                # 创建行容器
                row_container = QtWidgets.QWidget()
                row_layout = QtWidgets.QHBoxLayout(row_container)
                row_layout.setSpacing(8)
                row_layout.setContentsMargins(indent_size, 2, 0, 2)
                
                if isinstance(value, (dict, list)) and value:
                    # 创建展开/折叠控件组
                    control_widget = self._create_expand_control_clean(current_key, value, level)
                    row_layout.addWidget(control_widget)
                    
                    # 键标签 - 黑色系，仅用深浅区分层级
                    key_label = self._create_key_label_clean(key, level)
                    row_layout.addWidget(key_label)
                    
                    # 值概览标签
                    value_preview = self._create_value_preview_clean(value, level)
                    row_layout.addWidget(value_preview)
                    row_layout.addStretch()
                    
                    layout.addWidget(row_container)
                    
                    # 连接展开/折叠事件
                    expand_button = control_widget.findChild(QtWidgets.QPushButton, f"expandBtn_{current_key}")
                    if expand_button:
                        expand_button.clicked.connect(
                            lambda checked, k=current_key, v=value, w=row_container, l=level+1: 
                            self._toggle_expand_clean(k, v, w, l)
                        )
                    
                    # 如果当前展开，显示子内容
                    if self.expanded_states.get(current_key, True):
                        child_container = self._create_child_container_clean(current_key, level + 1)
                        self._recursive_display_clean(value, child_container.layout(), level + 1, current_key)
                        layout.addWidget(child_container)
                else:
                    # 简单键值对
                    # 占位符（保持对齐）
                    placeholder = QtWidgets.QWidget()
                    placeholder.setFixedSize(25, 25)
                    row_layout.addWidget(placeholder)
                    
                    key_label = self._create_key_label_clean(key, level)
                    row_layout.addWidget(key_label)
                    
                    value_label = self._create_simple_value_label_clean(value, level)
                    row_layout.addWidget(value_label)
                    row_layout.addStretch()
                    
                    layout.addWidget(row_container)
                    
        elif isinstance(data, list):
            for i, item in enumerate(data):
                list_key = f"{parent_key}[{i}]"
                
                # 创建行容器
                row_container = QtWidgets.QWidget()
                row_layout = QtWidgets.QHBoxLayout(row_container)
                row_layout.setSpacing(8)
                row_layout.setContentsMargins(indent_size, 2, 0, 2)
                
                if isinstance(item, (dict, list)) and item:
                    # 展开控件
                    control_widget = self._create_expand_control_clean(list_key, item, level, is_list=True)
                    row_layout.addWidget(control_widget)
                    
                    # 索引标签
                    index_label = self._create_index_label_clean(i, level)
                    row_layout.addWidget(index_label)
                    
                    # 值概览
                    value_preview = self._create_value_preview_clean(item, level)
                    row_layout.addWidget(value_preview)
                    row_layout.addStretch()
                    
                    layout.addWidget(row_container)
                    
                    # 连接事件
                    expand_button = control_widget.findChild(QtWidgets.QPushButton, f"expandBtn_{list_key}")
                    if expand_button:
                        expand_button.clicked.connect(
                            lambda checked, k=list_key, v=item, w=row_container, l=level+1: 
                            self._toggle_expand_clean(k, v, w, l)
                        )
                    
                    if self.expanded_states.get(list_key, True):
                        child_container = self._create_child_container_clean(list_key, level + 1)
                        self._recursive_display_clean(item, child_container.layout(), level + 1, list_key)
                        layout.addWidget(child_container)
                else:
                    # 简单列表项
                    placeholder = QtWidgets.QWidget()
                    placeholder.setFixedSize(25, 25)
                    row_layout.addWidget(placeholder)
                    
                    index_label = self._create_index_label_clean(i, level)
                    row_layout.addWidget(index_label)
                    
                    item_label = self._create_simple_value_label_clean(item, level)
                    row_layout.addWidget(item_label)
                    row_layout.addStretch()
                    
                    layout.addWidget(row_container)
        else:
            # 基本数据类型
            data_label = self._create_simple_value_label_clean(data, level)
            layout.addWidget(data_label)

    def _create_expand_control_clean(self, key, value, level, is_list=False):
        """简洁版展开/折叠控制组件"""
        control_widget = QtWidgets.QWidget()
        control_layout = QtWidgets.QHBoxLayout(control_widget)
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(2)
        
        # 展开按钮 - 简洁的黑白样式
        expand_button = QtWidgets.QPushButton()
        expand_button.setObjectName(f"expandBtn_{key}")
        expand_button.setFixedSize(20, 20)
        expand_button.setCursor(Qt.CursorShape.PointingHandCursor)
        
        # 初始化状态
        is_expanded = self.expanded_states.get(key, True)
        self.expanded_states[key] = is_expanded
        
        # 黑白样式
        expand_button.setStyleSheet("""
            QPushButton {
                background-color: #333;
                border: 1px solid #666;
                border-radius: 3px;
                color: white;
                font-weight: bold;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #555;
                border-color: #888;
            }
        """)
        
        expand_button.setText("−" if is_expanded else "+")
        control_layout.addWidget(expand_button)

        
        return control_widget

    def _create_key_label_clean(self, key, level):
        """简洁版键标签 - 黑色系，仅用深浅区分层级"""
        key_label = QtWidgets.QLabel(f"{key}:")
        font_size = max(14 - level, 10)
        
        # 根据层级设置颜色深浅，使用不同灰度
        if level == 0:
            color = "#000000"  # 最深黑
        elif level == 1:
            color = "#333333"  # 较深灰
        elif level == 2:
            color = "#666666"  # 中等灰
        else:
            color = "#999999"  # 浅灰
        
        key_label.setStyleSheet(f"""
            font-size: {font_size}px;
            font-family: "Segoe UI", "Microsoft YaHei", monospace;
            color: {color};
            font-weight: {'bold' if level <= 1 else 'normal'};
            padding-left: 4px;
            min-width: 150px;
        """)
        key_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return key_label

    def _create_index_label_clean(self, index, level):
        """简洁版索引标签"""
        index_label = QtWidgets.QLabel(f"[{index}]:")
        font_size = max(13 - level, 9)
        
        # 根据层级设置颜色深浅
        if level == 0:
            color = "#000000"
        elif level == 1:
            color = "#333333"
        elif level == 2:
            color = "#666666"
        else:
            color = "#999999"
        
        index_label.setStyleSheet(f"""
            font-size: {font_size}px;
            font-family: "Segoe UI", "Microsoft YaHei", monospace;
            color: {color};
            font-weight: {'bold' if level <= 1 else 'normal'};
            min-width: 60px;
        """)
        index_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return index_label

    def _create_value_preview_clean(self, value, level):
        """简洁版值预览标签"""
        preview_label = QtWidgets.QLabel()
        font_size = max(12 - level, 8)
        
        # 根据层级设置颜色深浅
        if level == 0:
            color = "#000000"
        elif level == 1:
            color = "#333333"
        elif level == 2:
            color = "#666666"
        else:
            color = "#999999"
        
        if isinstance(value, dict):
            preview_text = f"{{...{len(value)} items}}" if value else "{}"
        elif isinstance(value, list):
            preview_text = f"[...{len(value)} items]" if value else "[]"
        else:
            preview_text = str(value)[:50] + "..." if len(str(value)) > 50 else str(value)
        
        preview_label.setText(preview_text)
        preview_label.setStyleSheet(f"""
            font-size: {font_size}px;
            font-family: "Segoe UI", "Microsoft YaHei", monospace;
            color: {color};
            font-style: italic;
            min-width: 200px;
        """)
        preview_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return preview_label

    def _create_simple_value_label_clean(self, value, level):
        """简洁版简单值标签 - 黑色系"""
        value_label = QtWidgets.QLabel()
        font_size = max(12 - level, 8)
        
        # 根据层级设置颜色深浅
        if level == 0:
            color = "#000000"
        elif level == 1:
            color = "#333333"
        elif level == 2:
            color = "#666666"
        else:
            color = "#999999"
        
        # 根据值类型设置样式，但保持黑色系
        if value is None:
            value_label.setText("null")
            value_label.setStyleSheet(f"""
                font-size: {font_size}px;
                color: #999999;
                font-style: italic;
                font-family: "Segoe UI", "Microsoft YaHei", monospace;
                min-width: 100px;
            """)
        elif isinstance(value, bool):
            value_label.setText(str(value).lower())
            value_label.setStyleSheet(f"""
                font-size: {font_size}px;
                color: #666666;
                font-family: "Segoe UI", "Microsoft YaHei", monospace;
                min-width: 100px;
            """)
        elif isinstance(value, (int, float)):
            value_label.setText(str(value))
            value_label.setStyleSheet(f"""
                font-size: {font_size}px;
                color: #666666;
                font-family: "Segoe UI", "Microsoft YaHei", monospace;
                min-width: 100px;
            """)
        elif isinstance(value, str):
            display_text = value.replace('\n', '\\n').replace('\t', '\\t')
            if len(display_text) > 80:
                display_text = display_text[:77] + "..."
            value_label.setText(f'"{display_text}"')
            value_label.setStyleSheet(f"""
                font-size: {font_size}px;
                color: #666666;
                font-family: "Segoe UI", "Microsoft YaHei", monospace;
                min-width: 100px;
            """)
        else:
            value_label.setText(str(value))
            value_label.setStyleSheet(f"""
                font-size: {font_size}px;
                color: {color};
                font-family: "Segoe UI", "Microsoft YaHei", monospace;
                min-width: 100px;
            """)
        
        value_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | 
            Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        return value_label

    def _create_child_container_clean(self, key, level):
        """简洁版子内容容器 - 无背景色"""
        child_container = QtWidgets.QWidget()
        child_container.setObjectName(f"child_{key}")
        child_container.setStyleSheet("")
        
        child_layout = QtWidgets.QVBoxLayout(child_container)
        child_layout.setContentsMargins(0, 2, 0, 2)
        child_layout.setSpacing(1)
        return child_container

    def _toggle_expand_clean(self, key, data, parent_widget, level):
        """简洁版切换展开/折叠状态"""
        # 切换状态
        current_state = self.expanded_states.get(key, True)
        self.expanded_states[key] = not current_state
        
        # 更新按钮样式
        button = parent_widget.findChild(QtWidgets.QPushButton, f"expandBtn_{key}")
        if button:
            is_expanded = self.expanded_states[key]
            button.setText("−" if is_expanded else "+")
            button.setToolTip(tr("点击折叠") if is_expanded else tr("点击展开"))
        
        # 查找并处理子容器
        layout = parent_widget.parent().layout()
        child_container = None
        
        # 查找子容器
        found_parent = False
        for i in range(layout.count()):
            widget = layout.itemAt(i).widget()
            if widget == parent_widget:
                found_parent = True
            elif found_parent and widget and widget.objectName() == f"child_{key}":
                child_container = widget
                break
        
        if child_container and not self.expanded_states[key]:
            # 折叠：移除子容器
            self._cleanup_widget_clean(child_container)
            child_container.setParent(None)
            child_container.deleteLater()
        elif not child_container and self.expanded_states[key]:
            # 展开：创建子容器
            child_container = self._create_child_container_clean(key, level)
            self._recursive_display_clean(data, child_container.layout(), level, key)
            
            # 插入到正确位置
            for i in range(layout.count()):
                if layout.itemAt(i).widget() == parent_widget:
                    layout.insertWidget(i + 1, child_container)
                    break

    def _cleanup_widget_clean(self, widget):
        """简洁版清理widget及其子组件"""
        if not widget:
            return
            
        # 断开按钮信号
        for button in widget.findChildren(QtWidgets.QPushButton):
            try:
                button.clicked.disconnect()
            except:
                pass
        
        # 递归清理子组件
        for child in widget.findChildren(QtWidgets.QWidget):
            self._cleanup_widget_clean(child)

    def _display_error_message(self, message):
        """显示错误信息"""
        # 确保setting_tab_layout已正确设置
        if not hasattr(self, 'setting_tab_layout'):
            self.setting_tab_layout = self.bottom_container_layout
            
        # 清除现有内容
        while self.setting_tab_layout.count():
            item = self.setting_tab_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

        # 创建错误信息标签
        error_label = QtWidgets.QLabel(message)
        error_label.setStyleSheet("""
            QLabel {
                color: #f44336;
                font-size: 14px;
                font-weight: bold;
                padding: 20px;
                font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
            }
        """)
        error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.setting_tab_layout.addWidget(error_label) 
    
    # ======================================= 原始数据=======================================

    def src_convert(self):
        self.setEnabled(False)

        self.update_sub_projects()

        try:
            self.sampling_rate = int(self.lineEdit_src_1.text())
        except ValueError as exc:
            show_warning(self, "参数错误", f"请检查采样率设置是否正确：\n{exc}")
            self.setEnabled(True)
            return
        self.data_format = self.comboBox_src_1.currentText()
        self.data_dtype = self.comboBox_src_2.currentText()
        

        from PySide6.QtCore import QTimer, QThread, Signal

        # 使用线程执行转换任务
        class ConvertThread(QThread):
            progress_signal = Signal(int, str)  # 进度值和文本
            finished_signal = Signal(bool)  # 是否成功
            error_signal = Signal(str)  # 错误信息
            log_signal = Signal(str, str)  # (level, message)
            # 信号用于控制进度对话框的显示和隐藏
            show_dialog_signal = Signal()
            hide_dialog_signal = Signal()

            def __init__(self, parent, src_data_path, sub_project_name, output_path, data_format, data_accuracy, sampling_rate):
                super().__init__()
                self.parent = parent
                self.cancelled = False
                # 将参数存储为线程实例的属性
                self.src_data_path = src_data_path
                self.sub_project_name = sub_project_name
                self.output_path = output_path
                self.data_format = data_format
                self.data_accuracy = data_accuracy
                self.sampling_rate = sampling_rate
                self.start_time = None
                self._current_output_path: Optional[str] = None

            def _cleanup_partial_outputs(self) -> None:
                """取消或异常时清理当前未完成的输出文件和临时文件。"""
                out_path = self._current_output_path
                if out_path and os.path.exists(out_path):
                    try:
                        os.remove(out_path)
                        self.log_signal.emit("status", f"已清理未完成文件：{out_path}")
                    except Exception as e:
                        self.log_signal.emit("warn", f"清理未完成文件失败：{e}")
                if out_path:
                    raw_dir = os.path.dirname(out_path)
                    for tmp in glob.glob(os.path.join(raw_dir, "*.tmp*")):
                        try:
                            os.remove(tmp)
                        except Exception:
                            pass
                    try:
                        if os.path.isdir(raw_dir) and not os.listdir(raw_dir):
                            os.rmdir(raw_dir)
                    except Exception:
                        pass
                self._current_output_path = None

            def stop(self):
                self.cancelled = True
                self.log_signal.emit("status", "正在请求取消数据转换...")

            def format_duration_ms(self, duration_s, fs):
                """
                将 duration（秒）转换为毫秒显示，
                并按采样率 fs 的最小时间步长 (1000/fs ms) 做量化。
                若 duration 或 fs 不可用，则返回 N/A。
                """
                import math
                if duration_s is None or fs is None:
                    return "N/A"
                try:
                    d = float(duration_s)
                    f = float(fs)
                except (TypeError, ValueError):
                    return "N/A"
                if f <= 0 or not math.isfinite(d) or not math.isfinite(f) or d < 0:
                    return "N/A"

                # 最小时间步长（ms）
                step_ms = 1000.0 / f
                # 量化到 step_ms 的整数倍（ROUND_HALF_UP）
                q = math.floor(d * 1000.0 / step_ms + 0.5) * step_ms

                # 根据 step_ms 决定小数位数（上限 6；fs 不整除 1000 时不会位过长）
                decimals = 0
                tmp = step_ms
                while decimals < 6:
                    r = round(tmp, 9)
                    if abs(r - int(r)) < 1e-9:
                        break
                    tmp = r * 10
                    decimals += 1

                return f"{q:.{decimals}f}"
                
            def _read_data_information(self):
                """从 DATA_information.txt 读取 label -> source_path 映射"""
                info_path = os.path.join(self.output_path, "DATA_information.txt")
                if not os.path.exists(info_path):
                    return {}

                pattern = re.compile(r'^\s*(\d+)\s*\|\s*([^|]+)\s*\|\s*([^|]+)\s*\|\s*(.+)$')
                mapping = {}
                data_started = False

                with open(info_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if "index | label | time" in line:
                            data_started = True
                            continue
                        if not data_started:
                            continue
                        if line.startswith('-') or line.startswith('#'):
                            continue
                        m = pattern.match(line)
                        if m:
                            label = m.group(2).strip()
                            source_path = m.group(4).strip()
                            mapping[label] = source_path
                return mapping

            def write_readonly_order_summary(self, project_dir, items, data_format):

                out_file = os.path.join(project_dir, "DATA_information.txt")
                # 覆盖写入：项目创建时可能已生成初始版本（不含 duration），
                # 转换完成后需要更新为完整版本。
                if os.path.exists(out_file):
                    print(f"[INFO] DATA_information.txt 已存在，将覆盖更新：{out_file}")

                now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                project_name = os.path.basename(project_dir)
                
                lines: list[str] = []
                lines.append("# ==========================================================")
                lines.append("# Project Order Summary (AUTO-GENERATED, READ-ONLY)")
                lines.append("# Do NOT modify this file.")
                lines.append("# ==========================================================")
                lines.append(f"# Project name     : {project_name}")
                lines.append(f"# Data format      : {data_format}")
                lines.append(f"# Sampling rate    : {self.sampling_rate}")
                lines.append(f"# Generated at     : {now}")
                lines.append("# ==========================================================\n")

                lines.append("# index | label | time(ms) | source_path")
                lines.append("-" * 110)
                
                
                for idx, it in enumerate(items, start=1):
                    src = os.path.abspath(it["source_path"])  # 使用 os.path.abspath 替代 Path.resolve()
                    label = str(it["label"])
                    dur_s = it.get("duration_s", None)
                    fs_hz = it.get("fs_hz", None)

                    time_str = self.format_duration_ms(dur_s, fs_hz)
                    lines.append(f"{idx:<6} | {label:<20} | {time_str:<12} | {src}")

                content = "\n".join(lines) + "\n"

                # 如果旧文件是只读的，先尝试解除只读，否则 open('w') 会报 PermissionError
                if os.path.exists(out_file):
                    try:
                        os.chmod(out_file, 0o644)
                    except Exception as e:
                        print(f"[WARN] 无法修改 {out_file} 权限: {e}")

                with open(out_file, "w", encoding="utf-8") as f:
                    f.write(content)

                print(f"[INFO] 已生成只读说明文件：{out_file}")
                                
                return out_file
                
                
                
            def run(self):
                import time
                self.start_time = time.time()
                # 发送信号显示进度对话框
                self.show_dialog_signal.emit()
                self.log_signal.emit("status", "开始数据转换...")

                summary_items = []

                try:
                    # 优先从 DATA_information.txt 获取 label -> source_path 映射
                    label_to_source = self._read_data_information()

                    if label_to_source:
                        self.log_signal.emit("info", f"从 DATA_information.txt 读取到 {len(label_to_source)} 个子项目")
                        items_to_process = list(label_to_source.items())
                    else:
                        self.log_signal.emit("warn", "未找到 DATA_information.txt，回退到使用当前 src_data_path")
                        items_to_process = list(zip(self.sub_project_name, self.src_data_path))

                    for sub_dir_name, sub_src_data_path in items_to_process:
                        if self.cancelled:
                            self.log_signal.emit("status", "数据转换已取消")
                            break

                        self.sub_dir_name = sub_dir_name
                        # 生成子文件路径
                        input_target_dir = os.path.join(self.output_path, sub_dir_name)

                        input_target_raw_dir = os.path.join(self.output_path, sub_dir_name, "raw", f'combined_{self.data_accuracy}.dat')

                        if os.path.exists(input_target_raw_dir):
                            self.log_signal.emit("info", f"[SKIP] dat 已存在，跳过转换：{sub_dir_name}")
                            summary_items.append({
                                "source_path": sub_src_data_path,
                                "label": sub_dir_name,
                                "duration_s": None,
                                "fs_hz": float(self.sampling_rate) if self.sampling_rate is not None else None,
                            })
                            continue

                        if not os.path.exists(sub_src_data_path):
                            self.log_signal.emit("warn", f"原始数据路径不存在，跳过：{sub_src_data_path} (label={sub_dir_name})")
                            continue

                        def progress_callback(progress, current, total):
                            self.progress_signal.emit(int(progress), f"正在处理：{self.sub_dir_name}，请耐心等待...")
                            return not self.cancelled

                        self.log_signal.emit("info", f"开始转换：{sub_dir_name}")
                        self._current_output_path = input_target_raw_dir
                        dur = None
                        try:
                            if self.data_format == "BGI_16x16_100um":

                                BGI_converter = BGI_convert_data.convert_data(
                                    src_data_path=sub_src_data_path,
                                    output_path=input_target_dir,
                                    data_format=self.data_format,
                                    data_accuracy=self.data_accuracy
                                )

                                n_samples = BGI_converter.BGI_convert(progress_callback=progress_callback)
                                dur = n_samples / self.sampling_rate

                            elif self.data_format == "MaxWell_1024_100um":

                                MaxWell_converter = MaxWell_convert_data.convert_data(
                                    src_data_path=sub_src_data_path,
                                    output_path=input_target_dir,
                                    data_format=self.data_format,
                                    data_accuracy=self.data_accuracy
                                )

                                dur = MaxWell_converter.MaxWell_convert(progress_callback=progress_callback)

                            elif self.data_format == "MCS_8x8_100um":

                                MCS_converter = MCS_convert_data.convert_data(
                                    src_data_path=sub_src_data_path,
                                    output_path=input_target_dir,
                                    data_format=self.data_format,
                                    data_accuracy=self.data_accuracy
                                )

                                dur = MCS_converter.MCS_convert(progress_callback=progress_callback)

                            elif self.data_format == "3Brain_CorePlate1W_27_42":

                                BRW_converter = BRW_convert_data.convert_data(
                                    src_data_path=sub_src_data_path,
                                    output_path=input_target_dir,
                                    data_format=self.data_format,
                                    data_accuracy=self.data_accuracy
                                )

                                dur = BRW_converter.BRW_convert(progress_callback=progress_callback)

                            else:
                                raise ValueError(tr(f"不支持的数据格式：{self.data_format}"))
                        except Exception:
                            if self.cancelled:
                                self._cleanup_partial_outputs()
                            raise

                        if self.cancelled:
                            self._cleanup_partial_outputs()
                            break
                        self._current_output_path = None

                        # 添加数据信息至列表
                        summary_items.append({
                            "source_path": sub_src_data_path,
                            "label": sub_dir_name,
                            "duration_s": float(dur) if dur is not None else None,
                            "fs_hz": float(self.sampling_rate) if self.sampling_rate is not None else None,
                        })

                    # 批量结束后生成 DATA_information.txt（首次运行时生成，已存在则跳过）
                    if not self.cancelled:
                        _ = self.write_readonly_order_summary(
                            project_dir=self.output_path,
                            items=summary_items,
                            data_format=self.data_format,
                        )

                        self.elapsed_seconds = time.time() - self.start_time
                        self.log_signal.emit("status", f"数据转换完成，耗时 {self.elapsed_seconds:.1f} 秒")
                        self.finished_signal.emit(True)
                    else:
                        self.finished_signal.emit(False)

                except (ConversionCancelledError, KeyboardInterrupt):
                    self.cancelled = True
                    self._cleanup_partial_outputs()
                    self.log_signal.emit("status", "数据转换已取消")
                    self.finished_signal.emit(False)

                except Exception as e:
                    self._cleanup_partial_outputs()
                    self.log_signal.emit("error", f"数据转换出错：{e}")
                    self.error_signal.emit(str(e))
                finally:
                    # 发送信号隐藏进度对话框
                    self.hide_dialog_signal.emit()


        def on_progress(value, text):
            if progress_dialog is not None:
                # 更新现代化进度对话框
                progress_dialog.setProgress(value)
                progress_dialog.setSubtitle(text)

        def on_log(level, message):
            self.log_panel.append(message, level=level)

        def on_finished(success):
            if progress_dialog is not None:
                progress_dialog.hide()
            if success:
                # 使用现代化成功提示对话框
                from workline.tab3_data_kilosort.run_sorting_cli import SuccessDialog
                elapsed = getattr(thread, 'elapsed_seconds', 0)
                minutes = int(elapsed // 60)
                seconds = int(elapsed % 60)
                if minutes > 0:
                    time_str = tr("{}分{}秒").format(minutes, seconds)
                else:
                    time_str = tr("{}秒").format(seconds)
                message = f"数据导入成功！共计{time_str}"
                success_dialog = SuccessDialog(self, title="数据转换完成", message=message, button_text="确定")
                success_dialog.exec()
            elif thread.cancelled:
                show_warning(self, "已取消", "数据转换已被取消。")
            self.setEnabled(True)
            thread.quit()
            thread.wait()

        def on_error(error_msg):
            if progress_dialog is not None:
                progress_dialog.hide()
            self.setEnabled(True)
            show_error(self, "错误", f"数据转换过程中发生错误：{error_msg}")
            thread.quit()
            thread.wait()

        def on_cancel():
            # 使用项目统一的现代化确认弹窗，并将父对象设为进度弹窗，
            # 确保它能稳定堆叠在置顶的进度弹窗之上（原生 QMessageBox 会被遮挡）。
            if not ask_yes_no(
                progress_dialog,
                title="确认终止",
                message="确定要终止数据转换吗？\n当前未完成的子项目将被清理。",
                yes_text="终止",
                no_text="取消",
            ):
                return
            thread.stop()
            if progress_dialog is not None:
                progress_dialog.hide()

        def show_progress_dialog():
            nonlocal progress_dialog
            # 使用现代化进度对话框（参考附件图片样式）
            progress_dialog = CustomProgressDialog(
                parent=self,
                title="提示",
                subtitle="数据处理中...",
                cancelable=True,
            )
            # 断开内部默认隐藏行为，改用带二次确认的 on_cancel
            try:
                progress_dialog.cancel_btn.clicked.disconnect(progress_dialog._on_cancel)
            except Exception:
                pass
            try:
                progress_dialog.close_btn.clicked.disconnect(progress_dialog._on_close_clicked)
            except Exception:
                pass
            # 连接取消/关闭按钮到取消操作
            progress_dialog.cancel_btn.clicked.connect(on_cancel)
            progress_dialog.close_btn.clicked.connect(on_cancel)
            progress_dialog.show()

        def hide_progress_dialog():
            nonlocal progress_dialog
            if progress_dialog:
                progress_dialog.hide()

        # 数据转换主代码

        def _read_labels_from_data_information(output_path):
            """从 DATA_information.txt 读取所有 label 列表"""
            info_path = os.path.join(output_path, "DATA_information.txt")
            if not os.path.exists(info_path):
                return None
            pattern = re.compile(r'^\s*(\d+)\s*\|\s*([^|]+)\s*\|\s*([^|]+)\s*\|\s*(.+)$')
            labels = []
            data_started = False
            with open(info_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if "index | label | time" in line:
                        data_started = True
                        continue
                    if not data_started:
                        continue
                    if line.startswith('-') or line.startswith('#'):
                        continue
                    m = pattern.match(line)
                    if m:
                        labels.append(m.group(2).strip())
            return labels

        def judge(data_dtype):
            # 优先从 DATA_information.txt 获取 label 列表
            labels = _read_labels_from_data_information(self.output_path)
            check_list = labels if labels is not None else self.sub_new_project_name

            for sub_dir_name in check_list:
                input_target_raw_dir = os.path.join(self.output_path, sub_dir_name, "raw", f'combined_{data_dtype}.dat')
                if not os.path.exists(input_target_raw_dir):
                    return False
            return True
                

        if judge(self.data_dtype) == False:   
        
            # 创建线程实例
            thread = ConvertThread(
                parent=self,
                src_data_path=self.src_data_path,
                sub_project_name = self.sub_new_project_name,
                output_path=self.output_path,
                data_format=self.data_format,
                data_accuracy=self.data_dtype,
                sampling_rate =  self.sampling_rate
            )
            
            # 创建进度对话框变量
            progress_dialog = None

            # 连接信号和槽
            thread.progress_signal.connect(on_progress)
            thread.log_signal.connect(on_log)
            thread.finished_signal.connect(on_finished)
            thread.error_signal.connect(on_error)
            thread.show_dialog_signal.connect(show_progress_dialog)
            thread.hide_dialog_signal.connect(hide_progress_dialog)
            
            
            # 开始转换
            thread.start()
            # 注意：不在此处调用 setEnabled(True)，由 on_finished / on_error 回调负责恢复

        else:
            show_success(self, "导入完成", "数据已导入，无需重新导入！")
            self.setEnabled(True)
            
            
    # ================================ 数据展示================================
    def update_display_combo(self):
        """更新数据预处理下拉框的选项"""
        # 清空现有选项
        self.data_selector_pre.clear()

        self.update_sub_projects()

        # 如果有子项目路径列表，添加到下拉框
        if hasattr(self, 'sub_and_merge_dirs') and self.sub_and_merge_dirs:
            # 添加子项目名称作为显示文本和数据
            for sub_project in self.sub_and_merge_dirs:
                # 直接使用子项目名称（已经是相对路径）
                display_name = sub_project
                # 存储子项目名称，用于后续路径构建
                self.data_selector_pre.addItem(display_name, sub_project)


        else:
            # 如果没有数据，添加一个默认选项
            self.data_selector_pre.addItem(tr("暂无项目"), "")
            self.data_selector_pre.setEnabled(False)  # 禁用下拉框

        # 可以选择设置默认选中第一个项目
        if self.data_selector_pre.count() > 0:
            self.data_selector_pre.setCurrentIndex(0)
    
    
    
    def data_display(self):
        self.setEnabled(False)

        self.update_sub_projects()
        
        try:
            self.sampling_rate = int(self.lineEdit_src_1.text())
        except ValueError as exc:
            show_warning(self, "参数错误", f"请检查“原始数据”页面中的采样率设置是否正确：\n{exc}")
            self.setEnabled(True)
            return
        self.data_format = self.comboBox_src_1.currentText()
        self.data_dtype = self.comboBox_src_2.currentText()
        # 使用 currentData() 获取存储的子项目名称，而不是 currentText()
        self.data_selected = self.data_selector_pre.currentData()

        # 检查raw目录下是否存在.dat文件
        self.input_path = os.path.join(self.output_path, self.data_selected, "raw")
        if not os.path.exists(self.input_path):
            show_warning(self, "警告", f"路径不存在：{self.input_path}，请先进行数据导入！")
            self.setEnabled(True)
            return
        dat_files = [f for f in os.listdir(self.input_path) if f.lower().endswith('.dat')]

        if not dat_files:
            # 如果没有.dat文件，显示警告并切换回原始数据标签页
            show_warning(self, "警告", f"{self.input_path}下没有.dat数据文件，请在“原始数据”页面进行数据导入！")
            self.setEnabled(True)
            return

        # ================加载probe.json文件==================
        def load_probe_json(filename):
            """从 JSON 文件加载 probe 配置"""
            with open(filename, 'r', encoding='utf-8') as f:
                loaded_dict = json.load(f)
            return loaded_dict

        probe_path = os.path.join(self.output_path, self.data_selected, "raw", f"{self.data_format}.json")

        if not os.path.exists(probe_path):
            show_warning(self, "警告", f"找不到探针配置文件：{probe_path}，请检查“原始数据”页面中的探针文件设置")
            self.setEnabled(True)
            return
        try:
            raw_probe = load_probe_json(probe_path)
        except Exception as exc:
            show_error(self, "错误", f"加载探针配置失败：{exc}，该文件可能损坏，请重新在“原始数据”界面中进行数据导入！")
            self.setEnabled(True)
            return
        
        probe = {
            "chanMap": np.array(raw_probe.get("chanMap", []), dtype=np.int64),
            "xc": np.array(raw_probe.get("xc", []), dtype=np.float32),
            "yc": np.array(raw_probe.get("yc", []), dtype=np.float32),
            "kcoords": np.array(raw_probe.get("kcoords", []), dtype=np.int64),
            "n_chan": int(raw_probe.get("n_chan", 0)),
            "diameter_um": float(raw_probe.get("diameter_um", 12.0)),
        }
        self.channel_num = probe["n_chan"]

        def clear_layout(layout):
            """递归清除布局中的所有子控件和子布局"""
            while layout.count():
                child = layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()
                elif child.layout():
                    clear_layout(child.layout())  # 递归清除嵌套布局

        clear_layout(self.bottom_layout)

        # ================= 1. 创建加载提示 =================
        # 获取父窗口的尺寸
        tab_width = self.bottom_widget.width()
        tab_height = self.bottom_widget.height()

        # 计算标签的位置，使其居中
        label_width = 400
        label_height = 20
        x = (tab_width - label_width) // 2
        y = (tab_height - label_height) // 2

        # 加载提示标签
        self.loading_label_pre = QtWidgets.QLabel(parent=self.bottom_widget)
        self.loading_label_pre.setText(tr("程序正在运行中请稍候..."))
        self.loading_label_pre.setGeometry(QtCore.QRect(x, y, label_width, label_height))
        self.loading_label_pre.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_label_pre.setStyleSheet("""
            font-size: 16px;
            font-weight: bold;
        """)
        self.loading_label_pre.setVisible(True)

        QtWidgets.QApplication.processEvents()

        # ================= 2. 执行耗时操作 =================
        try:
            self.plot_traces()
        except Exception as exc:
            show_error(self, "错误", f"数据预览失败：{exc}")

        # ================= 3. 移除加载提示 =================
        self.loading_label_pre.setVisible(False)
        self.loading_label_pre.deleteLater()

        self.setEnabled(True)

    # 绘制预处理结果

    def plot_traces(self):
        """在画布上绘制信号轨迹（带交互控件）"""
        
        # 获取 self.input_path 路径下的.dat文件
        try:
            raw_path = os.path.join(self.output_path, self.data_selected, "raw")
            files = [f for f in os.listdir(raw_path) if os.path.isfile(os.path.join(raw_path, f)) and f.lower().endswith('.dat')]
            first_file_name = files[0] if files else None
            if first_file_name:
                pass
            else:
                show_info(self, "提示", f"路径{raw_path}下缺少.dat数据文件, 请先进行数据导入")

        except Exception as e:
            show_info(self, "提示", f"获取文件列表失败: {e}")
            first_file_name = None

        if not first_file_name:
            return

        show_data = os.path.join(raw_path, first_file_name)

        print(f"[INFO] 参数: src_dir={show_data}, out_dir={self.channel_num}, num_channels={self.data_dtype}, "
        f"data_format={self.sampling_rate}")

        # 实例化预处理类
        self.pre_data = data_display.pre_data(
            show_data,
            self.channel_num,
            self.data_dtype,
            self.sampling_rate
        )
        self.rec_dict = self.pre_data.RUN_PREPROCESSING_DATA()

        # 创建控制面板（顶部水平布局）
        control_panel = QtWidgets.QWidget()
        control_layout = QtWidgets.QHBoxLayout(control_panel)

        # 数据选择下拉菜单
        self.data_selector = QtWidgets.QComboBox()
        self.data_selector.setObjectName("data_selector")
        self.data_selector.setMinimumWidth(100)
        self.data_selector.setFixedHeight(32)
        self.data_selector.setStyleSheet("""
            QComboBox {
                padding: 4px 8px;
                border: 1px solid #e5e7eb;
                border-radius: 6px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover {
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus {
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                border: none;
                width: 12px;
                height: 12px;
                margin-right: 4px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb;
                background-color: #ffffff;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 4px 8px;
                min-height: 24px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #e0f7f4;
                color: #0d9484;
            }
        """)
        for _data_key in ('raw_data', 'band_pass', 'pre_process', 'All'):
            self.data_selector.addItem(tr(_data_key), _data_key)
        control_layout.addWidget(QtWidgets.QLabel(tr("Data Source:")))
        control_layout.addWidget(self.data_selector)
        control_layout.addSpacing(50)  # 可选间距

        # 显示模式切换按钮
        self.mode_selector = QtWidgets.QComboBox()
        self.mode_selector.setObjectName("mode_selector")
        self.mode_selector.setMinimumWidth(80)
        self.mode_selector.setFixedHeight(32)
        self.mode_selector.setStyleSheet("""
            QComboBox {
                padding: 4px 8px;
                border: 1px solid #e5e7eb;
                border-radius: 6px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover {
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus {
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                border: none;
                width: 12px;
                height: 12px;
                margin-right: 4px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb;
                background-color: #ffffff;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 4px 8px;
                min-height: 24px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #e0f7f4;
                color: #0d9484;
            }
        """)
        for _mode_key in ('map', 'line'):
            self.mode_selector.addItem(tr(_mode_key), _mode_key)
        control_layout.addWidget(QtWidgets.QLabel(tr("Display Mode:")))
        control_layout.addWidget(self.mode_selector)

        # 添加伸缩项
        control_layout.addStretch()

        # 范围选择组件
        self.range_start = QtWidgets.QLineEdit()
        self.range_start.setPlaceholderText(tr("起始ID"))
        self.range_start.setFixedHeight(32)
        self.range_start.setFixedWidth(70)
        self.range_start.setStyleSheet("""
            QLineEdit {
                padding: 4px 8px;
                border: 1px solid #e5e7eb;
                border-radius: 6px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QLineEdit:focus {
                border-color: #19c5ab;
                outline: none;
            }
            QLineEdit:hover {
                border-color: #19c5ab;
            }
            QLineEdit::placeholder { color: #9ca3af; }
        """)

        self.range_end = QtWidgets.QLineEdit()
        self.range_end.setPlaceholderText(tr("结束ID"))
        self.range_end.setFixedHeight(32)
        self.range_end.setFixedWidth(70)
        self.range_end.setStyleSheet("""
            QLineEdit {
                padding: 4px 8px;
                border: 1px solid #e5e7eb;
                border-radius: 6px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QLineEdit:focus {
                border-color: #19c5ab;
                outline: none;
            }
            QLineEdit:hover {
                border-color: #19c5ab;
            }
            QLineEdit::placeholder { color: #9ca3af; }
        """)

        self.range_btn = QtWidgets.QPushButton(tr("确定"))
        self.range_btn.setFixedHeight(32)
        self.range_btn.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                border: none;
                color: white;
                padding: 4px 12px;
                text-align: center;
                font-size: 12px;
                border-radius: 4px;
                min-width: 50px;
            }
            QPushButton:hover {
                background-color: #15b09a;
            }
            QPushButton:pressed {
                background-color: #119e8a;
            }
            QPushButton:disabled {
                background-color: #a0a0a0;
                color: #666666;
                border: 1px solid #808080;
            }
        """)
        self.range_btn.clicked.connect(self._select_range)

        control_layout.addWidget(QtWidgets.QLabel(tr("批量通道选择：")))
        control_layout.addWidget(self.range_start)
        control_layout.addWidget(QtWidgets.QLabel("-"))
        control_layout.addWidget(self.range_end)
        control_layout.addWidget(self.range_btn)

        # 创建主显示区域（画布+通道控制），使用 QSplitter 支持动态调整宽度
        body_splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        body_splitter.setChildrenCollapsible(False)  # 禁止任一侧被完全折叠
        body_splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #bdc3c7;
                width: 4px;
            }
            QSplitter::handle:hover {
                background-color: #7f8c8d;
            }
        """)

        # 左侧画布区域
        canvas_widget = QtWidgets.QWidget()
        canvas_layout = QtWidgets.QVBoxLayout(canvas_widget)

        # 创建Matplotlib画布
        self.fig = Figure(figsize=(10, 10), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvas(self.fig)
        toolbar = NavigationToolbar(self.canvas, canvas_widget)

        # 配置子图布局
        self.ax = self.fig.add_subplot(111)  # 主信号图

        # 获取记录总时长和设置显示窗口
        total_duration = self.rec_dict['raw_data'].get_total_duration()
        window_size = 5  # 显示5秒窗口
        self.time_range = (0, window_size)

        # 时间控制条
        self.time_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(int((total_duration - window_size)*100))
        self.time_slider.setValue(self.time_range[0])
        self.time_slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.time_slider.setTickInterval(1000)

        # 调整工具条、画布、时间条布局
        canvas_layout.addWidget(toolbar)
        canvas_layout.addWidget(self.canvas, stretch=1)
        canvas_layout.addWidget(self.time_slider)

        # === 右侧控制面板 ===
        control_side = QtWidgets.QWidget()
        control_side_layout = QtWidgets.QVBoxLayout(control_side)

        # 右侧通道控制
        channel_control = self.create_channel_controls()

        # 微调按钮和时间尺度选择下拉栏
        fine_control_widget = QtWidgets.QWidget()
        fine_control_layout = QtWidgets.QHBoxLayout(fine_control_widget)
        self.prev_button = QtWidgets.QPushButton("<<") # 微调按钮
        self.next_button = QtWidgets.QPushButton(">>")
        fine_control_layout.addWidget(self.prev_button)
        fine_control_layout.addWidget(self.next_button)

        # 时间尺度选择下拉栏
        self.scale_selector = QtWidgets.QComboBox()
        self.scale_selector.addItems(['0.1s', '0.5s', '1s', '5s'])
        self.scale_selector.setStyleSheet("""
            QComboBox {
                padding: 4px 8px;
                border: 1px solid #e5e7eb;
                border-radius: 6px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover {
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus {
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                border: none;
                width: 12px;
                height: 12px;
                margin-right: 4px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb;
                background-color: #ffffff;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 4px 8px;
                min-height: 24px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #e0f7f4;
                color: #0d9484;
            }
        """)
        fine_control_layout.addWidget(self.scale_selector)

        # 组装右侧面板
        control_side_layout.addWidget(channel_control, stretch=10)
        control_side_layout.addWidget(fine_control_widget, stretch=1)

        # 组装布局（通道面板设最小宽度，初始按 7:3 分割，可拖动调整）
        control_side.setMinimumWidth(200)
        body_splitter.addWidget(canvas_widget)
        body_splitter.addWidget(control_side)
        body_splitter.setStretchFactor(0, 7)   # 画布随窗口放大占 70%
        body_splitter.setStretchFactor(1, 3)   # 通道面板随窗口放大占 30%
        body_splitter.setSizes([700, 300])      # 初始像素比例

        # 总装布局
        self.bottom_layout.addWidget(control_panel)
        self.bottom_layout.addWidget(body_splitter)

        # 初始化选中的通道列表
        self.selected_ids = []

        # 事件处理函数
        def on_slider_change(value):
            '''时间滑动条'''
            self.time_range = (value / 100, (value / 100) + window_size)
            if len(self.selected_ids) == 0 or len(self.selected_ids) == self.channel_num:
                self.update_plot()
            else:
                self.update_plot(channels=self.selected_ids)

        def on_data_change():
            '''数据处理阶段选择'''
            if len(self.selected_ids) == 0 or len(self.selected_ids) == self.channel_num:
                self.update_plot()
            else:
                self.update_plot(channels=self.selected_ids)

        def on_mode_change():
            '''模式选择'''
            if len(self.selected_ids) == 0 or len(self.selected_ids) == self.channel_num:
                self.update_plot()
            else:
                self.update_plot(channels=self.selected_ids)

        def on_prev_click():
            current_val = self.time_slider.value()
            scale =  int(float(self.scale_selector.currentText()[:-1]) * 100) # 获取微调尺度
            new_val = max(current_val - scale, self.time_slider.minimum())
            self.time_slider.setValue(new_val)

        def on_next_click():
            current_val = self.time_slider.value()
            scale =  int(float(self.scale_selector.currentText()[:-1]) * 100) # 获取微调尺度
            new_val = min(current_val + scale, self.time_slider.maximum())
            self.time_slider.setValue(new_val)       

        # 在创建通道控件后添加
        self.init_channels()

        # 绑定信号
        self.time_slider.valueChanged.connect(on_slider_change)
        self.data_selector.currentIndexChanged.connect(on_data_change)
        self.mode_selector.currentIndexChanged.connect(on_mode_change)
        self.prev_button.clicked.connect(on_prev_click)
        self.next_button.clicked.connect(on_next_click)

        # 初始绘制
        self.update_plot()
        self.canvas.draw()

    def create_channel_controls(self):
        """创建通道选择控件，样式与 postprocessing.py GridButton 一致"""
        outer_widget = QWidget()
        outer_layout = QVBoxLayout(outer_widget)
        outer_layout.setContentsMargins(5, 5, 5, 5)
        outer_layout.setSpacing(6)

        # 通道网格区域（带样式化滚动条）
        self.channel_scroll = QScrollArea()
        self.channel_scroll.setWidgetResizable(True)
        self.channel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.channel_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.channel_scroll.setStyleSheet("""
            QScrollArea {
                border: 0px;
                background-color: transparent;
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
            QScrollBar::handle:vertical:hover { background: #a1a1a1; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
            QScrollBar:horizontal {
                background: #f5f6f8;
                height: 6px;
                border-radius: 3px;
            }
            QScrollBar::handle:horizontal {
                background: #c1c1c1;
                min-width: 30px;
                border-radius: 3px;
            }
            QScrollBar::handle:horizontal:hover { background: #a1a1a1; }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; }
        """)

        self.channel_grid_widget = QWidget()
        self.grid_layout = QtWidgets.QGridLayout(self.channel_grid_widget)
        self.grid_layout.setSpacing(4)
        self.grid_layout.setContentsMargins(5, 5, 5, 5)
        self.channel_scroll.setWidget(self.channel_grid_widget)
        outer_layout.addWidget(self.channel_scroll, stretch=10)

        # 操作按钮区
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(6)

        self.select_all_btn = QtWidgets.QPushButton(tr("全选"))
        self.select_all_btn.setStyleSheet("""
            QPushButton {
                background-color: #1E293B;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 10pt;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #334155;
            }
            QPushButton:pressed {
                background-color: #0f172a;
            }
        """)
        self.select_all_btn.clicked.connect(self._select_all_channels)

        self.clear_btn = QtWidgets.QPushButton(tr("清除"))
        self.clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #F59E0B;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 10pt;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #fbbf24;
            }
            QPushButton:pressed {
                background-color: #d97706;
            }
        """)
        self.clear_btn.clicked.connect(self._clear_selection)

        self.confirm_btn = QtWidgets.QPushButton(tr("确定"))
        self.confirm_btn.setStyleSheet("""
            QPushButton {
                background-color: #10B981;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 10pt;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #34d399;
            }
            QPushButton:pressed {
                background-color: #059669;
            }
        """)
        self.confirm_btn.clicked.connect(self._confirm_selection)

        btn_row.addWidget(self.select_all_btn)
        btn_row.addWidget(self.clear_btn)
        btn_row.addWidget(self.confirm_btn)
        outer_layout.addLayout(btn_row)

        self.all_channels = []
        self.visible_channels = []

        return outer_widget
    
    def init_channels(self):
        """初始化通道数据，采用 ChannelGridButton 正方形布局"""
        raw = self.rec_dict['raw_data']
        channel_ids = raw.get_channel_ids()

        self._clear_channel_grid()
        self.all_channels = []

        num_channels = len(channel_ids)
        if num_channels <= 16:
            side_length = 4
        elif num_channels <= 64:
            side_length = 8
        elif num_channels <= 256:
            side_length = 16
        elif num_channels <= 1024:
            side_length = 32
        else:
            import math
            side_length = int(math.ceil(math.sqrt(num_channels)))

        for idx, ch in enumerate(sorted(channel_ids)):
            row_num = idx // side_length + 1   # 1-indexed 行号
            col_num = idx % side_length + 1    # 1-indexed 列号
            display_label = f"{row_num}-{col_num}"
            btn = ChannelGridButton(int(ch), display_label)
            self.all_channels.append(btn)
            row = idx // side_length
            col = idx % side_length
            self.grid_layout.addWidget(btn, row, col)
            # toggle_selection 已在 ChannelGridButton.__init__ 中连接 clicked
            # 单独点击只切换视觉状态，不触发绘图更新（需点击"确定"才更新）

        self.visible_channels = list(self.all_channels)

        # ── 框选功能 ──
        self.is_selecting = False
        self.start_pos = None
        self.end_pos = None
        self.rubber_band = None

        self.channel_grid_widget.setMouseTracking(True)

        original_mouse_press = self.channel_grid_widget.mousePressEvent
        original_mouse_move = self.channel_grid_widget.mouseMoveEvent
        original_mouse_release = self.channel_grid_widget.mouseReleaseEvent

        def custom_mouse_press(event):
            if event.button() == Qt.MouseButton.LeftButton:
                pos = event.position().toPoint()
                widget_at_pos = self.channel_grid_widget.childAt(pos)
                if widget_at_pos is None:
                    self.is_selecting = True
                    self.start_pos = pos
                    self.end_pos = self.start_pos
                    if not self.rubber_band:
                        self.rubber_band = QRubberBand(
                            QRubberBand.Shape.Rectangle, self.channel_grid_widget)
                    self.rubber_band.setGeometry(
                        QtCore.QRect(self.start_pos, QSize()))
                    self.rubber_band.show()
                else:
                    if original_mouse_press:
                        original_mouse_press(event)
            else:
                if original_mouse_press:
                    original_mouse_press(event)

        def custom_mouse_move(event):
            if self.is_selecting and self.rubber_band:
                self.end_pos = event.position().toPoint()
                rect = QtCore.QRect(self.start_pos, self.end_pos).normalized()
                self.rubber_band.setGeometry(rect)
            else:
                if original_mouse_move:
                    original_mouse_move(event)

        def custom_mouse_release(event):
            if event.button() == Qt.MouseButton.LeftButton and self.is_selecting:
                self.is_selecting = False
                if self.rubber_band:
                    self.rubber_band.hide()
                if self.end_pos:
                    rect = QtCore.QRect(self.start_pos, self.end_pos).normalized()
                    self._select_buttons_in_area(rect)
                self.end_pos = None
            else:
                if original_mouse_release:
                    original_mouse_release(event)

        self.channel_grid_widget.mousePressEvent = custom_mouse_press
        self.channel_grid_widget.mouseMoveEvent = custom_mouse_move
        self.channel_grid_widget.mouseReleaseEvent = custom_mouse_release
    
    def _confirm_selection(self):
        """点击"确定"后触发绘图更新"""
        self._perform_update_plot()

    def _select_buttons_in_area(self, rect):
        """将框选矩形范围内的通道按钮设为选中状态（以按钮中心是否落入框内为准）"""
        for btn in self.all_channels:
            if btn.is_enabled:
                btn_rect = QtCore.QRect(btn.pos(), btn.size())
                if rect.contains(btn_rect.center()):
                    if not btn.is_selected:
                        btn.set_selected(True)

    def _perform_update_plot(self):
        """执行实际的绘图更新"""
        self.selected_ids = sorted(
            btn.channel_id for btn in self.all_channels if btn.is_selected
        )
        if len(self.selected_ids) == 0 or len(self.selected_ids) == len(self.all_channels):
            self.update_plot()
        else:
            self.update_plot(channels=self.selected_ids)

    def _select_all_channels(self):
        """选择所有通道（不触发绘图更新，需点击"确定"）"""
        for btn in self.all_channels:
            btn.set_selected(True)

    def _clear_selection(self):
        """清空通道选择（不触发绘图更新，需点击"确定"）"""
        for btn in self.all_channels:
            btn.set_selected(False)

    def _select_range(self):
        """基于ID的范围选择"""
        start_id_text = self.range_start.text().strip()
        end_id_text = self.range_end.text().strip()

        if not start_id_text or not end_id_text:
            return

        try:
            start_id = int(start_id_text)
            end_id = int(end_id_text)
        except ValueError:
            show_warning(self, "错误", f"请输入有效的数字ID: {start_id_text} 或 {end_id_text}")
            return

        if start_id > end_id:
            start_id, end_id = end_id, start_id

        for btn in self.all_channels:
            btn.set_selected(start_id <= btn.channel_id <= end_id)

    def _clear_channel_grid(self):
        """清除通道网格布局中的所有控件"""
        # 清除现有布局中的所有控件
        while self.grid_layout.count():
            child = self.grid_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def update_plot(self, channels=None):
        """更新绘图的核心函数"""
        self.ax.clear()  

        # 获取当前设置
        current_data = self.data_selector.currentData()
        current_mode = self.mode_selector.currentData()
        if current_data is None:
            current_data = self.data_selector.currentText()
        if current_mode is None:
            current_mode = self.mode_selector.currentText()

        # 类型转换：如果channels是字符串列表，转换为整数列表
        if isinstance(channels, list) and channels:
            processed_channels = []
            for ch in channels:
                if isinstance(ch, str):
                    try:
                        processed_channels.append(int(ch))
                    except ValueError:
                        # 如果无法转换为整数，跳过该通道
                        continue
                else:
                    processed_channels.append(ch)
            channels = processed_channels

        if current_data == "All":
            if current_mode == "line":
                pass
            elif current_mode == "map":
                show_warning(None, "功能限制", f"暂不支持绘制All数据源的map图")

            # 获取通道选择
            if channels is None:
                channels = self.rec_dict["raw_data"].get_channel_ids()

            try:
                sw.plot_traces(
                    recording=self.rec_dict,
                    time_range=self.time_range,
                    channel_ids=channels,
                    backend="matplotlib",
                    color='k',
                    show_channel_ids=True,
                    mode="line",
                    ax=self.ax,
                    order_channel_by_depth=False,
                    color_groups=False,
                    with_colorbar= False
                )

            except Exception as e:
                print(f"绘图错误: {e}")
                return

        else:
            # 获取通道选择
            if channels is None:
                channels = self.rec_dict[current_data].get_channel_ids()

            try:
                sw.plot_traces(
                        recording=self.rec_dict[current_data],
                        time_range=self.time_range,
                        channel_ids=channels,
                        backend="matplotlib",
                        color='k',
                        show_channel_ids=True,
                        mode=current_mode,
                        ax=self.ax,
                        order_channel_by_depth=False,
                        color_groups=False,
                        with_colorbar= False
                    )

            except Exception as e:
                print(f"绘图错误: {e}")
                return

        # 更新标签
        self.ax.set_title(tr("{} - Time: {}s-{}s").format(
            self.data_selector.currentText(),
            f"{self.time_range[0]:.1f}", f"{self.time_range[1]:.1f}"))

        n_ch = len(channels) if channels is not None else 1
        if n_ch > 1:
            # 多通道：去掉 Amplitude 标签，通道号改用 row-col 格式（与右侧通道选择一致）
            self.ax.set_ylabel('')
            if hasattr(self, 'all_channels') and self.all_channels:
                label_map = {btn.channel_id: btn.display_label for btn in self.all_channels}
                ytl = self.ax.get_yticklabels()
                new_labels = []
                for t in ytl:
                    try:
                        ch_id = int(float(t.get_text()))
                        new_labels.append(label_map.get(ch_id, str(ch_id)))
                    except (ValueError, TypeError):
                        new_labels.append(t.get_text())
                if new_labels:
                    self.ax.set_yticklabels(new_labels)
        else:
            self.ax.set_ylabel(tr('Amplitude (μV)') if current_mode == "line" else tr('Channels'))
        self.ax.set_xlabel(tr('time:s'))
        # 颜色条处理
        # 移除旧的colorbar（如果存在）
        if hasattr(self, 'cbar') and self.cbar is not None:
            try:
                self.cbar.remove()
            except AttributeError:
                # 处理colorbar已被移除或axes不存在的情况
                    pass
            finally:
                self.cbar = None  # 确保引用被清除 

        if current_mode == "map" and len(self.ax.images) > 0:
            self.cbar = self.fig.colorbar(self.ax.images[0], ax=self.ax)
            self.cbar.set_label(tr('Amplitude (μV)'))

        self.canvas.draw_idle()    


    # ================================ 尖峰分类================================

    def add_merge_order_combobox(self):
        """添加分类顺序下拉框，插入到自动分类按钮之前"""
        
        self.update_sub_projects()
        
        # 创建新的下拉框
        new_combobox = QtWidgets.QComboBox(parent=self.tab_sorting)
        new_combobox.setObjectName(f"merge_order_combobox_{len(self.dynamic_comboboxes)}")
        
        # 设置样式 - 与新设计保持一致
        new_combobox.setFixedHeight(48)
        new_combobox.setStyleSheet("""
            QComboBox {
                padding: 0 16px;
                border: 1.5px solid #e5e7eb;
                border-radius: 10px;
                background-color: #ffffff;
                font-size: 11pt;
                color: #374151;
            }
            QComboBox:hover { border-color: #19c5ab; }
            QComboBox:focus { border-color: #19c5ab; outline: none; }
            QComboBox::drop-down { border: none; width: 30px; }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                width: 16px; height: 16px; margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb; background: white;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484; border-radius: 4px; outline: none;
            }
            QComboBox QAbstractItemView::item { padding: 8px 12px; min-height: 32px; }
            QComboBox QAbstractItemView::item:hover { background: #f0f0f0; }
            QComboBox QAbstractItemView::item:selected { background: #e0f7f4; color: #0d9484; }
        """)
        
        # 填充下拉框选项 - 使用项目名称
        if hasattr(self, 'sub_new_project_name'):
            for project_name in self.sub_new_project_name:
                new_combobox.addItem(project_name)
        
        # 创建包含下拉框和删除按钮的水平布局容器
        combobox_container = QtWidgets.QWidget()
        combobox_container.setObjectName(f"combobox_container_{len(self.dynamic_comboboxes)}")
        hbox = QtWidgets.QHBoxLayout(combobox_container)
        hbox.setContentsMargins(0, 8, 0, 8)  # 设置边距
        
        # 添加序号标签
        order_label = QtWidgets.QLabel(tr("分类顺序 {}: ").format(len(self.dynamic_comboboxes) + 1))
        order_label.setObjectName("merge_order_label")
        order_label.setStyleSheet("font-size: 11pt; font-weight: 600; color: #6b7280; background: transparent; border: none;")
        hbox.addWidget(order_label)
        
        # 设置标签的大小策略，使其不拉伸
        order_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Preferred)
        
        # 添加下拉框
        hbox.addWidget(new_combobox)
        
        # 添加删除按钮
        remove_btn = QtWidgets.QPushButton(tr("移除"))
        remove_btn.setFixedHeight(48)
        remove_btn.setMinimumWidth(72)
        remove_btn.setStyleSheet("""
            QPushButton {
                background-color: #fee2e2;
                border: 1.5px solid #fca5a5;
                color: #dc2626;
                font-size: 11pt;
                font-weight: 600;
                border-radius: 10px;
                padding: 0 14px;
            }
            QPushButton:hover  { background-color: #fecaca; border-color: #f87171; }
            QPushButton:pressed { background-color: #fca5a5; }
        """)
        remove_btn.clicked.connect(lambda: self.remove_merge_order_combobox(new_combobox, combobox_container))
        hbox.addWidget(remove_btn)

        hbox.setStretch(0, 0)  # 标签列不拉伸
        hbox.setStretch(1, 1)  # 下拉框列拉伸
        hbox.setStretch(2, 0)  # 删除按钮列不拉伸
        
        # 设置较小的间距
        hbox.setSpacing(5)  # 设置较小的控件间距
        
        # 设置对齐方式为左对齐
        hbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        
        # 插入到滚动容器内部，不再直接插入 verticalLayout_6
        self.merge_container_layout.addWidget(combobox_container)
        self._merge_container.setVisible(True)

        # 添加到动态下拉框列表
        self.dynamic_comboboxes.append((new_combobox, combobox_container))

    def remove_merge_order_combobox(self, combobox, container_widget):
        """移除分类顺序下拉框"""
        for i, (cb, cw) in enumerate(self.dynamic_comboboxes):
            if cb == combobox and cw == container_widget:
                self.dynamic_comboboxes.pop(i)
                break
        container_widget.setParent(None)
        # 无条目时隐藏滚动容器
        if not self.dynamic_comboboxes:
            self._merge_container.setVisible(False)
        # 重新编号剩余的控件（按 objectName 定位，避免依赖显示文本，兼容语言切换）
        for i, (cb, cw) in enumerate(self.dynamic_comboboxes):
            for child in cw.children():
                if isinstance(child, QtWidgets.QLabel) and child.objectName() == "merge_order_label":
                    child.setText(tr("分类顺序 {}: ").format(i + 1))

    # ==================== 伪迹去除相关方法 ====================

    def on_artifact_removal_mode_changed(self, text):
        """伪迹去除模式改变时的响应"""
        if self.comboBox_artifact_removal.currentData() == "yes":
            self.artifact_removal_enabled = True
            self.pushButton_add_artifact.setEnabled(True)
            # 如果之前没有数据行，则添加第一个
            if not self.artifact_removal_rows:
                self.add_artifact_removal_row()
        else:
            self.artifact_removal_enabled = False
            self.pushButton_add_artifact.setEnabled(False)
            # 清除所有数据行
            self.clear_artifact_removal_rows()

    def add_artifact_removal_row(self):
        """添加伪迹去除数据行"""
        self.update_sub_projects()

        # 创建水平布局容器
        row_container = QtWidgets.QWidget()
        row_container.setObjectName(f"artifact_row_{len(self.artifact_removal_rows)}")

        hbox = QtWidgets.QHBoxLayout(row_container)
        hbox.setContentsMargins(0, 6, 0, 6)
        hbox.setSpacing(10)

        # 序号标签
        order_label = QtWidgets.QLabel(tr("数据 {}: ").format(len(self.artifact_removal_rows) + 1))
        order_label.setStyleSheet(
            "font-size: 11pt; font-weight: 600; color: #6b7280; "
            "background: transparent; border: none;"
        )
        hbox.addWidget(order_label)

        # 时间范围标签
        time_label = QtWidgets.QLabel(tr("时间范围:"))
        time_label.setStyleSheet(
            "font-size: 11pt; color: #374151; background: transparent; border: none;"
        )
        hbox.addWidget(time_label)

        # PRE_US 文本框
        pre_us_edit = QtWidgets.QLineEdit(parent=self.tab_sorting)
        pre_us_edit.setObjectName(f"pre_us_{len(self.artifact_removal_rows)}")
        pre_us_edit.setText("80")
        pre_us_edit.setFixedHeight(40)
        pre_us_edit.setMinimumWidth(80)
        pre_us_edit.setPlaceholderText(tr("前置时长"))
        pre_us_edit.setStyleSheet("""
            QLineEdit {
                padding: 0 12px;
                border: 1.5px solid #dde1e7;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #333333;
            }
            QLineEdit:focus { border-color: #19c5ab; }
            QLineEdit:hover { border-color: #c4c9d4; }
            QLineEdit::placeholder { color: #b0b8c4; }
        """)
        hbox.addWidget(pre_us_edit)

        # PRE_US 单位标签
        pre_unit_label = QtWidgets.QLabel(tr("μs (前)"))
        pre_unit_label.setStyleSheet(
            "font-size: 10pt; color: #9ca3af; background: transparent; border: none;"
        )
        hbox.addWidget(pre_unit_label)

        # LAG_US 文本框
        lag_us_edit = QtWidgets.QLineEdit(parent=self.tab_sorting)
        lag_us_edit.setObjectName(f"lag_us_{len(self.artifact_removal_rows)}")
        lag_us_edit.setText("2500")
        lag_us_edit.setFixedHeight(40)
        lag_us_edit.setMinimumWidth(80)
        lag_us_edit.setPlaceholderText(tr("后置时长"))
        lag_us_edit.setStyleSheet("""
            QLineEdit {
                padding: 0 12px;
                border: 1.5px solid #dde1e7;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #333333;
            }
            QLineEdit:focus { border-color: #19c5ab; }
            QLineEdit:hover { border-color: #c4c9d4; }
            QLineEdit::placeholder { color: #b0b8c4; }
        """)
        hbox.addWidget(lag_us_edit)

        # LAG_US 单位标签
        lag_unit_label = QtWidgets.QLabel(tr("μs (后)"))
        lag_unit_label.setStyleSheet(
            "font-size: 10pt; color: #9ca3af; background: transparent; border: none;"
        )
        hbox.addWidget(lag_unit_label)

        # 数据选择下拉框
        data_combobox = QtWidgets.QComboBox(parent=self.tab_sorting)
        data_combobox.setObjectName(f"artifact_data_{len(self.artifact_removal_rows)}")
        data_combobox.setFixedHeight(40)
        data_combobox.setMinimumWidth(150)
        data_combobox.setStyleSheet("""
            QComboBox {
                padding: 0 16px;
                border: 1.5px solid #e5e7eb;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover { border-color: #19c5ab; }
            QComboBox:focus { border-color: #19c5ab; outline: none; }
            QComboBox::drop-down { border: none; width: 30px; }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                width: 14px; height: 14px; margin-right: 6px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb; background: white;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484; border-radius: 4px; outline: none;
            }
            QComboBox QAbstractItemView::item { padding: 6px 12px; min-height: 28px; }
            QComboBox QAbstractItemView::item:hover { background: #f0f0f0; }
            QComboBox QAbstractItemView::item:selected { background: #e0f7f4; color: #0d9484; }
        """)

        # 填充下拉框选项
        if hasattr(self, 'sub_new_project_name'):
            for project_name in self.sub_new_project_name:
                data_combobox.addItem(project_name)

        hbox.addWidget(data_combobox)

        # 删除按钮
        delete_btn = QtWidgets.QPushButton(parent=self.tab_sorting)
        delete_btn.setObjectName(f"delete_artifact_{len(self.artifact_removal_rows)}")
        delete_btn.setText("×")
        delete_btn.setFixedSize(36, 36)
        delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #fee2e2;
                border: none;
                color: #ef4444;
                font-size: 16pt;
                font-weight: 700;
                border-radius: 8px;
            }
            QPushButton:hover { background-color: #fecaca; }
            QPushButton:pressed { background-color: #fca5a5; }
        """)
        hbox.addWidget(delete_btn)

        # 保存行数据
        self.artifact_removal_rows.append({
            'container': row_container,
            'pre_us_edit': pre_us_edit,
            'lag_us_edit': lag_us_edit,
            'data_combobox': data_combobox,
            'delete_btn': delete_btn,
            'order_label': order_label,
        })

        # 连接删除按钮信号
        delete_btn.clicked.connect(lambda: self.remove_artifact_removal_row(row_container))

        # 添加到容器布局
        self.artifact_container_layout.addWidget(row_container)
        self._artifact_container.setVisible(True)

    def remove_artifact_removal_row(self, row_container):
        """移除伪迹去除数据行"""
        # 从列表中移除
        for i, row in enumerate(self.artifact_removal_rows):
            if row['container'] == row_container:
                self.artifact_removal_rows.pop(i)
                break

        # 从布局中移除
        row_container.setParent(None)

        # 无条目时隐藏滚动容器
        if not self.artifact_removal_rows:
            self._artifact_container.setVisible(False)

        # 重新编号剩余的控件
        for i, row in enumerate(self.artifact_removal_rows):
            row['order_label'].setText(tr("数据 {}: ").format(i + 1))

    def clear_artifact_removal_rows(self):
        """清除所有伪迹去除数据行"""
        for row in self.artifact_removal_rows:
            row['container'].setParent(None)
        self.artifact_removal_rows.clear()
        self._artifact_container.setVisible(False)

    def get_artifact_removal_data(self):
        """获取伪迹去除数据"""
        if not self.artifact_removal_enabled or not self.artifact_removal_rows:
            return None

        artifact_data = []
        for row in self.artifact_removal_rows:
            data_label = row['data_combobox'].currentText()
            time_pre_us = float(row['pre_us_edit'].text() or 80)
            time_lag_us = float(row['lag_us_edit'].text() or 2500)

            artifact_data.append({
                'data_label': data_label,
                'time_pre_us': time_pre_us,
                'time_lag_us': time_lag_us,
            })

        return artifact_data if artifact_data else None

    def on_processing_mode_changed(self, text):
        """处理模式改变时的响应"""
        if self.comboBox_processing_mode.currentData() == "merged":
            self.pushButton_merge_order.setEnabled(True)
            # 如果之前没有动态下拉框，且当前没有任何下拉框，则添加第一个
            if not self.dynamic_comboboxes:
                self.add_merge_order_combobox()
        else:
            # 单独模式也允许使用"添加数据"按钮手动选择要排序的数据
            # 保留用户已添加的动态下拉框；未添加时默认对所有 label 排序
            self.pushButton_merge_order.setEnabled(True)

    def clear_dynamic_comboboxes(self):
        """清除所有动态下拉框"""
        for combobox, container in self.dynamic_comboboxes[:]:
            container.setParent(None)
        self.dynamic_comboboxes.clear()
        self._merge_container.setVisible(False)

    
    def get_all_dynamic_combobox_contents(self):
        """获取所有动态下拉框的内容并添加到列表中"""
        combobox_contents = []
        
        # 遍历所有动态下拉框
        for combobox, container in self.dynamic_comboboxes:
            # 获取当前下拉框选中的文本
            current_text = combobox.currentText()
            # 将内容添加到列表中
            combobox_contents.append(current_text)
        
        return combobox_contents
    
    
    def write_readonly_order_summary_merged(self, project_dir, items, data_format):
                
                
        out_file = os.path.join(project_dir,"readme_merged.txt")
        
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        project_name = os.path.basename(project_dir)
        
        lines: list[str] = []
        lines.append("# ==========================================================")
        lines.append("# Project Order Summary (AUTO-GENERATED, READ-ONLY)")
        lines.append("# Do NOT modify this file.")
        lines.append("# ==========================================================")
        lines.append(f"# Project name     : {project_name}")
        lines.append(f"# Data format      : {data_format}")
        lines.append(f"# Sampling rate    : {self.sampling_rate}")
        lines.append(f"# Generated at     : {now}")
        lines.append("# ==========================================================\n")

        lines.append("# index | label | time(ms) ")
        lines.append("-" * 110)
        
        
        for idx, it in enumerate(items, start=1):
            label = str(it["label"])
            dur_s = it.get("time", None)

            lines.append(f"order—{idx:<6} | {label:<20} | {dur_s:<12}")

        content = "\n".join(lines) + "\n"

        with open(out_file, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"[INFO] 已生成只读说明文件：{out_file}")
                        
        return out_file

    
    
    def read_source_paths_with_regex(self,info_file_path) :
        """
        使用正则表达式解析 readme_merged.txt 文件
        """
        if not os.path.exists(info_file_path):
            return []
        
        with open(info_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 匹配数据行的正则表达式
        pattern = r'(\d+)\s*\|\s*([^|]+)\s*\|\s*([^|]+)\s*\|\s*(.+)'
        
        lines = content.split('\n')
        source_info_list = []
        
        data_section_started = False
        for line in lines:
            line = line.strip()
            
            # 检测数据部分的开始
            if "index | label | time" in line:
                data_section_started = True
                continue
            
            if data_section_started:
                # 跳过分隔线
                if line.startswith('-'):
                    continue
                
                # 匹配数据行
                match = re.match(pattern, line)
                if match:
                    index = int(match.group(1))
                    label = match.group(2).strip()
                    time_info = match.group(3).strip()
                    source_path = match.group(4).strip()
                    
                    if os.path.exists(source_path):
                        source_info_list.append({
                            "label": label,
                            "time": time_info,
                            "source_path": source_path
                        })
        
        return source_info_list 
    
    
    def extract_time_by_comparison_detailed(self, sorting_data, source_info_list):
        """
        查找时间戳
        """
        time_list = []
        matched_items = []

        
        for sorting_item in sorting_data:
            sorting_label = str(sorting_item)
            
            for info_item in source_info_list:
                if info_item.get("label") == sorting_label:
                    time_list.append(info_item.get("time"))
                    matched_items.append({
                        'label': info_item.get("label"),
                        'time': info_item.get("time"),
                        "source_path": info_item.get("source_path")
                    })
                    break

        
        return matched_items
     
      
    def kilosort_data(self):
        """触发 Kilosort 排序"""
        
        self.update_sub_projects()
        
        try:
            self.sampling_rate = int(self.lineEdit_src_1.text())
        except ValueError as exc:
            show_warning(self, "参数错误", f"请检查“原始数据”页面中参数设置是否正确：\n{exc}")
            return False

        
        self.data_format = self.comboBox_src_1.currentText()
        self.data_dtype = self.comboBox_src_2.currentText()

        # ====== 数据格式一致性验证（收集无效子项目，允许部分跳过） ======
        _processing_mode = self.comboBox_processing_mode.currentData()
        _dynamic_contents = self.get_all_dynamic_combobox_contents()
        if _processing_mode == "independent":
            # 单独模式：用户通过"添加数据"选择了数据则只排序选中的；否则默认排序所有 label
            _check_subs = _dynamic_contents if _dynamic_contents else self.sub_new_project_name
        else:
            _check_subs = _dynamic_contents
        _invalid_subs = set()
        _skip_reasons = []

        for _sub in _check_subs:
            _raw_dir = os.path.join(self.output_path, _sub, "raw")
            _expected_probe = os.path.join(_raw_dir, f"{self.data_format}.json")
            _dat_files = [f for f in os.listdir(_raw_dir) if f.lower().endswith('.dat')] if os.path.isdir(_raw_dir) else []

            if not os.path.isdir(_raw_dir):
                _invalid_subs.add(_sub)
                _skip_reasons.append(tr(f"  • {_sub}：raw 目录不存在"))
                continue

            if not _dat_files:
                _invalid_subs.add(_sub)
                _skip_reasons.append(tr(f"  • {_sub}：raw 目录下没有 .dat 数据文件"))
                continue

            if not os.path.exists(_expected_probe):
                # 查找实际存在的 probe.json
                _actual_probes = [f for f in os.listdir(_raw_dir) if f.endswith('.json')] if os.path.isdir(_raw_dir) else []
                if _actual_probes:
                    _actual_format = _actual_probes[0].replace('.json', '')
                    _invalid_subs.add(_sub)
                    _skip_reasons.append(tr(f"  • {_sub}：UI 选择了 [{self.data_format}]，但实际数据格式为 [{_actual_format}]"))
                else:
                    _invalid_subs.add(_sub)
                    _skip_reasons.append(tr(f"  • {_sub}：找不到探针配置文件"))

        _valid_subs = [s for s in _check_subs if s not in _invalid_subs]

        if not _valid_subs:
            show_warning(
                self, "数据格式不匹配",
                tr("检测到所有子项目均不符合排序条件：") + "\n\n"
                + "\n".join(_skip_reasons)
                + "\n\n" + tr("请在「原始数据」页面选择正确的数据格式后重新导入。")
            )
            return False

        if _invalid_subs:
            show_info(
                self, "跳过无效数据",
                tr("以下子项目不符合排序条件，将被跳过：") + "\n\n"
                + "\n".join(_skip_reasons)
                + "\n\n" + tr(f"继续对 {_valid_subs} 进行排序。")
            )
        # ==================================

        # 判断分类模式（comboBox_processing_mode 的 data 为 independent/merged）
        if _processing_mode == "independent":
            sorting_data = _valid_subs
            sorting_output_path = self.output_path

        elif _processing_mode == "merged":
            # 创建合并文件夹数据
            merged_path = os.path.join(self.output_path, "sort_merged")
            os.makedirs(merged_path, exist_ok=True)

            merged_sort_path = os.path.join(merged_path, "sort")
            os.makedirs(merged_sort_path, exist_ok=True)

            sorting_data = _valid_subs
            sorting_output_path = merged_path

            # 读取数据信息
            DATA_information_path = os.path.join(self.output_path, "DATA_information.txt")
            source_info_list = self.read_source_paths_with_regex(DATA_information_path)

            matched_items = self.extract_time_by_comparison_detailed(sorting_data, source_info_list)

            # 写入数据信息
            _ = self.write_readonly_order_summary_merged(
                project_dir=merged_path,
                items=matched_items,
                data_format=self.data_format,
            )


        else:
            # 兜底：未知模式按独立模式处理，避免 sorting_output_path 未赋值
            sorting_data = _valid_subs
            sorting_output_path = self.output_path

        # 读取排除通道号
        ignore_channels = self.lineEdit_sorting_1.text().strip()

        # 获取伪迹去除数据
        artifact_removal_data = self.get_artifact_removal_data()

        # 收集并校验 Kilosort 高级参数，合法则保存到项目
        try:
            kilosort_settings = self.kilosort_settings_panel.get_settings()
        except ValueError as exc:
            show_warning(self, "参数错误", str(exc))
            return False
        save_project_settings(self.output_path, kilosort_settings)

        return start_kilosort(
            self,
            project_path=sorting_output_path,
            sub_path=sorting_data,
            data_dtype=self.data_dtype,
            sampling_rate=self.sampling_rate,
            conda_env="kilosort",
            data_format=self.data_format,
            ignore_channels=ignore_channels if ignore_channels else None,
            artifact_removal_data=artifact_removal_data,
            max_workers=0,  # 默认自动检测 GPU 并行
            kilosort_settings=kilosort_settings,
        )


    # ================================ 人工矫正================================
    def update_project_combo_check(self):
        """更新下拉框的选项"""
        # 清空现有选项
        self.data_selector_check.clear()
        
        self.update_sub_projects()
        
        # 如果有子项目路径列表，添加到下拉框
        if hasattr(self, 'sub_and_merge_dirs') and self.sub_and_merge_dirs:
            # 添加路径的基名称作为显示文本
            for sub_project in self.sub_and_merge_dirs:
                
                sub_project_path = os.path.join(self.output_path, sub_project)
                # 获取路径的基名称，如果路径为空则使用默认名称
                if sub_project_path and os.path.exists(sub_project_path):
                    display_name = os.path.basename(sub_project_path.rstrip('/\\'))
                else:
                    display_name = tr("未知项目")
                
                # 将完整路径作为数据存储，显示名称作为文本
                self.data_selector_check.addItem(display_name, sub_project_path)
        else:
            # 如果没有数据，添加一个默认选项
            self.data_selector_check.addItem(tr("暂无项目"), "")
            self.data_selector_check.setEnabled(False)  # 禁用下拉框
        
        # 可以选择设置默认选中第一个项目
        if self.data_selector_check.count() > 0:
            self.data_selector_check.setCurrentIndex(0)


    def phy_show(self):


        self.setEnabled(False)
        self.log_panel.append("正在启动 Phy 人工矫正界面...", level="status")

        self.update_sub_projects()
        
        
        # 2. 自动运行 phy
        try:
            # ===判断是否有dat/分类结果===
            current_text = self.data_selector_check.currentText()
            
            if current_text != "sort_merged":
                input_path_dat = os.path.join(self.output_path, current_text,"raw")
                check_dat_files = [f for f in os.listdir(input_path_dat) if f.lower().endswith('.dat')]
                
                if not check_dat_files:
                    show_warning(self, "警告", f"{input_path_dat}目录下没有.dat数据文件，请先进行数据导入！")
                    self.setEnabled(True)
                    return False
            
        
            input_path_sort = os.path.join(self.output_path, current_text, "sort")
            
            if not os.path.exists(input_path_sort):
                show_warning(self, "警告", "请先进行尖峰分类！")
                self.setEnabled(True)
                return
            
            # 检查sort目录下是否为空
            if len(os.listdir(input_path_sort)) == 0:
                # 如果没有.dat文件，显示警告并切换回原始数据标签页
                show_warning(self, "警告", "请先进行尖峰分类！")
                self.setEnabled(True)
                return
            
            
            
            # 自动修复 Kilosort4 的 dat_path list → string（phy 兼容）
            _params = os.path.join(input_path_sort, "params.py")
            if os.path.exists(_params):
                with open(_params) as f:
                    _c = f.read()

                # 修复 list 格式（仅处理 dat_path 赋值行，避免误改文件中其他列表）
                _fixed = re.sub(r"dat_path\s*=\s*\['([^']*)'\]", r"dat_path = '\1'", _c)
                if _fixed != _c:
                    _c = _fixed
                    with open(_params, 'w') as f:
                        f.write(_c)

                # 检测 dat_path 是否有效，无效则自动修正（re 已在模块顶部导入）
                _match = re.search(r"dat_path = '(.+?)'", _c)
                if _match:
                    _current_dat = _match.group(1)
                    if not os.path.exists(_current_dat):
                        # 尝试在项目目录下找 fallback（按实际转换产物名 combined_<dtype>.dat 查找）
                        _project_name = os.path.basename(os.path.dirname(input_path_sort))
                        _raw_dir = os.path.join(self.output_path, _project_name, "raw")
                        _fallback = None
                        if os.path.isdir(_raw_dir):
                            _cands = sorted(f for f in os.listdir(_raw_dir)
                                            if f.startswith("combined_") and f.endswith(".dat"))
                            if _cands:
                                _fallback = os.path.join(_raw_dir, _cands[0])
                        if _fallback and os.path.exists(_fallback):
                            _c = _c.replace(_current_dat, _fallback)
                            with open(_params, 'w') as f:
                                f.write(_c)
                            print(f"[INFO] dat_path 自动修正: {_current_dat} → {_fallback}")
                        else:
                            print(f"[WARN] dat_path 无效且找不到 fallback: {_current_dat}")
                            show_warning(self, "警告", f"原始数据文件不存在: {_current_dat}\n"
                                f"请检查数据是否已迁移，或手动修改 {input_path_sort}/params.py 中的 dat_path。")
                            self.setEnabled(True)
                            return False

            # 使用 conda run 调用环境，不需要手动 conda activate
            # 用绝对路径定位 conda（打包程序经图形界面启动时 PATH 可能不含 conda）
            command = [
                resolve_conda_exe() or "conda", "run", "-n", "phy2",
                "phy", "template-gui", "params.py"
            ]

            # 在分类结果路径下运行
            subprocess.Popen(
                command,
                cwd=input_path_sort,
                shell=False
            )
            self.log_panel.append(f"Phy 已启动：{input_path_sort}", level="info")

        except Exception as e:
            self.log_panel.append(f"[ERROR] 启动 Phy 失败：{e}", level="error")
            show_error(None, "错误", f"无法启动 Phy:\n{e}")
            self.setEnabled(True)
            return False    
        
        # 显示现代化信息提示对话框
        info_dialog = InfoDialog(self, title="提示", message="即将生成矫正界面，请稍等！", button_text="OK")
        info_dialog.show()

        self.setEnabled(True )
        

        

    # ======根据标签过滤=======
    def manual_correct(self):
        """在 phy 环境中将结果导出为 NWB"""
        
        
        self.update_sub_projects()

        current_text = self.data_selector_check.currentText()
        
        sub_path = os.path.join(self.output_path, current_text)

        sort_path = os.path.join(self.output_path, current_text, "sort")
        
        output_path = os.path.join(self.output_path, current_text, "output")
        
        os.makedirs(output_path, exist_ok=True)
        
        try:
            # ===判断是否有dat/分类结果===
            current_text = self.data_selector_check.currentText()
            
            if current_text != "sort_merged":

                input_path_dat = os.path.join(self.output_path, current_text,"raw")
                check_dat_files = [f for f in os.listdir(input_path_dat) if f.lower().endswith('.dat')]
                
                if not check_dat_files:
                    show_warning(self, "警告", f"{input_path_dat}目录下没有.dat数据文件，请先进行数据导入！")
                    return False
            
            if not os.path.exists(sort_path):
                show_warning(self, "警告", "请先进行尖峰分类！")
                return
            
            # 检查sort目录下是否为空
            if len(os.listdir(sort_path)) == 0:
                # 如果没有.dat文件，显示警告并切换回原始数据标签页
                show_warning(self, "警告", "请先进行尖峰分类！")
                return
            
            
            # ===判断是否有.phy===

            # 检查sort目录下是否已存在.phy文件
            check_phy = os.path.join(sort_path,".phy")

            if not os.path.exists(check_phy):
                show_warning(self, "提示", "在phy界面完成校正后未保存，请进入phy界面中保存")
                return False
        

            selected_labels = []
            if self.checkBox_1.isChecked():
                selected_labels.append("good")
            if self.checkBox_2.isChecked():
                selected_labels.append("mua")
            if self.checkBox_3.isChecked():
                selected_labels.append("noise")
            if self.checkBox_4.isChecked():
                selected_labels.append("unsorted")

            script_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "tab4_data_phy",
                "phy_data.py",
            )

            if not os.path.exists(script_path):
                show_error(self, "错误", f"无法找到导出脚本：{script_path}")
                return False

            labels_arg = ",".join(selected_labels)

            command = [
                "conda",
                "run",
                "-n",
                "neuroconv",
                "python",
                script_path,
                "--project",
                sub_path,
                "--sorting",
                sort_path,
                "--check",
                output_path,
                "--labels",
                labels_arg,
            ]
            existing_thread = getattr(self, "_manual_export_thread", None)
            if existing_thread and existing_thread.isRunning():
                show_warning(self, "提示", "人工矫正数据正在导出中，请等待完成...")
                return False

            progress_dialog = CustomProgressDialog(
                self,
                title="导出选中数据中",
                subtitle="正在准备人工矫正导出任务...",
                cancelable=True,
            )
            progress_dialog.setWindowModality(Qt.WindowModality.NonModal)
            progress_dialog.setEnabled(True)
            progress_dialog.show()
            QApplication.processEvents()

            thread = ManualExportThread(command, "neuroconv")
            self._manual_export_thread = thread
            self._manual_export_progress_dialog = progress_dialog
            self._manual_export_running = True

            def update_progress(text):
                progress_dialog.setSubtitle(text)

            def update_progress_percent(percent):
                if percent >= 0:
                    progress_dialog.setProgress(percent)

            def append_log(line: str):
                self.log_panel.append(line)

            def finish_export(returncode, message):
                self._manual_export_running = False
                progress_dialog.setProgress(100 if returncode == 0 else 0)
                progress_dialog.hide()
                self.pushButton_manual_confirm.setEnabled(True)

                if returncode == 0:
                    info_dialog = InfoDialog(self, title="提示", message="导出完成！", button_text="OK")
                    info_dialog.show()
                else:
                    show_error(self, "错误", message or "导出失败")

            def on_cancel_export():
                # 使用项目统一的现代化确认弹窗，并将父对象设为进度弹窗，
                # 确保它能稳定堆叠在置顶的进度弹窗之上（原生 QMessageBox 会被遮挡）。
                if not ask_yes_no(
                    progress_dialog,
                    title="确认终止",
                    message="确定要终止导出吗？\n未保存的导出进度将丢失。",
                    yes_text="终止",
                    no_text="取消",
                ):
                    return
                thread.stop()
                progress_dialog.hide()

            thread.progress_signal.connect(update_progress)
            thread.progress_percent_signal.connect(update_progress_percent)
            thread.output_signal.connect(append_log)
            thread.finished_signal.connect(finish_export)
            # 断开内部默认隐藏，改用带二次确认的 on_cancel_export
            try:
                progress_dialog.cancel_btn.clicked.disconnect(progress_dialog._on_cancel)
            except Exception:
                pass
            try:
                progress_dialog.close_btn.clicked.disconnect(progress_dialog._on_close_clicked)
            except Exception:
                pass
            progress_dialog.cancel_btn.clicked.connect(on_cancel_export)
            progress_dialog.close_btn.clicked.connect(on_cancel_export)

            self.pushButton_manual_confirm.setEnabled(False)
            thread.start()

            return True
        except Exception as exc:  # pragma: no cover
            show_error(self, "错误", f"导出过程中出错：\n{exc}")
            return False
        finally:
            if not (
                hasattr(self, "_manual_export_running")
                and self._manual_export_running
            ):
                self.pushButton_manual_confirm.setEnabled(True)


    def _go_to_start_window(self):
        """点击左侧 logo 返回启动窗口"""
        if self.start_window:
            self.start_window.show()
        self.close()


if __name__ == "__main__":
    output_path = os.path.join(os.path.expanduser("~"), "work_dir", "b")
    NewProject_name = "test"
    sub_project_path = ["x", "2", "q"]
    ina = r"load"
    base_test_path = os.path.join(os.path.expanduser("~"), "work_dir", "b", "test_data")
    src = [os.path.join(base_test_path, "BOC_2025032511374"),
           os.path.join(base_test_path, "BOC_20250325113745_2"),
           os.path.join(base_test_path, "BOC_20250325113745_q")]
    app = QtWidgets.QApplication(sys.argv)
    ui = Ui_workline(src, sub_project_path, output_path, NewProject_name)
    ui.show()
    sys.exit(app.exec())
