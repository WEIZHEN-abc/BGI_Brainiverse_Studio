"""Utilities for launching Kilosort sorting in the background thread."""

from __future__ import annotations

import subprocess
import time
import platform
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Signal, Qt, QTimer
from PySide6.QtGui import QPainter, QColor, QPen, QFont, QIcon
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget, QDialog, QProgressBar, QPushButton, QHBoxLayout, QScrollArea, QFrame
import os


from util.i18n import tr
from util.env_utils import build_child_env, resolve_conda_env_python
from util.resource_path import pic_path as _pic_path


class SortingConfigError(Exception):
    """Raised when the Kilosort configuration is invalid."""


class SuccessDialog(QDialog):
    """现代化成功提示对话框"""

    def __init__(self, parent=None, title="任务已完成", message="尖峰分类算法运行成功！\n您可以立即进入人工核验界面进行校准。", button_text="进入人工核验"):
        super().__init__(parent)
        self.setMinimumSize(420, 280)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.Dialog |
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowIcon(QIcon(_pic_path("新图标_256.png")))

        # 主布局
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 顶部标题栏
        header = QWidget()
        header.setFixedHeight(60)
        header.setStyleSheet("background-color: #f7fafc; border-top-left-radius: 16px; border-top-right-radius: 16px;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 10pt; font-weight: 500; color: #1a2035; background: transparent;")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        close_btn = QPushButton("×")
        close_btn.setFixedSize(32, 32)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                color: #718096;
                font-size: 18pt;
                border-radius: 16px;
            }
            QPushButton:hover {
                background-color: #e2e8f0;
                color: #4a5568;
            }
        """)
        close_btn.clicked.connect(self.close)
        header_layout.addWidget(close_btn)

        main_layout.addWidget(header)

        # 内容区域
        content = QWidget()
        content.setStyleSheet("background-color: #ffffff; border-bottom-left-radius: 16px; border-bottom-right-radius: 16px;")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(32, 20, 32, 24)
        content_layout.setSpacing(8)

        icon_widget = SuccessIcon()
        icon_widget.setFixedSize(80, 80)
        content_layout.addWidget(icon_widget, alignment=Qt.AlignmentFlag.AlignCenter)

        content_layout.addSpacing(16)

        main_title = QLabel("任务已完成")
        main_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_title.setStyleSheet("font-size: 11pt; font-weight: bold; color: #1a2035; padding: 4px 8px; margin: 0;")
        content_layout.addWidget(main_title)

        subtitle = QLabel(message)
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("font-size: 10pt; color: #718096; padding: 2px 8px; margin: 0;")
        subtitle.setWordWrap(True)
        content_layout.addWidget(subtitle)

        content_layout.addSpacing(24)

        confirm_btn = QPushButton(button_text)
        confirm_btn.setFixedHeight(48)
        confirm_btn.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                color: #ffffff;
                border: none;
                border-radius: 8px;
                font-size: 11pt;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #14b8a6;
            }
            QPushButton:pressed {
                background-color: #0d9488;
            }
        """)
        confirm_btn.clicked.connect(self.close)
        content_layout.addWidget(confirm_btn)

        main_layout.addWidget(content)

        self.setStyleSheet("""
            QDialog {
                background-color: #ffffff;
                border-radius: 16px;
            }
        """)

    def closeEvent(self, event):
        event.accept()


class SuccessIcon(QWidget):
    """成功图标控件（绿色圆形勾选）"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(80, 80)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.setBrush(QColor("#48bb78"))
        painter.setPen(Qt.PenStyle.NoPen)
        center = self.rect().center()
        radius = min(self.width(), self.height()) // 2
        painter.drawEllipse(center, radius, radius)

        pen = QPen(QColor("#ffffff"), 4, Qt.PenStyle.SolidLine)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)

        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2

        painter.drawLine(int(cx - 12), int(cy), int(cx - 4), int(cy + 8))
        painter.drawLine(int(cx - 4), int(cy + 8), int(cx + 12), int(cy - 8))


class InfoDialog(QDialog):
    """现代化信息提示对话框（用于导出完成等场景）"""

    def __init__(self, parent=None, title="提示", message="点击 ok 后开始应用", button_text="OK"):
        super().__init__(parent)
        self.setMinimumSize(380, 260)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.Dialog |
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowIcon(QIcon(_pic_path("新图标_256.png")))

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 顶部标题栏
        header = QWidget()
        header.setFixedHeight(60)
        header.setStyleSheet("background-color: #f7fafc; border-top-left-radius: 16px; border-top-right-radius: 16px;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 10pt; font-weight: 500; color: #1a2035; background: transparent;")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        close_btn = QPushButton("×")
        close_btn.setFixedSize(32, 32)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                color: #718096;
                font-size: 18pt;
                border-radius: 16px;
            }
            QPushButton:hover {
                background-color: #e2e8f0;
                color: #4a5568;
            }
        """)
        close_btn.clicked.connect(self.close)
        header_layout.addWidget(close_btn)

        main_layout.addWidget(header)

        # 内容区域
        content = QWidget()
        content.setStyleSheet("background-color: #ffffff; border-bottom-left-radius: 16px; border-bottom-right-radius: 16px;")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(32, 20, 32, 24)
        content_layout.setSpacing(8)

        icon_widget = SuccessIcon()
        icon_widget.setFixedSize(80, 80)
        content_layout.addWidget(icon_widget, alignment=Qt.AlignmentFlag.AlignCenter)

        content_layout.addSpacing(16)

        main_title = QLabel(message)
        main_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_title.setStyleSheet("font-size: 11pt; font-weight: bold; color: #374151; padding: 4px 8px; margin: 0;")
        main_title.setWordWrap(True)
        content_layout.addWidget(main_title)

        content_layout.addSpacing(24)

        confirm_btn = QPushButton(button_text)
        confirm_btn.setFixedHeight(48)
        confirm_btn.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                color: #ffffff;
                border: none;
                border-radius: 8px;
                font-size: 11pt;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #14b8a6;
            }
            QPushButton:pressed {
                background-color: #0d9488;
            }
        """)
        confirm_btn.clicked.connect(self.close)
        content_layout.addWidget(confirm_btn)

        main_layout.addWidget(content)

        self.setStyleSheet("""
            QDialog {
                background-color: #ffffff;
                border-radius: 16px;
            }
        """)

    def closeEvent(self, event):
        event.accept()


class WarningIcon(QWidget):
    """警告图标控件（橙色圆形感叹号）"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(80, 80)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.setBrush(QColor("#d97706"))
        painter.setPen(Qt.PenStyle.NoPen)
        center = self.rect().center()
        radius = min(self.width(), self.height()) // 2
        painter.drawEllipse(center, radius, radius)

        pen = QPen(QColor("#ffffff"), 5, Qt.PenStyle.SolidLine)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)

        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2

        # 感叹号竖线
        painter.drawLine(int(cx), int(cy - 14), int(cx), int(cy - 2))
        # 感叹号圆点
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(int(cx - 3), int(cy + 6), 6, 6)


class ErrorIcon(QWidget):
    """错误图标控件（红色圆形叉号）"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(80, 80)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.setBrush(QColor("#dc2626"))
        painter.setPen(Qt.PenStyle.NoPen)
        center = self.rect().center()
        radius = min(self.width(), self.height()) // 2
        painter.drawEllipse(center, radius, radius)

        pen = QPen(QColor("#ffffff"), 5, Qt.PenStyle.SolidLine)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)

        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        offset = 10

        painter.drawLine(int(cx - offset), int(cy - offset), int(cx + offset), int(cy + offset))
        painter.drawLine(int(cx + offset), int(cy - offset), int(cx - offset), int(cy + offset))


class WarningDialog(QDialog):
    """现代化警告提示对话框"""

    def __init__(self, parent=None, title="警告", message="操作可能存在问题", button_text="确定"):
        super().__init__(parent)
        self.setMinimumSize(380, 260)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.Dialog |
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowIcon(QIcon(_pic_path("新图标_256.png")))

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        header = QWidget()
        header.setFixedHeight(60)
        header.setStyleSheet("background-color: #f7fafc; border-top-left-radius: 16px; border-top-right-radius: 16px;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 10pt; font-weight: 500; color: #1a2035; background: transparent;")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        close_btn = QPushButton("×")
        close_btn.setFixedSize(32, 32)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent; border: none; color: #718096;
                font-size: 18pt; border-radius: 16px;
            }
            QPushButton:hover { background-color: #e2e8f0; color: #4a5568; }
        """)
        close_btn.clicked.connect(self.close)
        header_layout.addWidget(close_btn)
        main_layout.addWidget(header)

        content = QWidget()
        content.setStyleSheet("background-color: #ffffff; border-bottom-left-radius: 16px; border-bottom-right-radius: 16px;")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(32, 20, 32, 24)
        content_layout.setSpacing(8)

        icon_widget = WarningIcon()
        icon_widget.setFixedSize(80, 80)
        content_layout.addWidget(icon_widget, alignment=Qt.AlignmentFlag.AlignCenter)

        content_layout.addSpacing(16)

        main_title = QLabel(message)
        main_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_title.setStyleSheet("font-size: 11pt; font-weight: bold; color: #374151; padding: 4px 8px; margin: 0;")
        main_title.setWordWrap(True)
        content_layout.addWidget(main_title)

        content_layout.addSpacing(24)

        confirm_btn = QPushButton(button_text)
        confirm_btn.setFixedHeight(48)
        confirm_btn.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab; color: #ffffff; border: none;
                border-radius: 8px; font-size: 11pt; font-weight: 500;
            }
            QPushButton:hover { background-color: #14b8a6; }
            QPushButton:pressed { background-color: #0d9488; }
        """)
        confirm_btn.clicked.connect(self.close)
        content_layout.addWidget(confirm_btn)
        main_layout.addWidget(content)

        self.setStyleSheet("QDialog { background-color: #ffffff; border-radius: 16px; }")

    def closeEvent(self, event):
        event.accept()


class ErrorDialog(QDialog):
    """现代化错误提示对话框（支持可选的详细错误文本）"""

    def __init__(self, parent=None, title="错误", message="操作失败", detail=None, button_text="确定"):
        super().__init__(parent)
        has_detail = detail is not None and str(detail).strip()
        # 有详细文本时增加对话框高度
        self.setMinimumSize(380, 400 if has_detail else 260)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.Dialog |
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowIcon(QIcon(_pic_path("新图标_256.png")))

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        header = QWidget()
        header.setFixedHeight(60)
        header.setStyleSheet("background-color: #f7fafc; border-top-left-radius: 16px; border-top-right-radius: 16px;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 10pt; font-weight: 500; color: #1a2035; background: transparent;")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        close_btn = QPushButton("×")
        close_btn.setFixedSize(32, 32)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent; border: none; color: #718096;
                font-size: 18pt; border-radius: 16px;
            }
            QPushButton:hover { background-color: #e2e8f0; color: #4a5568; }
        """)
        close_btn.clicked.connect(self.close)
        header_layout.addWidget(close_btn)
        main_layout.addWidget(header)

        content = QWidget()
        content.setStyleSheet("background-color: #ffffff; border-bottom-left-radius: 16px; border-bottom-right-radius: 16px;")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(32, 20, 32, 24)
        content_layout.setSpacing(8)

        icon_widget = ErrorIcon()
        icon_widget.setFixedSize(80, 80)
        content_layout.addWidget(icon_widget, alignment=Qt.AlignmentFlag.AlignCenter)

        content_layout.addSpacing(16)

        main_title = QLabel(message)
        main_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_title.setStyleSheet("font-size: 11pt; font-weight: bold; color: #374151; padding: 4px 8px; margin: 0;")
        main_title.setWordWrap(True)
        content_layout.addWidget(main_title)

        # 可选的详细错误文本区域
        if has_detail:
            content_layout.addSpacing(15)
            from PySide6.QtWidgets import QTextEdit
            detail_edit = QTextEdit()
            detail_edit.setPlainText(str(detail))
            detail_edit.setReadOnly(True)
            detail_edit.setFixedHeight(120)
            detail_edit.setStyleSheet("""
                QTextEdit {
                    background-color: #f9fafb;
                    border: 1px solid #e5e7eb;
                    border-radius: 8px;
                    padding: 8px;
                    font-size: 10pt;
                    color: #4b5563;
                }
            """)
            content_layout.addWidget(detail_edit)

        content_layout.addSpacing(24)

        confirm_btn = QPushButton(button_text)
        confirm_btn.setFixedHeight(48)
        confirm_btn.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab; color: #ffffff; border: none;
                border-radius: 8px; font-size: 11pt; font-weight: 500;
            }
            QPushButton:hover { background-color: #14b8a6; }
            QPushButton:pressed { background-color: #0d9488; }
        """)
        confirm_btn.clicked.connect(self.close)
        content_layout.addWidget(confirm_btn)
        main_layout.addWidget(content)

        self.setStyleSheet("QDialog { background-color: #ffffff; border-radius: 16px; }")

    def closeEvent(self, event):
        event.accept()


# ========== 便捷函数 ==========

def show_success(parent, title="已完成", message="操作成功", button_text="确定"):
    """显示现代化成功对话框"""
    dialog = SuccessDialog(parent, title=tr(title), message=tr(message), button_text=tr(button_text))
    dialog.exec()


def show_info(parent, title="提示", message="", button_text="确定"):
    """显示现代化信息对话框"""
    dialog = InfoDialog(parent, title=tr(title), message=tr(message), button_text=tr(button_text))
    dialog.exec()


def show_warning(parent, title="警告", message="", button_text="确定"):
    """显示现代化警告对话框"""
    dialog = WarningDialog(parent, title=tr(title), message=tr(message), button_text=tr(button_text))
    dialog.exec()


def show_error(parent, title="错误", message="", detail=None, button_text="确定"):
    """显示现代化错误对话框（支持可选的详细错误文本）"""
    dialog = ErrorDialog(parent, title=tr(title), message=tr(message), detail=detail, button_text=tr(button_text))
    dialog.exec()


class QuestionDialog(QDialog):
    """现代化确认对话框（是/否）"""

    def __init__(self, parent=None, title="确认", message="是否继续？", yes_text="是", no_text="否"):
        super().__init__(parent)
        self.setMinimumSize(400, 240)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.Dialog |
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowIcon(QIcon(_pic_path("新图标_256.png")))

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        header = QWidget()
        header.setFixedHeight(60)
        header.setStyleSheet("background-color: #f7fafc; border-top-left-radius: 16px; border-top-right-radius: 16px;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 10pt; font-weight: 500; color: #1a2035; background: transparent;")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        close_btn = QPushButton("×")
        close_btn.setFixedSize(32, 32)
        close_btn.setStyleSheet("""
            QPushButton { background-color: transparent; border: none; color: #718096;
                font-size: 18pt; border-radius: 16px; }
            QPushButton:hover { background-color: #e2e8f0; color: #4a5568; }
        """)
        close_btn.clicked.connect(self.reject)
        header_layout.addWidget(close_btn)
        main_layout.addWidget(header)

        content = QWidget()
        content.setStyleSheet("background-color: #ffffff; border-bottom-left-radius: 16px; border-bottom-right-radius: 16px;")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(32, 20, 32, 24)
        content_layout.setSpacing(8)

        main_title = QLabel(message)
        main_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_title.setStyleSheet("font-size: 11pt; font-weight: bold; color: #374151; padding: 4px 8px; margin: 0;")
        main_title.setWordWrap(True)
        content_layout.addWidget(main_title)

        content_layout.addStretch()

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(16)

        self.no_btn = QPushButton(no_text)
        self.no_btn.setFixedHeight(44)
        self.no_btn.setStyleSheet("""
            QPushButton {
                background-color: #f3f4f6; color: #374151; border: 1.5px solid #e5e7eb;
                border-radius: 8px; font-size: 11pt; font-weight: 500;
            }
            QPushButton:hover { background-color: #e5e7eb; }
            QPushButton:pressed { background-color: #d1d5db; }
        """)
        self.no_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.no_btn)

        self.yes_btn = QPushButton(yes_text)
        self.yes_btn.setFixedHeight(44)
        self.yes_btn.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab; color: #ffffff; border: none;
                border-radius: 8px; font-size: 11pt; font-weight: 500;
            }
            QPushButton:hover { background-color: #14b8a6; }
            QPushButton:pressed { background-color: #0d9488; }
        """)
        self.yes_btn.clicked.connect(self.accept)
        btn_layout.addWidget(self.yes_btn)

        content_layout.addLayout(btn_layout)
        main_layout.addWidget(content)

        self.setStyleSheet("QDialog { background-color: #ffffff; border-radius: 16px; }")

    def closeEvent(self, event):
        self.reject()
        event.accept()


def ask_yes_no(parent, title="确认", message="是否继续？", yes_text="是", no_text="否"):
    """显示现代化确认对话框，返回 True(是) / False(否)"""
    dialog = QuestionDialog(parent, title=tr(title), message=tr(message), yes_text=tr(yes_text), no_text=tr(no_text))
    result = dialog.exec()
    return result == QDialog.DialogCode.Accepted


class CircularProgress(QWidget):
    """圆形进度环控件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(120, 120)
        self._progress = 0
        self._target_progress = 0
        self.setMinimumSize(120, 120)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_animation)
        self._timer.start(50)

    def setProgress(self, value):
        """设置目标进度值（0-100）"""
        self._target_progress = max(0, min(100, value))

    def _update_animation(self):
        """平滑更新进度"""
        diff = self._target_progress - self._progress
        if abs(diff) > 0.5:
            self._progress += diff * 0.2
            self.update()
        else:
            self._progress = self._target_progress
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        center = self.rect().center()
        radius = min(self.width(), self.height()) // 2 - 10

        bg_pen = QPen(QColor("#e2e8f0"), 8)
        bg_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(bg_pen)
        painter.drawEllipse(center, radius, radius)

        if self._progress > 0:
            progress_pen = QPen(QColor("#4299e1"), 8)
            progress_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(progress_pen)

            span_angle = int(self._progress * 16 * 3.6)
            start_angle = 90 * 16

            painter.drawArc(
                center.x() - radius,
                center.y() - radius,
                radius * 2,
                radius * 2,
                start_angle,
                -span_angle
            )

        # 在进度环中心绘制与对话框背景同色的圆形遮罩，
        # 避免百分比文字直接覆盖在进度环上造成视觉重叠。
        text_bg_radius = radius - 8
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(center, text_bg_radius, text_bg_radius)

        painter.setPen(QColor("#1a2035"))
        font = painter.font()
        font.setPointSize(14)
        font.setBold(True)
        painter.setFont(font)

        text = f"{int(self._progress)}%"
        text_rect = self.rect()
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, text)


class CustomProgressDialog(QDialog):
    """现代化处理进度对话框（支持可选的取消按钮）"""

    def __init__(self, parent=None, title="尖峰分类中", subtitle="Kilosort 正在提取神经脉冲特征...", cancelable=False):
        super().__init__(parent)
        self._canceled = False
        self._cancelable = cancelable
        self.setWindowTitle(title)
        # 有取消按钮时增加高度（额外预留计时器空间 24px）
        self.setMinimumSize(420, 380 if cancelable else 320)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.Dialog |
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setWindowIcon(QIcon(_pic_path("新图标_256.png")))

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 顶部标题栏
        header = QWidget()
        header.setFixedHeight(60)
        header.setStyleSheet("background-color: #f7fafc; border-top-left-radius: 16px; border-top-right-radius: 16px;")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)

        blank_widget = QWidget()
        blank_widget.setStyleSheet("background-color: transparent;")
        header_layout.addWidget(blank_widget)
        header_layout.addStretch()

        self.close_btn = QPushButton("×")
        self.close_btn.setFixedSize(32, 32)
        self.close_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #718096;
                font-size: 18pt;
                font-weight: 300;
                border-radius: 16px;
                border: none;
            }
            QPushButton:hover {
                background-color: #e2e8f0;
                color: #4a5568;
            }
        """)
        self.close_btn.clicked.connect(self._on_close_clicked)
        header_layout.addWidget(self.close_btn)

        main_layout.addWidget(header)

        # 内容区域
        content = QWidget()
        content.setStyleSheet("background-color: #ffffff;")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(40, 20, 40, 20)
        content_layout.setSpacing(15)

        self.circular_progress = CircularProgress()
        self.circular_progress.setProgress(0)
        content_layout.addWidget(self.circular_progress, alignment=Qt.AlignmentFlag.AlignCenter)

        content_layout.addSpacing(22)

        self.main_label = QLabel(title)
        self.main_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_label.setStyleSheet("font-size: 14pt; font-weight: bold; color: #1a2035; padding: 8px 0 5px 0;")
        content_layout.addWidget(self.main_label)

        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subtitle_label.setStyleSheet("font-size: 10pt; color: #718096; padding: 2px 0 8px 0;")
        self.subtitle_label.setWordWrap(True)
        content_layout.addWidget(self.subtitle_label)

        content_layout.addSpacing(10)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background-color: #e2e8f0;
                border-radius: 3px;
            }
            QProgressBar::chunk {
                background-color: #4299e1;
                border-radius: 3px;
            }
        """)
        content_layout.addWidget(self.progress_bar)

        # 计时器标签
        self.elapsed_label = QLabel("⏱ 已运行 00分00秒")
        self.elapsed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.elapsed_label.setStyleSheet("font-size: 9pt; color: #718096; margin: 4px 0 0 0;")
        self.elapsed_label.setVisible(False)
        content_layout.addWidget(self.elapsed_label)

        # 可选的取消按钮
        if cancelable:
            content_layout.addSpacing(10)
            self.cancel_btn = QPushButton("终止")
            self.cancel_btn.setFixedHeight(40)
            self.cancel_btn.setStyleSheet("""
                QPushButton {
                    background-color: #252b3b;
                    color: white;
                    border: none;
                    border-radius: 8px;
                    font-size: 11pt;
                    font-weight: 600;
                    padding: 0 24px;
                }
                QPushButton:hover { background-color: #e53e3e; }
                QPushButton:pressed { background-color: #c53030; }
            """)
            self.cancel_btn.clicked.connect(self._on_cancel)
            content_layout.addWidget(self.cancel_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        main_layout.addWidget(content)

        # 计时器内部状态
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.timeout.connect(self._update_elapsed)
        self._start_time = None

        self.setStyleSheet("""
            QDialog {
                background-color: #ffffff;
                border-radius: 16px;
            }
        """)

    def _on_close_clicked(self):
        if self._cancelable:
            self._canceled = True
        self.hide()

    def _on_cancel(self):
        self._canceled = True
        self.hide()

    def wasCanceled(self):
        """返回用户是否点击了取消"""
        return self._canceled

    def setLabelText(self, text):
        """更新副标题文本"""
        self.subtitle_label.setText(tr(text))

    def setSubtitle(self, text):
        self.subtitle_label.setText(tr(text))

    def setProgress(self, value):
        self.circular_progress.setProgress(value)
        # 始终使用确定模式，0% 时显示空条并显示百分比，
        # 避免 range(0, 0) 的忙碌指示器让用户误以为进度条卡住。
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(value)

    # ---------- 计时器 ----------

    def start_timer(self):
        """启动计时器，首次调用或重新开始。"""
        self._start_time = time.time()
        self._elapsed_timer.start(1000)
        self.elapsed_label.setVisible(True)
        self._update_elapsed()

    def stop_timer(self):
        """停止计时器。"""
        self._elapsed_timer.stop()

    def _update_elapsed(self):
        """每秒更新一次已运行时间。"""
        if self._start_time is None:
            return
        elapsed = int(time.time() - self._start_time)
        minutes = elapsed // 60
        seconds = elapsed % 60
        self.elapsed_label.setText(tr("⏱ 已运行 {}分{}秒").format(f"{minutes:02d}", f"{seconds:02d}"))

    def showEvent(self, event):
        super().showEvent(event)
        if self._start_time is None:
            self.start_timer()

    def hide(self):
        self.stop_timer()
        super().hide()

    def closeEvent(self, event):
        self.stop_timer()
        if self._cancelable and self.cancel_btn is not None:
            self.cancel_btn.click()
        else:
            self.hide()
        event.ignore()


class ParallelSortingProgressDialog(QDialog):
    """并行排序多进度条对话框（与 CustomProgressDialog 风格一致）"""

    COLORS = ["#4299e1", "#48bb78", "#ed8936", "#9f7aea", "#38b2ac", "#667eea"]

    def __init__(self, parent=None, sub_names=None):
        super().__init__(parent)
        self.sub_names = sub_names or []
        self._sub_progress = {name: 0 for name in self.sub_names}
        self._sub_widgets = {}

        self.setWindowTitle("尖峰分类中")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            Qt.WindowType.Dialog |
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setWindowIcon(QIcon(_pic_path("新图标_256.png")))

        # 自适应高度：紧凑基础高度 + 每行 42px，最大 500px
        base_height = 170
        row_height = 42
        max_rows_height = 280
        calc_height = base_height + min(len(self.sub_names) * row_height, max_rows_height)
        self.setFixedSize(460, calc_height)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 顶部标题栏
        header = QWidget()
        header.setFixedHeight(44)
        header.setStyleSheet("background-color: #f7fafc; border-top-left-radius: 16px; border-top-right-radius: 16px;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 0, 16, 0)

        title_label = QLabel("尖峰分类中")
        title_label.setStyleSheet("font-size: 12pt; font-weight: bold; color: #1a2035;")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        self.close_btn = QPushButton("×")
        self.close_btn.setFixedSize(28, 28)
        self.close_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent; color: #718096;
                font-size: 16pt; font-weight: 300;
                border-radius: 14px; border: none;
            }
            QPushButton:hover { background-color: #e2e8f0; color: #4a5568; }
        """)
        header_layout.addWidget(self.close_btn)

        main_layout.addWidget(header)

        # 内容区域
        content = QWidget()
        content.setStyleSheet("background-color: #ffffff;")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(20, 12, 20, 12)
        content_layout.setSpacing(6)

        # 总状态文字
        self.status_label = QLabel(f"正在并行处理 {len(self.sub_names)} 个子实验...")
        self.status_label.setStyleSheet("font-size: 10pt; color: #4a5568;")
        content_layout.addWidget(self.status_label)

        # 子实验列表区域（可滚动）
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("""
            QScrollArea {
                background-color: transparent;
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

        list_widget = QWidget()
        list_layout = QVBoxLayout(list_widget)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.setSpacing(4)

        for i, name in enumerate(self.sub_names):
            color = self.COLORS[i % len(self.COLORS)]
            row = self._create_sub_row(name, color)
            list_layout.addWidget(row)

        # 不添加 addStretch，避免列表下方出现多余留白
        scroll.setWidget(list_widget)
        content_layout.addWidget(scroll)

        # 分隔线
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color: #e2e8f0;")
        content_layout.addWidget(line)

        # 总进度
        total_layout = QHBoxLayout()
        total_layout.setContentsMargins(0, 2, 0, 0)
        total_label = QLabel("总进度")
        total_label.setStyleSheet("font-size: 10pt; color: #718096;")
        total_layout.addWidget(total_label)

        self.total_percent_label = QLabel("0%")
        self.total_percent_label.setStyleSheet("font-size: 10pt; font-weight: bold; color: #19c5ab;")
        self.total_percent_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        total_layout.addWidget(self.total_percent_label)
        content_layout.addLayout(total_layout)

        self.total_progress = QProgressBar()
        self.total_progress.setRange(0, 100)
        self.total_progress.setValue(0)
        self.total_progress.setTextVisible(False)
        self.total_progress.setFixedHeight(6)
        self.total_progress.setStyleSheet(f"""
            QProgressBar {{ background-color: #e2e8f0; border-radius: 3px; }}
            QProgressBar::chunk {{ background-color: #19c5ab; border-radius: 3px; }}
        """)
        content_layout.addWidget(self.total_progress)

        # 计时器标签
        self.elapsed_label = QLabel("⏱ 已运行 00分00秒")
        self.elapsed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.elapsed_label.setStyleSheet("font-size: 9pt; color: #718096; margin: 4px 0 0 0;")
        self.elapsed_label.setVisible(False)
        content_layout.addWidget(self.elapsed_label)

        # 终止按钮
        self.cancel_btn = QPushButton("终止")
        self.cancel_btn.setFixedHeight(40)
        self.cancel_btn.setStyleSheet("""
            QPushButton {
                background-color: #252b3b;
                color: white;
                border: none;
                border-radius: 8px;
                font-size: 11pt;
                font-weight: 600;
                padding: 0 24px;
            }
            QPushButton:hover { background-color: #e53e3e; }
            QPushButton:pressed { background-color: #c53030; }
        """)
        content_layout.addWidget(self.cancel_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        main_layout.addWidget(content)

        self.setStyleSheet("""
            QDialog { background-color: #ffffff; border-radius: 16px; }
        """)

        # 计时器内部状态
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.timeout.connect(self._update_elapsed)
        self._start_time = None

    def start_timer(self):
        """启动计时器，首次调用或重新开始。"""
        self._start_time = time.time()
        self._elapsed_timer.start(1000)
        self.elapsed_label.setVisible(True)
        self._update_elapsed()

    def stop_timer(self):
        """停止计时器。"""
        self._elapsed_timer.stop()

    def _update_elapsed(self):
        """每秒更新一次已运行时间。"""
        if self._start_time is None:
            return
        elapsed = int(time.time() - self._start_time)
        minutes = elapsed // 60
        seconds = elapsed % 60
        self.elapsed_label.setText(tr("⏱ 已运行 {}分{}秒").format(f"{minutes:02d}", f"{seconds:02d}"))

    def showEvent(self, event):
        super().showEvent(event)
        if self._start_time is None:
            self.start_timer()

    def hide(self):
        self.stop_timer()
        super().hide()

    def _create_sub_row(self, name, color):
        """创建单个子实验的紧凑进度行"""
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)

        name_label = QLabel(name)
        name_label.setFixedWidth(80)
        name_label.setStyleSheet("font-size: 9pt; color: #1a2038;")
        name_label.setWordWrap(True)
        row_layout.addWidget(name_label)

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(5)
        bar.setStyleSheet(f"""
            QProgressBar {{ background-color: #e2e8f0; border-radius: 2px; }}
            QProgressBar::chunk {{ background-color: {color}; border-radius: 2px; }}
        """)
        row_layout.addWidget(bar, 1)

        pct_label = QLabel("0%")
        pct_label.setFixedWidth(36)
        pct_label.setStyleSheet(f"font-size: 8pt; font-weight: bold; color: {color};")
        pct_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        row_layout.addWidget(pct_label)

        stage_label = QLabel(tr("初始化"))
        stage_label.setFixedWidth(52)
        stage_label.setStyleSheet("font-size: 8pt; color: #718096;")
        stage_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        row_layout.addWidget(stage_label)

        self._sub_widgets[name] = {
            "bar": bar,
            "pct": pct_label,
            "stage": stage_label,
        }
        return row

    def update_sub_progress(self, sub_name: str, percent: int):
        """更新单个子实验的进度"""
        self._sub_progress[sub_name] = percent
        widgets = self._sub_widgets.get(sub_name)
        if widgets:
            widgets["bar"].setValue(percent)
            widgets["pct"].setText(f"{percent}%")
            stage = self._infer_stage(percent)
            widgets["stage"].setText(tr(stage))

        # 更新总进度
        if self.sub_names:
            total = sum(self._sub_progress.values()) / len(self.sub_names)
            self.total_progress.setValue(int(total))
            self.total_percent_label.setText(f"{int(total)}%")

    def _infer_stage(self, percent: int) -> str:
        if percent >= 100:
            return "完成"
        elif percent >= 95:
            return "后处理"
        elif percent >= 68:
            return "聚类"
        elif percent >= 30:
            return "spike检测"
        elif percent >= 10:
            return "预处理"
        else:
            return "初始化"

    def setSubtitle(self, text: str):
        self.status_label.setText(tr(text))

    def setProgress(self, percent: int):
        """兼容 CustomProgressDialog 接口（串行模式弹窗回调用）"""
        self.total_progress.setValue(percent)
        self.total_percent_label.setText(f"{percent}%")

    def closeEvent(self, event):
        self.stop_timer()
        event.ignore()
        self.hide()


class KilosortThread(QThread):
    """Background thread that runs the external Kilosort command."""

    output_signal = Signal(str)
    finished_signal = Signal(int, str)
    progress_signal = Signal(str)
    progress_percent_signal = Signal(int)
    current_sub_signal = Signal(str)  # 当前正在处理的子目录名
    sub_progress_signal = Signal(str, int)  # (sub_name, percent) 并行子实验进度

    def __init__(self, command: list[str], sorting_script_path: str, conda_env: str):
        super().__init__()
        self.command = command
        self.sorting_script_path = sorting_script_path
        self.conda_env = conda_env
        self.process: Optional[subprocess.Popen[str]] = None
        self._should_stop = False
        self.start_time: Optional[float] = None
        self.elapsed_seconds: float = 0.0

    def _parse_progress(self, line: str) -> int:
        """从输出行中解析进度百分比"""
        import re
        match = re.search(r'\[PROGRESS\]\s*(\d+)%', line, re.IGNORECASE)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                pass
        return -1

    def _parse_current(self, line: str) -> str | None:
        """从输出行中解析当前正在处理的子目录名"""
        import re
        match = re.search(r'\[CURRENT\]\s*(.+)', line, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None

    def _parse_sub_progress(self, line: str) -> tuple[str, int] | None:
        """从输出行中解析并行子实验的进度"""
        import re
        match = re.search(r'\[SUB_PROGRESS\]\s*(.+?):(\d+)', line, re.IGNORECASE)
        if match:
            return match.group(1).strip(), int(match.group(2))
        return None

    def run(self):
        self.start_time = time.time()
        self.progress_signal.emit("正在启动 Kilosort...")
        self.progress_percent_signal.emit(0)

        import platform
        import os

        # 设置环境变量（冻结环境下会剥离打包内部目录，避免污染 conda/python 子进程）
        env = build_child_env()
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        # kilosort 子进程为无头排序：强制 matplotlib 用 Agg 后端，
        # 避免其默认 qtagg 后端在打包环境下错误加载 _internal 里的 PySide6。
        env["MPLBACKEND"] = "Agg"

        popen_kwargs: dict[str, object] = {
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
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            except AttributeError:
                pass

        # 获取 conda 环境中 Python 的实际路径，避免使用 conda run。
        # 优先直接定位环境内的 python（不依赖 PATH 中的 conda 命令，
        # 打包程序经图形界面启动时 PATH 往往不含 conda）；定位失败时
        # 退回 conda run 探测（兼容 conda 在 PATH 上的场景）。
        python_path = resolve_conda_env_python(self.conda_env)
        if python_path is None:
            try:
                result = subprocess.run(
                    ["conda", "run", "-n", self.conda_env, "python", "-c", "import sys; print(sys.executable)"],
                    capture_output=True, text=True, timeout=30
                )
                if result.returncode == 0:
                    python_path = result.stdout.strip()
            except Exception:
                pass

        # 构建新命令：使用实际 Python 路径替代 conda run
        new_command = self.command
        if python_path:
            # 原始命令: ['conda', 'run', '-n', 'env', 'python', 'script.py', ...]
            # 新命令:   ['/path/to/python.exe', 'script.py', ...]
            try:
                py_idx = self.command.index("python")
                new_command = [python_path] + self.command[py_idx + 1:]
            except ValueError:
                # 命令结构不符合预期时退回原命令
                new_command = self.command

        try:
            self.process = subprocess.Popen(new_command, shell=False, **popen_kwargs)  # type: ignore[arg-type]
        except FileNotFoundError as exc:
            error_msg = (
                "无法找到 conda 命令或 Python 解释器。\n"
                "请确保已安装 Anaconda/Miniconda 并添加到系统 PATH。\n"
                f"错误详情：{exc}"
            )
            self.finished_signal.emit(-1, error_msg)
            return

        output_lines: list[str] = []
        seen_lines: set[str] = set()
        last_progress = -1
        self.progress_signal.emit("Kilosort 正在运行中...")

        # 使用线程异步读取输出
        import threading
        output_buffer = []
        buffer_lock = threading.Lock()
        reader_done = threading.Event()

        def read_output():
            try:
                if self.process and self.process.stdout:
                    for line in self.process.stdout:
                        if line:
                            line = line.rstrip()
                            if line:
                                with buffer_lock:
                                    output_buffer.append(line)
                                self.output_signal.emit(line + "\n")
            except Exception:
                pass
            finally:
                reader_done.set()

        reader_thread = threading.Thread(target=read_output, daemon=True)
        reader_thread.start()

        # 使用 wait() 检测进程结束
        returncode = -1
        while True:
            if self._should_stop and self.process:
                self.process.terminate()
                break

            if self.process:
                try:
                    returncode = self.process.wait(timeout=1.0)
                    break
                except subprocess.TimeoutExpired:
                    pass
                except Exception as exc:
                    self.finished_signal.emit(-1, f"等待子进程退出时出错: {exc}")
                    return

            # 处理缓冲区中的输出
            with buffer_lock:
                while output_buffer:
                    line = output_buffer.pop(0)
                    if line and line not in seen_lines:
                        seen_lines.add(line)
                        output_lines.append(line)
                        progress = self._parse_progress(line)
                        if progress >= 0 and progress != last_progress:
                            self.progress_percent_signal.emit(progress)
                            last_progress = progress
                        current_sub = self._parse_current(line)
                        if current_sub is not None:
                            self.current_sub_signal.emit(current_sub)
                        sub_progress = self._parse_sub_progress(line)
                        if sub_progress is not None:
                            self.sub_progress_signal.emit(sub_progress[0], sub_progress[1])

            time.sleep(0.1)

        # 等待读取线程结束并处理剩余输出
        reader_done.wait(timeout=5.0)

        # 确保子进程已退出（取消时 stop() 只发 terminate，这里在工作线程里等待/清理）
        _ = self._wait_and_kill()

        with buffer_lock:
            for line in output_buffer:
                if line and line not in seen_lines:
                    seen_lines.add(line)
                    output_lines.append(line)
                    progress = self._parse_progress(line)
                    if progress >= 0 and progress != last_progress:
                        self.progress_percent_signal.emit(progress)
                        last_progress = progress
                    current_sub = self._parse_current(line)
                    if current_sub is not None:
                        self.current_sub_signal.emit(current_sub)
                    sub_progress = self._parse_sub_progress(line)
                    if sub_progress is not None:
                        self.sub_progress_signal.emit(sub_progress[0], sub_progress[1])

        all_output = "\n".join(output_lines) if output_lines else ""

        if self.start_time:
            self.elapsed_seconds = time.time() - self.start_time

        if self._should_stop:
            self.progress_signal.emit("Kilosort 已终止")
            self.finished_signal.emit(-1, "任务已终止")
            return

        if returncode == 0:
            self.progress_signal.emit("Kilosort 执行完成")
            self.progress_percent_signal.emit(100)
            self.finished_signal.emit(returncode, "")
            return

        error_msg = tr("Kilosort 执行失败，返回码: {}").format(returncode)
        if all_output:
            last_lines = "\n".join(output_lines[-10:]) if len(output_lines) > 10 else all_output
            error_msg += "\n\n" + tr("最后输出:") + "\n" + last_lines
        self.finished_signal.emit(returncode, error_msg)

    def stop(self):
        """请求终止 Kilosort，立即返回，不阻塞 GUI 主线程。

        本地单独模式 + 多 label 并行时，sorting_data_core.py 内部会用
        ProcessPoolExecutor fork worker 跑 kilosort。若只 terminate 主进程，
        这些 worker 会变孤儿继续占 GPU/CPU 并污染输出目录。这里用 psutil
        递归杀整个进程树；未安装 psutil 时退回原行为（只 terminate 主进程）。
        """
        self._should_stop = True
        if self.process and self.process.poll() is None:
            try:
                import psutil
                parent = psutil.Process(self.process.pid)
                # 先杀所有子孙进程（ProcessPoolExecutor worker），再杀主进程
                for child in parent.children(recursive=True):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                try:
                    parent.terminate()
                except psutil.NoSuchProcess:
                    pass
            except ImportError:
                # psutil 未安装时退回原行为
                try:
                    self.process.terminate()
                except Exception:
                    pass
            except Exception:
                try:
                    self.process.terminate()
                except Exception:
                    pass

    def _wait_and_kill(self, timeout: float = 5.0) -> int:
        """等待子进程结束，必要时 kill；在工作线程中调用。"""
        if self.process is None:
            return -1
        try:
            returncode = self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                self.process.terminate()
                returncode = self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    self.process.kill()
                    returncode = self.process.wait(timeout=timeout)
                except Exception:
                    returncode = -1
        except Exception:
            returncode = -1
        return returncode


def _resolve_sorting_script() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "tab3_data_kilosort" / "sorting_data_core.py"
    if not script_path.exists():
        raise SortingConfigError(f"无法找到排序脚本：{script_path}")
    return script_path.resolve()


def _build_command(
    *,
    project_path: Path,
    sub_path: str,
    data_dtype: str,
    sampling_rate: int,
    sorting_script_path: Path,
    conda_env: str,
    data_format: str,
    ignore_channels: str = None,
    artifact_removal_data: str = None,
    max_workers: int = 1,
    kilosort_settings: dict = None,
) -> list[str]:
    import json as json_module

    cmd = [
        "conda",
        "run",
        "-n",
        conda_env,
        "python",
        str(sorting_script_path),
        "--sub_path",
        str(sub_path),
        "--project_path",
        str(project_path),
        "--dtype",
        data_dtype,
        "--sampling_rate",
        str(sampling_rate),
        "--data_format",
        str(data_format),
        "--max_workers",
        str(max_workers),
    ]
    if ignore_channels:
        cmd.extend(["--ignore_channels", ignore_channels])
    if artifact_removal_data:
        artifact_json = json_module.dumps(artifact_removal_data)
        cmd.extend(["--artifact_removal_data", artifact_json])
    if kilosort_settings:
        settings_json = json_module.dumps(kilosort_settings)
        cmd.extend(["--kilosort_settings", settings_json])
    return cmd


def start_kilosort(
    parent,
    *,
    project_path: Path,
    sub_path: str,
    data_dtype: str,
    sampling_rate: int,
    conda_env: str = "kilosort",
    data_format: str,
    ignore_channels: str = None,
    artifact_removal_data: list = None,
    max_workers: int = 1,
    kilosort_settings: dict = None,
) -> bool:
    """Validate configuration and launch Kilosort in the background."""

    existing_thread = getattr(parent, "_kilosort_thread", None)
    if existing_thread and existing_thread.isRunning():
        show_warning(parent, "提示", "Kilosort 正在运行中，请等待完成...")
        return False

    try:
        sorting_script_path = _resolve_sorting_script()
    except SortingConfigError as exc:
        show_warning(parent, "提示", str(exc))
        return False
    except Exception as exc:
        show_error(parent, "错误", f"初始化 Kilosort 失败：\n{exc}")
        return False

    command = _build_command(
        project_path=project_path,
        sub_path=sub_path,
        data_dtype=data_dtype,
        sampling_rate=sampling_rate,
        sorting_script_path=sorting_script_path,
        conda_env=conda_env,
        data_format=data_format,
        ignore_channels=ignore_channels,
        artifact_removal_data=artifact_removal_data,
        max_workers=max_workers,
        kilosort_settings=kilosort_settings,
    )

    # 判断是否为合并模式（多个子实验合并成一个任务串行执行）
    is_merge_mode = Path(project_path).name == "sort_merged"

    # 提取当前处理的项目名称用于进度显示
    if is_merge_mode:
        display_name = "数据准备中..."
    elif isinstance(sub_path, list):
        display_name = str(sub_path[0])
    else:
        display_name = str(sub_path)

    # 判断并行/串行模式，选择对应弹窗
    # 合并模式下即使有多个 sub_path，也应使用串行进度条
    is_parallel = (isinstance(sub_path, list) and len(sub_path) > 1
                   and max_workers != 1 and not is_merge_mode)

    if is_parallel:
        progress_dialog = ParallelSortingProgressDialog(parent, sub_names=sub_path)
    else:
        progress_dialog = CustomProgressDialog(
            parent,
            title="尖峰分类中",
            subtitle=f"正在处理：{display_name}，请耐心等待...",
            cancelable=True,
        )
    progress_dialog.show()
    QApplication.processEvents()

    parent.setEnabled(False)
    # 关键：parent 被禁用会递归禁用作为其子控件的进度弹窗，
    # 导致「终止」按钮收不到点击事件。这里显式把弹窗重新启用。
    # 参考 UI_workline.py 手动导出流程的同款写法。
    progress_dialog.setEnabled(True)

    try:
        thread = KilosortThread(command, str(sorting_script_path), conda_env)
    except Exception as exc:
        parent.setEnabled(True)
        progress_dialog.close()
        show_error(parent, "错误", f"无法启动 Kilosort 线程：\n{exc}")
        return False

    parent._kilosort_thread = thread
    parent._progress_dialog = progress_dialog

    # 取消按钮：协作停止 Kilosort（先断开内部默认隐藏，添加二次确认）
    try:
        progress_dialog.cancel_btn.clicked.disconnect(progress_dialog._on_cancel)
    except Exception:
        pass
    try:
        progress_dialog.close_btn.clicked.disconnect(progress_dialog._on_close_clicked)
    except Exception:
        pass

    def _on_cancel_kilosort():
        # 使用项目统一的现代化确认弹窗，并将父对象设为进度弹窗，
        # 确保它能稳定堆叠在置顶的进度弹窗之上（原生 QMessageBox 会被遮挡）。
        if not ask_yes_no(
            progress_dialog,
            title="确认终止",
            message="确定要终止 Kilosort 吗？\n未保存的进度将丢失。",
            yes_text="终止",
            no_text="取消",
        ):
            return
        # 禁用按钮防止重复点击，保持进度条可见以提示“正在终止”
        if hasattr(progress_dialog, "cancel_btn") and progress_dialog.cancel_btn is not None:
            progress_dialog.cancel_btn.setEnabled(False)
        if hasattr(progress_dialog, "close_btn") and progress_dialog.close_btn is not None:
            progress_dialog.close_btn.setEnabled(False)
        if hasattr(progress_dialog, "setSubtitle"):
            progress_dialog.setSubtitle("正在终止 Kilosort，请稍候...")
        thread.stop()
        QApplication.processEvents()

    if hasattr(progress_dialog, "cancel_btn") and progress_dialog.cancel_btn is not None:
        progress_dialog.cancel_btn.clicked.connect(_on_cancel_kilosort)
    if hasattr(progress_dialog, "close_btn") and progress_dialog.close_btn is not None:
        progress_dialog.close_btn.clicked.connect(_on_cancel_kilosort)

    # 用于跟踪当前正在处理的子目录名
    current_sub_name = [display_name]

    if hasattr(parent, "_on_kilosort_progress"):
        thread.progress_signal.connect(parent._on_kilosort_progress, type=Qt.ConnectionType.QueuedConnection)
    else:
        # 使用默认进度处理
        def update_progress(text):
            # 只更新提示文字，不干预进度条数值（进度条由 update_progress_percent 独控）
            if "完成" in text or "finished" in text.lower() or "执行完成" in text:
                progress_dialog.setSubtitle("Kilosort 执行完成！")

                def show_complete_message():
                    progress_dialog.hide()
                    parent.setEnabled(True)
                    elapsed = getattr(thread, 'elapsed_seconds', 0)
                    minutes = int(elapsed // 60)
                    seconds = int(elapsed % 60)
                    if minutes > 0:
                        time_str = tr("{}分{}秒").format(minutes, seconds)
                    else:
                        time_str = tr("{}秒").format(seconds)
                    message = tr("尖峰分类算法运行成功！，共计{}").format(time_str)
                    success_dialog = SuccessDialog(parent, message=message)
                    success_dialog.show()
                QTimer.singleShot(1500, show_complete_message)

        thread.progress_signal.connect(update_progress, type=Qt.ConnectionType.QueuedConnection)

        # 串行模式才显示"正在处理：xxx"；并行模式固定显示总状态
        if not is_parallel:
            def update_current_sub(sub_name):
                current_sub_name[0] = sub_name
                progress_dialog.setSubtitle(f"正在处理：{sub_name}，请耐心等待...")

            thread.current_sub_signal.connect(update_current_sub, type=Qt.ConnectionType.QueuedConnection)

            def update_progress_percent(percent):
                if percent >= 0:
                    progress_dialog.setProgress(percent)
                    progress_dialog.setSubtitle(f"正在处理：{current_sub_name[0]}，请耐心等待... ({percent}%)")

            thread.progress_percent_signal.connect(update_progress_percent, type=Qt.ConnectionType.QueuedConnection)
        else:
            # 并行模式：总进度只更新总进度条，subtitle 保持"正在并行处理 X 个子实验..."
            def update_progress_percent_parallel(percent):
                if percent >= 0:
                    progress_dialog.setProgress(percent)

            thread.progress_percent_signal.connect(update_progress_percent_parallel, type=Qt.ConnectionType.QueuedConnection)

            def update_sub_progress(sub_name, percent):
                progress_dialog.update_sub_progress(sub_name, percent)

            thread.sub_progress_signal.connect(update_sub_progress, type=Qt.ConnectionType.QueuedConnection)

    if hasattr(parent, "_on_kilosort_output"):
        thread.output_signal.connect(parent._on_kilosort_output, type=Qt.ConnectionType.QueuedConnection)

    if hasattr(parent, "_on_kilosort_finished"):
        thread.finished_signal.connect(parent._on_kilosort_finished, type=Qt.ConnectionType.QueuedConnection)
    else:
        thread.finished_signal.connect(
            lambda code, message: _default_finish_handler(parent, progress_dialog, code, message),
            type=Qt.ConnectionType.QueuedConnection,
        )

    thread.start()
    return True


def _default_finish_handler(parent, progress_dialog, returncode: int, error_message: str):
    if returncode == -1 and error_message == "任务已终止":
        progress_dialog.hide()
        parent.setEnabled(True)
        show_warning(parent, "已终止", "Kilosort 已被终止。")
        return
    if returncode != 0:
        progress_dialog.hide()
        parent.setEnabled(True)
        error_msg = f"分类失败（返回码：{returncode}）"
        if error_message:
            error_msg += f"\n\n{error_message}"
        show_error(parent, "错误", error_msg)
