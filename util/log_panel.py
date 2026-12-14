"""统一的日志面板与日志处理器。"""

from __future__ import annotations

import os
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QPushButton, QTextEdit, QVBoxLayout, QWidget
from util.i18n import tr

_HAS_CJK = re.compile(r'[一-鿿]')


class LogPanel(QWidget):
    """只读日志面板，支持按级别着色、自动滚动、清屏、保存。"""

    # 文本颜色映射
    LEVEL_COLORS = {
        "debug": "#6b7280",
        "info": "#1f2937",
        "status": "#2563eb",
        "warn": "#d97706",
        "warning": "#d97706",
        "error": "#dc2626",
        "fatal": "#991b1b",
    }

    hide_requested = Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None, max_blocks: int = 5000):
        super().__init__(parent)
        self._max_blocks = max_blocks
        self._log_file: Optional[Path] = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # 工具栏
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(4, 0, 4, 0)
        toolbar.setSpacing(8)

        self.title_label = QtWidgets.QLabel("运行日志")
        self.title_label.setStyleSheet("font-weight: bold; color: #1a2035;")
        toolbar.addWidget(self.title_label)
        toolbar.addStretch()

        self.auto_scroll_btn = QPushButton("自动滚动")
        self.auto_scroll_btn.setCheckable(True)
        self.auto_scroll_btn.setChecked(True)
        self.auto_scroll_btn.setFixedHeight(24)
        self.auto_scroll_btn.toggled.connect(self._update_auto_scroll_style)
        toolbar.addWidget(self.auto_scroll_btn)

        clear_btn = QPushButton("清屏")
        clear_btn.setFixedHeight(24)
        clear_btn.setStyleSheet(self._tool_btn_style())
        clear_btn.clicked.connect(self.clear)
        toolbar.addWidget(clear_btn)

        save_btn = QPushButton("保存")
        save_btn.setFixedHeight(24)
        save_btn.setStyleSheet(self._tool_btn_style())
        save_btn.clicked.connect(self.save_to_file)
        toolbar.addWidget(save_btn)

        hide_btn = QPushButton("隐藏")
        hide_btn.setFixedHeight(24)
        hide_btn.setStyleSheet(self._tool_btn_style())
        hide_btn.clicked.connect(self.hide_requested.emit)
        toolbar.addWidget(hide_btn)

        layout.addLayout(toolbar)

        # 日志文本区
        self.text_edit = QTextEdit(self)
        self.text_edit.setReadOnly(True)
        self.text_edit.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.text_edit.document().setMaximumBlockCount(self._max_blocks)
        self.text_edit.setStyleSheet(
            """
            QTextEdit {
                background-color: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 6px;
                font-family: "SF Mono", "Consolas", "Monaco", monospace;
                font-size: 9pt;
                color: #1f2937;
                padding: 6px;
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
            QScrollBar::handle:horizontal:hover {
                background: #a1a1a1;
            }
            QScrollBar::add-line:horizontal,
            QScrollBar::sub-line:horizontal {
                width: 0px;
            }
            QScrollBar::add-page:horizontal,
            QScrollBar::sub-page:horizontal {
                background: none;
            }
        """
        )
        layout.addWidget(self.text_edit, 1)

        # 初始化一次样式，确保与默认勾选状态一致
        self._update_auto_scroll_style(True)

    @staticmethod
    def _tool_btn_style() -> str:
        return """
            QPushButton {
                background-color: #f3f4f6;
                color: #374151;
                border: 1px solid #e5e7eb;
                border-radius: 4px;
                font-size: 9pt;
                padding: 0 10px;
            }
            QPushButton:hover { background-color: #e5e7eb; }
        """

    def _update_auto_scroll_style(self, checked: bool) -> None:
        """根据勾选状态切换自动滚动按钮的颜色。"""
        if checked:
            style = """
                QPushButton {
                    background-color: #22c55e;
                    color: #ffffff;
                    border: 1px solid #22c55e;
                    border-radius: 4px;
                    font-size: 9pt;
                    padding: 0 10px;
                }
                QPushButton:hover { background-color: #16a34a; }
            """
        else:
            style = self._tool_btn_style()
        self.auto_scroll_btn.setStyleSheet(style)

    def _detect_level(self, text: str) -> str:
        """从文本前缀或 [LEVEL] 标记推断日志级别。"""
        lower = text.lower()
        # 优先匹配行首的 [LEVEL]
        m = re.match(r"^\[(debug|info|status|warn|warning|error|fatal)\]", lower)
        if m:
            return m.group(1)
        # 兜底：根据关键字判断
        if "error" in lower or "traceback" in lower or "exception" in lower:
            return "error"
        if "warn" in lower:
            return "warn"
        if "[status]" in lower:
            return "status"
        return "info"

    def append(self, text: str, level: Optional[str] = None) -> None:
        """追加一行日志。"""
        if level is None:
            level = self._detect_level(text)
        # 英文界面下，显示时把词典收录的中文日志行翻译为英文（不影响写文件与解析）
        if _HAS_CJK.search(text):
            text = tr(text)
        color = self.LEVEL_COLORS.get(level, self.LEVEL_COLORS["info"])

        # 给没有前缀的行自动加上时间戳
        display_text = text
        if not re.match(r"^\d{4}-\d{2}-\d{2}", display_text):
            display_text = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  {display_text}"

        html = f'<span style="color:{color};">{self._escape_html(display_text)}</span>'
        self.text_edit.append(html)

        if self.auto_scroll_btn.isChecked():
            scrollbar = self.text_edit.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def append_lines(self, lines: list[str]) -> None:
        for line in lines:
            self.append(line)

    def clear(self) -> None:
        self.text_edit.clear()

    def set_log_file(self, path: Optional[str | os.PathLike]) -> None:
        self._log_file = Path(path) if path else None
        if self._log_file:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)

    def save_to_file(self) -> None:
        default_name = f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        path, _ = QFileDialog.getSaveFileName(
            self, tr("保存日志"), str(Path.home() / default_name), tr("Text Files (*.txt);;All Files (*.*)")
        )
        if path:
            try:
                Path(path).write_text(self.text_edit.toPlainText(), encoding="utf-8")
            except Exception as e:
                self.append(f"[ERROR] 保存日志失败：{e}", level="error")

    @staticmethod
    def _escape_html(text: str) -> str:
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )


class LogHandler(QObject):
    """把 worker 的日志信号同时写入文件和刷新到面板。

    文件写入通过后台线程异步执行，避免日志文件所在磁盘（如 NFS）慢 I/O
    阻塞 GUI 线程。
    """

    def __init__(
        self,
        panel: LogPanel,
        log_file: Optional[Path] = None,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self.panel = panel
        self.log_file = log_file
        self._queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._writer_thread: Optional[threading.Thread] = None
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._writer_thread.start()

    def _writer_loop(self) -> None:
        """后台线程：从队列取出日志行并写入文件。"""
        try:
            with open(self.log_file, "a", encoding="utf-8", buffering=1) as f:
                while not self._stop_event.is_set() or not self._queue.empty():
                    try:
                        ts, level, message = self._queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    try:
                        f.write(f"[{ts}] [{level.upper()}] {message}\n")
                    except Exception:
                        pass
        except Exception:
            pass

    @Slot(str, str)
    def handle(self, level: str, message: str) -> None:
        self.panel.append(message, level=level)
        if self.log_file:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._queue.put((ts, level, message))

    @Slot(str)
    def handle_raw(self, message: str) -> None:
        """兼容只发送原始字符串的信号（如旧的 output_signal）。"""
        level = self.panel._detect_level(message)
        self.handle(level, message)

    def close(self) -> None:
        self._stop_event.set()
        if self._writer_thread:
            self._writer_thread.join(timeout=2.0)
            self._writer_thread = None

    def __del__(self):
        self.close()
