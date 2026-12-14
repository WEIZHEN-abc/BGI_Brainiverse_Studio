"""批量任务监控面板：任务列表 + 操作按钮 + 日志显示。"""

from __future__ import annotations

import os
import queue
import threading
import time
import datetime
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Signal, Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from util.log_panel import LogPanel
from util.i18n import tr
from Startwindow.batch_process.batch_worker import BatchSubprocessWorker
from workline.tab3_data_kilosort.run_sorting_cli import ask_yes_no


@dataclass
class _TaskRow:
    worker: BatchSubprocessWorker
    task_type: str
    config_path: str
    task_id: str
    start_time: float = field(default_factory=time.time)
    status: str = "pending"
    progress: int = 0
    elapsed: str = "00:00"
    slurm_job_id: str = ""
    log_file: Optional[Path] = None
    log_lines: list[tuple[str, str]] = field(default_factory=list)


class BatchTaskMonitor(QWidget):
    """批量任务列表与日志面板。"""

    task_finished_signal = Signal(str, bool, str)  # task_id, success, message

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._tasks: dict[str, _TaskRow] = {}
        self._current_task_id: Optional[str] = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_elapsed)
        self._timer.start(1000)

        # 后台日志写线程：避免慢文件系统阻塞 GUI
        self._log_queue: queue.Queue = queue.Queue()
        self._log_writer_stop = threading.Event()
        self._log_writer_thread = threading.Thread(target=self._log_writer_loop, daemon=True)
        self._log_writer_thread.start()

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._splitter = QSplitter(Qt.Orientation.Vertical)
        self._splitter.setHandleWidth(8)
        self._splitter.setOpaqueResize(True)
        self._splitter.setStyleSheet("""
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

        # 上半：任务列表 + 工具栏
        top = QWidget()
        top.setMinimumHeight(120)
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(12, 12, 12, 8)
        top_layout.setSpacing(8)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        title = QLabel("任务列表")
        title.setStyleSheet("font-weight: bold; color: #1a2035; font-size: 11pt;")
        toolbar.addWidget(title)
        toolbar.addStretch()

        self._follow_logs_cb = QCheckBox("跟随当前任务")
        self._follow_logs_cb.setChecked(True)
        self._follow_logs_cb.setStyleSheet("font-size: 9pt; color: #4a5568;")
        toolbar.addWidget(self._follow_logs_cb)

        self._show_log_btn = QPushButton("显示日志")
        self._show_log_btn.setFixedHeight(28)
        self._show_log_btn.setStyleSheet(self._tool_btn_style())
        self._show_log_btn.clicked.connect(self._show_log_panel)
        self._show_log_btn.setVisible(False)
        toolbar.addWidget(self._show_log_btn)

        self.stop_all_btn = QPushButton("全部终止")
        self.stop_all_btn.setFixedHeight(28)
        self.stop_all_btn.setStyleSheet(self._tool_btn_style("#dc2626", "#b91c1c"))
        self.stop_all_btn.clicked.connect(self.stop_all_tasks)
        toolbar.addWidget(self.stop_all_btn)

        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.setFixedHeight(28)
        self.refresh_btn.setStyleSheet(self._tool_btn_style())
        self.refresh_btn.clicked.connect(self._refresh_table)
        toolbar.addWidget(self.refresh_btn)

        self.open_log_dir_btn = QPushButton("打开日志目录")
        self.open_log_dir_btn.setFixedHeight(28)
        self.open_log_dir_btn.setStyleSheet(self._tool_btn_style())
        self.open_log_dir_btn.clicked.connect(self._open_log_dir)
        toolbar.addWidget(self.open_log_dir_btn)

        top_layout.addLayout(toolbar)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["类型", "配置文件", "状态", "进度", "耗时", "Job ID", "操作"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setStyleSheet(
            """
            QTableWidget {
                background-color: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 6px;
                gridline-color: #e2e8f0;
            }
            QHeaderView::section {
                background-color: #f7fafc;
                color: #4a5568;
                padding: 6px;
                border: 1px solid #e2e8f0;
                font-weight: 600;
            }
            QTableWidget::item:selected {
                background-color: #e6fffa;
                color: #1a2035;
            }
        """
        )
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        top_layout.addWidget(self.table, 1)
        self._splitter.addWidget(top)

        # 下半：日志面板
        self.log_panel = LogPanel(self)
        self.log_panel.title_label.setText("任务日志（请选择上方任务）")
        self.log_panel.setMinimumHeight(120)
        self._splitter.addWidget(self.log_panel)
        self._splitter.setSizes([260, 240])
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 0)
        self.log_panel.hide_requested.connect(self._hide_log_panel)

        layout.addWidget(self._splitter)

    def _hide_log_panel(self) -> None:
        """隐藏底部日志面板，并显示工具栏恢复按钮。"""
        self._last_log_sizes = self._splitter.sizes()
        self.log_panel.setVisible(False)
        self._show_log_btn.setVisible(True)

    def _show_log_panel(self) -> None:
        """恢复显示底部日志面板。"""
        self.log_panel.setVisible(True)
        self._show_log_btn.setVisible(False)
        if hasattr(self, "_last_log_sizes") and self._last_log_sizes:
            self._splitter.setSizes(self._last_log_sizes)
        else:
            self._splitter.setSizes([260, 240])

    def _log_writer_loop(self) -> None:
        """后台线程：异步把日志行写入各任务的日志文件。"""
        handles: dict[str, object] = {}
        try:
            while not self._log_writer_stop.is_set() or not self._log_queue.empty():
                try:
                    item = self._log_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                kind, task_id, level, message, ts = item

                if kind == "close":
                    h = handles.pop(task_id, None)
                    if h:
                        try:
                            h.close()
                        except Exception:
                            pass
                    continue

                if kind != "line":
                    continue

                row = self._tasks.get(task_id)
                if not row or not row.log_file:
                    continue

                h = handles.get(task_id)
                if h is None:
                    try:
                        row.log_file.parent.mkdir(parents=True, exist_ok=True)
                        h = open(row.log_file, "a", encoding="utf-8", buffering=1)
                        handles[task_id] = h
                    except Exception:
                        continue

                try:
                    h.write(f"[{ts}] [{level.upper()}] {message}\n")
                except Exception:
                    pass
        finally:
            for h in handles.values():
                try:
                    h.close()
                except Exception:
                    pass

    @staticmethod
    def _tool_btn_style(color: Optional[str] = None, hover: Optional[str] = None) -> str:
        bg = color or "#252b3b"
        hov = hover or "#19c5ab"
        return f"""
            QPushButton {{
                background-color: {bg};
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 9pt;
                padding: 0 12px;
            }}
            QPushButton:hover {{ background-color: {hov}; }}
        """

    def start_task(
        self,
        script_type: str,
        config_path: str,
        task_name: str,
        log_file: Optional[Path] = None,
        extra_cli_args: Optional[list] = None,
    ) -> str:
        """启动一个批量任务并返回 task_id。"""
        task_id = str(uuid.uuid4())[:8]

        # 停止标志文件
        stop_flag_file = Path(config_path).parent / ".logs" / f"{script_type}_{task_id}.stop"
        stop_flag_file.parent.mkdir(parents=True, exist_ok=True)

        worker = BatchSubprocessWorker(
            task_name=task_name,
            script_type=script_type,
            config_path=config_path,
            log_file=log_file,
            stop_flag_file=stop_flag_file,
            extra_cli_args=extra_cli_args,
        )

        row = _TaskRow(
            worker=worker,
            task_type=script_type,
            config_path=config_path,
            task_id=task_id,
            log_file=log_file,
        )
        self._tasks[task_id] = row

        worker.log_signal.connect(self._make_log_handler(task_id))
        worker.progress_signal.connect(self._make_progress_handler(task_id))
        worker.progress_percent_signal.connect(self._make_percent_handler(task_id))
        worker.status_signal.connect(self._make_status_handler(task_id))
        worker.finished_signal.connect(self._make_finished_handler(task_id))
        worker.job_info_signal.connect(self._make_job_info_handler(task_id))
        worker.slurm_cancel_result_signal.connect(self._make_slurm_cancel_handler(task_id))

        self._add_table_row(row)
        if self._follow_logs_cb.isChecked():
            self.table.selectRow(getattr(row, "_row_index", self.table.rowCount() - 1))
        worker.start()
        return task_id

    def _make_log_handler(self, task_id: str):
        def handler(level: str, message: str):
            row = self._tasks.get(task_id)
            if not row:
                return
            row.log_lines.append((level, message))
            # 限制内存中保存的日志行数，避免长时间任务占用过多内存
            if len(row.log_lines) > 5000:
                row.log_lines = row.log_lines[-5000:]

            if self._current_task_id == task_id:
                self.log_panel.append(message, level=level)

            if row.log_file:
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._log_queue.put(("line", task_id, level, message, ts))

        return handler

    def _make_progress_handler(self, task_id: str):
        def handler(message: str):
            self._update_status(task_id, "running")

        return handler

    def _make_percent_handler(self, task_id: str):
        def handler(percent: int):
            row = self._tasks.get(task_id)
            if row:
                row.progress = max(0, min(100, percent))
                self._update_table_row(row)

        return handler

    def _make_status_handler(self, task_id: str):
        def handler(status: str):
            self._update_status(task_id, status)

        return handler

    def _make_finished_handler(self, task_id: str):
        def handler(success: bool, message: str):
            row = self._tasks.get(task_id)
            if row:
                if success:
                    status = "completed"
                elif row.worker.is_stop_requested() or "取消" in message:
                    status = "cancelled"
                else:
                    status = "error"
                self._update_status(task_id, status)
                row.progress = 100 if success else row.progress
                self._update_table_row(row)

            # 通知后台写线程关闭该任务的文件句柄
            self._log_queue.put(("close", task_id, None, None, None))

            self.task_finished_signal.emit(task_id, success, message)

        return handler

    def _make_job_info_handler(self, task_id: str):
        def handler(job_id: str, n_tasks: str, log_dir: str):
            row = self._tasks.get(task_id)
            if row:
                row.slurm_job_id = job_id
                self._update_table_row(row)

        return handler

    def _make_slurm_cancel_handler(self, task_id: str):
        """Slurm 取消结果回调：成功则仅刷新界面；失败则弹窗提示手动 scancel。"""

        def handler(success: bool, job_id: str):
            row = self._tasks.get(task_id)
            if row:
                self._update_table_row(row)
            if not success:
                QMessageBox.warning(
                    self,
                    tr("Slurm 作业取消未确认"),
                    tr("未能确认 Slurm 作业 {} 已被取消。\n\n"
                       "计算节点上可能仍有残留任务，请登录集群手动执行：\n\n"
                       "    scancel {}\n\n"
                       "并用 squeue -j {} 确认作业已消失，避免节点被 drain。").format(job_id, job_id, job_id),
                )

        return handler

    def _update_status(self, task_id: str, status: str) -> None:
        row = self._tasks.get(task_id)
        if not row:
            return
        row.status = status
        self._update_table_row(row)

    def _add_table_row(self, row: _TaskRow) -> None:
        idx = self.table.rowCount()
        self.table.insertRow(idx)

        self.table.setItem(idx, 0, QTableWidgetItem(self._type_label(row.task_type)))
        self.table.setItem(idx, 1, QTableWidgetItem(Path(row.config_path).name))
        self.table.setItem(idx, 2, QTableWidgetItem(self._status_label(row.status)))

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(row.progress)
        bar.setTextVisible(True)
        bar.setFixedHeight(16)
        bar.setStyleSheet(
            """
            QProgressBar { background-color: #e2e8f0; border-radius: 3px; text-align: center; font-size: 8pt; }
            QProgressBar::chunk { background-color: #19c5ab; border-radius: 3px; }
        """
        )
        self.table.setCellWidget(idx, 3, bar)

        self.table.setItem(idx, 4, QTableWidgetItem(row.elapsed))
        self.table.setItem(idx, 5, QTableWidgetItem(row.slurm_job_id))

        stop_btn = QPushButton("终止")
        stop_btn.setFixedHeight(24)
        stop_btn.setStyleSheet(self._tool_btn_style("#dc2626", "#b91c1c"))
        stop_btn.clicked.connect(lambda _checked, tid=row.task_id: self._confirm_stop(tid))
        self.table.setCellWidget(idx, 6, stop_btn)

        # 记录行索引，便于刷新
        row._row_index = idx  # type: ignore

    def _update_table_row(self, row: _TaskRow) -> None:
        idx = getattr(row, "_row_index", None)
        if idx is None or idx >= self.table.rowCount():
            return

        self.table.item(idx, 0).setText(self._type_label(row.task_type))
        self.table.item(idx, 2).setText(self._status_label(row.status))

        bar = self.table.cellWidget(idx, 3)
        if isinstance(bar, QProgressBar):
            bar.setValue(row.progress)

        self.table.item(idx, 4).setText(row.elapsed)
        self.table.item(idx, 5).setText(row.slurm_job_id)

        # 根据状态禁用/启用停止按钮，并在取消中给出明确反馈
        btn = self.table.cellWidget(idx, 6)
        if isinstance(btn, QPushButton):
            if row.status == "cancelling":
                btn.setEnabled(False)
                btn.setText(tr("终止中..."))
            else:
                btn.setEnabled(row.status in {"pending", "running"})
                btn.setText(tr("终止"))

    def _refresh_table(self) -> None:
        for row in self._tasks.values():
            self._update_table_row(row)

    def _refresh_elapsed(self) -> None:
        for row in self._tasks.values():
            if row.status in {"pending", "running", "cancelling"}:
                elapsed = int(time.time() - row.start_time)
                minutes = elapsed // 60
                seconds = elapsed % 60
                row.elapsed = f"{minutes:02d}:{seconds:02d}"
                self._update_table_row(row)

    def _on_selection_changed(self) -> None:
        selected = self.table.selectedItems()
        if not selected:
            return
        idx = selected[0].row()
        for row in self._tasks.values():
            if getattr(row, "_row_index", None) == idx:
                self._current_task_id = row.task_id
                self.log_panel.clear()
                self.log_panel.title_label.setText(
                    tr("任务日志：{} / {}").format(self._type_label(row.task_type), Path(row.config_path).name)
                )
                # 大量历史日志只显示最后部分，避免 GUI 卡顿
                lines = row.log_lines
                max_display = 2000
                if len(lines) > max_display:
                    self.log_panel.append(
                        f"[INFO] 日志较多，仅显示最后 {max_display} 行（共 {len(lines)} 行）",
                        level="info",
                    )
                    lines = lines[-max_display:]
                for level, msg in lines:
                    self.log_panel.append(msg, level=level)
                return

    def _confirm_stop(self, task_id: str) -> None:
        row = self._tasks.get(task_id)
        if not row or row.status not in {"pending", "running"}:
            return
        if ask_yes_no(
            self,
            title="确认终止",
            message=f"确定要终止任务 {self._type_label(row.task_type)} 吗？\n未保存的进度将丢失。",
            yes_text="终止",
            no_text="取消",
        ):
            self.stop_task(task_id)

    def stop_task(self, task_id: str) -> None:
        row = self._tasks.get(task_id)
        if not row or row.status not in {"pending", "running"}:
            return
        row.status = "cancelling"
        self._update_table_row(row)
        row.worker.stop()

    def stop_all_tasks(self) -> None:
        running = [r for r in self._tasks.values() if r.status in {"pending", "running"}]
        if not running:
            return
        if ask_yes_no(
            self,
            title="确认全部终止",
            message=f"确定要终止 {len(running)} 个运行中的任务吗？",
            yes_text="全部终止",
            no_text="取消",
        ):
            for row in running:
                self.stop_task(row.task_id)

    def has_running_tasks(self) -> bool:
        return any(r.status in {"pending", "running", "cancelling"} for r in self._tasks.values())

    def has_running_config(self, config_path: str) -> bool:
        """同一配置文件是否已有任务在运行/排队中（用于防止重复提交）。"""
        target = os.path.abspath(config_path)
        return any(
            r.status in {"pending", "running", "cancelling"}
            and os.path.abspath(r.config_path) == target
            for r in self._tasks.values()
        )

    def closeEvent(self, event) -> None:
        """关闭窗口前停止后台日志写线程。"""
        self._log_writer_stop.set()
        self._log_writer_thread.join(timeout=2.0)
        super().closeEvent(event)

    def _open_log_dir(self) -> None:
        if not self._tasks:
            return
        # 打开最近一个任务的日志目录
        row = list(self._tasks.values())[-1]
        log_dir = Path(row.config_path).parent / ".logs"
        if log_dir.exists():
            url = QtCore.QUrl.fromLocalFile(str(log_dir))
            QtGui.QDesktopServices.openUrl(url)

    @staticmethod
    def _type_label(script_type: str) -> str:
        return tr({
            "clip": "数据切片",
            "conversion": "数据转换",
            "artifact": "伪迹去除",
            "kilosort": "尖峰分类",
        }.get(script_type, script_type))

    @staticmethod
    def _status_label(status: str) -> str:
        return tr({
            "pending": "等待中",
            "running": "运行中",
            "cancelling": "终止中",
            "cancelled": "已取消",
            "completed": "已完成",
            "error": "失败",
        }.get(status, status))
