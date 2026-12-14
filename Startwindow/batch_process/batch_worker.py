"""批量处理统一 Worker。"""

from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Signal

from util.worker_base import BaseSubprocessWorker
from util.env_utils import resolve_conda_exe


class BatchSubprocessWorker(BaseSubprocessWorker):
    """用于批量数据切片/转换/伪迹去除/尖峰分类的子进程 Worker。"""

    job_info_signal = Signal(str, str, str)  # job_id, n_tasks, log_dir
    slurm_cancel_result_signal = Signal(bool, str)  # success, job_id

    SCRIPT_MAP = {
        "clip": "data_clip_order.py",
        "conversion": "data_conversion_all.py",
        "artifact": "data_artifact_removal_all.py",
        "kilosort": "data_kilosort_all.py",
    }

    CONDA_ENV = {
        "kilosort": "kilosort",
    }

    def __init__(
        self,
        task_name: str,
        script_type: str,
        config_path: str,
        log_file: Optional[Path] = None,
        stop_flag_file: Optional[Path] = None,
        extra_cli_args: Optional[list] = None,
    ):
        self.script_type = script_type
        self.config_path = config_path
        self.extra_cli_args = list(extra_cli_args) if extra_cli_args else []
        script_path = Path(__file__).parent / self.SCRIPT_MAP[script_type]

        command = self._build_command(script_path, config_path, stop_flag_file)

        # cwd：转换/分类在配置文件所在目录跑，切片/伪迹使用脚本目录
        if script_type in ("conversion", "kilosort"):
            cwd = Path(config_path).parent
        elif script_type == "clip":
            cwd = Path(__file__).parent
        else:
            cwd = None

        super().__init__(task_name, command, log_file=log_file, stop_flag_file=stop_flag_file, cwd=cwd)
        self.slurm_job_id: Optional[str] = None
        # 本次批跑可能提交多个 job array（按 GPU 资源组 g1/g2/g3 分组），
        # 全部记录下来，停止时逐个 scancel，避免只取消最后一个而漏掉其余作业。
        self.slurm_job_ids: list[str] = []
        self.slurm_log_dir: Optional[Path] = None
        self.slurm_n_tasks: Optional[str] = None
        self.gpu_shortage_message: Optional[str] = None

    def _build_command(self, script_path: Path, config_path: str, stop_flag_file: Optional[Path]) -> list[str]:
        command: list[str] = []
        if self.script_type == "kilosort":
            # 用绝对路径定位 conda（打包程序经图形界面启动时 PATH 可能不含 conda）
            command = [
                resolve_conda_exe() or "conda", "run", "-n", self.CONDA_ENV[self.script_type],
                "--no-capture-output", "python", "-u", str(script_path),
                "--config", str(config_path),
            ]
        else:
            if getattr(sys, "frozen", False):
                # PyInstaller 打包后 sys.executable 是 brainiverse.exe，
                # 不能再当 Python 解释器执行 .py（bootloader 会忽略脚本参数、
                # 直接再启动一个 GUI 实例）。改用入口内置的批处理 worker 模式：
                # brainiverse.exe --batch-worker <script.py> [--config ...]
                command = [
                    sys.executable,
                    "--batch-worker",
                    str(script_path),
                    "--config",
                    str(config_path),
                ]
            else:
                command = [sys.executable, str(script_path), "--config", str(config_path)]

        if stop_flag_file:
            command.extend(["--stop-flag-file", str(stop_flag_file)])
        if self.extra_cli_args:
            command.extend(self.extra_cli_args)
        return command

    def _parse_output_line(self, line: str) -> None:
        text = line.rstrip()
        if not text:
            return

        # 解析 Slurm 提交信息
        m = re.search(
            r"\[SLURM\]\s*job_id=(\S+)\s+n_tasks=(\d+)\s+log_dir=(\S+)",
            text,
            re.IGNORECASE,
        )
        if m:
            self.slurm_job_id = m.group(1)
            if self.slurm_job_id not in self.slurm_job_ids:
                self.slurm_job_ids.append(self.slurm_job_id)
            self.slurm_n_tasks = m.group(2)
            self.slurm_log_dir = Path(m.group(3))
            self.job_info_signal.emit(self.slurm_job_id, self.slurm_n_tasks, str(self.slurm_log_dir))
            self.emit_log("status", f"Slurm job {self.slurm_job_id} 已提交（{self.slurm_n_tasks} tasks）")
            return

        # 捕获 GPU 资源不足错误
        if self.gpu_shortage_message is None and re.search(r"\[ERROR\].*GPU 资源不足", text, re.IGNORECASE):
            self.gpu_shortage_message = text.strip()

        super()._parse_output_line(line)

    def stop(self, timeout: float = 5.0) -> None:
        """请求停止任务，立即返回，不阻塞 GUI 主线程。

        关键修复：Slurm 作业的 scancel + 等待结束在一个**非守护**后台线程中执行，
        确保即使本地监控进程被终止 / 用户随后关闭应用，scancel 也已可靠发出并尽量
        等到作业进入 terminal 状态，避免计算节点因 "Kill task failed" 被 drain。
        """
        # 取消本次批跑提交的全部 job array（可能多个，见 slurm_job_ids）。
        job_ids = self.slurm_job_ids if self.slurm_job_ids else (
            [self.slurm_job_id] if self.slurm_job_id else []
        )
        for job_id in job_ids:
            self._start_slurm_cancel_thread(job_id)
        # 终止本地监控进程 / 设置协作停止标志（不阻塞 GUI）
        super().stop(timeout=timeout)

    def _start_slurm_cancel_thread(self, job_id: str) -> None:
        """后台可靠取消 Slurm 作业并等待其结束（仅用于确认与日志）。"""

        self.emit_log("status", f"正在取消 Slurm 作业 {job_id} ...")

        def _cancel_and_wait() -> None:
            success = False
            try:
                from Startwindow.batch_process import slurm_scheduler

                success = slurm_scheduler.cancel_slurm_job_and_wait(job_id, timeout=30)
                if success:
                    self.emit_log("status", f"Slurm job {job_id} 已取消并结束")
                else:
                    self.emit_log(
                        "error",
                        f"未能在超时内确认 Slurm job {job_id} 结束，"
                        f"请检查 squeue 或手动执行：scancel {job_id}",
                    )
            except Exception as e:
                self.emit_log(
                    "error",
                    f"取消 Slurm job {job_id} 失败：{e}，请手动执行：scancel {job_id}",
                )
            finally:
                self.slurm_cancel_result_signal.emit(success, job_id)

        # 非守护线程：保证 scancel 发出并尽量等到确认，避免应用退出时线程被提前销毁。
        t = threading.Thread(target=_cancel_and_wait, name=f"slurm-cancel-{job_id}", daemon=False)
        t.start()
