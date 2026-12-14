"""统一的后台任务 Worker 基类。

为 GUI 工作流和批量处理提供：
- 统一的信号（日志、进度、状态、完成）
- 协作式停止标志
- 子进程终止 / 等待 / kill 兜底
- 半成品输出清理
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import QThread, Signal

from util.stop_flag import StopFlag
from util.env_utils import build_child_env


class BaseTaskWorker(QThread):
    """不依赖子进程的后台任务基类（如直接调用 Python 函数）。"""

    # (level, message)
    log_signal = Signal(str, str)
    progress_signal = Signal(str)
    progress_percent_signal = Signal(int)
    status_signal = Signal(str)
    # (success, message)
    finished_signal = Signal(bool, str)

    def __init__(self, task_name: str, log_file: Optional[Path] = None):
        super().__init__()
        self.task_name = task_name
        self.log_file = log_file
        self._stop_event = threading.Event()
        self._start_time: Optional[float] = None
        self._current_outputs: list[Path] = []

    def emit_log(self, level: str, message: str) -> None:
        self.log_signal.emit(level, message)

    def emit_progress(self, message: str) -> None:
        self.progress_signal.emit(message)

    def emit_percent(self, percent: int) -> None:
        self.progress_percent_signal.emit(percent)

    def emit_status(self, status: str) -> None:
        self.status_signal.emit(status)

    def is_stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def request_stop(self) -> None:
        """请求停止（协作式）。"""
        self._stop_event.set()
        self.emit_status("cancelling")
        self.emit_log("status", f"[{self.task_name}] 收到停止请求...")

    def stop(self, timeout: float = 5.0) -> None:
        """默认的停止入口；子类可覆盖。"""
        self.request_stop()

    def register_output(self, path: Optional[Path]) -> None:
        """注册一个正在写入的输出路径，取消时会被清理。"""
        if path and path not in self._current_outputs:
            self._current_outputs.append(path)

    def unregister_output(self, path: Optional[Path]) -> None:
        if path and path in self._current_outputs:
            self._current_outputs.remove(path)

    def cleanup_outputs(self) -> None:
        cleanup_partial_outputs(self._current_outputs)
        self._current_outputs.clear()

    def _format_elapsed(self) -> str:
        if self._start_time is None:
            return "共00分00秒"
        elapsed = int(time.time() - self._start_time)
        minutes = elapsed // 60
        seconds = elapsed % 60
        return f"共{minutes:02d}分{seconds:02d}秒"

    def run(self) -> None:
        """子类必须实现。"""
        raise NotImplementedError


class BaseSubprocessWorker(BaseTaskWorker):
    """通过 subprocess.Popen 启动外部脚本的后台任务基类。"""

    def __init__(
        self,
        task_name: str,
        command: list[str],
        log_file: Optional[Path] = None,
        stop_flag_file: Optional[Path] = None,
        cwd: Optional[Path] = None,
    ):
        super().__init__(task_name, log_file)
        self.command = command
        self.stop_flag_file = stop_flag_file
        self.cwd = cwd
        self.process: Optional[subprocess.Popen[str]] = None

    def _build_env(self) -> dict[str, str]:
        """构建子进程环境变量（详见 util.env_utils.build_child_env）。"""
        env = build_child_env()

        if self.stop_flag_file:
            env["BOC_STOP_FLAG_FILE"] = str(self.stop_flag_file)
        return env

    def _popen_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            # 跟随子进程实际输出编码：Windows 子进程为 GBK，Linux/macOS 为 UTF-8；
            # errors=replace 防止个别异常字节（如 C 扩展/conda 原始输出）中断读取
            "encoding": "gbk" if sys.platform == "win32" else "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "universal_newlines": True,
            "env": self._build_env(),
        }
        if sys.platform == "win32":
            try:
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            except AttributeError:
                pass
        return kwargs

    def _parse_output_line(self, line: str) -> None:
        """解析子进程输出；子类可覆盖或扩展。"""
        text = line.rstrip()
        if not text:
            return

        # 按标记分级
        lower = text.lower()
        if lower.startswith("[error]") or "traceback" in lower:
            self.emit_log("error", text)
        elif lower.startswith("[warn]"):
            self.emit_log("warn", text)
        elif lower.startswith("[status]"):
            self.emit_log("status", text)
            # 同时触发进度信号
            msg = text[8:].strip() if len(text) > 8 else text
            self.emit_progress(msg)
        elif lower.startswith("[info]"):
            self.emit_log("info", text)
        else:
            self.emit_log("info", text)

        # 解析 [PROGRESS]
        import re

        m = re.search(r"\[PROGRESS\]\s*(\d+)%", text, re.IGNORECASE)
        if m:
            try:
                self.emit_percent(int(m.group(1)))
            except ValueError:
                pass

    def run(self) -> None:
        self._start_time = time.time()
        self.emit_status("running")
        self.emit_log("status", f"[{self.task_name}] 启动子进程...")
        self.emit_log("info", f"命令：{' '.join(str(x) for x in self.command)}")

        try:
            self.process = subprocess.Popen(
                self.command,
                cwd=str(self.cwd) if self.cwd else None,
                **self._popen_kwargs(),
            )
        except FileNotFoundError as exc:
            self.emit_log("error", f"无法找到命令：{exc}")
            self.emit_status("error")
            self.finished_signal.emit(False, f"无法启动子进程：{exc}")
            return
        except Exception as exc:
            self.emit_log("error", f"启动子进程失败：{exc}")
            self.emit_status("error")
            self.finished_signal.emit(False, f"启动子进程失败：{exc}")
            return

        try:
            if self.process.stdout:
                for line in self.process.stdout:
                    if self.is_stop_requested():
                        self.emit_log("status", f"[{self.task_name}] 检测到停止请求，结束读取...")
                        break
                    self._parse_output_line(line)
        except Exception as exc:
            self.emit_log("error", f"读取子进程输出时出错：{exc}")

        # 给 scancel 与本地清理留出更多时间（原 5s 偏紧，易导致 SIGKILL 兜底）
        returncode = self._wait_and_kill(timeout=15.0)

        if self.is_stop_requested():
            self.emit_status("cancelled")
            self.emit_log("status", f"[{self.task_name}] 已取消。{self._format_elapsed()}")
            self.cleanup_outputs()
            self.finished_signal.emit(False, f"任务已取消。{self._format_elapsed()}")
            return

        if returncode == 0:
            self.emit_status("completed")
            self.emit_log("status", f"[{self.task_name}] 完成。{self._format_elapsed()}")
            self.finished_signal.emit(True, f"完成。{self._format_elapsed()}")
        else:
            self.emit_status("error")
            self.emit_log("error", f"[{self.task_name}] 失败，返回码：{returncode}")
            self.finished_signal.emit(False, f"运行失败，返回码：{returncode}")

    def _wait_and_kill(self, timeout: float = 15.0) -> int:
        """等待子进程结束，若未结束则先 terminate 再 kill。

        默认 15s：停止时需给 Slurm 作业取消与本地清理留出足够时间，
        避免过早 SIGKILL 导致远端任务/子进程残留。
        """
        if self.process is None:
            return -1

        if self.is_stop_requested() and self.process.poll() is None:
            try:
                self.process.terminate()
            except Exception:
                pass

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

    def stop(self, timeout: float = 5.0) -> None:
        """请求停止任务：设置协作标志、通知子进程并立即返回，不阻塞 GUI。

        实际的进程等待/清理由 run() 中的 _wait_and_kill() 在工作线程里完成。
        """
        self.request_stop()

        # 1. 通知子进程协作退出
        if self.stop_flag_file:
            StopFlag(self.stop_flag_file).set()

        # 2. 请求子进程终止（不等待，避免阻塞 GUI 主线程）
        if self.process and self.process.poll() is None:
            try:
                self.process.terminate()
            except Exception as exc:
                self.emit_log("error", f"终止子进程时出错：{exc}")


class CancelledError(Exception):
    """任务被取消时抛出的异常。"""

    pass


def check_cancelled(stop_flag: Optional[StopFlag] = None) -> None:
    """在子进程/函数的长循环中调用，检测到取消时抛出 CancelledError。"""
    if stop_flag and stop_flag.is_set():
        raise CancelledError("任务被取消")


def cleanup_partial_outputs(paths: list[Path]) -> None:
    """删除未完成的输出文件/目录。"""
    for p in paths:
        if p and p.exists():
            try:
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
            except Exception as e:
                print(f"[WARN] 清理半成品失败 {p}: {e}", flush=True)


def format_elapsed(start_time: Optional[float]) -> str:
    if start_time is None:
        return "共00分00秒"
    elapsed = int(time.time() - start_time)
    minutes = elapsed // 60
    seconds = elapsed % 60
    return f"共{minutes:02d}分{seconds:02d}秒"
