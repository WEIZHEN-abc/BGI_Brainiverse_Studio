#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 运行环境：应在支持 Kilosort4 的 Python 环境中运行。
# 为便于 PyInstaller 打包发布，脚本不再自动切换 conda 环境。

"""
run_kilosort_tmpfs.py

批处理：按照 kilosort_order.txt 中的顺序批量运行 Kilosort
"""

from __future__ import annotations
import datetime
import os
import sys
import time
import json
import multiprocessing
import shutil
import subprocess
import re
import logging
import inspect
import threading
import traceback
import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import slurm_scheduler
except ImportError:
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import slurm_scheduler

DEFAULT_ORDER_FILE = "kilosort_order.txt"
import numpy as np

_RUN_KILOSORT_FN = None
_RUN_KILOSORT_ACCEPTS_BAD_CHANNELS: bool | None = None
_RUN_KILOSORT_ACCEPTS_PROGRESS_BAR: bool | None = None


def _process_pool_kwargs(max_workers: int) -> dict:
    """ProcessPoolExecutor 参数；max_tasks_per_child 仅 Python 3.11+ 支持。"""
    kw = {"max_workers": max_workers}
    if sys.version_info >= (3, 11):
        kw["max_tasks_per_child"] = 1
    return kw


def _is_stop_requested() -> bool:
    """检查是否设置了停止标志文件。"""
    path = os.environ.get("BOC_STOP_FLAG_FILE")
    if not path:
        return False
    return Path(path).exists()


def _install_sigterm_handler() -> None:
    """注册 SIGTERM/SIGINT 处理器，把"收到终止信号"转换为"协作式停止"。

    Slurm 的 scancel 会向作业发送 SIGTERM；默认行为是立即终止进程，导致
    finally 中的 GPU 显存清理、ProcessPoolExecutor 子进程回收无法执行，进而
    触发计算节点 "Kill task failed" 被 drain。

    这里在收到信号时只做最轻量操作——触碰停止标志文件并打印日志；
    真正的退出由主循环的 _is_stop_requested() 检查点与 finally 块接管。
    由于同一作业的父子进程共享同一个 BOC_STOP_FLAG_FILE（经 sbatch 环境继承），
    触碰该文件即可让整个进程树在下一个检查点协作退出。
    """
    import signal as _signal

    def _handle(signum, frame):  # noqa: ARG001 - 信号处理器签名固定
        flag = os.environ.get("BOC_STOP_FLAG_FILE")
        if flag:
            try:
                Path(flag).touch()
            except Exception:
                pass
        print("[STATUS] 收到终止信号(SIGTERM/SIGINT)，已设置停止标志，正在安全退出...", flush=True)

    try:
        _signal.signal(_signal.SIGTERM, _handle)
        _signal.signal(_signal.SIGINT, _handle)
    except (ValueError, OSError):
        # 非主线程或不支持该信号的平台（如部分 Windows 环境）则忽略
        pass


def _cleanup_on_stop(path: Path) -> None:
    """取消时删除半成品输出目录或文件。"""
    if path and path.exists():
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            print(f"[INFO] 取消后已清理：{path}", flush=True)
        except Exception as e:
            print(f"[WARN] 清理失败 {path}: {e}", flush=True)


def get_kilosort_runner():
    """Lazy-load kilosort entry for better PyInstaller compatibility."""
    global _RUN_KILOSORT_FN, _RUN_KILOSORT_ACCEPTS_BAD_CHANNELS, _RUN_KILOSORT_ACCEPTS_PROGRESS_BAR

    if (_RUN_KILOSORT_FN is not None
            and _RUN_KILOSORT_ACCEPTS_BAD_CHANNELS is not None
            and _RUN_KILOSORT_ACCEPTS_PROGRESS_BAR is not None):
        return _RUN_KILOSORT_FN, _RUN_KILOSORT_ACCEPTS_BAD_CHANNELS, _RUN_KILOSORT_ACCEPTS_PROGRESS_BAR

    try:
        import importlib

        kilosort_mod = importlib.import_module("kilosort")
        run_kilosort_fn = getattr(kilosort_mod, "run_kilosort")
    except Exception as e:
        msg = "[ERROR] 未安装或未打包 kilosort4 依赖（kilosort）。"
        if getattr(sys, "frozen", False):
            msg += " 若使用 PyInstaller 打包，请加入 hidden-import: kilosort"
        else:
            msg += " 请先在当前环境安装：pip install kilosort"
        raise ImportError(msg) from e

    _RUN_KILOSORT_FN = run_kilosort_fn
    sig = inspect.signature(run_kilosort_fn)
    _RUN_KILOSORT_ACCEPTS_BAD_CHANNELS = "bad_channels" in sig.parameters
    _RUN_KILOSORT_ACCEPTS_PROGRESS_BAR = "progress_bar" in sig.parameters
    return _RUN_KILOSORT_FN, _RUN_KILOSORT_ACCEPTS_BAD_CHANNELS, _RUN_KILOSORT_ACCEPTS_PROGRESS_BAR


class _ProgressReporter:
    """Kilosort 进度报告器，输出 [STATUS] 和 [PROGRESS] 供 UI 解析。

    Kilosort 只在完成一定比例后才会调用 ``emit``，且同一百分比可能持续很久
    （尤其 nblocks=0 跳过 drift correction、前期批次整数百分比为 0 时）。
    因此额外启动一条守护线程，按固定间隔输出心跳状态，避免界面长期卡在 0%。
    """

    def __init__(self, label: str | None = None, heartbeat_interval: float = 5.0,
                 silent: bool = False, progress_callback=None):
        self.label = label
        self._heartbeat_interval = heartbeat_interval
        self._silent = silent
        self._progress_callback = progress_callback
        self._lock = threading.Lock()
        self._last_pct = -1
        self._last_emit_time = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        if (not silent or progress_callback is not None) and heartbeat_interval and heartbeat_interval > 0:
            self._thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._thread.start()

    def _format_status(self, pct: int, suffix: str = "") -> str:
        prefix = f"{self.label} " if self.label else ""
        return f"[STATUS] {prefix}排序进度 {pct}%{suffix}"

    def _emit(self, pct: int, suffix: str = ""):
        """原子地输出一条状态/进度行。"""
        if self._silent:
            return
        print(self._format_status(pct, suffix), flush=True)
        print(f"[PROGRESS] {pct}%", flush=True)

    def _heartbeat_loop(self):
        """守护线程：当长时间没有新进度时，周期性刷新状态。"""
        while not self._stop_event.wait(self._heartbeat_interval):
            with self._lock:
                pct = self._last_pct
                last_time = self._last_emit_time
            now = time.time()
            # 只有确实已经 emit 过至少一次，且超过心跳周期没有变化时才刷心跳
            if pct >= 0 and (now - last_time) >= self._heartbeat_interval:
                if self._progress_callback is not None:
                    self._progress_callback(pct)
                if not self._silent:
                    self._emit(pct, suffix=" (运行中...)")

    def emit(self, pct: int):
        """Kilosort 每完成一个批次都会调用此方法。"""
        if self._silent and self._progress_callback is None:
            return
        pct = int(pct)
        if pct < 0:
            return
        now = time.time()
        with self._lock:
            # 百分比未变且距上次 emit 不足 2 秒时跳过，避免刷屏
            if pct == self._last_pct and (now - self._last_emit_time) < 2.0:
                return
            self._last_pct = pct
            self._last_emit_time = now
        if self._progress_callback is not None:
            self._progress_callback(pct)
        if not self._silent:
            self._emit(pct)

    def close(self):
        """停止心跳线程。应在 Kilosort 调用结束后调用。"""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def _fix_params_dat_path(params_py: Path, target_dat_path: Path | str):
    """把 params.py 中的 dat_path 修正为真实数据路径（而非 tmpfs 临时路径）。"""
    if not params_py.exists() or not target_dat_path:
        return
    try:
        target = str(target_dat_path).replace("\\", "/")
        content = params_py.read_text(encoding="utf-8")
        # 匹配 dat_path = '...' / dat_path = "..." / dat_path = ['...']
        new_content, n = re.subn(
            r"(?m)^(\s*dat_path\s*=\s*)(?:\[[^\]]*\]|'[^']*'|\"[^\"]*\")",
            rf"\1'{target}'",
            content,
        )
        if n > 0 and new_content != content:
            params_py.write_text(new_content, encoding="utf-8")
            print(f"[INFO] 已修复 {params_py} 中的 dat_path 为：{target}", flush=True)
    except Exception as e:
        print(f"[WARN] 修复 {params_py} 中的 dat_path 失败：{e}", flush=True)


# ============================================================
# 0) CPU 并行优化（一次全局设置）
# ============================================================

def configure_cpu_threads():
    # 本地/GUI 总预算与 IO 密集型任务保持一致；Slurm 下使用分配的核心数
    env = os.environ.get("SLURM_CPUS_PER_TASK")
    if env:
        try:
            n = max(1, int(env))
        except ValueError:
            n = os.cpu_count() or 1
    else:
        n = max(1, (os.cpu_count() or 1) // 4)

    if n >= 96:
        t = 64
    elif n >= 64:
        t = 48
    elif n >= 32:
        t = 24
    else:
        t = max(1, n - 2)

    # 不超过总预算
    t = min(t, n)

    for k in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[k] = str(t)

    print(f"[CPU] cores={n}, threads={t}", flush=True)

# 启动时配置 CPU 线程
configure_cpu_threads()


# ============================================================
# 1) Kilosort 参数（原有配置）
# ============================================================

KILOSORT_CONFIG = {
    # ---------- 数据 / 硬件 ----------
    "sampling_rate": 20000.0,     # 采样率（Hz）
    "data_dtype": "float32",      # 数据类型
    "device": None,               # None=自动选择 GPU

    # ---------- 预处理 ----------
    "do_CAR": True,
    "invert_sign": False,

    # ---------- Kilosort 设置 ----------
    "settings": {
        'nt': 61,
        "batch_size": 40000,
        
        # === MEA 核心修改 ===
        'highpass_cutoff': 300,     # 你已设
        'nblocks': 0,
        'dmin': 100,
        'dminx': 100,
        'min_template_size': 40,
        'whitening_range': 16,      # 新增：避免全局过度白化
        
        # 检测阈值（先默认，Phy 后迭代）
        'Th_universal': 9,
        'Th_learned': 8,
        
        'nearest_chans': 8,
        'nearest_templates': 16,
        'templates_from_data': True,
        'n_pcs': 8,
        
        # 伪迹与范围（按需启用）
        # 'artifact_threshold': 50,   # 有刺激伪迹时取消注释
        'tmin': 0,
        'tmax': float('inf'),
        'duplicate_spike_ms': 0.25,
        'acg_threshold': 0.2,
        'ccg_threshold': 0.25,
    },

    # ---------- 运行控制 ----------
    "verbose_console": True,
    "verbose_log": True,
}

# GUI 批处理界面传入的 Kilosort 高级参数（main 解析后由 worker 重放）
_KILOSORT_OVERRIDES: Dict[str, Any] = {}


def _apply_kilosort_settings_overrides(overrides: Dict[str, Any] = None) -> None:
    """把 GUI 传入的 Kilosort 高级参数合并进全局 KILOSORT_CONFIG。

    ProcessPoolExecutor 在 spawn 启动方式下 worker 会重新 import 本模块，
    全局变量的修改不会继承，因此 overrides 需显式传给每个 worker 入口重放。
    """
    global _KILOSORT_OVERRIDES
    if not overrides:
        return
    if "do_CAR" in overrides:
        KILOSORT_CONFIG["do_CAR"] = bool(overrides["do_CAR"])
    for key, value in (overrides.get("settings") or {}).items():
        if value is None:
            continue  # 例如 artifact_threshold 留空 = 不启用
        KILOSORT_CONFIG["settings"][key] = value
    _KILOSORT_OVERRIDES = dict(overrides)


# ============================================================
# 2) 探针 JSON 读取
# ============================================================

def load_probe_json(p: Path) -> dict:
    with open(p, "r") as f:
        obj = json.load(f)
    return {
        "chanMap": np.asarray(obj["chanMap"], int),
        "xc": np.asarray(obj["xc"], float),
        "yc": np.asarray(obj["yc"], float),
        "kcoords": np.asarray(obj.get("kcoords", np.zeros(len(obj["chanMap"]))), int),
        "n_chan": int(obj.get("n_chan", len(obj["chanMap"]))),
    }


# ============================================================
# 3) DATA_information.txt 解析
# ============================================================

def parse_DATA_information(p: Path) -> List[str]:
    pat = re.compile(r"^\s*(\d+)\s*\|\s*(.*?)\s*\|\s*(.+?)\s*$")
    labels = []
    with open(p, "r") as f:
        for line in f:
            m = pat.match(line)
            if m:
                labels.append(m.group(2).strip())
    if not labels:
        raise RuntimeError("DATA_information.txt 解析失败")
    return labels


def strip_quotes(s: str) -> str:
    s = s.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s


def parse_order_directive(raw_line: str) -> Tuple[str, str] | None:
    s = raw_line.strip()
    if not s.startswith("@"):
        return None
    if "#" in s:
        s = s.split("#", 1)[0].rstrip()
    m = re.match(r"^@([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$", s)
    if not m:
        raise ValueError(f"指令格式错误：{raw_line.rstrip()}，期望 @KEY=VALUE")
    key = m.group(1).upper()
    value = strip_quotes(m.group(2).strip())
    return key, value


def parse_bool01(v: str, key: str) -> bool:
    vv = (v or "").strip()
    if vv not in ("0", "1"):
        raise ValueError(f"@{key} 只能是 0 或 1，当前值：{v}")
    return vv == "1"


def clean_inline_text(v: str) -> str:
    return (v or "").replace("\n", " ").replace("\t", " ").strip()


def resolve_project_dir(cfg: Dict[str, str]) -> Path:
    """Resolve project path from PROJECT_ROOT + PROJECT_NAME."""
    project_root = clean_inline_text(strip_quotes(cfg.get("PROJECT_ROOT", "")))
    project_name = clean_inline_text(strip_quotes(cfg.get("PROJECT_NAME", "")))

    if not project_root:
        raise ValueError("缺少 @PROJECT_ROOT。")
    root_path = Path(project_root).expanduser()
    if not root_path.is_absolute():
        raise ValueError(f"@PROJECT_ROOT 必须是绝对路径：{project_root}")

    if not project_name:
        raise ValueError("缺少 @PROJECT_NAME。")
    name_path = Path(project_name)
    if name_path.is_absolute() or len(name_path.parts) != 1:
        raise ValueError(f"@PROJECT_NAME 必须是纯项目名，不能包含路径：{project_name}")

    return (root_path / project_name).resolve()


def _count_block_labels(block: Dict[str, str], globals_: Dict[str, str]) -> int:
    """统计一个 block 包含多少个子实验（label）。"""
    merged = dict(globals_)
    merged.update(block)
    try:
        project = resolve_project_dir(merged)
    except Exception:
        return 1
    info_file = project / "DATA_information.txt"
    if not info_file.exists():
        return 1
    try:
        labels = parse_DATA_information(info_file)
        return max(1, len(labels))
    except Exception:
        return 1


def _count_total_labels(blocks: List[Dict[str, str]], globals_: Dict[str, str]) -> int:
    """统计所有 block 的子实验（label）总数。"""
    return sum(_count_block_labels(b, globals_) for b in blocks)


def _increment_completed(completed, lock, n: int = 1) -> int:
    """线程/进程安全地增加完成计数并返回新值。"""
    with lock:
        completed.value += n
        return completed.value


def _emit_label_progress(completed: int, total: int, project_name: str, label: str | None = None,
                         finished: bool = False):
    """输出基于总 label 数的全局进度和字幕。"""
    pct = int(100 * completed / total) if total else 0
    name = f"{project_name}/{label}" if label else f"{project_name}/merged"
    action = "已完成" if finished else "正在处理"
    print(f"[STATUS] {action}：{name}", flush=True)
    print(f"[PROGRESS] {pct}%", flush=True)


# ==================== BGI 刺激电极默认排除 ====================
# BGI 16x16_100um 芯片：每 3 行×每 3 列（0 基行、列 ∈ {0,3,6,9,12,15}）共 36 个电极
# 带刺激电路，噪声地板 ~30µV（普通记录电极 ~5µV，实测 2026-11-19），会把噪声模板
# 吸进 sorting（实测该 36 通道承载 43% 单元、密度富集 3 倍）。
# 默认作为 kilosort bad_channels 排除；IGNORE_CHANNELS=none 可明确保留全部通道。
# 与 workline/tab3_data_kilosort/sorting_data_core.py 的同名常量同源
# （本模块在独立进程/Slurm array 中运行，刻意不跨模块 import）。
BGI_STIM_ELECTRODE_CHANNELS = sorted(
    r * 16 + c for r in range(0, 16, 3) for c in range(0, 16, 3))
_BGI_KEEP_ALL_MARKER = [-1]      # parse_ignore_channels("none") 的内部哨兵


def parse_ignore_channels(spec: str) -> List[int]:
    """Parse channel list spec like `24,30-35` to sorted unique ints.

    传 "none"/"keep-all" 表示明确不排除任何通道（跳过 BGI 刺激电极默认排除），
    返回内部哨兵 [-1]，由 _run_single_label 解释。"""
    s = (spec or "").strip()
    if s.lower() in ("none", "keep-all"):
        return list(_BGI_KEEP_ALL_MARKER)
    if not s:
        return []

    chans: List[int] = []
    for tok in re.split(r"[,\s;]+", s):
        if not tok:
            continue
        if "-" in tok:
            a_str, b_str = tok.split("-", 1)
            try:
                a = int(a_str)
                b = int(b_str)
            except ValueError as e:
                raise ValueError(f"IGNORE_CHANNELS 范围格式错误：{tok}") from e
            if a < 0 or b < 0 or a > b:
                raise ValueError(f"IGNORE_CHANNELS 范围非法：{tok}")
            chans.extend(range(a, b + 1))
        else:
            try:
                c = int(tok)
            except ValueError as e:
                raise ValueError(f"IGNORE_CHANNELS 通道号非法：{tok}") from e
            if c < 0:
                raise ValueError(f"IGNORE_CHANNELS 通道号必须 >= 0：{tok}")
            chans.append(c)

    return sorted(set(chans))


def write_readonly_order_summary_merged(project_dir: Path, items: List[Dict], data_format: str, sampling_rate: int):
    """生成只读的合并项目说明文件 readme_merged.txt"""
    # 确保目录存在
    project_dir.mkdir(parents=True, exist_ok=True)
    out_file = project_dir / "readme_merged.txt"
    if out_file.exists():
        print(f"[INFO] readme_merged.txt 已存在，保持原样：{out_file}")
        return out_file

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    project_name = project_dir.name

    lines: list[str] = []
    lines.append("# ==========================================================")
    lines.append("# Project Order Summary (AUTO-GENERATED, READ-ONLY)")
    lines.append("# Do NOT modify this file.")
    lines.append("# ==========================================================")
    lines.append(f"# Project name     : {project_name}")
    lines.append(f"# Data format      : {data_format}")
    lines.append(f"# Sampling rate    : {sampling_rate}")
    lines.append(f"# Generated at     : {now}")
    lines.append("# ==========================================================\n")

    lines.append("# index | label | time(ms)")
    lines.append("-" * 110)

    for idx, it in enumerate(items, start=1):
        label = str(it.get("label", ""))
        dur_s = it.get("time", None)
        lines.append(f"order—{idx:<6} | {label:<20} | {dur_s:<12}")

    content = "\n".join(lines) + "\n"

    with open(out_file, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"[INFO] 已生成只读说明文件：{out_file}")
    return out_file


# ============================================================
# 4) tmpfs 工具
# ============================================================

CENTER_ID_RE = re.compile(r"\b[Cc]enter\s+(\d+)\b")


class CenterTracker(logging.Handler):
    """Track latest `Center N` seen in Kilosort logs."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.last_center: int | None = None

    def emit(self, record: logging.LogRecord):
        msg = record.getMessage()
        m = CENTER_ID_RE.search(msg)
        if m:
            self.last_center = int(m.group(1))


class RunBlockError(RuntimeError):
    def __init__(
        self,
        message: str,
        center_idx: int | None = None,
        channel_id: int | None = None,
        probe_xy: Tuple[float, float] | None = None,
    ):
        super().__init__(message)
        self.center_idx = center_idx
        self.channel_id = channel_id
        self.probe_xy = probe_xy


def center_to_channel_info(center_idx: int | None, probe: dict) -> Tuple[int | None, Tuple[float, float] | None]:
    if center_idx is None:
        return None, None

    chan_map = probe.get("chanMap")
    if chan_map is None or not (0 <= center_idx < len(chan_map)):
        return None, None

    channel_id = int(chan_map[center_idx])

    xy = None
    xc = probe.get("xc")
    yc = probe.get("yc")
    if xc is not None and yc is not None and center_idx < len(xc) and center_idx < len(yc):
        xy = (float(xc[center_idx]), float(yc[center_idx]))

    return channel_id, xy


def format_center_diag(center_idx: int | None, channel_id: int | None, probe_xy: Tuple[float, float] | None) -> str | None:
    if center_idx is None:
        return None

    msg = f"center={center_idx}"
    if channel_id is not None:
        msg += f", chanMap={channel_id}"
    if probe_xy is not None:
        msg += f", xy=({probe_xy[0]:.1f}, {probe_xy[1]:.1f})"
    return msg


# ============================================================
# Slurm unit helpers
# ============================================================

# 常用 GPU 型号显存表（单位：GB），用于 @SLURM_LABELS_PER_GPU=AUTO
GPU_VRAM_GB = {
    "nvidia_rtx_a6000": 48,
    "nvidia_geforce_rtx_4090": 24,
    "nvidia_geforce_rtx_4070": 12,
    "nvidia_geforce_rtx_3060": 12,
}

# 不同数据格式下单个 label 估计显存占用（单位：GB）
VRAM_PER_LABEL_GB = {
    "BGI": 6,
    "MCS": 6,
    "MAXWELL": 12,
    "3BRAIN": 20,   # CorePlate 1W 27/42: 4096 通道, 显存需求最高
}


def auto_labels_per_gpu(gpu_type: str, data_format: str) -> int:
    """根据 GPU 型号和 DATA_FORMAT 自动计算每个 GPU 可并行的 label 数。

    若 GPU 型号不在表中，或未提供，则保守返回 1。
    """
    vram = GPU_VRAM_GB.get((gpu_type or "").strip().lower())
    if vram is None:
        print(f"[WARN] GPU 型号 '{gpu_type}' 不在显存表中，@SLURM_LABELS_PER_GPU=AUTO 回退为 1", flush=True)
        return 1
    fmt = str(data_format).upper()
    if "3BRAIN" in fmt:
        per_label = VRAM_PER_LABEL_GB["3BRAIN"]
    elif "MAXWELL" in fmt:
        per_label = VRAM_PER_LABEL_GB["MAXWELL"]
    elif "MCS" in fmt:
        per_label = VRAM_PER_LABEL_GB["MCS"]
    else:
        per_label = VRAM_PER_LABEL_GB["BGI"]
    return max(1, vram // per_label)


def _resolve_labels_per_gpu(resources: slurm_scheduler.SlurmResources,
                            gpu_type: str | None = None,
                            data_format: str = "BGI") -> int:
    """解析 labels_per_gpu，支持 AUTO 和整数；缺省/无效返回 1。"""
    raw = (resources.labels_per_gpu or "1").strip()
    if not raw:
        return 1
    if raw.upper() == "AUTO":
        if not gpu_type:
            print("[WARN] @SLURM_LABELS_PER_GPU=AUTO 需要 @SLURM_GPU_TYPE，已回退为 1", flush=True)
            return 1
        return auto_labels_per_gpu(gpu_type, data_format)
    try:
        n = int(raw)
    except ValueError:
        print(f"[WARN] @SLURM_LABELS_PER_GPU 值 '{raw}' 无效，已回退为 1", flush=True)
        return 1
    return max(1, n)


@dataclasses.dataclass
class KilosortUnit:
    """Kilosort 单个任务单元。"""
    index: int
    block_idx: int
    mode: str  # SINGLE | MERGED
    project_name: str
    label: str | None = None  # SINGLE 模式下指定 label；MERGED 为 None
    labels: List[str] = dataclasses.field(default_factory=list)  # chunk 模式下的 label 列表
    label_sources: List[Tuple[int, str]] = dataclasses.field(default_factory=list)  # 跨 block chunk 时每个 label 的 (block_idx, project_name)
    packed_blocks: List[int] = dataclasses.field(default_factory=list)  # MERGED 模式下打包的 block 索引列表
    resources: slurm_scheduler.SlurmResources = dataclasses.field(
        default_factory=slurm_scheduler.SlurmResources
    )
    gpu_pool_type: str | None = None  # 来自全局 GPU 池的 GPU 型号（调试用）


def _block_slurm_resources(globals_: Dict[str, str], block: Dict[str, str]) -> slurm_scheduler.SlurmResources:
    """合并全局和 block 级的 Slurm 资源指令。"""
    merged = dict(globals_)
    merged.update(block)
    return slurm_scheduler.parse_slurm_resources(merged)


def _block_has_local_gpu(block: Dict[str, str]) -> bool:
    """block 是否通过 @SLURM_GPU_TYPE 指定了本地 GPU（不参与全局池）。"""
    return bool(clean_inline_text(strip_quotes(block.get("SLURM_GPU_TYPE", ""))))


def _get_most_conservative_format(
    globals_: Dict[str, str],
    blocks: List[Dict[str, str]],
    block_indices: List[int],
) -> str:
    """返回一组 block 中最保守（显存需求最大）的 DATA_FORMAT。"""
    max_priority = 1
    result = "BGI"
    for bi in block_indices:
        blk = blocks[bi - 1]
        merged = dict(globals_)
        merged.update(blk)
        fmt = clean_inline_text(strip_quotes(merged.get("DATA_FORMAT", "BGI"))).upper()
        if "3BRAIN" in fmt:
            priority = 4
        elif "MAXWELL" in fmt:
            priority = 3
        elif "MCS" in fmt:
            priority = 2
        else:
            priority = 1
        if priority > max_priority:
            max_priority = priority
            result = fmt
    return result


def _build_single_block_units(
    bi: int,
    blk: Dict[str, str],
    globals_: Dict[str, str],
    gpu_type: Optional[str] = None,
    cpus: Optional[int] = None,
    gpu_pool_type: Optional[str] = None,
) -> List[KilosortUnit]:
    """为一个 block 构建 SINGLE 模式的 units（支持可选的 GPU/CPU 覆盖）。"""
    merged = dict(globals_)
    merged.update(blk)
    project_name = clean_inline_text(strip_quotes(merged.get("PROJECT_NAME", "")))
    block_resources = _block_slurm_resources(globals_, blk)
    data_format = clean_inline_text(strip_quotes(merged.get("DATA_FORMAT", "BGI")))

    if gpu_type is not None:
        block_resources.gpu_type = gpu_type
    if cpus is not None:
        block_resources.cpus_per_task = str(cpus)

    resolved_gpu_type = clean_inline_text(strip_quotes(block_resources.gpu_type or ""))
    labels_per_gpu = _resolve_labels_per_gpu(
        block_resources, gpu_type=resolved_gpu_type, data_format=data_format
    )
    block_resources.labels_per_gpu = str(labels_per_gpu)

    project = resolve_project_dir(merged)
    info_file = project / "DATA_information.txt"
    labels = parse_DATA_information(info_file) if info_file.exists() else []

    units: List[KilosortUnit] = []
    if not labels:
        units.append(KilosortUnit(
            index=0,
            block_idx=bi,
            mode="SINGLE",
            project_name=project_name,
            label=None,
            resources=block_resources,
            gpu_pool_type=gpu_pool_type,
        ))
    elif labels_per_gpu == 1:
        for label in labels:
            units.append(KilosortUnit(
                index=0,
                block_idx=bi,
                mode="SINGLE",
                project_name=project_name,
                label=label,
                resources=block_resources,
                gpu_pool_type=gpu_pool_type,
            ))
    else:
        for i in range(0, len(labels), labels_per_gpu):
            chunk = labels[i:i + labels_per_gpu]
            units.append(KilosortUnit(
                index=0,
                block_idx=bi,
                mode="SINGLE",
                project_name=project_name,
                labels=chunk,
                resources=block_resources,
                gpu_pool_type=gpu_pool_type,
            ))
    return units


def _build_pool_single_units(
    globals_: Dict[str, str],
    blocks: List[Dict[str, str]],
    gpu_pool: List[Tuple[str, int]],
) -> List[KilosortUnit]:
    """SINGLE 模式下使用 GPU 池：跨 block 收集 label，一个 GPU 满了再申请下一个。"""
    units: List[KilosortUnit] = []
    pool_items: List[Tuple[int, str, str]] = []  # (block_idx, project_name, label)

    # 先处理本地 GPU block（不参与池），保持原有按 block 切分逻辑
    for bi, blk in enumerate(blocks, start=1):
        if _block_has_local_gpu(blk):
            units.extend(_build_single_block_units(bi, blk, globals_))

    # 收集 pool block 的 labels
    for bi, blk in enumerate(blocks, start=1):
        if _block_has_local_gpu(blk):
            continue
        merged = dict(globals_)
        merged.update(blk)
        project_name = clean_inline_text(strip_quotes(merged.get("PROJECT_NAME", "")))
        project = resolve_project_dir(merged)
        info_file = project / "DATA_information.txt"
        labels = parse_DATA_information(info_file) if info_file.exists() else []
        if not labels:
            # 无 label 的 pool block 回退为使用池第一个 GPU 的单个 unit
            gpu_type, cpus = gpu_pool[0]
            units.extend(_build_single_block_units(
                bi, blk, globals_, gpu_type=gpu_type, cpus=cpus, gpu_pool_type=gpu_type
            ))
        else:
            for label in labels:
                pool_items.append((bi, project_name, label))

    if not pool_items:
        return units

    # 判断用户是否手动指定了 labels_per_gpu
    raw_lp = clean_inline_text(strip_quotes(globals_.get("SLURM_LABELS_PER_GPU", "AUTO")))
    manual_labels_per_gpu: Optional[int] = None
    if raw_lp.upper() != "AUTO":
        try:
            manual_labels_per_gpu = max(1, int(raw_lp))
        except ValueError:
            manual_labels_per_gpu = None

    # 用最保守的格式计算每个 GPU 的容量
    data_format = _get_most_conservative_format(
        globals_, blocks, list({bi for bi, _, _ in pool_items})
    )

    gpu_idx = 0
    i = 0
    while i < len(pool_items):
        gpu_type, cpus = gpu_pool[gpu_idx % len(gpu_pool)]
        if manual_labels_per_gpu is not None:
            capacity = manual_labels_per_gpu
        else:
            capacity = auto_labels_per_gpu(gpu_type, data_format)
        chunk = pool_items[i:i + capacity]
        labels = [label for _, _, label in chunk]
        label_sources = [(bi, pname) for bi, pname, _ in chunk]
        first_bidx, first_pname, _ = chunk[0]
        first_blk = blocks[first_bidx - 1]

        # 资源以 chunk 第一个 block 的合并 directives 为基础，
        # 再覆盖 GPU 池指定的 gpu_type/cpus_per_task/labels_per_gpu。
        # 这样 block 级的 partition/time/mem 等局部 SLURM 参数可以被尊重。
        res = _block_slurm_resources(globals_, first_blk)
        res.gpu_type = gpu_type
        res.cpus_per_task = str(cpus)
        res.labels_per_gpu = str(capacity)

        units.append(KilosortUnit(
            index=0,
            block_idx=first_bidx,
            mode="SINGLE",
            project_name=first_pname,
            labels=labels,
            label_sources=label_sources,
            resources=res,
            gpu_pool_type=gpu_type,
        ))
        i += len(chunk)
        gpu_idx += 1

    return units


def _build_legacy_units(
    globals_: Dict[str, str],
    blocks: List[Dict[str, str]],
    gpu_pool: List[Tuple[str, int]],
) -> List[KilosortUnit]:
    """无 GPU 池或 MERGED 模式时的原有构建逻辑。"""
    mode = globals_.get("MODE", "SINGLE").upper()
    units: List[KilosortUnit] = []
    raw_units: List[KilosortUnit] = []
    pool_idx = 0

    for bi, blk in enumerate(blocks, start=1):
        merged = dict(globals_)
        merged.update(blk)
        project_name = clean_inline_text(strip_quotes(merged.get("PROJECT_NAME", "")))
        block_resources = _block_slurm_resources(globals_, blk)
        data_format = clean_inline_text(strip_quotes(merged.get("DATA_FORMAT", "BGI")))

        has_local_gpu = _block_has_local_gpu(blk)
        if gpu_pool and not has_local_gpu:
            gpu_type, cpus = gpu_pool[pool_idx % len(gpu_pool)]
            pool_idx += 1
            block_resources.gpu_type = gpu_type
            block_resources.cpus_per_task = str(cpus)
            labels_per_gpu = _resolve_labels_per_gpu(
                block_resources, gpu_type=gpu_type, data_format=data_format
            )
            gpu_pool_type = gpu_type
        else:
            gpu_type = clean_inline_text(strip_quotes(merged.get("SLURM_GPU_TYPE", "")))
            labels_per_gpu = _resolve_labels_per_gpu(
                block_resources, gpu_type=gpu_type, data_format=data_format
            )
            gpu_pool_type = None

        block_resources.labels_per_gpu = str(labels_per_gpu)

        if mode == "MERGED":
            raw_units.append(KilosortUnit(
                index=0,
                block_idx=bi,
                mode="MERGED",
                project_name=project_name,
                resources=block_resources,
                gpu_pool_type=gpu_pool_type,
            ))
        else:
            units.extend(_build_single_block_units(
                bi, blk, globals_, gpu_type=block_resources.gpu_type,
                cpus=int(block_resources.cpus_per_task or 1),
                gpu_pool_type=gpu_pool_type,
            ))

    if mode == "MERGED":
        return _pack_merged_units(raw_units)
    return units


def _pack_merged_units(raw_units: List[KilosortUnit]) -> List[KilosortUnit]:
    """将 MERGED 模式的 raw unit 按资源签名 + labels_per_gpu 打包。

    同资源组内每 labels_per_gpu 个 unit 合并为一个 packed unit，
    该 packed unit 在单个 Slurm array task / 单个 GPU 上并行执行多个 MERGED 项目。
    保持原始 block 顺序不变。
    """
    if not raw_units:
        return []

    def _sig(u: KilosortUnit) -> str:
        r = u.resources
        return (
            f"{r.partition or ''}|"
            f"{r.gpus or ''}|"
            f"{r.gpu_type or ''}|"
            f"{r.mem or ''}|"
            f"{r.tmp or ''}|"
            f"{r.time or ''}|"
            f"{r.nodes or ''}|"
            f"{r.ntasks or ''}|"
            f"{r.cpus_per_task or ''}|"
            f"{r.labels_per_gpu or ''}"
        )

    # 按资源签名分组，保持原始出现顺序
    groups: Dict[str, List[KilosortUnit]] = {}
    group_order: List[str] = []
    for u in raw_units:
        sig = _sig(u)
        if sig not in groups:
            groups[sig] = []
            group_order.append(sig)
        groups[sig].append(u)

    packed: List[KilosortUnit] = []
    for sig in group_order:
        group_list = groups[sig]
        first = group_list[0]
        lp_str = first.resources.labels_per_gpu or "1"
        try:
            labels_per_gpu = max(1, int(lp_str))
        except ValueError:
            labels_per_gpu = 1

        for i in range(0, len(group_list), labels_per_gpu):
            chunk = group_list[i:i + labels_per_gpu]
            chunk_first = chunk[0]
            # 打包后清空 labels_per_gpu，避免 Slurm 调度器按该字段再细分资源组
            packed_resources = dataclasses.replace(chunk_first.resources, labels_per_gpu=None)
            packed.append(KilosortUnit(
                index=len(packed) + 1,
                block_idx=chunk_first.block_idx,
                mode="MERGED",
                project_name=chunk_first.project_name,
                packed_blocks=[u.block_idx for u in chunk],
                resources=packed_resources,
                gpu_pool_type=chunk_first.gpu_pool_type,
            ))
    return packed


def build_kilosort_units(order_path: Path, globals_: Dict[str, str], blocks: List[Dict[str, str]]) -> List[KilosortUnit]:
    """构建 Kilosort 的 unit 列表，每个 unit 带有资源覆盖。"""
    mode = globals_.get("MODE", "SINGLE").upper()
    gpu_pool = slurm_scheduler.parse_gpu_pool(globals_.get("SLURM_GPU_POOL", ""))

    if mode == "SINGLE" and gpu_pool:
        units = _build_pool_single_units(globals_, blocks, gpu_pool)
    else:
        units = _build_legacy_units(globals_, blocks, gpu_pool)

    # 统一重新编号，保证 index 连续
    for i, u in enumerate(units, start=1):
        u.index = i

    return units


def _get_merged_directives(globals_: Dict[str, str], blocks: List[Dict[str, str]], block_idx: int) -> Dict[str, str]:
    merged = dict(globals_)
    merged.update(blocks[block_idx - 1])
    return merged


def _run_kilosort_unit(order_path: Path, globals_: Dict[str, str], blocks: List[Dict[str, str]], unit: KilosortUnit) -> bool:
    """在 Slurm array task 中执行单个 Kilosort unit。"""
    d = _get_merged_directives(globals_, blocks, unit.block_idx)
    project = resolve_project_dir(d)
    project_name = clean_inline_text(strip_quotes(d.get("PROJECT_NAME", ""))) or project.name
    mode = d.get("MODE", "SINGLE").upper()
    data_type = clean_inline_text(strip_quotes(d.get("DATA_TYPE", "float32")))
    dat_filename = f"combined_{data_type}.dat"
    probe_spec = d.get("PROBE_JSON", "")
    probe_filename = strip_quotes(probe_spec)
    ignore_channels = parse_ignore_channels(d.get("IGNORE_CHANNELS", ""))
    use_tmpfs = parse_bool01(d.get("USE_TMPFS", "1"), "USE_TMPFS")
    cleanup = parse_bool01(d.get("CLEANUP_TMPFS", "1"), "CLEANUP_TMPFS")
    tmpfs_dirname = strip_quotes(d.get("TMPFS_DIRNAME", "kilosort_run")).strip() or "kilosort_run"

    print(f"\n[UNIT {unit.index}] block={unit.block_idx} mode={unit.mode} project={project_name}", flush=True)

    if _is_stop_requested():
        print(f"[STATUS] UNIT {unit.index} 收到取消信号，跳过处理", flush=True)
        return False

    if unit.mode == "MERGED":
        if unit.packed_blocks:
            # MERGED 打包模式：一个 array task 内并行执行多个 block
            target_blocks = unit.packed_blocks
            print(
                f"[INFO] MERGED packed unit 包含 {len(target_blocks)} 个 block：{target_blocks}",
                flush=True,
            )
            from concurrent.futures import ProcessPoolExecutor, as_completed

            max_workers = len(target_blocks)
            failed_blocks: List[int] = []
            with ProcessPoolExecutor(**_process_pool_kwargs(max_workers)) as executor:
                futures = {
                    executor.submit(run_block, blocks[bidx - 1], globals_,
                                    max_workers=max_workers,
                                    kilosort_overrides=_KILOSORT_OVERRIDES): bidx
                    for bidx in target_blocks
                }
                cancelled = False
                for future in as_completed(futures):
                    if _is_stop_requested():
                        cancelled = True
                        for f in futures:
                            f.cancel()
                        break
                    bidx = futures[future]
                    try:
                        future.result()
                    except Exception as e:
                        err = traceback.format_exc()
                        print(f"[ERROR] block {bidx} 执行失败：{e}\n{err}", flush=True)
                        failed_blocks.append(bidx)

            if cancelled:
                print(f"[STATUS] UNIT {unit.index} 已取消", flush=True)
                return False
            if failed_blocks:
                print(f"[ERROR] 以下 block 执行失败：{failed_blocks}", flush=True)
                return False
            return True
        else:
            run_block(blocks[unit.block_idx - 1], globals_)
            return True

    # SINGLE 模式
    if unit.labels:
        # chunk 模式：在 array task 内并行处理多个 label
        print(f"[INFO] chunk 包含 {len(unit.labels)} 个 label：{unit.labels}", flush=True)
        tasks = []
        pre_check_failed = []
        for i, label in enumerate(unit.labels):
            # 跨 block chunk：根据 label_sources 定位每个 label 所属项目
            if unit.label_sources and i < len(unit.label_sources):
                src_bidx = unit.label_sources[i][0]
                src_directives = _get_merged_directives(globals_, blocks, src_bidx)
                src_project = resolve_project_dir(src_directives)
                src_project_name = clean_inline_text(strip_quotes(src_directives.get("PROJECT_NAME", "")))
                src_data_type = clean_inline_text(strip_quotes(src_directives.get("DATA_TYPE", data_type)))
            else:
                src_project = project
                src_project_name = project_name
                src_data_type = data_type

            src_dat_filename = f"combined_{src_data_type}.dat"
            label_probe_path = src_project / label / "raw" / probe_filename
            label_dat = src_project / label / "raw" / src_dat_filename
            label_outdir = src_project / label / "sort"
            if not label_dat.exists():
                err_msg = f"输入数据文件不存在：{label_dat}"
                print(f"[SKIP] label={label}: {err_msg}", flush=True)
                pre_check_failed.append({"label": label, "error": err_msg})
                continue
            if not label_probe_path.exists():
                err_msg = f"探针配置文件不存在：{label_probe_path}"
                print(f"[SKIP] label={label}: {err_msg}", flush=True)
                pre_check_failed.append({"label": label, "error": err_msg})
                continue
            tasks.append({
                "label": label,
                "project_name": src_project_name,
                "data_type": src_data_type,
                "probe_path": label_probe_path,
                "dat_path": label_dat,
                "outdir": label_outdir,
            })

        if not tasks:
            details = "; ".join(f"{r['label']}: {r['error']}" for r in pre_check_failed)
            print(f"[ERROR] chunk 内所有 label 均不符合排序条件：{details}", flush=True)
            return False

        actual_concurrent = len(tasks)

        from concurrent.futures import ProcessPoolExecutor, as_completed

        max_workers = min(len(tasks), len(unit.labels))
        failed_labels = list(pre_check_failed)
        success_count = 0
        _LABEL_TIMEOUT = 7200  # 单 chunk 最长等待 2 小时

        try:
            with ProcessPoolExecutor(**_process_pool_kwargs(max_workers)) as executor:
                futures = {
                    executor.submit(
                        _run_single_label,
                        task["label"], task["project_name"], task["probe_path"], task["dat_path"],
                        task["outdir"], task["data_type"], ignore_channels, use_tmpfs, cleanup,
                        tmpfs_dirname,
                        labels_per_gpu=actual_concurrent,
                        kilosort_overrides=_KILOSORT_OVERRIDES,
                    ): task["label"]
                    for task in tasks
                }
                cancelled = False
                try:
                    for future in as_completed(futures, timeout=_LABEL_TIMEOUT):
                        if _is_stop_requested():
                            cancelled = True
                            for f in futures:
                                f.cancel()
                            break
                        label = futures[future]
                        try:
                            result = future.result()
                        except Exception as e:
                            failed_labels.append({"label": label, "error": f"子进程异常：{e}"})
                            continue
                        if result["success"]:
                            success_count += 1
                        else:
                            if result.get("error") == "cancelled":
                                cancelled = True
                            else:
                                failed_labels.append({
                                    "label": result["label"],
                                    "error": result.get("error", "未知错误"),
                                })
                except TimeoutError:
                    unfinished = [l for f, l in futures.items() if not f.done()]
                    print(f"[ERROR] chunk 内排序超时（>{_LABEL_TIMEOUT}s），强制终止 {len(unfinished)} 个 label：{unfinished}", flush=True)
                    for f in futures:
                        f.cancel()
                    for lbl in unfinished:
                        failed_labels.append({"label": lbl, "error": f"排序超时（>{_LABEL_TIMEOUT}s）"})

            if cancelled:
                print(f"[STATUS] UNIT {unit.index} 已取消", flush=True)
                return False
        except Exception as e:
            print(f"[ERROR] chunk 并行执行失败：{e}", flush=True)
            return False

        if failed_labels:
            print(f"\n[WARN] 本 chunk 部分 label 排序失败（成功 {success_count}/{len(unit.labels)}）：", flush=True)
            for rec in failed_labels:
                print(f"  - {rec['label']}: {rec['error']}", flush=True)
            return False

        return True

    label = unit.label
    if label is None:
        # 无 labels 时直接跑整个 block（单 label 场景）
        run_block(blocks[unit.block_idx - 1], globals_)
        return True

    label_probe_path = project / label / "raw" / probe_filename
    label_dat = project / label / "raw" / dat_filename
    label_outdir = project / label / "sort"

    if not label_dat.exists():
        print(f"[ERROR] 输入数据文件不存在：{label_dat}", flush=True)
        return False
    if not label_probe_path.exists():
        print(f"[ERROR] 探针配置文件不存在：{label_probe_path}", flush=True)
        return False

    result = _run_single_label(
        label=label,
        project_name=project_name,
        probe_path=label_probe_path,
        dat_path=label_dat,
        outdir=label_outdir,
        data_type=data_type,
        ignore_channels=ignore_channels,
        use_tmpfs=use_tmpfs,
        cleanup=cleanup,
        tmpfs_dirname=tmpfs_dirname,
        labels_per_gpu=1,
    )
    if not result["success"]:
        print(f"[ERROR] {label} 排序失败：{result.get('error', '未知错误')}", flush=True)
        return False
    return True


def rsync_copy(src: Path, dst: Path):
    rsync_bin = shutil.which("rsync")
    if rsync_bin:
        try:
            subprocess.check_call(
                [rsync_bin, "-ah", "--info=progress2", str(src), str(dst)]
            )
            return
        except Exception as e:
            print(f"[WARN] rsync 复制失败，回退到 shutil.copy2：{e}", flush=True)

    # 兼容无 rsync 的环境（常见于部分打包/跨平台部署场景）
    shutil.copy2(src, dst)


def copy_to_tmpfs(src: Path, dst: Path) -> Path:
    """Copy source dat into tmpfs without touching original file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    rsync_copy(src, dst)
    return dst


# ============================================================
# 5) kilosort_order.txt 解析
# ============================================================

def parse_kilosort_order(p: Path) -> Tuple[Dict, List[Dict]]:
    order_path = Path(p).resolve()
    cfg_name = order_path.name
    if not order_path.exists() or not order_path.is_file():
        raise FileNotFoundError(f"找不到配置文件：{order_path}")

    globals_: Dict[str, str] = {}
    blocks: List[Dict[str, str]] = []

    in_block = False
    cur: Dict[str, str] = {}

    with open(order_path, "r", encoding="utf-8") as f:
        for ln, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            up = line.upper()
            if up == "@BEGIN":
                if in_block:
                    raise ValueError(f"{cfg_name} 第 {ln} 行：不允许嵌套 @BEGIN。")
                in_block = True
                cur = {}
                continue

            if up == "@END":
                if not in_block:
                    raise ValueError(f"{cfg_name} 第 {ln} 行：@END 前没有 @BEGIN。")
                if "PROJECT_NAME" not in cur:
                    raise ValueError(f"{cfg_name} 第 {ln} 行：block 缺少 @PROJECT_NAME。")
                blocks.append(cur)
                in_block = False
                cur = {}
                continue

            kv = parse_order_directive(raw)
            if kv is not None:
                k, v = kv
                if in_block:
                    cur[k] = v
                else:
                    globals_[k] = v
                continue

            raise ValueError(f"{cfg_name} 第 {ln} 行：非法行：{raw.rstrip()}")

    if in_block:
        raise ValueError(f"{cfg_name}：文件结束但仍在 @BEGIN block 内，缺少 @END。")
    if not blocks:
        raise ValueError(f"{cfg_name}：未解析到任何 @BEGIN ... @END 任务块。")

    has_probe = ("PROBE_JSON" in globals_) or any("PROBE_JSON" in b for b in blocks)
    if not has_probe:
        raise ValueError(f"{cfg_name}：缺少 @PROBE_JSON（可写在全局或 block 内）。")

    for bi, blk in enumerate(blocks, start=1):
        merged = dict(globals_)
        merged.update(blk)
        try:
            resolve_project_dir(merged)
        except Exception as e:
            raise ValueError(f"{cfg_name} block#{bi} 项目路径配置错误：{e}") from e

    return globals_, blocks


# ============================================================
# 6) 单个 label 排序（worker，用于 SINGLE 模式项目内并行）
# ============================================================

def _run_single_label(
    label: str,
    project_name: str,
    probe_path: Path,
    dat_path: Path,
    outdir: Path,
    data_type: str,
    ignore_channels: List[int],
    use_tmpfs: bool,
    cleanup: bool,
    tmpfs_dirname: str,
    completed_labels=None,
    completed_lock=None,
    total_labels: int = 0,
    labels_per_gpu: int = 1,
    kilosort_overrides: Dict[str, Any] = None,
):
    """在独立进程中为单个 label 执行 Kilosort 排序。"""
    # spawn 启动方式下 worker 重新 import 模块，需重放 GUI 传入的高级参数
    _apply_kilosort_settings_overrides(kilosort_overrides)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if _is_stop_requested():
        print(f"[STATUS] {label} 收到取消信号，跳过处理", flush=True)
        _cleanup_on_stop(outdir)
        return {"success": False, "label": label, "error": "cancelled"}

    # 限制子进程 CPU 线程数：本地整体预算 os.cpu_count()//4，Slurm 预算 SLURM_CPUS_PER_TASK
    _t = slurm_scheduler.get_kilosort_cpu_threads(labels_per_gpu)
    for _k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[_k] = str(_t)
    # 强制 matplotlib 使用 Agg 后端，避免 fork 后 Qt 死锁
    os.environ["MPLBACKEND"] = "Agg"

    probe = load_probe_json(Path(probe_path))

    settings = {
        "n_chan_bin": probe["n_chan"],
        "fs": KILOSORT_CONFIG["sampling_rate"],
        **KILOSORT_CONFIG["settings"],
    }
    probe_name = Path(probe_path).name.upper()
    if "MAXWELL" not in probe_name:
        settings["batch_size"] = int(round(2 * float(KILOSORT_CONFIG["sampling_rate"])))

    # tmpfs
    run_file = Path(dat_path)
    tmpfs_active = False
    tmpdir = None
    if use_tmpfs and sys.platform == "linux":
        dev_shm_root = Path("/dev/shm")
        if dev_shm_root.is_dir():
            tmp_root = dev_shm_root / tmpfs_dirname
            tmpdir = tmp_root / f"{label}_{os.getpid()}_{int(time.time())}"
            try:
                tmpdir.mkdir(parents=True, exist_ok=True)
                tmp = tmpdir / f"{label}__{run_file.name}"
                run_file = copy_to_tmpfs(run_file, tmp)
                tmpfs_active = True
            except Exception as e:
                print(f"[WARN] {label} tmpfs 准备失败，回退到原始数据文件：{e}", flush=True)
                run_file = Path(dat_path)

    # Kilosort
    run_kilosort_fn, run_kilosort_accepts_bad_channels, run_kilosort_accepts_progress_bar = get_kilosort_runner()
    center_tracker = CenterTracker()
    root_logger = logging.getLogger()
    root_logger.addHandler(center_tracker)

    reporter = None
    try:
        run_kwargs = dict(
            settings=settings,
            probe=probe,
            filename=str(run_file),
            results_dir=outdir,
            data_dtype=data_type,
            do_CAR=KILOSORT_CONFIG["do_CAR"],
            invert_sign=KILOSORT_CONFIG["invert_sign"],
            device=KILOSORT_CONFIG["device"],
            verbose_console=True,
            verbose_log=True,
        )
        if run_kilosort_accepts_bad_channels:
            bad = list(ignore_channels or [])
            if bad == _BGI_KEEP_ALL_MARKER:          # 用户明确不排除任何通道
                bad = []
            elif not bad and "BGI" in Path(probe_path).name.upper():
                bad = list(BGI_STIM_ELECTRODE_CHANNELS)
                print(f"[INFO] BGI 默认排除 {len(bad)} 个刺激电极通道（每3行×每3列；"
                      f"IGNORE_CHANNELS=none 可保留全部通道）", flush=True)
            run_kwargs["bad_channels"] = bad if bad else None
        if run_kilosort_accepts_progress_bar:
            # batch 模式下由外层统一控制全局 label 进度，内部 reporter 静默
            # 但通过 progress_callback 把单 label 进度映射为全局进度输出，
            # 避免批处理进度环一直卡在 0%。
            def _batch_progress_callback(internal_pct: int):
                try:
                    if completed_labels is not None and completed_lock is not None and total_labels:
                        with completed_lock:
                            completed = completed_labels.value
                        global_pct = int((completed * 100 + internal_pct) / total_labels)
                    else:
                        global_pct = internal_pct
                    print(f"[STATUS] {label} 排序进度 {internal_pct}% (全局 {global_pct}%)", flush=True)
                    print(f"[PROGRESS] {global_pct}%", flush=True)
                except Exception:
                    pass

            reporter = _ProgressReporter(label, silent=True, progress_callback=_batch_progress_callback)
            run_kwargs["progress_bar"] = reporter

        print(f"[STATUS] 正在处理：{project_name}/{label}", flush=True)
        run_kilosort_fn(**run_kwargs)
        print(f"[INFO] {label} 排序完成", flush=True)
        if completed_labels is not None and completed_lock is not None and total_labels:
            new_completed = _increment_completed(completed_labels, completed_lock, 1)
            _emit_label_progress(new_completed, total_labels, project_name, label, finished=True)
        return {"success": True, "label": label}

    except Exception as e:
        if _is_stop_requested():
            _cleanup_on_stop(outdir)
            print(f"[STATUS] {label} 已取消", flush=True)
            return {"success": False, "label": label, "error": "cancelled"}
        center_idx = center_tracker.last_center
        if center_idx is None:
            tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
            m = CENTER_ID_RE.search(tb)
            if m:
                center_idx = int(m.group(1))
        channel_id, probe_xy = center_to_channel_info(center_idx, probe)
        err_msg = str(e)
        if center_idx is not None:
            err_msg += f" (center={center_idx}, channel={channel_id})"
        print(f"[ERROR] {label} 排序失败: {err_msg}", flush=True)
        return {"success": False, "label": label, "error": err_msg}

    finally:
        root_logger.removeHandler(center_tracker)
        if reporter is not None:
            reporter.close()
        # 显式释放 GPU 显存，避免同进程内多次 Kilosort 显存累积
        try:
            import torch
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass
        if tmpfs_active and cleanup and tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)

        # 修复 params.py 中的 dat_path：指向原始数据文件（而非 tmpfs 临时路径）
        params_py = outdir / "params.py"
        _fix_params_dat_path(params_py, dat_path)


# ============================================================
# 6) 单个 block 执行
# ============================================================

def run_block(cfg: Dict, gcfg: Dict, completed_labels=None, completed_lock=None, total_labels: int = 0,
              max_workers: int = 1, kilosort_overrides: Dict[str, Any] = None):
    # spawn 启动方式下 worker 重新 import 模块，需重放 GUI 传入的高级参数
    _apply_kilosort_settings_overrides(kilosort_overrides)

    c = dict(gcfg)
    c.update(cfg)

    if _is_stop_requested():
        print("[STATUS] block 收到取消信号，跳过", flush=True)
        return

    # 多 block 并行时，按并行数平分 CPU 线程
    if max_workers > 1:
        _t = slurm_scheduler.get_kilosort_cpu_threads(max_workers)
        for _k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
            os.environ[_k] = str(_t)
        print(f"[CPU] run_block 多 block 并行，max_workers={max_workers}, threads={_t}", flush=True)

    run_kilosort_fn, run_kilosort_accepts_bad_channels, run_kilosort_accepts_progress_bar = get_kilosort_runner()

    project = resolve_project_dir(c)
    mode = c.get("MODE", "SINGLE").upper()
    use_tmpfs = parse_bool01(c.get("USE_TMPFS", "1"), "USE_TMPFS")
    cleanup = parse_bool01(c.get("CLEANUP_TMPFS", "1"), "CLEANUP_TMPFS")
    tmpfs_dirname = strip_quotes(c.get("TMPFS_DIRNAME", "kilosort_run")).strip() or "kilosort_run"
    ignore_channels = parse_ignore_channels(c.get("IGNORE_CHANNELS", ""))
    project_name = clean_inline_text(strip_quotes(c.get("PROJECT_NAME", ""))) or project.name
    group_name = clean_inline_text(c.get("GROUP_NAME", "")) or project_name

    if mode not in ("SINGLE", "MERGED"):
        raise ValueError(f"@MODE 只能是 SINGLE 或 MERGED，当前值：{mode}")

    # Load probe JSON based on MODE
    probe_spec = c.get("PROBE_JSON", "")
    if not probe_spec:
        raise ValueError("缺少 @PROBE_JSON（可写在全局或 block 内）。")
    probe_filename = strip_quotes(probe_spec)

    # 统一读取 labels（SINGLE 和 MERGED 都可能需要）
    info_file = project / "DATA_information.txt"
    labels = parse_DATA_information(info_file) if info_file.exists() else []
    label_count = max(1, len(labels))

    if mode == "MERGED":
        if not labels:
            raise ValueError("MERGED 模式需要 DATA_information.txt 中至少有一个 label。")
        label = labels[0]  # Use first label for MERGED mode probe
        probe_path = project / label / "raw" / probe_filename
    elif mode == "SINGLE":
        if labels:
            # 单/多 label 都优先使用第一个 label 的 raw 目录（与数据转换管线一致）
            probe_path = project / labels[0] / "raw" / probe_filename
        else:
            # 无 label 时回退到项目级 raw 目录
            probe_path = project / "raw" / probe_filename
    else:
        raise ValueError(f"@MODE 只能是 SINGLE 或 MERGED，当前值：{mode}")
    probe = load_probe_json(probe_path)

    if "AUTO_ROLLBACK" in c:
        print("[WARN] AUTO_ROLLBACK is ignored: source .dat files are never replaced.", flush=True)
    if ignore_channels:
        print(f"[INFO] IGNORE_CHANNELS={ignore_channels}", flush=True)
        if not run_kilosort_accepts_bad_channels:
            print("[WARN] 当前 Kilosort 版本不支持 bad_channels，忽略 IGNORE_CHANNELS。", flush=True)
    print(f"[INFO] GROUP={group_name}, PROJECT={project}", flush=True)

    # 从配置中获取 DATA_TYPE，默认为 float32
    data_type = clean_inline_text(strip_quotes(c.get("DATA_TYPE", "float32")))
    dat_filename = f"combined_{data_type}.dat"
    print(f"[INFO] DATA_TYPE={data_type}, DAT_FILE={dat_filename}", flush=True)

    if mode == "SINGLE":
        if len(labels) > 1:
            # ========== SINGLE 模式 + 多个 label → 项目内并行 ==========
            print(f"[INFO] SINGLE 模式检测到 {len(labels)} 个 label，启用项目内并行", flush=True)

            # 自动检测 GPU 槽位
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "sorting_data_core",
                Path(__file__).resolve().parent.parent.parent / "workline" / "tab3_data_kilosort" / "sorting_data_core.py"
            )
            sdc = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sdc)
            data_format = clean_inline_text(strip_quotes(c.get("DATA_FORMAT", "BGI")))
            slots = sdc.auto_detect_gpu_slots(data_format)
            max_workers = min(len(labels), slots)
            print(f"[INFO] 项目内并行：{len(labels)} 个 label，并发数={max_workers}", flush=True)

            tasks = []
            pre_check_failed = []
            for label in labels:
                label_probe_path = project / label / "raw" / probe_filename
                label_dat = project / label / "raw" / dat_filename
                label_outdir = project / label / "sort"
                if not label_dat.exists():
                    err_msg = f"输入数据文件不存在：{label_dat}"
                    print(f"[SKIP] label={label}: {err_msg}", flush=True)
                    pre_check_failed.append({"label": label, "error": err_msg})
                    continue
                if not label_probe_path.exists():
                    err_msg = f"探针配置文件不存在：{label_probe_path}"
                    print(f"[SKIP] label={label}: {err_msg}", flush=True)
                    pre_check_failed.append({"label": label, "error": err_msg})
                    continue
                tasks.append({
                    "label": label,
                    "probe_path": label_probe_path,
                    "dat_path": label_dat,
                    "outdir": label_outdir,
                })

            if not tasks:
                # 所有 label 都预检失败，整个 block 失败
                details = "; ".join(f"{r['label']}: {r['error']}" for r in pre_check_failed)
                raise RunBlockError(f"所有 label 均不符合排序条件：{details}")

            from concurrent.futures import ProcessPoolExecutor, as_completed

            # 检测是否已在批处理 worker 进程中，防嵌套 ProcessPoolExecutor
            _batch_main_pid = int(os.environ.get("_BOC_BATCH_MAIN_PID", "0"))
            _in_batch_worker = (_batch_main_pid != 0 and os.getpid() != _batch_main_pid)

            failed_labels = list(pre_check_failed)
            success_count = 0

            actual_concurrent = len(tasks)

            if _in_batch_worker:
                # 已在 worker 进程中，串行跑 label 避免嵌套
                print(f"[INFO] 检测到批处理 worker 环境，label 间切换为串行模式", flush=True)
                for task in tasks:
                    result = _run_single_label(
                        task["label"], project_name, task["probe_path"], task["dat_path"],
                        task["outdir"], data_type, ignore_channels, use_tmpfs, cleanup,
                        tmpfs_dirname, completed_labels, completed_lock, total_labels,
                        labels_per_gpu=actual_concurrent,
                        kilosort_overrides=_KILOSORT_OVERRIDES,
                    )
                    if result["success"]:
                        success_count += 1
                    else:
                        failed_labels.append({
                            "label": result["label"],
                            "error": result.get("error", "未知错误"),
                        })
            else:
                with ProcessPoolExecutor(**_process_pool_kwargs(max_workers)) as executor:
                    futures = {
                        executor.submit(
                            _run_single_label,
                            task["label"], project_name, task["probe_path"], task["dat_path"],
                            task["outdir"], data_type, ignore_channels, use_tmpfs, cleanup,
                            tmpfs_dirname, completed_labels, completed_lock, total_labels,
                            labels_per_gpu=actual_concurrent,
                            kilosort_overrides=_KILOSORT_OVERRIDES,
                        ): task["label"]
                        for task in tasks
                    }
                    _LABEL_TIMEOUT = 7200  # 单 label 最长等待 2 小时
                    try:
                        for future in as_completed(futures, timeout=_LABEL_TIMEOUT):
                            result = future.result()
                            if result["success"]:
                                success_count += 1
                            else:
                                failed_labels.append({
                                    "label": result["label"],
                                    "error": result.get("error", "未知错误"),
                                })
                    except TimeoutError:
                        unfinished = [l for f, l in futures.items() if not f.done()]
                        print(f"[ERROR] 项目内并行排序超时（>{_LABEL_TIMEOUT}s），强制终止 {len(unfinished)} 个 label：{unfinished}", flush=True)
                        for f in futures:
                            f.cancel()
                        for lbl in unfinished:
                            failed_labels.append({"label": lbl, "error": f"排序超时（>{_LABEL_TIMEOUT}s）"})

            if failed_labels:
                print(f"\n[WARN] 本项目部分 label 排序失败（成功 {success_count}/{len(labels)}）：", flush=True)
                for rec in failed_labels:
                    print(f"  - {rec['label']}: {rec['error']}", flush=True)

            if success_count == 0:
                details = "; ".join(f"{r['label']}: {r['error']}" for r in failed_labels)
                raise RunBlockError(f"所有 label 排序失败：{details}")

            return  # SINGLE 多 label 并行处理完毕，直接返回

        else:
            # 单个 label 或没有 labels
            if labels:
                files = [project / labels[0] / "raw" / dat_filename]
                outdir = project / labels[0] / "sort"
            else:
                files = [project / "raw" / dat_filename]
                outdir = project / "sort"
    else:
        # MERGED 模式
        files = [project / l / "raw" / dat_filename for l in labels]
        outdir = project / "sort_merged" / "sort"

        # 生成 readme_merged.txt 说明文件
        # 参考 workline.py 的 read_source_paths_with_regex 函数，解析完整的4列格式
        info_file = project / "DATA_information.txt"
        print(f"[DEBUG] 检查 DATA_information.txt：{info_file}", flush=True)
        print(f"[DEBUG] 文件存在：{info_file.exists()}", flush=True)
        if info_file.exists():
            summary_items = []
            # 匹配数据行的正则表达式（4列：index, label, time, source_path）
            data_pattern = re.compile(r"(\d+)\s*\|\s*([^|]+)\s*\|\s*([^|]+)\s*\|\s*(.+)")
            with open(info_file, "r", encoding="utf-8") as f:
                content = f.read()

            lines = content.split("\n")
            print(f"[DEBUG] 文件共 {len(lines)} 行", flush=True)
            data_section_started = False
            for line_idx, line in enumerate(lines):
                line = line.strip()
                if len(line) > 80:
                    print(f"[DEBUG] 行 {line_idx}: {line[:80]}...", flush=True)

                # 检测数据部分的开始
                if "index | label | time" in line:
                    data_section_started = True
                    print(f"[DEBUG] 找到数据开始标记 at line {line_idx}", flush=True)
                    continue

                if data_section_started:
                    # 跳过分隔线
                    if line.startswith("-"):
                        continue

                    # 匹配数据行
                    match = data_pattern.match(line)
                    if match:
                        label = match.group(2).strip()
                        time_info = match.group(3).strip()
                        source_path = match.group(4).strip()

                        summary_items.append({
                            "label": label,
                            "time": time_info,
                            "source_path": source_path
                        })
                        print(f"[DEBUG] 解析成功：{label}, {time_info}", flush=True)

            print(f"[DEBUG] 共解析到 {len(summary_items)} 条数据", flush=True)
            if summary_items:
                data_format = strip_quotes(c.get("PROBE_JSON", "unknown"))
                sampling_rate = KILOSORT_CONFIG.get("sampling_rate", 0)
                write_readonly_order_summary_merged(
                    project / "sort_merged",
                    summary_items,
                    data_format,
                    sampling_rate
                )
            else:
                print(f"[WARN] 无法从 DATA_information.txt 解析到有效数据：{info_file}", flush=True)
                print(f"[DEBUG] 请检查文件格式是否正确（应包含 '# index | label | time' 头部）", flush=True)

    outdir.mkdir(exist_ok=True)

    # ========== 合并模式：复用或生成合并 dat 文件 ==========
    merged_dat_path = None
    source_files_to_delete = []
    if mode == "MERGED" and len(files) > 1:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "sorting_data_core",
            Path(__file__).resolve().parent.parent.parent / "workline" / "tab3_data_kilosort" / "sorting_data_core.py"
        )
        sdc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sdc)

        prep = sdc.prepare_merged_dat(
            project_path=project,
            labels=labels,
            dat_filename=dat_filename,
            probe_filename=probe_filename,
            copy_probe=True,
            data_type=data_type,
        )
        merged_dat_path = prep["merged_dat_path"]
        run_files = [merged_dat_path]
        source_files_to_delete = prep["source_files"]
    else:
        # 非合并模式：直接检查输入文件存在性
        for f in files:
            if not f.exists():
                raise FileNotFoundError(f"输入数据文件不存在：{f}")
        run_files = list(files)

    dev_shm_root = Path(os.environ.get("BOC_TMPFS_ROOT", "/dev/shm"))
    # 仅 Linux 支持 tmpfs (/dev/shm)
    if use_tmpfs and sys.platform != "linux":
        print("[WARN] tmpfs 仅支持 Linux 系统，USE_TMPFS 自动降级为 0。", flush=True)
        use_tmpfs = False
    elif use_tmpfs and not dev_shm_root.is_dir():
        print(f"[WARN] {dev_shm_root} 不可用，USE_TMPFS 自动降级为 0。", flush=True)
        use_tmpfs = False

    tmp_root = dev_shm_root / tmpfs_dirname
    tmpdir = tmp_root / f"{project.name}_{os.getpid()}_{int(time.time())}"
    tmpfs_active = False
    center_tracker = CenterTracker()
    root_logger = logging.getLogger()
    root_logger.addHandler(center_tracker)

    # 记录真实数据路径（用于最后修正 params.py，避免指向 tmpfs）
    canonical_dat_path = str(run_files[0]) if run_files else ""

    try:
        if use_tmpfs:
            try:
                tmpdir.mkdir(parents=True, exist_ok=True)
                tmp_run_files = []
                for f in run_files:
                    tmp = tmpdir / f"{project.name}__{f.parent.parent.name}__{f.name}"
                    tmp_run_files.append(copy_to_tmpfs(f, tmp))
                run_files = tmp_run_files
                tmpfs_active = True
                print(f"[INFO] tmpfs 就绪，共 {len(run_files)} 个文件：{run_files}", flush=True)
            except Exception as e:
                print(f"[WARN] tmpfs 准备失败，回退到原始数据文件：{e}", flush=True)
                run_files = [Path(canonical_dat_path)] if canonical_dat_path else []
                shutil.rmtree(tmpdir, ignore_errors=True)

        settings = {
            "n_chan_bin": probe["n_chan"],
            "fs": KILOSORT_CONFIG["sampling_rate"],
            **KILOSORT_CONFIG["settings"],
        }

        reporter = None
        try:
            run_kwargs = dict(
                settings=settings,
                probe=probe,
                filename=[str(f) for f in run_files] if len(run_files) > 1 else str(run_files[0]),
                results_dir=outdir,
                data_dtype=data_type,
                do_CAR=KILOSORT_CONFIG["do_CAR"],
                invert_sign=KILOSORT_CONFIG["invert_sign"],
                device=KILOSORT_CONFIG["device"],
                verbose_console=True,
                verbose_log=True,
            )
            if run_kilosort_accepts_bad_channels:
                run_kwargs["bad_channels"] = ignore_channels if ignore_channels else None
            if run_kilosort_accepts_progress_bar:
                # batch 模式下由外层统一控制全局 label 进度，内部 reporter 静默
                # 但通过 progress_callback 把合并模式下单个排序任务的进度
                # 映射为全局进度输出，避免批处理进度环一直卡在 0%。
                def _batch_progress_callback(internal_pct: int):
                    try:
                        if completed_labels is not None and completed_lock is not None and total_labels:
                            with completed_lock:
                                completed = completed_labels.value
                            global_pct = int((completed * 100 + internal_pct * label_count) / total_labels)
                        else:
                            global_pct = internal_pct
                        print(f"[STATUS] {project_name} 排序进度 {internal_pct}% (全局 {global_pct}%)", flush=True)
                        print(f"[PROGRESS] {global_pct}%", flush=True)
                    except Exception:
                        pass

                reporter = _ProgressReporter(project.name, silent=True, progress_callback=_batch_progress_callback)
                run_kwargs["progress_bar"] = reporter

            display_label = labels[0] if mode == "SINGLE" and labels else "merged"
            print(f"[STATUS] 正在处理：{project_name}/{display_label}", flush=True)

            run_kilosort_fn(**run_kwargs)

            if completed_labels is not None and completed_lock is not None and total_labels:
                new_completed = _increment_completed(completed_labels, completed_lock, label_count)
                _emit_label_progress(new_completed, total_labels, project_name,
                                     display_label, finished=True)

            # Kilosort 完成后删除源 dat 文件（避免 NFS .nfs 残留）
            for f in source_files_to_delete:
                try:
                    if f.exists():
                        f.unlink()
                        print(f"[INFO] 已删除源文件: {f}", flush=True)
                except Exception as e:
                    print(f"[WARN] 删除源文件失败: {f}, {e}", flush=True)

        except Exception as e:
            center_idx = center_tracker.last_center
            if center_idx is None:
                tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
                m = CENTER_ID_RE.search(tb)
                if m:
                    center_idx = int(m.group(1))
            channel_id, probe_xy = center_to_channel_info(center_idx, probe)
            raise RunBlockError(
                str(e),
                center_idx=center_idx,
                channel_id=channel_id,
                probe_xy=probe_xy,
            ) from e

    finally:
        root_logger.removeHandler(center_tracker)
        if reporter is not None:
            reporter.close()
        if tmpfs_active and cleanup:
            shutil.rmtree(tmpdir, ignore_errors=True)

        # 修复 params.py 中的 dat_path：指向真实数据文件（而非 tmpfs 临时路径）
        params_py = outdir / "params.py"
        _fix_params_dat_path(params_py, canonical_dat_path)


def _run_single_block(i: int, b: Dict, gcfg: Dict, total_blocks: int,
                      completed_labels=None, completed_lock=None, total_labels: int = 0,
                      batch_max_workers: int = 1,
                      kilosort_overrides: Dict[str, Any] = None) -> Dict:
    """在独立进程中执行单个 block 的排序任务。"""
    # spawn 启动方式下 worker 重新 import 模块，需重放 GUI 传入的高级参数
    _apply_kilosort_settings_overrides(kilosort_overrides)

    merged = dict(gcfg)
    merged.update(b)
    proj = str(resolve_project_dir(merged))
    project_name = clean_inline_text(strip_quotes(merged.get("PROJECT_NAME", "")))
    group = clean_inline_text(merged.get("GROUP_NAME", "")) or project_name or Path(proj).name

    print(f"\n===== RUN {i}/{total_blocks} | GROUP={group} =====", flush=True)
    try:
        run_block(b, gcfg, completed_labels=completed_labels,
                  completed_lock=completed_lock, total_labels=total_labels,
                  max_workers=batch_max_workers)
        return {"success": True, "run": i, "group": group}
    except Exception as e:
        err = traceback.format_exc()
        center_diag = format_center_diag(
            getattr(e, "center_idx", None),
            getattr(e, "channel_id", None),
            getattr(e, "probe_xy", None),
        )
        failure_rec = {
            "run": str(i),
            "group": group,
            "project": proj,
            "message": str(e).replace("\n", "\\n").replace("\t", " "),
            "channel_hint": center_diag or "N/A",
        }
        if center_diag:
            print(f"[DIAG] RUN {i} GROUP={group} likely problematic channel: {center_diag}", flush=True)
        print(f"[ERROR] RUN {i} GROUP={group} ({proj}) failed, will continue with next.\n{err}")
        return {"success": False, "failure": failure_rec}


# ============================================================
# 7) 入口 main
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None,
                        help="Kilosort 配置文件路径（默认使用当前目录 kilosort_order.txt）")
    parser.add_argument("--unit-index", type=int, default=None,
                        help="Slurm array task 索引：只处理第 N 个 unit（1-based）")
    parser.add_argument("--batch_max_workers", type=int, default=0,
                        help="Batch 项目间最大并发数，0=自动检测（默认），1=串行")
    parser.add_argument("--kilosort_settings", type=str, default=None,
                        help="JSON格式的Kilosort高级参数（GUI批处理界面传入）")
    parser.add_argument("--stop-flag-file", type=str, default=None,
                        help="停止标志文件路径；当该文件存在时任务协作退出")
    args = parser.parse_args()

    if args.stop_flag_file:
        os.environ["BOC_STOP_FLAG_FILE"] = args.stop_flag_file

    # 处理kilosort_settings参数（GUI批处理界面传入，覆盖KILOSORT_CONFIG默认值）
    ks_overrides: Dict[str, Any] = {}
    if args.kilosort_settings:
        try:
            user_settings = json.loads(args.kilosort_settings)
            if "do_CAR" in user_settings:
                ks_overrides["do_CAR"] = bool(user_settings.pop("do_CAR"))
            ks_overrides["settings"] = user_settings
            _apply_kilosort_settings_overrides(ks_overrides)
            print(f"[INFO] Kilosort settings: {KILOSORT_CONFIG['settings']}", flush=True)
            print(f"[INFO] do_CAR: {KILOSORT_CONFIG['do_CAR']}", flush=True)
        except Exception as e:
            print(f"[WARN] Kilosort高级参数解析失败，使用默认值: {e}", flush=True)

    if args.config:
        order = Path(args.config).resolve()
    else:
        cwd = Path.cwd()
        order = (cwd / DEFAULT_ORDER_FILE).resolve()

    if not order.exists() or not order.is_file():
        raise FileNotFoundError(
            f"未找到配置文件：{order}\n"
            f"请先编辑好 {DEFAULT_ORDER_FILE}，并确保它位于当前工作目录后再运行脚本。"
        )
    print(f"[INFO] 将从当前工作目录读取配置文件：{order}", flush=True)

    globals_, blocks = parse_kilosort_order(order)

    # 单 unit 模式（Slurm array task）
    if args.unit_index is not None:
        # 多资源组时，array task id 是组内索引，需映射回原始 unit index
        raw_idx = args.unit_index
        index_map_path = os.environ.get("BOC_UNIT_INDEX_MAP")
        if index_map_path:
            try:
                with open(index_map_path, "r", encoding="utf-8") as f:
                    mapping = json.load(f)
                raw_idx = int(mapping[str(args.unit_index)])
                print(f"[INFO] unit-index 映射：{args.unit_index} -> {raw_idx}", flush=True)
            except Exception as e:
                print(f"[ERROR] 单元索引映射读取失败（BOC_UNIT_INDEX_MAP={index_map_path}）：{e}", flush=True)
                sys.exit(1)

        units = build_kilosort_units(order, globals_, blocks)
        if not (1 <= raw_idx <= len(units)):
            raise IndexError(f"--unit-index {raw_idx} 超出范围 [1, {len(units)}]")
        unit = units[raw_idx - 1]
        success = _run_kilosort_unit(order, globals_, blocks, unit)
        print(f"[STATUS] 单元 {raw_idx} 处理结果：{'成功' if success else '失败'}", flush=True)
        print(f"[PROGRESS] 100%", flush=True)
        if not success:
            sys.exit(1)
        return

    # Slurm 自调度（支持按 block 指定 GPU 型号）
    scheduler = globals_.get("SCHEDULER", "LOCAL").upper()
    if scheduler == "SLURM":
        units = build_kilosort_units(order, globals_, blocks)
        if not units:
            print("[ERROR] 未解析到任何可处理单元。", flush=True)
            sys.exit(1)
        job_name = globals_.get("SLURM_JOB_NAME", "ks_batch") or "ks_batch"
        slurm_units = [
            slurm_scheduler.SlurmUnit(
                index=u.index,
                name=(
                    f"{u.project_name}_{u.labels[0]}_to_{u.labels[-1]}"
                    if u.labels
                    else (
                        f"{u.project_name}_{u.mode}_b{u.block_idx}_to_b{u.packed_blocks[-1]}"
                        if u.packed_blocks
                        else f"{u.project_name}_{u.label or u.mode}"
                    )
                ),
                resources=u.resources,
            )
            for u in units
        ]
        slurm_result = slurm_scheduler.maybe_run_slurm_units(
            order_path=order,
            directives=globals_,
            units=slurm_units,
            job_name=job_name,
            unit_command_factory=lambda task_idx: [
                sys.executable,
                str(Path(__file__).resolve()),
                "--config",
                str(order),
                "--unit-index",
                task_idx,
                *(["--kilosort_settings", args.kilosort_settings]
                  if args.kilosort_settings else []),
            ],
        )
        if slurm_result is not None:
            success, message = slurm_result
            if success:
                print(f"[STATUS] {message}", flush=True)
                print("[PROGRESS] 100%", flush=True)
            else:
                print(f"[ERROR] {message}", flush=True)
                sys.exit(1)
            return

    # 本地模式（GUI）：默认关闭 tmpfs，仅在配置中显式指定 USE_TMPFS=1 时启用
    globals_.setdefault("USE_TMPFS", "0")

    # 本地模式：保持原有逻辑不变
    total_labels = _count_total_labels(blocks, globals_)
    # 使用 Manager.Value/Lock 以兼容 spawn 启动方式的 ProcessPoolExecutor
    manager = multiprocessing.Manager()
    completed_labels = manager.Value('i', 0)
    completed_lock = manager.Lock()
    print(f"[INFO] 批量排序总 label 数：{total_labels}", flush=True)
    failures: List[Dict[str, str]] = []

    batch_max_workers = args.batch_max_workers
    if batch_max_workers == 0:
        # 自动检测：使用第一个项目的 data_format 估算
        first_format = "BGI"
        if blocks:
            merged = dict(globals_)
            merged.update(blocks[0])
            first_format = clean_inline_text(strip_quotes(merged.get("DATA_FORMAT", "BGI")))
        # 从 sorting_data_core 导入自动检测函数
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "sorting_data_core",
            Path(__file__).resolve().parent.parent.parent / "workline" / "tab3_data_kilosort" / "sorting_data_core.py"
        )
        sdc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sdc)
        batch_max_workers = sdc.auto_detect_gpu_slots(first_format)
        print(f"[INFO] 自动检测 batch_max_workers={batch_max_workers} (format={first_format})", flush=True)

    if batch_max_workers == 1 or len(blocks) == 1:
        # 串行处理
        cancelled = False
        for i, b in enumerate(blocks, 1):
            if _is_stop_requested():
                cancelled = True
                break
            result = _run_single_block(i, b, globals_, len(blocks),
                                       completed_labels=completed_labels,
                                       completed_lock=completed_lock,
                                       total_labels=total_labels,
                                       batch_max_workers=batch_max_workers,
                                       kilosort_overrides=ks_overrides)
            if not result["success"]:
                failures.append(result["failure"])
                print(f"[INFO] 项目失败：{result['failure'].get('group', 'UNKNOWN')} ({i}/{len(blocks)})", flush=True)
            else:
                print(f"[INFO] 已完成项目：{result.get('group', 'UNKNOWN')} ({i}/{len(blocks)})", flush=True)
        if cancelled:
            print("[STATUS] 任务已取消", flush=True)
            sys.exit(1)
    else:
        # 并行处理多个项目
        from concurrent.futures import ProcessPoolExecutor, as_completed
        print(f"[INFO] Batch 并行模式：{len(blocks)} 个项目，并发数={batch_max_workers}", flush=True)
        print(f"[STATUS] 开始批量排序：{len(blocks)} 个项目", flush=True)

        # 设置环境变量标记主进程，供 run_block 检测是否在 worker 中（防嵌套进程池）
        os.environ["_BOC_BATCH_MAIN_PID"] = str(os.getpid())

        completed_count = 0
        cancelled = False
        try:
            with ProcessPoolExecutor(**_process_pool_kwargs(batch_max_workers)) as executor:
                futures = {
                    executor.submit(_run_single_block, i, b, globals_, len(blocks),
                                    completed_labels, completed_lock, total_labels,
                                    batch_max_workers, ks_overrides): i
                    for i, b in enumerate(blocks, 1)
                }
                _BATCH_TIMEOUT = 14400  # 单 block 最长等待 4 小时
                try:
                    for future in as_completed(futures, timeout=_BATCH_TIMEOUT):
                        result = future.result()
                        if not result["success"]:
                            failures.append(result["failure"])
                        else:
                            completed_count += 1
                        if _is_stop_requested():
                            cancelled = True
                            for f in futures:
                                f.cancel()
                            break
                except TimeoutError:
                    unfinished = [i for f, i in futures.items() if not f.done()]
                    print(f"[ERROR] 批量排序超时（>{_BATCH_TIMEOUT}s），强制终止 {len(unfinished)} 个未完成任务", flush=True)
                    for f in futures:
                        f.cancel()
                    for i in unfinished:
                        failures.append({"run": str(i), "group": "UNKNOWN", "project": "UNKNOWN",
                                         "message": f"排序超时（>{_BATCH_TIMEOUT}s）", "channel_hint": "N/A"})
        finally:
            os.environ.pop("_BOC_BATCH_MAIN_PID", None)

        if cancelled:
            print("[STATUS] 任务已取消", flush=True)
            sys.exit(1)

    if total_labels and not failures:
        print(f"[STATUS] 已完成批量排序", flush=True)
        print(f"[PROGRESS] 100%", flush=True)

    print("\n[DONE] All Kilosort jobs finished")
    if failures:
        print("\n[SUMMARY] Failed runs:")
        for rec in failures:
            print(
                f" - RUN {rec['run']} | GROUP={rec['group']} | PROJECT={rec['project']} "
                f"| channel_hint: {rec['channel_hint']} | error: {rec['message']}"
            )

        report_path = Path("kilosort_failed_runs.txt").resolve()
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# Failed Kilosort runs\n")
            f.write("# run\tgroup\tproject\tchannel_hint\terror\n")
            for rec in failures:
                f.write(
                    f"{rec['run']}\t{rec['group']}\t{rec['project']}\t"
                    f"{rec['channel_hint']}\t{rec['message']}\n"
                )
        print(f"[SUMMARY] 失败记录已写入：{report_path}")
    else:
        print("\n[SUMMARY] All runs succeeded")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _install_sigterm_handler()
    try:
        main()
    except Exception as e:
        print(f"[FATAL] 程序异常退出：{e}", flush=True)
        traceback.print_exc()
        sys.exit(1)
