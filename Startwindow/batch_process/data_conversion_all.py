"""
combine_to_dat.py (multi-run)

运行环境说明：
- 本脚本应在支持 spikeinterface 的 Python 环境中运行。
- 为便于 PyInstaller 打包发布，脚本不再进行 conda 环境自动切换。

新增：支持一个 conversion_order.txt 包含多轮任务：
- 全局默认指令（文件开头的 @KEY=VALUE）
- 每轮任务用 @BEGIN ... @END 包裹
- 每轮必须提供 @PROJECT_NAME，数据行 path<TAB>label
"""

from __future__ import annotations

from pathlib import Path
import dataclasses
import os
import sys
import stat
import re
import shlex
import datetime
import json
import traceback
import shutil
DEFAULT_ORDER_FILE = "conversion_order.txt"

import numpy as np
from concurrent.futures import ThreadPoolExecutor


def _is_stop_requested() -> bool:
    """检查是否设置了停止标志文件。"""
    path = os.environ.get("BOC_STOP_FLAG_FILE")
    if not path:
        return False
    return Path(path).exists()


def _install_sigterm_handler() -> None:
    """注册 SIGTERM/SIGINT 处理器，把"收到终止信号"转换为"协作式停止"。

    Slurm 的 scancel 会向作业发送 SIGTERM；默认行为是立即终止进程，导致
    正在写入的输出/子线程无法被清理。这里在收到信号时只做最轻量操作——
    触碰停止标志文件并打印日志；真正的退出由主循环的 _is_stop_requested()
    检查点接管。由于同一作业的父子进程共享同一个 BOC_STOP_FLAG_FILE
    （经 sbatch 环境继承），触碰该文件即可让整个作业协作退出。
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


def _cleanup_on_stop(out_path: Path) -> None:
    """取消时删除半成品输出。"""
    if out_path and out_path.exists():
        try:
            out_path.unlink()
            print(f"[INFO] 取消后已清理：{out_path}", flush=True)
        except Exception as e:
            print(f"[WARN] 清理失败 {out_path}: {e}", flush=True)


_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)
from workline.tab1_data_conversion import BGI_convert_data
from workline.tab1_data_conversion import MaxWell_convert_data
from workline.tab1_data_conversion import MCS_convert_data
from workline.tab1_data_conversion import BRW_convert_data
from workline.tab1_data_conversion.chunked_binary_writer import (
    ConversionCancelledError,
    write_recording_chunked,
)

try:
    import slurm_scheduler
except ImportError:
    # 兼容直接通过 sys.path 导入的场景
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import slurm_scheduler


# ============================================================
# Basic utils
# ============================================================

def _load_spikeinterface_modules():
    """Lazy-load optional spikeinterface modules.

    This keeps BGI-only PyInstaller builds lightweight and avoids forcing
    spikeinterface to be present at startup.
    """
    try:
        import importlib

        se = importlib.import_module("spikeinterface.extractors")
        core = importlib.import_module("spikeinterface.core")
        write_binary_recording = getattr(core, "write_binary_recording")
        return se, write_binary_recording
    except Exception as e:
        msg = '[ERROR] 未安装或未打包 spikeinterface：pip install "spikeinterface[full]"'
        if getattr(sys, "frozen", False):
            msg += (
                "；若使用 PyInstaller 打包且需要 MCS 模式，"
                "请加入 hidden-import: spikeinterface.extractors, spikeinterface.core"
            )
        raise ImportError(msg) from e

def strip_quotes(s: str) -> str:
    s = s.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s


def _split_order_line(line: str) -> list[str]:
    line = line.strip()
    if "\t" in line:
        return [p.strip() for p in line.split("\t") if p.strip() != ""]
    # posix=False：避免 shlex 把 Windows 路径的反斜杠当作转义符吞掉
    return [strip_quotes(p) for p in shlex.split(line, posix=False)]


def _is_header_row(col1: str, col2: str) -> bool:
    c1 = col1.strip().lower()
    c2 = col2.strip().lower()
    if (c1, c2) in {("path", "label"), ("filepath", "label"), ("file", "label"),
                    ("data_path", "label"), ("source_path", "label"),
                    ("路径", "标签"), ("数据路径", "标签"), ("文件路径", "标签")}:
        return True
    if (("path" in c1) or ("路径" in c1)) and (("label" in c2) or ("标签" in c2)):
        return True
    return False


def _parse_order_directive(line: str) -> tuple[str, str] | None:
    s = line.strip()
    if not s.startswith("@"):
        return None
    if "#" in s:
        s = s.split("#", 1)[0].rstrip()
    m = re.match(r"^@([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)\s*$", s)
    if not m:
        raise ValueError(f"[ERROR] 指令行格式错误：{line.rstrip()}\n期望：@KEY=VALUE")
    key = m.group(1).upper()
    val = strip_quotes(m.group(2).strip())
    return key, val


def _parse_float_pos(v: str, key: str) -> float:
    try:
        x = float(v.strip())
    except Exception:
        raise ValueError(f"[ERROR] @{key} 不是合法数字：{v}")
    if x <= 0:
        raise ValueError(f"[ERROR] @{key} 必须 > 0，但得到：{v}")
    return x


def _parse_bool01(v: str, key: str) -> int:
    vv = v.strip()
    if vv not in ("0", "1"):
        raise ValueError(f"[ERROR] @{key} 只能是 0 或 1，但得到：{v}")
    return int(vv)


def _chunk_bytes_from_sources(order_chunk_gb: float | None) -> int:
    # 1) conversion_order.txt
    if order_chunk_gb is not None:
        return int(order_chunk_gb * 1024**3)
    # 2) env
    env = os.environ.get("BOC_CHUNK_GB", "").strip()
    if env:
        try:
            gb = float(env)
            if gb <= 0:
                raise ValueError
            return int(gb * 1024**3)
        except Exception:
            print(f"[WARN] BOC_CHUNK_GB={env} 解析失败，忽略。", flush=True)
    # 3) default
    return 2 * 1024**3


def _max_workers() -> int:
    """本地/Slurm 环境下根据运行环境限制线程池大小。"""
    return slurm_scheduler.get_io_worker_count()


# ============================================================
# Slurm unit helpers
# ============================================================

@dataclasses.dataclass
class ConversionUnit:
    """单个转换任务单元（对应一行 path<TAB>label）。"""
    index: int
    block_idx: int
    item_idx: int
    src_path: Path
    label: str
    directives: dict[str, str]


def build_conversion_units(global_dir: dict[str, str], blocks: list[RunBlock]) -> list[ConversionUnit]:
    """把所有 block 的 items 扁平化为全局 unit 列表。"""
    units: list[ConversionUnit] = []
    idx = 0
    for bi, blk in enumerate(blocks, start=1):
        merged = merge_directives(global_dir, blk.directives)
        for ii, (src_path, label) in enumerate(blk.items, start=1):
            idx += 1
            units.append(ConversionUnit(
                index=idx,
                block_idx=bi,
                item_idx=ii,
                src_path=src_path,
                label=label,
                directives=merged,
            ))
    return units


def _process_single_unit(unit: ConversionUnit, order_path: Path) -> dict:
    """处理一个 unit（在 Slurm array task 中调用）。"""
    if _is_stop_requested():
        print(f"[STATUS] UNIT {unit.index} 收到取消信号，跳过处理", flush=True)
        return {"status": "cancelled", "src": unit.src_path.resolve(), "label": unit.label, "dur_s": None}

    d = unit.directives
    fmt = d.get("FORMAT", "").upper()
    project_root = d.get("PROJECT_ROOT", "")
    project_name = d.get("PROJECT_NAME", "")
    if not project_name:
        project_name = f"<block#{unit.block_idx}>"

    allow_overwrite = bool(_parse_bool01(d.get("ALLOW_OVERWRITE", "0"), "ALLOW_OVERWRITE"))
    force_regen = bool(_parse_bool01(d.get("FORCE_REGEN_DATA_information", "0"), "FORCE_REGEN_DATA_information"))

    expected_sampling_rate = None
    if "SAMPLING_RATE" in d:
        expected_sampling_rate = _parse_float_pos(d["SAMPLING_RATE"], "SAMPLING_RATE")
    sampling_rate_hz = expected_sampling_rate if expected_sampling_rate is not None else 20000.0

    chunk_gb = None
    if "CHUNK_GB" in d:
        chunk_gb = _parse_float_pos(d["CHUNK_GB"], "CHUNK_GB")
    chunk_bytes = _chunk_bytes_from_sources(chunk_gb)
    data_dtype = d.get("DATA_TYPE", "float32")

    base_dir = Path(project_root).expanduser().resolve() / project_name
    base_dir.mkdir(parents=True, exist_ok=True)

    src_path = unit.src_path
    label = unit.label
    out_label_dir = base_dir / label
    out_path = out_label_dir / "raw" / f"combined_{data_dtype}.dat"

    print(f"\n[UNIT {unit.index}] block={unit.block_idx} item={unit.item_idx} label={label}", flush=True)
    print(f"[SRC] {src_path}", flush=True)
    print(f"[OUT] {out_path}", flush=True)

    if out_path.exists() and not allow_overwrite:
        print("[SKIP] 输出已存在，跳过。", flush=True)
        return {"status": "skipped", "src": src_path.resolve(), "label": label, "dur_s": None}

    try:
        last_pct = -1

        def _progress_callback(progress, current, total):
            nonlocal last_pct
            pct = int(progress)
            if pct != last_pct:
                print(f"[PROGRESS] {pct}%", flush=True)
                last_pct = pct
            return not _is_stop_requested()

        if fmt == "BGI":
            readme_src = src_path / "Readme.json"
            if readme_src.exists():
                raw_out_dir = out_label_dir / "raw"
                raw_out_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(readme_src), str(raw_out_dir / "Readme.json"))

            BGI_converter = BGI_convert_data.convert_data(
                src_data_path=str(src_path),
                output_path=str(out_label_dir),
                data_format=fmt,
                data_accuracy=data_dtype,
            )
            n_samples = BGI_converter.BGI_convert(target_chunk_bytes=chunk_bytes)
            dur_s = n_samples / sampling_rate_hz if sampling_rate_hz > 0 else None

        elif fmt == "MCS":
            raw_out_dir = out_label_dir / "raw"
            raw_out_dir.mkdir(parents=True, exist_ok=True)
            MCS_converter = MCS_convert_data.convert_data(
                src_data_path=str(src_path),
                output_path=str(out_label_dir),
                data_format=fmt,
                data_accuracy=data_dtype,
            )
            dur_s = MCS_converter.MCS_convert(progress_callback=_progress_callback)

        elif fmt == "MAXWELL":
            raw_out_dir = out_label_dir / "raw"
            raw_out_dir.mkdir(parents=True, exist_ok=True)
            MaxWell_converter = MaxWell_convert_data.convert_data(
                src_data_path=str(src_path),
                output_path=str(out_label_dir),
                data_format=fmt,
                data_accuracy=data_dtype,
            )
            dur_s = MaxWell_converter.MaxWell_convert(progress_callback=_progress_callback)

        elif fmt == "3BRAIN":
            raw_out_dir = out_label_dir / "raw"
            raw_out_dir.mkdir(parents=True, exist_ok=True)
            BRW_converter = BRW_convert_data.convert_data(
                src_data_path=str(src_path),
                output_path=str(out_label_dir),
                data_format=fmt,
                data_accuracy=data_dtype,
            )
            dur_s = BRW_converter.BRW_convert(progress_callback=_progress_callback)
        else:
            raise ValueError(f"[ERROR] 不支持的 FORMAT：{fmt}，支持 BGI / MCS / MaxWell / 3Brain")

        print("[OK] 转换完成。", flush=True)
        return {"status": "ok", "src": src_path.resolve(), "label": label, "dur_s": dur_s}
    except ConversionCancelledError:
        _cleanup_on_stop(out_path)
        return {"status": "cancelled", "src": src_path.resolve(), "label": label, "dur_s": None}
    except Exception as e:
        if _is_stop_requested():
            _cleanup_on_stop(out_path)
            return {"status": "cancelled", "src": src_path.resolve(), "label": label, "dur_s": None}
        err_tb = traceback.format_exc()
        print("[FAIL] 本条处理失败。", flush=True)
        print(f"[ERROR] {e}", flush=True)
        return {
            "status": "fail",
            "src": src_path.resolve(),
            "label": label,
            "dur_s": None,
            "error": str(e),
            "traceback": err_tb.strip(),
            "out": str(out_path),
        }


def _write_readmes_after_slurm(order_path: Path, global_dir: dict[str, str], blocks: list[RunBlock]):
    """Slurm array 每个 task 只处理单个 item，任务完成后由主进程统一生成 README。"""
    for bi, blk in enumerate(blocks, start=1):
        d = merge_directives(global_dir, blk.directives)
        project_root = d.get("PROJECT_ROOT", "")
        project_name = d.get("PROJECT_NAME", "")
        if not project_name:
            project_name = f"<block#{bi}>"
        fmt = d.get("FORMAT", "").upper()
        force_regen = bool(_parse_bool01(d.get("FORCE_REGEN_DATA_information", "0"), "FORCE_REGEN_DATA_information"))
        sampling_rate_hz = 20000.0
        if "SAMPLING_RATE" in d:
            sampling_rate_hz = _parse_float_pos(d["SAMPLING_RATE"], "SAMPLING_RATE")
        data_dtype = d.get("DATA_TYPE", "float32")

        base_dir = Path(project_root).expanduser().resolve() / project_name
        item_stats: dict[Path, tuple[int | None, float | None, str | None, str | None]] = {}
        for src_path, label in blk.items:
            out_path = base_dir / label / "raw" / f"combined_{data_dtype}.dat"
            if out_path.exists():
                item_stats[src_path.resolve()] = (None, None, None, None)
            else:
                item_stats[src_path.resolve()] = (None, None, None, None)
        try:
            write_readonly_order_summary(
                project_dir=base_dir,
                items=blk.items,
                project_name=project_name,
                data_format=fmt,
                source_order_path=order_path,
                sampling_rate_hz=sampling_rate_hz,
                item_stats=item_stats,
                force_regen=force_regen,
            )
        except Exception as e:
            print(f"[WARN] block#{bi} README 生成失败：{e}", flush=True)


# ============================================================
# Multi-run order parser
# ============================================================

class RunBlock:
    def __init__(self, directives: dict[str, str], items: list[tuple[Path, str]]):
        self.directives = directives
        self.items = items


def parse_multi_run_order(order_path: Path) -> tuple[dict[str, str], list[RunBlock]]:
    """
    支持：
      - 全局默认指令：文件开头的 @KEY=VALUE（不在 @BEGIN..@END 里）
      - 多轮 block：@BEGIN ... @END
        block 内可写 @KEY=VALUE 覆盖全局
        数据行：path<TAB>label（可有表头行 path label）
    返回：
      global_directives, blocks
    """
    order_path = Path(order_path).resolve()
    cfg_name = order_path.name
    if not order_path.exists() or not order_path.is_file():
        raise FileNotFoundError(f"[ERROR] 配置文件不存在：{order_path}")

    global_dir: dict[str, str] = {}
    blocks: list[RunBlock] = []

    in_block = False
    block_dir: dict[str, str] = {}
    block_items: list[tuple[Path, str]] = []
    header_checked = False

    with open(order_path, "r", encoding="utf-8") as f:
        for ln, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            up = line.upper()

            if up == "@BEGIN":
                if in_block:
                    raise ValueError(f"[ERROR] {cfg_name} 第 {ln} 行：嵌套 @BEGIN 不允许。")
                in_block = True
                block_dir = {}
                block_items = []
                header_checked = False
                continue

            if up == "@END":
                if not in_block:
                    raise ValueError(f"[ERROR] {cfg_name} 第 {ln} 行：@END 但未处于 block。")
                # finalize
                if "PROJECT_NAME" not in block_dir:
                    raise ValueError(f"[ERROR] {cfg_name}：某个 @BEGIN..@END block 缺少 @PROJECT_NAME")
                if not block_items:
                    raise ValueError(f"[ERROR] {cfg_name}：项目 {block_dir.get('PROJECT_NAME')} 没有数据行")
                blocks.append(RunBlock(block_dir, block_items))
                in_block = False
                continue

            # directives
            if line.startswith("@") and "=" in line:
                kv = _parse_order_directive(raw)
                if kv is None:
                    continue
                k, v = kv
                if in_block:
                    block_dir[k] = v
                else:
                    global_dir[k] = v
                continue

            # data lines only allowed inside block
            if not in_block:
                raise ValueError(
                    f"[ERROR] {cfg_name} 第 {ln} 行：检测到数据行但不在 @BEGIN..@END 内。\n"
                    f"请把数据行放到某个 block 里面。"
                )

            parts = _split_order_line(raw)
            if len(parts) < 2:
                raise ValueError(f"[ERROR] {cfg_name} 第 {ln} 行：需要两列 path label。原始行：{raw.rstrip()}")

            if not header_checked:
                header_checked = True
                if _is_header_row(parts[0], parts[1]):
                    continue

            p = Path(strip_quotes(parts[0])).expanduser()
            if not p.is_absolute():
                raise ValueError(f"[ERROR] {cfg_name} 第 {ln} 行：路径不是绝对路径：{p}")
            label = parts[1].strip()
            block_items.append((p.resolve(), label))

    if in_block:
        raise ValueError(f"[ERROR] {cfg_name}：文件结束但仍处于 @BEGIN block，缺少 @END。")

    if not blocks:
        raise ValueError(f"[ERROR] {cfg_name}：未解析到任何 @BEGIN..@END block。")

    return global_dir, blocks


def merge_directives(global_dir: dict[str, str], block_dir: dict[str, str]) -> dict[str, str]:
    merged = dict(global_dir)
    merged.update(block_dir)
    return merged


# ============================================================
# README generation
# ============================================================

def write_readonly_order_summary(
    project_dir: Path,
    items: list[tuple[Path, str]],
    project_name: str,
    data_format: str,
    source_order_path: Path,
    sampling_rate_hz: float,
    item_stats: dict[Path, tuple[int | None, float | None, str | None, str | None]],
    force_regen: bool = False,
) -> Path:
    project_dir = project_dir.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    out_file = project_dir / "DATA_information.txt"
    if out_file.exists() and not force_regen:
        print(f"[INFO] DATA_information.txt 已存在，保持原样：{out_file}", flush=True)
        return out_file

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    lines.append("# ==========================================================")
    lines.append("# Project Order Summary (AUTO-GENERATED, READ-ONLY)")
    lines.append("# Do NOT modify this file.")
    lines.append("# ==========================================================")
    lines.append(f"# Project name : {project_name}")
    lines.append(f"# Data format  : {data_format}")
    lines.append(f"# Sampling rate: {sampling_rate_hz:.6f} Hz")
    lines.append(f"# Generated at : {now}")
    lines.append(f"# Source file  : {source_order_path.resolve()}")
    lines.append("# ==========================================================\n")

    lines.append("# index | label | time(ms) | source_path")
    lines.append("-" * 110)
    for idx, (src, label) in enumerate(items, start=1):
        samples, duration_s, start_time, end_time = item_stats.get(src.resolve(), (None, None, None, None))
        time_str = f"{duration_s * 1000.0:.3f}" if duration_s is not None else "N/A"
        lines.append(f"{idx:<6} | {label:<20} | {time_str:<12} | {src.resolve()}")

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    try:
        os.chmod(out_file, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    except Exception:
        pass

    print(f"[INFO] 已生成只读说明文件：{out_file}", flush=True)
    return out_file


# ============================================================
# BGI combine (optimized big-chunk sequential write)
# ============================================================

def build_channel_file_list(raw_dir: Path) -> list[Path]:
    files = []
    for row in range(1, 17):
        for col in range(1, 17):
            name = f"channel{row:02d}_{col:02d}"
            f = raw_dir / name / f"{name}_0.dat"
            if not f.exists():
                raise FileNotFoundError(f"缺少数据文件：{f}")
            files.append(f)
    return files


def _bgi_samples_from_raw(raw_dir: Path, dtype=np.float32) -> int:
    # 取第一个通道文件计算样本数（单通道）
    ch0 = raw_dir / "channel01_01" / "channel01_01_0.dat"
    if not ch0.exists():
        raise FileNotFoundError(f"缺少数据文件：{ch0}")
    itemsize = np.dtype(dtype).itemsize
    size = ch0.stat().st_size
    if size % itemsize != 0:
        raise ValueError(f"[ERROR] 通道文件大小异常，无法整除 dtype 大小：{ch0}")
    return size // itemsize


def _read_bgi_readme(src_dir: Path) -> tuple[float, str, str, datetime.datetime, datetime.datetime]:
    readme_path = src_dir / "Readme.json"
    if not readme_path.exists():
        raise FileNotFoundError(f"[ERROR] 未找到 Readme.json：{readme_path}")
    with open(readme_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    info = data.get("RecordInformation", {})
    sr_raw = info.get("SamplingRate")
    start_raw = info.get("StartTime")
    end_raw = info.get("EndTime")
    if sr_raw is None or start_raw is None or end_raw is None:
        raise ValueError(f"[ERROR] Readme.json 缺少 SamplingRate/StartTime/EndTime：{readme_path}")
    try:
        sr = float(sr_raw)
    except Exception:
        raise ValueError(f"[ERROR] SamplingRate 不是合法数字：{sr_raw} ({readme_path})")
    try:
        start_dt = datetime.datetime.strptime(start_raw, "%Y-%m-%d %H:%M:%S")
        end_dt = datetime.datetime.strptime(end_raw, "%Y-%m-%d %H:%M:%S")
    except Exception:
        raise ValueError(f"[ERROR] StartTime/EndTime 格式错误：{start_raw} / {end_raw} ({readme_path})")
    return sr, start_raw, end_raw, start_dt, end_dt

def combine_channels_to_dat(
    raw_dir: Path,
    out_path: Path,
    dtype=np.float32,
    target_chunk_bytes: int = 2 * 1024**3,
    allow_overwrite: bool = False,
):
    raw_dir = Path(raw_dir).resolve()
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"[ERROR] Raw 目录不存在：{raw_dir}")

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        if not allow_overwrite:
            raise FileExistsError(f"[ERROR] 输出已存在（不允许覆盖）：{out_path}")
        out_path.unlink()

    ch_files = build_channel_file_list(raw_dir)
    if len(ch_files) != 256:
        raise RuntimeError(f"[ERROR] 通道数量异常：{len(ch_files)}（应为 256）")

    empty = [f for f in ch_files if f.stat().st_size == 0]
    if empty:
        raise ValueError("[ERROR] 存在 0 字节通道文件：\n" + "\n".join(str(x) for x in empty))

    mmaps = []
    n_samples = None
    for f in ch_files:
        mm = np.memmap(f, mode="r", dtype=dtype)
        if n_samples is None:
            n_samples = mm.shape[0]
        elif mm.shape[0] != n_samples:
            raise ValueError(f"[ERROR] 文件长度不一致：{f}")
        mmaps.append(mm)

    n_channels = 256
    bytes_per_sample = np.dtype(dtype).itemsize * n_channels
    chunk_samples = max(1, target_chunk_bytes // bytes_per_sample)
    total_bytes = int(n_samples) * n_channels * np.dtype(dtype).itemsize

    print(f"[INFO] Raw 数据目录: {raw_dir}", flush=True)
    print(f"[INFO] 输出文件路径: {out_path}", flush=True)
    print(f"[INFO] 通道数: {n_channels}，每通道采样点: {n_samples}", flush=True)
    print(f"[INFO] chunk: {chunk_samples} samples (~{(chunk_samples * bytes_per_sample)/1e6:.1f} MB/块)", flush=True)
    print(f"[INFO] 输出大小: ~{total_bytes/(1024**3):.2f} GiB", flush=True)

    with open(out_path, "wb") as f:
        f.truncate(total_bytes)

    # 多线程并行读取各通道
    MAX_WORKERS = _max_workers()

    def _read_channel(args):
        ch_idx, mm, start, end = args
        return ch_idx, mm[start:end]

    with open(out_path, "r+b", buffering=0) as f:
        for start in range(0, n_samples, chunk_samples):
            end = min(start + chunk_samples, n_samples)
            blen = end - start

            # 提前输出当前块，避免长时间无日志
            print(f"[INFO] 正在处理块：samples {start} - {end} ({100*end/n_samples:.1f}%)", flush=True)

            block = np.empty((blen, n_channels), dtype=dtype)

            # 并行读取各通道到 block
            tasks = [(ch_idx, mmaps[ch_idx], start, end) for ch_idx in range(n_channels)]
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                for ch_idx, data in executor.map(_read_channel, tasks):
                    block[:, ch_idx] = data

            f.write(block.tobytes(order="C"))

            # 每块都打印进度，确保远程/SSH 能及时看到输出
            print(f"[INFO] 进度：{100*end/n_samples:.1f}% ({end}/{n_samples})", flush=True)

    # 关闭所有内存映射
    for mm in mmaps:
        try:
            mm._mmap.close()
        except Exception:
            pass

    print("[DONE] 通道整合完成。", flush=True)


# ============================================================
# MCS combine (unchanged)
# ============================================================

def combine_mcs_h5_to_dat(
    h5_file: Path,
    out_path: Path,
    dtype: str = "float32",
    allow_overwrite: bool = False,
    progress_callback=None,
):
    se, _ = _load_spikeinterface_modules()

    h5_file = Path(h5_file).resolve()
    if not h5_file.exists() or not h5_file.is_file():
        raise FileNotFoundError(f"[ERROR] HDF5 文件不存在：{h5_file}")
    if h5_file.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError("[ERROR] 仅支持 .h5/.hdf5")

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        if not allow_overwrite:
            raise FileExistsError(f"[ERROR] 输出已存在（不允许覆盖）：{out_path}")
        out_path.unlink()

    print(f"[INFO] 输入 HDF5：{h5_file}", flush=True)
    recording = se.read_mcsh5(file_path=str(h5_file))

    print(f"[INFO] 通道数：{recording.get_num_channels()}", flush=True)
    print(f"[INFO] 采样率：{recording.get_sampling_frequency()} Hz", flush=True)
    print(f"[INFO] 时长：{recording.get_total_duration():.2f} s", flush=True)

    write_recording_chunked(
        recording=recording,
        out_path=str(out_path),
        dtype=dtype,
        progress_callback=progress_callback,
    )

    # 显式释放 recording 引用，确保 h5 文件描述符被关闭
    del recording

    print("[DONE] MCS-HDF5 → .dat 转换完成。", flush=True)


# ============================================================
# Multi-run executor
# ============================================================

def run_multi(order_path: Path, unit_index: int | None = None):
    global_dir, blocks = parse_multi_run_order(order_path)

    # 若指定 unit_index，进入单单元处理模式（Slurm array task 用）
    if unit_index is not None:
        units = build_conversion_units(global_dir, blocks)
        if not (1 <= unit_index <= len(units)):
            raise IndexError(f"--unit-index {unit_index} 超出范围 [1, {len(units)}]")
        unit = units[unit_index - 1]
        result = _process_single_unit(unit, order_path)
        status = result["status"]
        print(f"[STATUS] 单元 {unit_index} 处理结果：{status}", flush=True)
        print(f"[PROGRESS] {100}%", flush=True)
        if status in ("fail", "cancelled"):
            sys.exit(1)
        return

    # 检查是否需要走 Slurm 自调度
    scheduler = global_dir.get("SCHEDULER", "LOCAL").upper()
    if scheduler == "SLURM":
        units = build_conversion_units(global_dir, blocks)
        if not units:
            print("[ERROR] 未解析到任何可处理单元。", flush=True)
            sys.exit(1)

        job_name = global_dir.get("SLURM_JOB_NAME", "conv_batch") or "conv_batch"
        slurm_result = slurm_scheduler.maybe_run_slurm(
            order_path=order_path,
            directives=global_dir,
            n_tasks=len(units),
            job_name=job_name,
            unit_command_factory=lambda task_idx: [
                sys.executable,
                str(Path(__file__).resolve()),
                "--config",
                str(order_path),
                "--unit-index",
                task_idx,
            ],
        )
        if slurm_result is not None:
            success, message = slurm_result
            if success:
                # Slurm 完成后，按 block 汇总生成 README（因为每个 task 只处理单个 item）
                _write_readmes_after_slurm(order_path, global_dir, blocks)
                print(f"[STATUS] {message}", flush=True)
                print("[PROGRESS] 100%", flush=True)
            else:
                print(f"[ERROR] {message}", flush=True)
                sys.exit(1)
            return

    # 本地模式：保持原有逻辑不变
    total_ok = 0
    total_fail = 0
    total_skipped = 0
    block_fail = 0
    failures: list[dict[str, str]] = []

    # required global defaults (can also be provided per block)
    # MODE here is mainly semantic: multi-run implies BATCH for each block
    for bi, blk in enumerate(blocks, start=1):
        if _is_stop_requested():
            print(f"[STATUS] 收到取消信号，停止处理后续 block", flush=True)
            break

        d = merge_directives(global_dir, blk.directives)
        fmt = d.get("FORMAT", "").upper()
        project_root = d.get("PROJECT_ROOT", "")
        project_name = d.get("PROJECT_NAME", "")
        if not project_name:
            project_name = f"<block#{bi}>"

        try:
            if fmt not in ("BGI", "MCS", "MAXWELL", "3BRAIN"):
                raise ValueError(f"[ERROR] block#{bi} 项目 {project_name} 缺少或错误 @FORMAT=BGI/MCS/MaxWell/3Brain")
            if not project_root:
                raise ValueError(f"[ERROR] block#{bi} 项目 {project_name} 缺少 @PROJECT_ROOT")

            allow_overwrite = bool(_parse_bool01(d.get("ALLOW_OVERWRITE", "0"), "ALLOW_OVERWRITE"))
            force_regen = bool(_parse_bool01(d.get("FORCE_REGEN_DATA_information", "0"), "FORCE_REGEN_DATA_information"))

            expected_sampling_rate = None
            if "SAMPLING_RATE" in d:
                expected_sampling_rate = _parse_float_pos(d["SAMPLING_RATE"], "SAMPLING_RATE")
            sampling_rate_hz = expected_sampling_rate if expected_sampling_rate is not None else 20000.0

            chunk_gb = None
            if "CHUNK_GB" in d:
                chunk_gb = _parse_float_pos(d["CHUNK_GB"], "CHUNK_GB")
            chunk_bytes = _chunk_bytes_from_sources(chunk_gb)

            data_dtype = d.get("DATA_TYPE", "float32")

            base_dir = Path(project_root).expanduser().resolve() / project_name
            base_dir.mkdir(parents=True, exist_ok=True)

            print("\n============================================================", flush=True)
            print(f"[RUN {bi}/{len(blocks)}] PROJECT_NAME={project_name}", flush=True)
            print(f"[STATUS] 开始处理项目：{project_name}", flush=True)
            print(f"[INFO] FORMAT={fmt}", flush=True)
            print(f"[INFO] PROJECT_ROOT={Path(project_root).expanduser().resolve()}", flush=True)
            print(f"[INFO] OUTPUT_BASE={base_dir}", flush=True)
            print(f"[INFO] ALLOW_OVERWRITE={int(allow_overwrite)}", flush=True)
            print(f"[INFO] DATA_TYPE={data_dtype}", flush=True)
            print(f"[INFO] SAMPLING_RATE={sampling_rate_hz:.6f} Hz", flush=True)
            print(f"[INFO] CHUNK_GB={chunk_bytes/(1024**3):.2f}", flush=True)
            print(f"[INFO] ITEMS={len(blk.items)}", flush=True)
            print("============================================================", flush=True)

            ok = fail = skipped = 0
            item_stats: dict[Path, tuple[int | None, float | None, str | None, str | None]] = {}

            # --------------------------------------------------------
            # 逐个处理 block 内的数据条目
            # --------------------------------------------------------
            def _process_single_item(args):
                """处理单个 item，返回结果字典供主线程汇总。"""
                if _is_stop_requested():
                    return {"status": "cancelled", "src": None, "label": "", "dur_s": None}

                idx, src_path, label = args
                out_label_dir = base_dir / label
                out_path = out_label_dir / "raw" / f"combined_{data_dtype}.dat"

                print(f"\n[{idx}/{len(blk.items)}] label={label}", flush=True)
                print(f"[SRC] {src_path}", flush=True)
                print(f"[OUT] {out_path}", flush=True)
                print("[INFO] 开始转换……", flush=True)

                if out_path.exists() and not allow_overwrite:
                    print("[SKIP] 输出已存在，跳过。", flush=True)
                    return {"status": "skipped", "src": src_path.resolve(), "dur_s": None}

                try:
                    if fmt == "BGI":
                        # 拷贝 Readme.json 到输出 raw 目录
                        readme_src = src_path / "Readme.json"
                        if readme_src.exists():
                            raw_out_dir = out_label_dir / "raw"
                            raw_out_dir.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(str(readme_src), str(raw_out_dir / "Readme.json"))
                            print(f"[INFO] 已拷贝 Readme.json → {raw_out_dir / 'Readme.json'}", flush=True)

                        BGI_converter = BGI_convert_data.convert_data(
                            src_data_path=str(src_path),
                            output_path=str(out_label_dir),
                            data_format=fmt,
                            data_accuracy=data_dtype
                        )
                        n_samples = BGI_converter.BGI_convert(target_chunk_bytes=chunk_bytes)
                        dur_s = n_samples / sampling_rate_hz if sampling_rate_hz > 0 else None

                    elif fmt == "MCS":
                        raw_out_dir = out_label_dir / "raw"
                        raw_out_dir.mkdir(parents=True, exist_ok=True)
                        MCS_converter = MCS_convert_data.convert_data(
                            src_data_path=str(src_path),
                            output_path=str(out_label_dir),
                            data_format=fmt,
                            data_accuracy=data_dtype
                        )
                        dur_s = MCS_converter.MCS_convert()

                    elif fmt == "MAXWELL":
                        raw_out_dir = out_label_dir / "raw"
                        raw_out_dir.mkdir(parents=True, exist_ok=True)
                        MaxWell_converter = MaxWell_convert_data.convert_data(
                            src_data_path=str(src_path),
                            output_path=str(out_label_dir),
                            data_format=fmt,
                            data_accuracy=data_dtype
                        )
                        dur_s = MaxWell_converter.MaxWell_convert()

                    elif fmt == "3BRAIN":
                        raw_out_dir = out_label_dir / "raw"
                        raw_out_dir.mkdir(parents=True, exist_ok=True)
                        BRW_converter = BRW_convert_data.convert_data(
                            src_data_path=str(src_path),
                            output_path=str(out_label_dir),
                            data_format=fmt,
                            data_accuracy=data_dtype
                        )
                        dur_s = BRW_converter.BRW_convert()
                    else:
                        raise ValueError(f"[ERROR] 不支持的 FORMAT：{fmt}，支持 BGI / MCS / MaxWell / 3Brain")

                    print("[OK] 转换完成。", flush=True)
                    return {"status": "ok", "src": src_path.resolve(), "dur_s": dur_s}
                except Exception as e:
                    if _is_stop_requested():
                        _cleanup_on_stop(out_path)
                        return {"status": "cancelled", "src": src_path.resolve(), "label": label, "dur_s": None}
                    err_tb = traceback.format_exc()
                    print("[FAIL] 本条处理失败，继续下一条。", flush=True)
                    print(f"[ERROR] {e}", flush=True)
                    return {
                        "status": "fail",
                        "src": src_path.resolve(),
                        "dur_s": None,
                        "error": str(e),
                        "traceback": err_tb.strip(),
                        "label": label,
                        "out": str(out_path),
                    }

            # 所有格式统一顺序执行，仅保留项目内的多通道/多 chunk 并行
            results = []
            cancelled_block = False
            for i, (src, lbl) in enumerate(blk.items):
                if _is_stop_requested():
                    cancelled_block = True
                    break
                result = _process_single_item((i + 1, src, lbl))
                results.append(result)
                if result.get("status") == "cancelled":
                    cancelled_block = True
                    break
                item_pct = int(100 * (i + 1) / len(blk.items))
                print(f"[STATUS] 正在转换：{lbl} ({i + 1}/{len(blk.items)})", flush=True)
                print(f"[PROGRESS] {item_pct}%", flush=True)

            if cancelled_block:
                print("[STATUS] 当前项目已取消，停止后续处理", flush=True)
                for res in results:
                    if res.get("status") == "cancelled" and res.get("out"):
                        _cleanup_on_stop(Path(res["out"]))
                break

            # 汇总执行结果
            for res in results:
                status = res["status"]
                src_key = res["src"]
                if status == "ok":
                    ok += 1
                    item_stats[src_key] = (None, float(res["dur_s"]) if res["dur_s"] is not None else None, None, None)
                elif status == "skipped":
                    skipped += 1
                    item_stats[src_key] = (None, None, None, None)
                else:
                    fail += 1
                    item_stats[src_key] = (None, None, None, None)
                    failures.append(
                        {
                            "scope": "ITEM",
                            "run": str(bi),
                            "project_name": project_name,
                            "label": res.get("label", ""),
                            "src": str(src_key),
                            "out": res.get("out", ""),
                            "error": res.get("error", ""),
                            "traceback": res.get("traceback", ""),
                        }
                    )

            # README after all conversions for this block
            write_readonly_order_summary(
                project_dir=base_dir,
                items=blk.items,
                project_name=project_name,
                data_format=fmt,
                source_order_path=order_path,
                sampling_rate_hz=sampling_rate_hz,
                item_stats=item_stats,
                force_regen=force_regen,
            )

            print("\n----------------- 本轮结果 -----------------", flush=True)
            print(f"[DONE] 成功：{ok}", flush=True)
            print(f"[DONE] 跳过：{skipped}", flush=True)
            print(f"[DONE] 失败：{fail}", flush=True)
            print("--------------------------------------------\n", flush=True)

            if fail > 0:
                print("[WARN] 本轮存在失败条目，已记录到最终失败汇总。", flush=True)

            total_ok += ok
            total_fail += fail
            total_skipped += skipped

            overall_pct = int(100 * bi / len(blocks))
            print(f"[PROGRESS] {overall_pct}%", flush=True)
        except Exception as e:
            block_fail += 1
            err_tb = traceback.format_exc()
            print(f"[FAIL] 本轮项目处理失败（PROJECT_NAME={project_name}），继续下一轮。", flush=True)
            print(f"[ERROR] {e}", flush=True)
            failures.append(
                {
                    "scope": "BLOCK",
                    "run": str(bi),
                    "project_name": project_name,
                    "label": "N/A",
                    "src": "N/A",
                    "out": "N/A",
                    "error": str(e),
                    "traceback": err_tb.strip(),
                }
            )
            overall_pct = int(100 * bi / len(blocks))
            print(f"[PROGRESS] {overall_pct}%", flush=True)
            continue

    if _is_stop_requested():
        print("\n[STATUS] 任务已取消", flush=True)
        sys.exit(1)

    print("\n================= 全部任务统计 =================", flush=True)
    print(f"[DONE] 总项目数：{len(blocks)}", flush=True)
    print(f"[DONE] 项目级失败：{block_fail}", flush=True)
    print(f"[DONE] 条目成功：{total_ok}", flush=True)
    print(f"[DONE] 条目跳过：{total_skipped}", flush=True)
    print(f"[DONE] 条目失败：{total_fail}", flush=True)
    print("================================================", flush=True)

    if failures:
        print("\n[SUMMARY] 失败详细信息：", flush=True)
        for i, rec in enumerate(failures, start=1):
            print(
                f"\n[{i}] SCOPE={rec['scope']} RUN={rec['run']} PROJECT={rec['project_name']} LABEL={rec['label']}",
                flush=True,
            )
            if rec["src"] != "N/A":
                print(f"[SRC] {rec['src']}", flush=True)
            if rec["out"] != "N/A":
                print(f"[OUT] {rec['out']}", flush=True)
            print(f"[ERROR] {rec['error']}", flush=True)
            print("[TRACEBACK]", flush=True)
            print(rec["traceback"], flush=True)

        report_path = (Path.cwd() / "conversion_failed_runs.txt").resolve()
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# Failed conversion runs\n")
            f.write("# scope\trun\tproject_name\tlabel\tsrc\tout\terror\ttraceback\n")
            for rec in failures:
                tb = rec["traceback"].replace("\r", " ").replace("\n", "\\n")
                err = rec["error"].replace("\r", " ").replace("\n", "\\n").replace("\t", " ")
                f.write(
                    f"{rec['scope']}\t{rec['run']}\t{rec['project_name']}\t{rec['label']}\t"
                    f"{rec['src']}\t{rec['out']}\t{err}\t{tb}\n"
                )
        print(f"[SUMMARY] 失败详情已写入：{report_path}", flush=True)


# ============================================================
# Fallback interactive mode (optional)
# ============================================================

def interactive_fallback():
    print("[INFO] 配置文件不满足多轮格式，进入交互模式（此处略）。", flush=True)
    print(f"请使用多轮 {DEFAULT_ORDER_FILE}：@BEGIN ... @END", flush=True)
    sys.exit(1)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    import argparse
    _install_sigterm_handler()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None,
                        help="批量转换配置文件路径（默认使用当前目录 conversion_order.txt）")
    parser.add_argument("--unit-index", type=int, default=None,
                        help="Slurm array task 索引：只处理第 N 个 unit（1-based）")
    parser.add_argument("--stop-flag-file", type=str, default=None,
                        help="停止标志文件路径；当该文件存在时任务协作退出")
    args = parser.parse_args()

    if args.stop_flag_file:
        os.environ["BOC_STOP_FLAG_FILE"] = args.stop_flag_file

    if args.config:
        order_path = Path(args.config).resolve()
    else:
        cwd = Path.cwd()
        order_path = (cwd / DEFAULT_ORDER_FILE).resolve()

    if not order_path.exists() or not order_path.is_file():
        print(
            f"[ERROR] 未找到配置文件：{order_path}\n"
            f"请先编辑好 {DEFAULT_ORDER_FILE}，并确保它位于当前工作目录后再运行脚本。",
            flush=True,
        )
        sys.exit(1)

    print(f"[INFO] 将从当前工作目录读取配置文件：{order_path}", flush=True)

    try:
        run_multi(order_path, unit_index=args.unit_index)
    except Exception as e:
        print(f"[FATAL] 程序异常退出：{e}", flush=True)
        traceback.print_exc()
        sys.exit(1)
