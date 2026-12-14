"""可中断的分块二进制写入辅助模块。

为 MaxWell / MCS 等依赖 spikeinterface 的转换器提供与 BGI 转换类似的
chunk-by-chunk 写入能力，允许在 chunk 边界检查取消标志并立即中断。
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np


class ConversionCancelledError(Exception):
    """分块写入过程中用户请求取消时抛出。"""

    pass


def _make_temp_output_path(out_path: str) -> str:
    """生成与 BGI_convert_data 风格一致的临时文件路径。"""
    out_path = os.path.abspath(out_path)
    parent = os.path.dirname(out_path)
    name = os.path.basename(out_path)
    ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
    return os.path.join(parent, f".{name}.tmp.{os.getpid()}.{ts}")


def _default_max_chunk_bytes() -> int:
    """默认 32 MiB，可通过环境变量 BOC_CONVERT_CHUNK_MB 覆盖。"""
    env = os.environ.get("BOC_CONVERT_CHUNK_MB", "").strip()
    if env:
        try:
            mb = float(env)
            if mb <= 0:
                raise ValueError
            return int(mb * 1024 * 1024)
        except Exception:
            print(f"[WARN] BOC_CONVERT_CHUNK_MB={env} 解析失败，使用默认 32 MiB。", flush=True)
    return 32 * 1024 * 1024


def write_recording_chunked(
    recording,
    out_path: str,
    dtype=None,
    progress_callback: Optional[Callable[[int, int, int], bool]] = None,
    max_chunk_bytes: Optional[int] = None,
) -> None:
    """将 spikeinterface Recording 按 chunk 写入 .dat 文件。

    输出布局与 spikeinterface.core.write_binary_recording 一致：
    time-major、C-order，shape=(n_samples, n_channels)。

    Parameters
    ----------
    recording : BaseRecording
        spikeinterface Recording 对象。
    out_path : str
        目标 .dat 文件路径。
    dtype : np.dtype or str, optional
        输出数据类型；None 时使用 recording.get_dtype()。
    progress_callback : callable(progress, current_bytes, total_bytes) -> bool, optional
        每个 chunk 开始前调用；返回 False 时立即取消并抛出 ConversionCancelledError。
    max_chunk_bytes : int, optional
        每个 chunk 的目标字节数；None 时使用默认值（32 MiB）。
    """
    out_path = os.path.abspath(out_path)
    parent_dir = os.path.dirname(out_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    num_segments = recording.get_num_segments()
    if num_segments != 1:
        raise NotImplementedError(
            f"write_recording_chunked 当前仅支持单 segment 数据，"
            f"实际 segment 数：{num_segments}"
        )

    if dtype is None:
        dtype = recording.get_dtype()
    dtype = np.dtype(dtype)

    num_channels = recording.get_num_channels()
    num_samples = int(recording.get_num_samples(segment_index=0))
    bytes_per_row = num_channels * dtype.itemsize
    total_bytes = num_samples * bytes_per_row

    if max_chunk_bytes is None:
        max_chunk_bytes = _default_max_chunk_bytes()
    if max_chunk_bytes <= 0:
        raise ValueError(f"max_chunk_bytes 必须 > 0，得到：{max_chunk_bytes}")

    chunk_samples = max(1, max_chunk_bytes // bytes_per_row)

    tmp_out_path = _make_temp_output_path(out_path)

    # 若临时文件已存在（极少见），先删除
    if os.path.exists(tmp_out_path):
        os.remove(tmp_out_path)

    written_bytes = 0
    try:
        with open(tmp_out_path, "wb") as fp:
            for start_frame in range(0, num_samples, chunk_samples):
                if progress_callback is not None:
                    progress = int(100 * written_bytes / total_bytes) if total_bytes > 0 else 100
                    if not progress_callback(progress, written_bytes, total_bytes):
                        raise ConversionCancelledError("用户取消写入")

                end_frame = min(start_frame + chunk_samples, num_samples)

                traces = recording.get_traces(
                    segment_index=0,
                    start_frame=start_frame,
                    end_frame=end_frame,
                )
                traces = np.asarray(traces).astype(dtype, order="c", copy=False)

                # 确保形状为 (n_samples, n_channels)
                if traces.ndim != 2 or traces.shape[1] != num_channels:
                    raise ValueError(
                        f"get_traces 返回形状异常：{traces.shape}，"
                        f"期望 (n_samples, {num_channels})"
                    )

                fp.write(traces.data)
                written_bytes += traces.nbytes

        if progress_callback is not None:
            progress_callback(100, total_bytes, total_bytes)

        # 原子替换到最终路径
        os.replace(tmp_out_path, out_path)

    except Exception:
        # 任何异常（包括取消）都清理临时文件
        try:
            if os.path.exists(tmp_out_path):
                os.remove(tmp_out_path)
        except Exception:
            pass
        raise
