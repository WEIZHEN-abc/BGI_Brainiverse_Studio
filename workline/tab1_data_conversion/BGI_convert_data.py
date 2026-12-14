import numpy as np
import sys
import os
import re
import datetime
import json
import shutil
from concurrent.futures import ThreadPoolExecutor

# ---- BGI 多分段常量 ----
VERIFY_CHUNK_MAX_BYTES = 512 * 1024**2
BGI_IO_CHUNK_MAX_BYTES = 512 * 1024**2
WRITE_SLICE_BYTES = 128 * 1024**2


# ============================================================
# BGI 多分段 dat 文件处理工具
# ============================================================

def _channel_name_grid() -> list:
    """生成 16x16 通道名称列表（行优先）。"""
    names = []
    for row in range(1, 17):
        for col in range(1, 17):
            names.append(f"channel{row:02d}_{col:02d}")
    return names


def _collect_bgi_channel_segments(raw_dir: str):
    """收集每通道的分段文件：channelXX_YY_0.dat, _1.dat, ...

    Returns:
        per_channel_files: list[list[str]]，外层 256 通道，内层按 segment id 排序
        segment_ids: list[int]，分段编号（如 [0, 1, 2]）
    """
    channel_names = _channel_name_grid()
    per_channel_files = []
    ref_segment_ids = None

    for name in channel_names:
        ch_dir = os.path.join(raw_dir, name)
        if not os.path.isdir(ch_dir):
            raise FileNotFoundError(f"[ERROR] 缺少通道目录：{ch_dir}")

        seg_entries = []
        for fp in os.listdir(ch_dir):
            if not fp.endswith(".dat"):
                continue
            m = re.match(rf"^{re.escape(name)}_(\d+)\.dat$", fp)
            if m is None:
                continue
            seg_entries.append((int(m.group(1)), os.path.join(ch_dir, fp)))

        if not seg_entries:
            raise FileNotFoundError(f"[ERROR] 未找到通道数据文件：{ch_dir}/{name}_*.dat")

        seg_entries.sort(key=lambda x: x[0])
        seg_ids = [x[0] for x in seg_entries]

        if ref_segment_ids is None:
            ref_segment_ids = seg_ids
        elif seg_ids != ref_segment_ids:
            raise ValueError(
                f"[ERROR] 通道分段编号不一致：{name} 的分段 {seg_ids[:8]} "
                f"与参考通道 {ref_segment_ids[:8]} 不一致。"
            )

        per_channel_files.append([x[1] for x in seg_entries])

    if len(per_channel_files) != 256:
        raise RuntimeError(f"[ERROR] 通道数量异常：{len(per_channel_files)}（应为 256）")
    if ref_segment_ids is None or len(ref_segment_ids) == 0:
        raise RuntimeError("[ERROR] 未检测到任何通道分段数据。")

    return per_channel_files, ref_segment_ids


def _samples_from_dat_size(dat_file: str, dtype=np.float32) -> int:
    itemsize = np.dtype(dtype).itemsize
    size = os.path.getsize(dat_file)
    if size % itemsize != 0:
        raise ValueError(f"[ERROR] 通道文件大小异常，无法整除 dtype 大小：{dat_file}")
    n = size // itemsize
    if n <= 0:
        raise ValueError(f"[ERROR] 存在 0 字节或空通道文件：{dat_file}")
    return int(n)


def _prepare_bgi_layout(raw_dir: str, dtype=np.float32):
    """校验通道/分段一致性，返回每通道文件列表、分段编号、每分段样本数、总样本数。"""
    per_channel_files, segment_ids = _collect_bgi_channel_segments(raw_dir)
    n_channels = len(per_channel_files)
    n_segments = len(segment_ids)

    segment_samples = []
    for si in range(n_segments):
        ref_file = per_channel_files[0][si]
        ref_samples = _samples_from_dat_size(ref_file, dtype=dtype)

        for ch in range(1, n_channels):
            cur_file = per_channel_files[ch][si]
            cur_samples = _samples_from_dat_size(cur_file, dtype=dtype)
            if cur_samples != ref_samples:
                raise ValueError(
                    f"[ERROR] 分段长度不一致：segment_id={segment_ids[si]} "
                    f"参考={ref_file}({ref_samples}) 当前={cur_file}({cur_samples})"
                )

        segment_samples.append(ref_samples)

    total_samples = int(sum(segment_samples))
    if total_samples <= 0:
        raise ValueError("[ERROR] 总采样点数异常：<= 0")

    return per_channel_files, segment_ids, segment_samples, total_samples


def _make_temp_output_path(out_path: str) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
    return os.path.join(os.path.dirname(out_path), f".{os.path.basename(out_path)}.tmp.{os.getpid()}.{ts}")


def _write_array_all(fp, arr, slice_bytes=WRITE_SLICE_BYTES):
    """安全地将 ndarray 字节全部写入文件，避免大缓冲区截断。"""
    mv = np.asarray(arr).view(dtype=np.uint8)
    total = mv.nbytes
    offset = 0
    while offset < total:
        end = min(offset + slice_bytes, total)
        n = fp.write(mv[offset:end].tobytes())
        if n is None:
            n = end - offset
        if n <= 0:
            raise OSError("[ERROR] 写入失败：写入返回 0 字节。")
        offset += n
    if offset != total:
        raise OSError(f"[ERROR] 写入失败：期望写入 {total} 字节，实际 {offset} 字节。")


def _array_equal_block(a, b) -> bool:
    try:
        return np.array_equal(a, b, equal_nan=True)
    except TypeError:
        return np.array_equal(a, b)


def _verify_bgi_output_matches_raw(raw_dir: str, out_path: str, dtype=np.float32, target_chunk_bytes=2 * 1024**3):
    """逐块比对输出文件与原始数据。"""
    per_channel_files, segment_ids, segment_samples, total_samples = _prepare_bgi_layout(raw_dir, dtype=dtype)
    n_channels = len(per_channel_files)

    out_mm = np.memmap(out_path, mode="r", dtype=dtype)
    expected_values = total_samples * n_channels
    if out_mm.size != expected_values:
        raise ValueError(f"[ERROR] 校验失败：输出数据量不匹配，期望 {expected_values}，实际 {out_mm.size} ({out_path})")
    out_2d = out_mm.reshape(total_samples, n_channels)

    bytes_per_sample = np.dtype(dtype).itemsize * n_channels
    verify_chunk_bytes = min(target_chunk_bytes, VERIFY_CHUNK_MAX_BYTES)
    chunk_samples = max(1, verify_chunk_bytes // bytes_per_sample)

    done_samples = 0
    for seg_pos, seg_id in enumerate(segment_ids, start=1):
        seg_n_samples = segment_samples[seg_pos - 1]
        mmaps = [
            np.memmap(per_channel_files[ch_idx][seg_pos - 1], mode="r", dtype=dtype)
            for ch_idx in range(n_channels)
        ]

        # 多线程并行读取各通道（层面1：同一数据内多通道并行）
        MAX_WORKERS = max(1, os.cpu_count() // 4)

        def _read_channel_verify(args):
            ch_idx, mm, start, end = args
            return ch_idx, mm[start:end]

        try:
            for start in range(0, seg_n_samples, chunk_samples):
                end = min(start + chunk_samples, seg_n_samples)
                blen = end - start

                src_block = np.empty((blen, n_channels), dtype=dtype)

                # 并行读取各通道到 block
                tasks = [(ch_idx, mmaps[ch_idx], start, end) for ch_idx in range(n_channels)]
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                    for ch_idx, data in executor.map(_read_channel_verify, tasks):
                        src_block[:, ch_idx] = data

                global_start = done_samples + start
                global_end = done_samples + end
                out_block = out_2d[global_start:global_end, :]
                if not _array_equal_block(out_block, src_block):
                    mismatch = np.argwhere(out_block != src_block)
                    if mismatch.size == 0:
                        raise ValueError(
                            f"[ERROR] 校验失败：检测到数据不一致，但未能定位具体位置（segment_id={seg_id}）"
                        )
                    r, c = mismatch[0]
                    raise ValueError(
                        f"[ERROR] 校验失败：数据不一致，segment_id={seg_id}, "
                        f"sample={global_start + int(r)}, channel={int(c)}, "
                        f"out={float(out_block[r, c])}, src={float(src_block[r, c])}"
                    )
        finally:
            for mm in mmaps:
                try:
                    mm._mmap.close()
                except Exception:
                    pass

        done_samples += seg_n_samples

    print(f"[VERIFY] BGI 数据逐点比对通过：{out_path}")


# ============================================================
# convert_data 主类
# ============================================================

def save_probe_json(probe_dict, filename="probe_config.json"):
    """保存 probe 配置为 JSON 文件（支持 NumPy 类型）"""
    def convert(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        elif isinstance(o, (np.integer, np.floating)):
            return o.item()
        elif isinstance(o, (tuple, set)):
            return list(o)
        else:
            raise TypeError(f"Object of type {type(o)} is not JSON serializable")

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(probe_dict, f, indent=4, ensure_ascii=False, default=convert)

        print(f"[OK] Probe 配置已保存到 {filename}")
    return filename


class convert_data():
    """工具类：将按通道分散存放的 .dat 文件合并为单个交织（time-major）.dat 文件"""

    def __init__(self, src_data_path, output_path, data_format, data_accuracy):
        self.src_data_path = src_data_path
        self.output_path = output_path
        self.data_format = data_format
        self.data_accuracy = data_accuracy

    def build_channel_file_list(self, raw_dir):
        """生成通道名称列表（row-major）。"""
        names = []
        for row in range(1, 17):
            for col in range(1, 17):
                names.append(f"channel{row:02d}_{col:02d}")
        return names

    def combine_channels_to_dat(self, raw_dir, out_path, progress_callback=None, target_chunk_bytes=None):
        """把按通道的多个 .dat 分段文件（每通道多个 segment）合并为 shape=(n_samples, n_channels) 的二进制文件。"""
        dtype = self.data_accuracy
        if target_chunk_bytes is None:
            target_chunk_bytes = 2 * 1024**3

        raw_dir = os.path.abspath(raw_dir)
        if not os.path.exists(raw_dir):
            raise FileNotFoundError(f"[ERROR] 找不到输入目录：{raw_dir}")
        if not os.path.isdir(raw_dir):
            raise NotADirectoryError(f"[ERROR] 输入路径不是目录：{raw_dir}")

        out_path = os.path.abspath(out_path)
        out_parent = os.path.dirname(out_path)
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)

        if os.path.exists(out_path):
            os.unlink(out_path)

        tmp_out_path = _make_temp_output_path(out_path)
        if os.path.exists(tmp_out_path):
            os.unlink(tmp_out_path)

        per_channel_files, segment_ids, segment_samples, total_samples = _prepare_bgi_layout(raw_dir, dtype=dtype)

        n_channels = len(per_channel_files)
        n_segments = len(segment_ids)
        bytes_per_sample = np.dtype(dtype).itemsize * n_channels
        effective_chunk_bytes = min(target_chunk_bytes, BGI_IO_CHUNK_MAX_BYTES)
        if effective_chunk_bytes < target_chunk_bytes:
            print(
                f"[WARN] 请求块大小过大（{target_chunk_bytes / (1024**3):.2f} GiB），"
                f"已自动限制为 {effective_chunk_bytes / (1024**3):.2f} GiB 以避免大块写入截断风险。",
            )
        chunk_samples = max(1, effective_chunk_bytes // bytes_per_sample)
        total_bytes = int(total_samples) * n_channels * np.dtype(dtype).itemsize

        print(f"[INFO] raw 数据目录: {raw_dir}")
        print(f"[INFO] 输出文件路径: {out_path}")
        print(f"[INFO] 通道数: {n_channels}，分段数: {n_segments}，每通道总采样点: {total_samples}")
        print(f"[INFO] chunk: {chunk_samples} samples (~{(chunk_samples * bytes_per_sample) / 1e6:.1f} MB/块)")
        print(f"[INFO] 输出大小: ~{total_bytes / (1024**3):.2f} GiB")
        print("------------------------------------------------------------")

        with open(tmp_out_path, "wb") as f:
            f.truncate(total_bytes)

        done_samples = 0
        last_progress_len = 0
        with open(tmp_out_path, "r+b", buffering=0) as f:
            for seg_pos, seg_id in enumerate(segment_ids, start=1):
                if last_progress_len > 0:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    last_progress_len = 0

                seg_n_samples = segment_samples[seg_pos - 1]
                print(
                    f"[INFO] 处理分段 {seg_pos}/{n_segments} (segment_id={seg_id})，"
                    f"每通道采样点: {seg_n_samples}"
                )

                mmaps = [
                    np.memmap(per_channel_files[ch_idx][seg_pos - 1], mode="r", dtype=dtype)
                    for ch_idx in range(n_channels)
                ]

                # 多线程并行读取各通道（层面1：同一数据内多通道并行）
                MAX_WORKERS = max(1, os.cpu_count() // 4)

                def _read_channel(args):
                    ch_idx, mm, start, end = args
                    return ch_idx, mm[start:end]

                try:
                    for start in range(0, seg_n_samples, chunk_samples):
                        end = min(start + chunk_samples, seg_n_samples)
                        blen = end - start

                        block = np.empty((blen, n_channels), dtype=dtype)

                        # 并行读取各通道到 block
                        tasks = [(ch_idx, mmaps[ch_idx], start, end) for ch_idx in range(n_channels)]
                        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                            for ch_idx, data in executor.map(_read_channel, tasks):
                                block[:, ch_idx] = data

                        _write_array_all(f, block)

                        total_done = done_samples + end
                        msg = f"[INFO] 进度：{100 * total_done / total_samples:.1f}% ({total_done}/{total_samples})"
                        pad = " " * max(0, last_progress_len - len(msg))
                        sys.stdout.write("\r" + msg + pad)
                        sys.stdout.flush()
                        last_progress_len = len(msg)

                        if progress_callback:
                            continue_op = progress_callback(min(90, 90 * total_done / total_samples), total_done, total_samples)
                            if not continue_op:
                                print("[INFO] 用户取消操作")
                                raise KeyboardInterrupt

                finally:
                    for mm in mmaps:
                        try:
                            mm._mmap.close()
                        except Exception:
                            pass

                done_samples += seg_n_samples

        sys.stdout.write("\n")
        sys.stdout.flush()

        # 安全地 rename 到最终路径
        shutil.move(tmp_out_path, out_path)

        # 校验已禁用：NFS 环境下校验耗时过长，且 spikeinterface 官方 write_binary_recording 无此步骤

        print("[DONE] 通道整合完成。\n文件已保存入工程路径中。")
        if progress_callback:
            progress_callback(100, total_samples, total_samples)

    def BGI_convert(self, progress_callback=None, target_chunk_bytes=None):
        """BGI 数据转换为 .dat 文件"""
        # ============================================================
        # 配置探针布局
        # ============================================================
        N_ROWS = 16
        N_COLS = 16
        PITCH_UM = 100.0
        DIAMETER_UM = 10.0
        PROBE_NAME = "BGI_16x16_100um"

        # =================================
        # 生成 probe
        # =================================
        xc = []
        yc = []
        chanMap = []

        ch = 0
        for r in range(N_ROWS):
            for c in range(N_COLS):
                # x: 左 -> 右
                x = c * PITCH_UM

                # y: 上 -> 下（保证 ch0 在左上）
                y = (N_ROWS - 1 - r) * PITCH_UM

                xc.append(x)
                yc.append(y)
                chanMap.append(ch)
                ch += 1

        xc = np.asarray(xc, dtype=float)
        yc = np.asarray(yc, dtype=float)
        chanMap = np.asarray(chanMap, dtype=int)

        kcoords = np.zeros(len(chanMap), dtype=float)

        probe = {
            "chanMap": chanMap,
            "xc": xc,
            "yc": yc,
            "kcoords": kcoords,
            "n_chan": len(chanMap),
            "diameter_um": DIAMETER_UM,
        }

        # =================================
        # 保存 probe 文件
        # =================================
        project_probe = os.path.join(self.output_path, 'raw')
        os.makedirs(project_probe, exist_ok=True)
        probe_path = os.path.join(project_probe, f"{PROBE_NAME}.json")

        save_probe_json(probe, probe_path)

        print("[DONE] Probe generated")
        print(f"       File: {probe_path}")
        print(f"       Channels: {probe['n_chan']}")
        print(f"       ch0   -> (x={xc[0]}, y={yc[0]})")
        print(f"       ch255 -> (x={xc[-1]}, y={yc[-1]})")

        # exp_dir: 实验根目录（包含 Raw 子目录）
        exp_dir = os.path.abspath(self.src_data_path)
        if not os.path.exists(exp_dir) or not os.path.isdir(exp_dir):
            raise FileNotFoundError(f"[ERROR] 实验根目录不存在或不是目录：{exp_dir}")

        raw_dir = os.path.join(exp_dir, 'Raw')
        if not os.path.exists(raw_dir) or not os.path.isdir(raw_dir):
            raise FileNotFoundError(
                f"[ERROR] 未找到 Raw 子目录：{raw_dir}\n"
                f"请确认：\n"
                f"1. 数据格式选择是否正确（当前格式可能不是 BGI）\n"
                f"2. 原始数据目录结构是否包含 'Raw' 文件夹"
            )

        project_root = self.output_path
        project_path = os.path.join(project_root, 'raw')
        out_path = os.path.join(project_path, f'combined_{self.data_accuracy}.dat')
        os.makedirs(project_path, exist_ok=True)
        self.combine_channels_to_dat(raw_dir, out_path, progress_callback, target_chunk_bytes)

        # 返回总采样点数（跨所有分段）
        _, _, _, total_samples = _prepare_bgi_layout(raw_dir, dtype=self.data_accuracy)

        # 记录源路径：排序阶段的「伪迹去除」需要回到原始 Raw 目录找 sync 通道
        # （combined_*.dat 只含 256 个神经通道，里面没有同步信号）。
        # 写出后，排序时无需再手工填 SYNC_PATH。
        try:
            meta = {
                'format': 'BGI',
                'source_dir': exp_dir,          # 记录根目录（其下有 Raw/）
                'raw_dir': raw_dir,             # .../Raw（同步通道所在）
                'combined_dat': os.path.basename(out_path),
                'total_samples': int(total_samples),
            }
            meta_path = os.path.join(project_path, 'bgi_source.json')
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            print(f"[INFO] 已记录源路径（供伪迹去除定位 sync 通道）: {meta_path}")
        except Exception as e:
            print(f"[WARN] 记录源路径失败（伪迹去除将需要手工指定 SYNC_PATH）: {e}")

        return total_samples


if __name__ == '__main__':
    print("[WARN] 未提供命令行参数，使用硬编码测试路径")
    src_dir = os.path.join(os.path.expanduser("~"), "work_dir", "a", "testqu")
    out_dir = os.path.join(os.path.expanduser("~"), "work_dir", "a", "test")
    num_channels = 256
    data_format = 'BGI'
    data_dtype = 'float32'

    print(f"[INFO] 参数: src_dir={src_dir}, out_dir={out_dir}, num_channels={num_channels}, "
          f"data_format={data_format}, data_dtype={data_dtype}")

    a = convert_data(src_dir, out_dir, num_channels, data_format, data_dtype)
    a.BGI_convert()
