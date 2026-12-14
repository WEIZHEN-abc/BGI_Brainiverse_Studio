import numpy as np
import os
import h5py


# ============================================================
# 3Brain (CorePlate™ 1W 27/42) .brw 数据转换
# ============================================================
# 硬件参数（来自数据源规格）：
#   - 记录电极   : 4,096 个（64 × 64 二维网格）
#   - 电极尺寸   : 21 × 21 μm²（方形，铂涂层）
#   - 电极间距   : 42 μm（中心到中心）
#   - 有效记录区 : 2.7 × 2.7 mm²（芯片中心平坦区约 3 × 3 mm²）
#
# 读取链路：
#   .brw (3Brain BioCam 私有格式, HDF5 封装)
#     -> spikeinterface.extractors.read_biocam()   (底层为 Neo BiocamRawIO)
#     -> 修复 gain: Neo 读出的 gain 为 inf, 需按 ADC 参数计算 stepVolt(μV/LSB)
#     -> 修复 dtype: 原始为 uint16, 转 int16 (ADC 码值)
#     -> 写为 combined_<dtype>.dat (time-major, shape=(n_samples, n_channels))
#     -> 生成 64x64 网格探针 json
#
# 注意：
#   1) Neo 读取 .brw 时会打印 "divide by zero" / gain=inf 警告，属正常现象，
#      本模块会在其后按 ADC 头部参数修复 gain。
#   2) 通道顺序假设：read_biocam 返回的通道 id '1'..'4096' 按 64×64 网格
#      row-major（行优先、ch1 在左上）排列，与 dat 的列顺序一一对应。
#      若遇到非 row-major 的 brw，需在此调整 xc/yc 的映射。
# ============================================================

# 探针布局（与 UI data_format 字符串一致，probe 文件名为 <PROBE_NAME>.json）
PROBE_NAME = "3Brain_CorePlate1W_27_42"
N_ROWS = 64
N_COLS = 64
PITCH_UM = 42.0        # 电极间距（中心到中心）
DIAMETER_UM = 21.0     # 电极边长（μm）

# 默认探测通道（用于从头部读取 ADC 参数，实际通道数由 recording 决定）
DEFAULT_N_CHAN = 4096


def save_probe_json(probe_dict, filename="probe_config.json"):
    """保存 probe 配置为 JSON 文件（支持 NumPy 类型）"""
    import json

    def convert(o):
        if isinstance(o, np.ndarray):
            return o.tolist()      # 转为嵌套 list
        elif isinstance(o, (np.integer, np.floating)):
            return o.item()        # 转为 int 或 float
        elif isinstance(o, (tuple, set)):
            return list(o)         # tuple/set 转 list
        else:
            raise TypeError(f"Object of type {type(o)} is not JSON serializable")

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(probe_dict, f, indent=4, ensure_ascii=False, default=convert)

        print(f"[OK] Probe 配置已保存到 {filename}")
    return filename


def read_brw_adc_params(brw_path):
    """从 .brw 头部读取 ADC 硬件参数。

    Returns:
        (max_volt, min_volt, bit_depth): (float, float, int)
    """
    with h5py.File(brw_path, "r") as f:
        max_volt = float(np.asarray(f["3BRecInfo"]["3BRecVars"]["MaxVolt"])[0])
        min_volt = float(np.asarray(f["3BRecInfo"]["3BRecVars"]["MinVolt"])[0])
        bit_depth = int(np.asarray(f["3BRecInfo"]["3BRecVars"]["BitDepth"])[0])
    return max_volt, min_volt, bit_depth


def compute_step_volt(max_volt, min_volt, bit_depth):
    """计算每 LSB 对应的 μV（stepVolt）。"""
    return (max_volt - min_volt) / (2 ** bit_depth)


def fix_biocam_recording(recording, brw_path):
    """修复 read_biocam 读出的 recording 的 gain 与 dtype。

    返回 (recording, step_volt)。修复逻辑与用户提供的 demo 一致：
      1. gain 为 inf 时，按 ADC 参数填充 stepVolt
      2. dtype 为无符号时，转有符号 int16 并清零 offset
    """
    max_volt, min_volt, bit_depth = read_brw_adc_params(brw_path)
    step_volt = compute_step_volt(max_volt, min_volt, bit_depth)

    n_ch = recording.get_num_channels()

    # 1) 修复 gain（Neo 读出为 inf，会导致后续滤波/排序报错）
    if not np.all(np.isfinite(recording.get_channel_gains())):
        recording.set_channel_gains(np.full(n_ch, step_volt, dtype=np.float32))
        print(f"  ✅ 已修复 gain (inf -> stepVolt={step_volt:.4f} μV/LSB)")

    # 2) 修复 dtype（uint16 -> int16；ADC 码值减半程偏置转有符号）
    if np.dtype(recording.get_dtype()).kind == "u":
        import spikeinterface.preprocessing as spre
        recording = spre.unsigned_to_signed(recording, bit_depth=bit_depth)
        recording.set_channel_offsets(np.zeros(n_ch, dtype=np.float32))
        print(f"  ✅ 已转换类型 (uint16 -> int16), stepVolt={step_volt:.4f} μV/LSB")

    return recording, step_volt


def build_coreplate_probe():
    """构建 3Brain CorePlate 1W 27/42 的 64×64 网格探针。

    xc/yc 单位为 μm；ch0 位于网格左上（与现有 BGI/MCS 转换器一致）。
    """
    xc = []
    yc = []
    for r in range(N_ROWS):
        for c in range(N_COLS):
            x = c * PITCH_UM                 # 左 -> 右
            y = (N_ROWS - 1 - r) * PITCH_UM  # 上 -> 下（保证 ch0 在左上）
            xc.append(x)
            yc.append(y)

    xc = np.asarray(xc, dtype=float)
    yc = np.asarray(yc, dtype=float)
    chanMap = np.arange(N_ROWS * N_COLS, dtype=int)
    kcoords = np.zeros(len(chanMap), dtype=float)

    probe = {
        "chanMap": chanMap,
        "xc": xc,
        "yc": yc,
        "kcoords": kcoords,
        "n_chan": len(chanMap),
        "diameter_um": DIAMETER_UM,
    }
    return probe


class convert_data():
    """工具类：用于 3Brain (.brw) 数据格式转换"""

    def __init__(self, src_data_path, output_path, data_format, data_accuracy):
        self.src_data_path = src_data_path
        self.output_path = output_path
        self.data_format = data_format
        self.data_accuracy = data_accuracy

    def BRW_convert(self, progress_callback=None):
        """3Brain .brw 数据转换为 .dat 文件，并生成探针配置。"""
        # 懒加载 spikeinterface（避免启动时加载重型包）
        import spikeinterface.extractors as se

        # ---------------------------------------------------------
        # 定位输入 .brw 文件
        # ---------------------------------------------------------
        src_path = self.src_data_path
        if not os.path.exists(src_path):
            raise FileNotFoundError(f"[ERROR] 找不到输入路径：{src_path}")

        brw_file = None
        if os.path.isfile(src_path) and src_path.lower().endswith(".brw"):
            brw_file = os.path.abspath(src_path)
        elif os.path.isdir(src_path):
            for entry in os.scandir(src_path):
                if entry.is_file() and entry.name.lower().endswith(".brw"):
                    brw_file = os.path.abspath(entry.path)
                    break
            if brw_file is None:
                raise FileNotFoundError(f"[ERROR] 目录中找不到 .brw 文件：{src_path}")
        else:
            raise ValueError(f"[ERROR] 输入既不是 .brw 文件也不是目录：{src_path}")

        print(f"[INFO] 3Brain .brw 文件：{brw_file}")

        # ---------------------------------------------------------
        # 读取 + 修复 gain/dtype
        # ---------------------------------------------------------
        # Neo reader 会报 gain=inf 警告，属正常现象，随后由 fix 逻辑修复
        recording = se.read_biocam(brw_file)

        num_ch = recording.get_num_channels()
        fs = float(recording.get_sampling_frequency())
        dur = float(recording.get_total_duration())
        segs = recording.get_num_segments()

        print(f"[INFO] 通道数：{num_ch}")
        print(f"[INFO] 采样率：{fs:.2f} Hz")
        print(f"[INFO] 录制时长：{dur:.2f} 秒")
        print(f"[INFO] segments：{segs}")

        if num_ch != N_ROWS * N_COLS:
            print(f"[WARN] 通道数 {num_ch} 与预期 {N_ROWS * N_COLS} 不一致，"
                  f"probe 将按实际通道数生成。")

        if segs != 1:
            raise NotImplementedError(
                f"[ERROR] 当前仅支持单 segment 的 .brw 数据，实际 segments={segs}"
            )

        recording, step_volt = fix_biocam_recording(recording, brw_file)

        # ---------------------------------------------------------
        # 写 combined_<dtype>.dat
        # ---------------------------------------------------------
        project_root = self.output_path
        project_path = os.path.join(project_root, 'raw')
        os.makedirs(project_path, exist_ok=True)
        out_path = os.path.join(project_path, f'combined_{self.data_accuracy}.dat')

        n_samples = recording.get_num_samples(segment_index=0)
        dtype_size = np.dtype(self.data_accuracy).itemsize
        estimated_size = n_samples * num_ch * dtype_size

        print(f"[STEP] 正在写出 {os.path.basename(out_path)} "
              f"({estimated_size / (1024**3):.2f} GiB) ...")

        if progress_callback:
            progress_callback(0, 0, estimated_size)

        from workline.tab1_data_conversion.chunked_binary_writer import write_recording_chunked
        write_recording_chunked(
            recording=recording,
            out_path=out_path,
            dtype=self.data_accuracy,
            progress_callback=progress_callback,
        )

        if progress_callback:
            progress_callback(100, estimated_size, estimated_size)

        # 显式释放 recording 引用，确保底层文件句柄被关闭
        del recording

        # ---------------------------------------------------------
        # 生成并保存探针配置
        # ---------------------------------------------------------
        probe = build_coreplate_probe()
        if num_ch != N_ROWS * N_COLS:
            # 通道数与预期网格不一致时，截断到实际通道数，避免越界
            probe["chanMap"] = probe["chanMap"][:num_ch]
            probe["xc"] = probe["xc"][:num_ch]
            probe["yc"] = probe["yc"][:num_ch]
            probe["kcoords"] = probe["kcoords"][:num_ch]
            probe["n_chan"] = num_ch

        probe_path = os.path.join(project_path, f"{PROBE_NAME}.json")
        save_probe_json(probe, probe_path)

        print("[DONE] Probe generated")
        print(f"       File: {probe_path}")
        print(f"       Channels: {probe['n_chan']}")
        print(f"       ch0  -> (x={probe['xc'][0]}, y={probe['yc'][0]})")
        print(f"       ch{probe['n_chan'] - 1} -> (x={probe['xc'][-1]}, y={probe['yc'][-1]})")
        print(f"[DONE] 3Brain .brw → .dat 转换完成：{out_path}")

        return dur


if __name__ == '__main__':
    import sys
    src_dir = os.getcwd() if len(sys.argv) < 2 else sys.argv[1]
    out_dir = os.path.join(os.path.expanduser("~"), "work_dir", "a", "test")
    data_format = PROBE_NAME
    data_dtype = 'float32'

    print(f"[INFO] 参数: src_dir={src_dir}, out_dir={out_dir}, "
          f"data_format={data_format}, data_dtype={data_dtype}")

    a = convert_data(src_dir, out_dir, data_format, data_dtype)
    a.BRW_convert()
