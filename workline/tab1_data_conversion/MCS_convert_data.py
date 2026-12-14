import numpy as np
import os
import json
import platform


# 设置 HDF5 插件路径（必须在 import h5py / spikeinterface 之前）
# MCS 的 HDF5 文件若使用了自定义过滤器，需要此路径
# 注意：自 v2.15.14 起，本地不再随包分发 maxwell_plugins 二进制，
# 改为运行时通过 spikeinterface 自动下载（见 _ensure_maxwell_compression_plugin）。
_plugin_dir = dict(
    Linux='Linux',
    Darwin='MacOS',
    Windows='Windows',
).get(platform.system(), 'Linux')

plugin_base = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', '..', 'util', 'maxwell_plugins', _plugin_dir
)
if os.path.isdir(plugin_base):
    os.environ['HDF5_PLUGIN_PATH'] = plugin_base


def _ensure_maxwell_compression_plugin(se):
    """
    确保 MaxWell HDF5 压缩插件可用。

    MCS 部分新格式数据使用与 MaxWell 相同的自定义压缩过滤器，
    若本地 util/maxwell_plugins/ 不存在对应的 compression 库，
    则尝试通过 spikeinterface 自动下载安装。

    参数:
        se: spikeinterface.extractors 模块
    """
    # 若本地已配置 HDF5_PLUGIN_PATH 且目录存在，认为库已就绪，无需下载
    plugin_path = os.environ.get('HDF5_PLUGIN_PATH', '')
    if plugin_path and os.path.isdir(plugin_path):
        # 进一步检查目录内是否真的有 compression 库文件
        has_lib = any(
            f.startswith('libcompression') or f.startswith('compression')
            for f in os.listdir(plugin_path)
        )
        if has_lib:
            return

    try:
        print("[STEP] 本地未找到 MaxWell HDF5 压缩插件，尝试自动下载...")
        se.auto_install_maxwell_hdf5_compression_plugin()
        print("[OK] MaxWell HDF5 压缩插件已就绪")
    except Exception as e:
        print(f"[WARN] 自动下载 MaxWell HDF5 压缩插件失败：{e}")
        print("[INFO] 若数据使用了 MaxWell 自定义压缩格式，读取将失败。")
        print("[INFO] 解决方案：")
        print("       1. 检查网络连接后重试")
        print("       2. 手动从 MaxWell 官方获取 compression 库，放置到 util/maxwell_plugins/<平台>/ 目录")
        print("          - Windows: compression.dll")
        print("          - Linux:   libcompression.so")
        print("          - macOS:   libcompression.dylib")
        print("       注意：使用标准 HDF5 压缩（gzip/zlib）的数据不受影响，可正常读取。")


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
    """工具类：用于 MCS 数据格式转换"""

    def __init__(self, src_data_path, output_path, data_format, data_accuracy):
        self.src_data_path = src_data_path
        self.output_path = output_path
        self.data_format = data_format
        self.data_accuracy = data_accuracy

    def combine_mcs_h5_to_dat(self, h5_file, out_path, dtype="float32", progress_callback=None):
        """
        使用 SpikeInterface 读取 Multichannel Systems 的 HDF5 (.h5/.hdf5) 数据，
        并导出为 Kilosort 兼容的 .dat 文件（float32，按通道交织 time-major）。
        """
        # 懒加载 spikeinterface（避免启动时加载重型包）
        import spikeinterface.extractors as se
        import numpy as np

        h5_file = os.path.abspath(h5_file)
        if not os.path.exists(h5_file) or not os.path.isfile(h5_file):
            raise FileNotFoundError(f"[ERROR] HDF5 文件不存在：{h5_file}")

        _, ext = os.path.splitext(h5_file)
        if ext.lower() not in [".h5", ".hdf5"]:
            raise ValueError("[ERROR] 仅支持读取 MCS 的 HDF5 文件（扩展名 .h5 或 .hdf5）")

        out_path = os.path.abspath(out_path)
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        print("------------------------------------------------------------")
        print(f"[INFO] 输入 HDF5 文件：{h5_file}")
        print("[STEP] 正在通过 spikeinterface.extractors.read_mcsh5 解析 MCS H5 ...")

        # 确保 MaxWell HDF5 压缩插件可用（MCS 部分新格式数据使用与 MaxWell 相同的自定义压缩）
        # 若本地 util/maxwell_plugins/ 不存在，尝试自动下载
        _ensure_maxwell_compression_plugin(se)

        recording = se.read_mcsh5(file_path=h5_file)

        num_ch = recording.get_num_channels()
        fs = recording.get_sampling_frequency()
        dur = recording.get_total_duration()
        segs = recording.get_num_segments()

        print(f"[INFO] 通道数：{num_ch}")
        print(f"[INFO] 采样率：{fs} Hz")
        print(f"[INFO] 录制时长：{dur:.2f} 秒")
        print(f"[INFO] segments：{segs}")
        print("------------------------------------------------------------")

        # 计算预估输出文件大小
        dtype_size = np.dtype(dtype).itemsize
        n_samples = recording.get_num_samples(segment_index=0)
        estimated_size = n_samples * num_ch * dtype_size

        print(f"[STEP] 正在写出 combined_{np.dtype(dtype).name}.dat ...")

        if progress_callback:
            progress_callback(0, 0, estimated_size)

        from workline.tab1_data_conversion.chunked_binary_writer import write_recording_chunked
        write_recording_chunked(
            recording=recording,
            out_path=out_path,
            dtype=dtype,
            progress_callback=progress_callback,
        )

        if progress_callback:
            progress_callback(100, estimated_size, estimated_size)

        # 显式释放 recording 引用，确保 h5 文件描述符被关闭
        del recording

        print("[DONE] MCS-HDF5 → .dat 转换完成：")
        print(f"       {out_path}")

        return dur

    def MCS_convert(self, progress_callback=None):
        """MCS 数据转换为 .dat 文件"""
        # ============================================================
        # 配置探针布局
        # ============================================================
        N_ROWS = 8
        N_COLS = 8
        PITCH_UM = 100.0
        DIAMETER_UM = 10.0
        PROBE_NAME = "MCS_8x8_100um"

        # =================================
        # 生成 probe
        # =================================
        xc = []
        yc = []
        chanMap = []

        ch = 0
        for r in range(N_ROWS):
            for c in range(N_COLS):
                # 跳过四个角
                if (r == 0 and c == 0) or \
                (r == 0 and c == N_COLS - 1) or \
                (r == N_ROWS - 1 and c == 0) or \
                (r == N_ROWS - 1 and c == N_COLS - 1):
                    continue

                # x: 左 -> 右
                x = c * PITCH_UM

                # y: 上 -> 下（为了让 ch0 在左上）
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
        print(f"       ch0  -> (x={xc[0]}, y={yc[0]})")
        print(f"       ch59 -> (x={xc[-1]}, y={yc[-1]})")

        # ============================================================
        # MCS HDF5 (.h5/.hdf5) 相关函数
        # ============================================================
        MCS_folder = self.src_data_path

        if not os.path.exists(MCS_folder):
            raise FileNotFoundError(f"[ERROR] 找不到输入目录：{MCS_folder}")
        else:
            if len(os.listdir(MCS_folder)) == 0:
                raise FileNotFoundError(f"[ERROR] 文件夹内容为空:{MCS_folder}")
            else:
                # 获取第一个文件
                name_file = None
                for entry in os.scandir(MCS_folder):
                    if entry.is_file():
                        name_file = entry.name
                        break

        MCS_file = os.path.join(MCS_folder, name_file)

        if not os.path.exists(MCS_file):
            raise FileNotFoundError(f"[ERROR] 找不到输入路径：{MCS_file}")

        h5_path = os.path.abspath(MCS_file)
        if not os.path.exists(h5_path) or not os.path.isfile(h5_path):
            raise FileNotFoundError(f"[ERROR] HDF5 文件不存在或不是文件：{h5_path}")

        project_root = self.output_path
        project_path = os.path.join(project_root, 'raw')
        out_path = os.path.join(project_path, f'combined_{self.data_accuracy}.dat')

        dur = self.combine_mcs_h5_to_dat(h5_path, out_path, self.data_accuracy, progress_callback=progress_callback)

        return dur


if __name__ == '__main__':
    print("[WARN] 未提供命令行参数，使用硬编码测试路径")
    src_dir = os.path.join(os.path.expanduser("~"), "work_dir", "a", "testqu")
    out_dir = os.path.join(os.path.expanduser("~"), "work_dir", "a", "test")
    num_channels = 256
    data_format = 'MCS'
    data_dtype = 'float32'

    print(f"[INFO] 参数: src_dir={src_dir}, out_dir={out_dir}, num_channels={num_channels}, "
          f"data_format={data_format}, data_dtype={data_dtype}")

    a = convert_data(src_dir, out_dir, num_channels, data_format, data_dtype)
    a.MCS_convert()
