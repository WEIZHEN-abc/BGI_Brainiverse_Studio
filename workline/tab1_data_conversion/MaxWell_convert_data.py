import numpy as np
import os
import platform
from probeinterface.utils import import_safely


# 设置 maxwell HDF5 插件路径（必须在 import h5py / spikeinterface 之前）
# 注意：自 v2.15.14 起，本地不再随包分发 maxwell_plugins 二进制，
# 改为运行时通过 spikeinterface 自动下载（见 MaxWell_convert 中的调用）。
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

    若本地 util/maxwell_plugins/ 不存在对应的 compression 库，
    则尝试通过 spikeinterface 自动下载安装。
    下载失败时给出明确提示（而非静默忽略），便于用户排查。

    参数:
        se: spikeinterface.extractors 模块

    返回:
        bool: True 表示插件已就绪（本地存在或下载成功），False 表示下载失败
    """
    # 若本地已配置 HDF5_PLUGIN_PATH 且目录存在，认为库已就绪
    plugin_path = os.environ.get('HDF5_PLUGIN_PATH', '')
    if plugin_path and os.path.isdir(plugin_path):
        has_lib = any(
            f.startswith('libcompression') or f.startswith('compression')
            for f in os.listdir(plugin_path)
        )
        if has_lib:
            return True

    try:
        print("[STEP] 本地未找到 MaxWell HDF5 压缩插件，尝试自动下载...")
        se.auto_install_maxwell_hdf5_compression_plugin()
        print("[OK] MaxWell HDF5 压缩插件已就绪")
        return True
    except Exception as e:
        print(f"[ERROR] 自动下载 MaxWell HDF5 压缩插件失败：{e}")
        print("[INFO] MaxWell 数据通常需要自定义压缩插件才能读取，后续解析可能失败。")
        print("[INFO] 解决方案：")
        print("       1. 检查网络连接后重试")
        print("       2. 手动从 MaxWell 官方获取 compression 库，放置到 util/maxwell_plugins/<平台>/ 目录")
        print("          - Windows: compression.dll")
        print("          - Linux:   libcompression.so")
        print("          - macOS:   libcompression.dylib")
        return False


def save_probe_json(probe_dict, filename="probe_config.json"):
    """保存 probe 配置为 JSON 文件（支持 NumPy 类型）"""
    import json

    def convert(o):
        if isinstance(o, np.ndarray):
            return o.tolist()  # 转为嵌套 list
        elif isinstance(o, (np.integer, np.floating)):
            return o.item()    # 转为 int 或 float
        elif isinstance(o, (tuple, set)):
            return list(o)     # tuple/set 转 list
        else:
            raise TypeError(f"Object of type {type(o)} is not JSON serializable")

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(probe_dict, f, indent=4, ensure_ascii=False, default=convert)

        print(f"[OK] Probe 配置已保存到 {filename}")
    return filename


class convert_data():
    """工具类：用于 Maxwell 数据格式转换"""

    def __init__(self, src_data_path, output_path, data_format, data_accuracy):
        self.src_data_path = src_data_path
        self.output_path = output_path
        self.data_format = data_format
        self.data_accuracy = data_accuracy

    def MaxWell_convert(self, progress_callback=None):
        """Maxwell 数据转换为 .dat 文件"""
        # 懒加载 spikeinterface（避免启动时加载重型包）
        import spikeinterface.extractors as se
        # 确保 MaxWell HDF5 压缩插件可用（本地缺失时尝试自动下载，失败给出明确提示）
        _ensure_maxwell_compression_plugin(se)

        maxone_folder = self.src_data_path

        if not os.path.exists(maxone_folder):
            raise FileNotFoundError(f"[ERROR] 找不到输入目录：{maxone_folder}")
        else:
            if len(os.listdir(maxone_folder)) == 0:
                raise FileNotFoundError(f"[ERROR] 文件夹内容为空:{maxone_folder}")
            else:
                # 获取 maxone_folder 第一个 .h5 文件
                name_file = None
                for entry in os.scandir(maxone_folder):
                    if entry.is_file() and entry.name.endswith('.h5'):
                        name_file = entry.name
                        break
                if name_file is None:
                    raise FileNotFoundError(f"[ERROR] 文件夹中找不到 .h5 文件：{maxone_folder}")

        maxone_file = os.path.join(maxone_folder, name_file)

        if not os.path.exists(maxone_file):
            raise FileNotFoundError(f"[ERROR] 找不到输入路径：{maxone_file}")

        # 使用 MaxOneRecordingExtractor 读取数据
        # install_maxwell_plugin=True 作为双保险：若 _ensure_maxwell_compression_plugin
        # 因网络抖动失败，read_maxwell 还会再尝试一次安装
        try:
            recording = se.read_maxwell(
                file_path=maxone_file,
                stream_id=None,  # 如果有多个数据流，指定 stream_id
                stream_name='well000',  # 如果有多个数据流，指定 stream_name
                block_index=None,  # 如果有多个块，指定 block_index
                all_annotations=False,  # 是否加载所有注释
                rec_name='rec0000',  # 如果有多个记录，指定 rec_name
                install_maxwell_plugin=True,  # 是否安装 Maxwell 插件
                use_names_as_ids=False  # 是否使用名称作为通道 ID
            )
        except Exception as e:
            # 读取失败最常见的原因是 MaxWell 压缩插件缺失或下载失败
            raise RuntimeError(
                f"[ERROR] 读取 MaxWell HDF5 文件失败：{e}\n"
                "[INFO] 最常见原因：MaxWell HDF5 压缩插件未安装或下载失败。\n"
                "[INFO] 解决方案：\n"
                "       1. 检查网络连接后重试\n"
                "       2. 手动从 MaxWell 官方获取 compression 库，放置到 util/maxwell_plugins/<平台>/ 目录\n"
                "          - Windows: compression.dll\n"
                "          - Linux:   libcompression.so\n"
                "          - macOS:   libcompression.dylib"
            ) from e

        num_ch = recording.get_num_channels()
        fs = float(recording.get_sampling_frequency())
        dur = float(recording.get_total_duration())
        segs = recording.get_num_segments()

        project_root = self.output_path
        project_path = os.path.join(project_root, 'raw')
        out_path = os.path.join(project_path, f'combined_{self.data_accuracy}.dat')

        # 计算预估输出文件大小（用于进度回调）
        import numpy as np
        dtype_size = np.dtype(self.data_accuracy).itemsize  # float32=4, int16=2
        n_samples = recording.get_num_samples(segment_index=0)
        estimated_size = n_samples * num_ch * dtype_size

        # 进度回调：开始
        if progress_callback:
            progress_callback(0, 0, estimated_size)

        # 1) 先读取 mapping（避免 write_binary_recording 后 h5 文件被占用/锁死）
        h5py = import_safely("h5py")
        my_file = h5py.File(maxone_file, mode="r")

        if "mapping" in my_file.keys():
            mapping = my_file["mapping"][:]
        else:
            mapping = my_file["wells"]['well000']['rec0000']["settings"]["mapping"][:]

        channels = list(mapping["channel"])
        electrodes = list(mapping["electrode"])
        x_pos = list(mapping["x"])
        y_pos = list(mapping["y"])

        my_file.close()

        # 2) h5 转换 dat 文件（分块写入，支持取消）
        from workline.tab1_data_conversion.chunked_binary_writer import write_recording_chunked
        write_recording_chunked(
            recording=recording,
            out_path=out_path,
            dtype=self.data_accuracy,
            progress_callback=progress_callback,
        )

        # 进度回调：完成
        if progress_callback:
            progress_callback(100, estimated_size, estimated_size)

        # 3) 显式释放 recording 引用，确保 h5 文件描述符被关闭
        del recording

        n_chan = len(channels)
        chanmap = np.arange(n_chan, dtype=int)
        kcoords = np.zeros(n_chan, dtype=int)
        diameter_um = 0.5

        probe_dict = {
            "chanMap": chanmap,
            "xc": x_pos,
            "yc": y_pos,
            "kcoords": kcoords,
            "n_chan": n_chan,
            "diameter_um": float(diameter_um),
        }

        project_probe = os.path.join(self.output_path, 'raw')
        # 确保目录存在
        os.makedirs(project_probe, exist_ok=True)
        probe_path = os.path.join(project_probe, 'MaxWell_1024_100um.json')

        save_probe_json(probe_dict, probe_path)

        return dur


if __name__ == '__main__':
    # 回退到硬编码的测试路径
    print("[WARN] 未提供命令行参数，使用硬编码测试路径")
    src_dir = os.path.join(os.path.expanduser("~"), "work_dir", "a", "testqu")
    out_dir = os.path.join(os.path.expanduser("~"), "work_dir", "a", "test")
    data_format = 'MaxWell'
    data_dtype = 'int16'

    print(f"[INFO] 参数: src_dir={src_dir}, out_dir={out_dir}, "
          f"data_format={data_format}, data_dtype={data_dtype}")

    a = convert_data(src_dir, out_dir, data_format, data_dtype)
    a.MaxWell_convert()
