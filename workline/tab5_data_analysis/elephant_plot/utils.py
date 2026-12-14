"""
elephant_plot 统一工具模块
提供 bin_size 单位转换、NWB 文件 IO 管理、索引验证等公共函数
"""
import numpy as np
from contextlib import contextmanager


def ensure_cjk_font():
    """为 matplotlib 配置中文字体，避免中文图表标签显示为方框。

    仅在系统存在候选 CJK 字体时修改 rcParams；找不到或导入失败时静默跳过，
    不影响英文显示与程序运行。
    """
    try:
        import matplotlib
        from matplotlib import font_manager
    except Exception:
        return None
    candidates = (
        "Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC",
        "WenQuanYi Micro Hei", "PingFang SC",
    )
    try:
        available = {f.name for f in font_manager.fontManager.ttflist}
    except Exception:
        return None
    for name in candidates:
        if name in available:
            current = list(matplotlib.rcParams.get("font.sans-serif", []))
            matplotlib.rcParams["font.sans-serif"] = [name] + [x for x in current if x != name]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    return None


_CJK_FONT = ensure_cjk_font()


def parse_bin_size_to_seconds(bin_size):
    """
    将 bin_size 统一转换为秒（浮点数）。

    支持的输入类型:
    - quantities 对象 (pq.s, pq.ms 等): 自动 rescale 到秒
    - MockQuantity 或带 .magnitude 属性的对象: 假设 magnitude 单位为秒
    - 普通数值 (int/float): 假设单位已是秒

    Returns:
        float: 以秒为单位的 bin_size
    """
    if hasattr(bin_size, 'rescale'):
        return float(bin_size.rescale('s').magnitude)
    elif hasattr(bin_size, 'magnitude'):
        return float(bin_size.magnitude)
    else:
        return float(bin_size)


def get_spike_times_in_seconds(spike_train):
    """
    从 SpikeTrain 对象获取以秒为单位的 spike 时间数组。

    使用 quantities 的 rescale 确保单位正确转换，
    避免对 .magnitude 返回值的单位做错误假设。

    Returns:
        numpy.ndarray: 以秒为单位的 spike 时间
    """
    if hasattr(spike_train.times, 'rescale'):
        return np.sort(spike_train.times.rescale('s').magnitude)
    elif hasattr(spike_train.times, 'magnitude'):
        return np.sort(np.array(spike_train.times.magnitude))
    else:
        return np.sort(np.array(spike_train.times))


def get_time_in_seconds(time_value):
    """
    将单个时间值（如 t_start, t_stop）转换为秒（浮点数）。

    Returns:
        float: 以秒为单位的时间值
    """
    if hasattr(time_value, 'rescale'):
        return float(time_value.rescale('s').magnitude)
    elif hasattr(time_value, 'magnitude'):
        return float(time_value.magnitude)
    else:
        return float(time_value)


@contextmanager
def open_nwb_file(filepath):
    """
    NWB 文件上下文管理器，确保文件句柄在正常和异常路径下都被正确关闭。

    用法:
        with open_nwb_file('data.nwb') as nwbfile:
            # 使用 nwbfile 进行数据读取
            ...
    """
    from pynwb import NWBHDF5IO
    io = NWBHDF5IO(filepath, 'r')
    try:
        nwbfile = io.read()
        yield nwbfile
    finally:
        io.close()


def validate_neuron_indices(selected_neurons, max_count, name="selected_neurons"):
    """
    验证神经元索引是否在有效范围内。

    Parameters:
        selected_neurons (list): 神经元索引列表
        max_count (int): 最大有效索引 + 1（即数组长度）
        name (str): 参数名，用于错误消息

    Raises:
        IndexError: 如果任何索引超出范围
    """
    if not selected_neurons:
        raise ValueError(f"{name} 不能为空")
    invalid = [i for i in selected_neurons if i < 0 or i >= max_count]
    if invalid:
        raise IndexError(
            f"{name} 中的索引 {invalid} 超出有效范围 [0, {max_count - 1}]"
        )


def validate_spike_trains_input(spike_trains, selected_neurons=None):
    """
    验证 spike_trains 输入的基本有效性。

    Parameters:
        spike_trains (list): spike train 列表
        selected_neurons (list, optional): 选中的神经元索引

    Returns:
        list: 有效的 spike train 列表（根据 selected_neurons 筛选）

    Raises:
        ValueError: 如果输入无效
    """
    if spike_trains is None or len(spike_trains) == 0:
        raise ValueError("spike_trains 不能为空")

    if selected_neurons is not None:
        validate_neuron_indices(selected_neurons, len(spike_trains))
        return [spike_trains[i] for i in selected_neurons]

    return spike_trains
