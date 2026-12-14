import scipy.io
import numpy as np
import quantities as pq
import matplotlib.pyplot as plt
import seaborn as sns
import neo
from scipy import stats
import os
from pynwb import NWBHDF5IO
from .utils import parse_bin_size_to_seconds, open_nwb_file, get_spike_times_in_seconds, validate_neuron_indices
from util.i18n import tr

def load_spike_data_from_mat(filepath):
    """
    从.mat文件中加载神经元放电数据

    参数:
    filepath: .mat文件路径
    """
    mat_data = scipy.io.loadmat(filepath)
    return mat_data


def load_spike_data_from_nwb(filepath):
    """
    从.nwb文件中加载神经元放电数据

    参数:
    filepath: .nwb文件路径
    """
    print(f"Loading NWB file: {filepath}")
    
    # 打开NWB文件
    io = NWBHDF5IO(filepath, 'r')
    nwbfile = io.read()
    
    # 查看文件内容
    print("NWB file content overview:")
    print(f"  Session description: {nwbfile.session_description}")
    print(f"  Session start time: {nwbfile.session_start_time}")
    print(f"  Identifier: {nwbfile.identifier}")
    
    # 查看acquisition group中的内容
    if hasattr(nwbfile, 'acquisition') and nwbfile.acquisition:
        print("  Acquisition data:")
        for name, obj in nwbfile.acquisition.items():
            print(f"    {name}: {type(obj)}")
    
    # 查看units (spike数据)
    if hasattr(nwbfile, 'units') and nwbfile.units:
        print("  Units (spike data) found:")
        print(f"    Number of units: {len(nwbfile.units) if hasattr(nwbfile.units, '__len__') else 'unknown'}")
        if hasattr(nwbfile.units, 'colnames'):
            for col in nwbfile.units.colnames:
                print(f"    Column: {col}")
    else:
        print("  No units (spike data) found in this NWB file")
        
        # 检查processing group中是否有spike数据
        if hasattr(nwbfile, 'processing') and nwbfile.processing:
            print("  Processing data:")
            for name, obj in nwbfile.processing.items():
                print(f"    {name}: {type(obj)}")
                # 检查processing下的子对象
                if hasattr(obj, 'children') and obj.children:
                    for child_name, child_obj in obj.children.items():
                        print(f"      {child_name}: {type(child_obj)}")
    
    return nwbfile, io


def prepare_spike_trains_from_nwb(nwb_data):
    """
    从NWB数据中提取spike时间并转换为Neo SpikeTrain对象列表

    参数:
    nwb_data: (nwbfile, io) 元组，包含读取的NWB文件和IO对象
    """
    nwbfile, io = nwb_data
    spike_trains = []
    
    # 检查是否有units数据（spike数据通常存储在这里）
    if not nwbfile.units:
        print("No spike data (units) found in NWB file")
        return spike_trains
    
    print(f"Processing spike data from {len(nwbfile.units)} units")
    
    # 遍历所有神经元/单元
    unit_ids = nwbfile.units.id[:]
    for i, unit_id in enumerate(unit_ids):
        print(f"  Processing unit {unit_id} (index {i})")
        
        # 获取spike时间 - 不同的NWB文件可能有不同的组织结构
        try:
            # 尝试直接从spike_times列获取数据
            if 'spike_times' in nwbfile.units:
                spike_times = nwbfile.units['spike_times'][i]
            else:
                # 如果没有spike_times列，尝试其他可能的列名
                possible_cols = [col for col in nwbfile.units.colnames if 'spike' in col.lower() or 'time' in col.lower()]
                if possible_cols:
                    spike_times = nwbfile.units[possible_cols[0]][i]
                    print(f"    Using column '{possible_cols[0]}' for spike times")
                else:
                    print(f"    No spike times column found for unit {unit_id}")
                    continue
            
            # 确保spike_times是numpy数组
            if not isinstance(spike_times, np.ndarray):
                spike_times = np.array(spike_times)
                
            print(f"    Spike times: {len(spike_times)} events, range {np.min(spike_times):.3f} - {np.max(spike_times):.3f} s")
            
            # 转换为Neo SpikeTrain对象
            if len(spike_times) > 0:
                times = spike_times * pq.s
                t_start = 0 * pq.s
                t_stop = np.max(times) + 1 * pq.s if len(times) > 0 else 10 * pq.s
                train = neo.SpikeTrain(times, t_start=t_start, t_stop=t_stop)
                spike_trains.append(train)
                print(f"    Created SpikeTrain with {len(times)} spikes")
            else:
                print(f"    No spike times found for unit {unit_id}")
        except Exception as e:
            print(f"    Error processing unit {unit_id}: {e}")
            continue
    
    return spike_trains


def prepare_spike_trains(mat_data, spike_times_key=None):
    """
    将.mat数据转换为Neo SpikeTrain对象列表

    参数:
    mat_data: 从.mat文件加载的数据
    spike_times_key: 包含放电时间的键名
    """
    # 显示.mat文件中的所有键
    print("Available keys in .mat file:")
    for key in mat_data.keys():
        if not key.startswith("__"):
            print(f"  {key}: {type(mat_data[key])}")
            # 显示一些数据样本
            data = mat_data[key]
            if isinstance(data, np.ndarray):
                print(f"    shape: {data.shape}, dtype: {data.dtype}")
                if data.size > 0 and data.ndim > 0:
                    print(
                        f"    sample data: {data.flat[0] if data.ndim == 1 else data[0]}"
                    )

    # 自动查找可能的spike时间键
    if spike_times_key is None:
        possible_keys = [key for key in mat_data.keys() if not key.startswith("__")]
        # 寻找可能包含spike数据的键
        spike_keys = [
            key
            for key in possible_keys
            if any(
                keyword in key.lower()
                for keyword in ["spike", "times", "train", "neuron"]
            )
        ]
        if spike_keys:
            spike_times_key = spike_keys[0]
            print(f"Auto-selected key for spike times: {spike_times_key}")
        else:
            # 如果找不到合适的键，使用第一个非内置键
            spike_times_key = [key for key in possible_keys][0]
            print(f"Using first available key: {spike_times_key}")

    spike_data = mat_data[spike_times_key]
    spike_trains = []
    print(
        f"Processing data from key '{spike_times_key}' with shape {spike_data.shape} and dtype {spike_data.dtype}"
    )

    # 处理不同的数据结构
    if isinstance(spike_data, np.ndarray):
        # 特殊处理(34, 3)形状的对象数组
        if spike_data.ndim == 2 and spike_data.dtype == np.dtype("O"):
            print(f"Processing object array with shape {spike_data.shape}")
            # 遍历所有神经元
            for i in range(spike_data.shape[0]):
                neuron_data = spike_data[i, :]  # 获取第i个神经元的所有数据
                print(
                    f"  Neuron {i}: data type = {type(neuron_data)}, shape = {neuron_data.shape}"
                )

                # 对于每个神经元，处理其所有spike时间数据
                neuron_spike_times = []
                for j in range(neuron_data.shape[0]):
                    single_data = neuron_data[j]
                    print(
                        f"    Data segment {j}: type = {type(single_data)}, shape = {single_data.shape if hasattr(single_data, 'shape') else 'no shape'}"
                    )

                    # 提取spike时间
                    try:
                        if isinstance(single_data, np.ndarray):
                            if single_data.ndim == 2 and single_data.shape[1] == 1:
                                # 形状为(N, 1)的数组，提取第一列
                                times = single_data.flatten()
                            else:
                                times = single_data.flatten()

                            # 转换为浮点数并过滤无效值
                            times = times.astype(float)
                            finite_mask = np.isfinite(times)
                            valid_times = times[finite_mask]
                            neuron_spike_times.extend(valid_times)
                            print(f"      Extracted {len(valid_times)} spike times")
                    except Exception as e:
                        print(f"      Error processing data segment {j}: {e}")
                        continue

                # 为该神经元创建SpikeTrain
                if len(neuron_spike_times) > 0:
                    times = np.array(neuron_spike_times)
                    times = times * pq.s
                    t_start = 0 * pq.s
                    t_stop = np.max(times) + 1 * pq.s if len(times) > 0 else 10 * pq.s
                    train = neo.SpikeTrain(times, t_start=t_start, t_stop=t_stop)
                    spike_trains.append(train)
                    print(
                        f"    Created SpikeTrain for neuron {i} with {len(times)} spikes"
                    )
                else:
                    print(f"    No valid spike times for neuron {i}")
        elif spike_data.ndim == 2:
            # 处理2D数组
            print(f"Processing 2D array with {spike_data.shape[0]} rows (neurons)")
            for i in range(spike_data.shape[0]):
                times = spike_data[i, :]
                print(f"  Neuron {i}: data type = {type(times)}, shape = {times.shape}")
                # 确保数据是数值类型后再检查有限值
                try:
                    # 如果是对象数组，需要特殊处理
                    if times.dtype == np.dtype("O"):
                        # 展平并过滤非数值元素
                        flat_times = []
                        for item in times:
                            if isinstance(item, (int, float, np.integer, np.floating)):
                                flat_times.append(float(item))
                            elif isinstance(item, (list, np.ndarray)):
                                flat_times.extend(
                                    [
                                        float(x)
                                        for x in item
                                        if isinstance(
                                            x, (int, float, np.integer, np.floating)
                                        )
                                    ]
                                )
                        times = np.array(flat_times)
                    else:
                        times = times.astype(float)
                    # 过滤NaN和inf值
                    finite_mask = np.isfinite(times)
                    times = times[finite_mask]
                    print(f"    Finite spike times: {len(times)}")
                    if len(times) > 0:
                        times = times * pq.s  # 假设时间单位是秒
                        t_start = 0 * pq.s
                        t_stop = (
                            np.max(times) + 1 * pq.s if len(times) > 0 else 10 * pq.s
                        )
                        train = neo.SpikeTrain(times, t_start=t_start, t_stop=t_stop)
                        spike_trains.append(train)
                        print(f"    Created SpikeTrain with {len(times)} spikes")
                    else:
                        print(f"    No valid spike times for neuron {i}")
                except Exception as e:
                    print(f"处理神经元 {i} 时出错: {e}")
                    continue
        elif spike_data.ndim == 1:
            # 单个神经元或需要额外的神经元标识
            print(f"Processing 1D array")
            try:
                # 如果是对象数组，需要特殊处理
                if spike_data.dtype == np.dtype("O"):
                    # 展平并过滤非数值元素
                    flat_times = []
                    for item in spike_data:
                        if isinstance(item, (int, float, np.integer, np.floating)):
                            flat_times.append(float(item))
                        elif isinstance(item, (list, np.ndarray)):
                            flat_times.extend(
                                [
                                    float(x)
                                    for x in item
                                    if isinstance(
                                        x, (int, float, np.integer, np.floating)
                                    )
                                ]
                            )
                    times = np.array(flat_times)
                else:
                    times = spike_data.astype(float)
                # 过滤NaN和inf值
                finite_mask = np.isfinite(times)
                times = times[finite_mask]
                print(f"  Finite spike times: {len(times)}")
                if len(times) > 0:
                    times = times * pq.s
                    t_start = 0 * pq.s
                    t_stop = np.max(times) + 1 * pq.s if len(times) > 0 else 10 * pq.s
                    train = neo.SpikeTrain(times, t_start=t_start, t_stop=t_stop)
                    spike_trains.append(train)
                    print(f"  Created SpikeTrain with {len(times)} spikes")
                else:
                    print(f"  No valid spike times")
            except Exception as e:
                print(f"处理spike数据时出错: {e}")
        else:
            print(f"Unsupported array dimension: {spike_data.ndim}")
            # 尝试展平高维数组
            try:
                flattened = spike_data.flatten()
                if flattened.dtype == np.dtype("O"):
                    # 展平并过滤非数值元素
                    flat_times = []
                    for item in flattened:
                        if isinstance(item, (int, float, np.integer, np.floating)):
                            flat_times.append(float(item))
                        elif isinstance(item, (list, np.ndarray)):
                            flat_times.extend(
                                [
                                    float(x)
                                    for x in item
                                    if isinstance(
                                        x, (int, float, np.integer, np.floating)
                                    )
                                ]
                            )
                    times = np.array(flat_times)
                else:
                    times = flattened.astype(float)
                # 过滤NaN和inf值
                finite_mask = np.isfinite(times)
                times = times[finite_mask]
                print(f"  Finite spike times after flattening: {len(times)}")
                if len(times) > 0:
                    times = times * pq.s
                    t_start = 0 * pq.s
                    t_stop = np.max(times) + 1 * pq.s if len(times) > 0 else 10 * pq.s
                    train = neo.SpikeTrain(times, t_start=t_start, t_stop=t_stop)
                    spike_trains.append(train)
                    print(
                        f"  Created SpikeTrain with {len(times)} spikes after flattening"
                    )
            except Exception as e:
                print(f"处理展平数据时出错: {e}")

    print(f"成功创建 {len(spike_trains)} 个SpikeTrain对象")
    return spike_trains


def create_uniform_time_spike_trains(spike_trains, window_seconds=2.0):
    """
    创建具有统一时间范围的SpikeTrain对象

    参数:
    spike_trains: 原始SpikeTrain对象列表
    window_seconds: 统一时间窗长度（秒），默认2.0秒

    返回:
    uniform_trains: 统一时间范围的SpikeTrain对象列表
    """
    if not spike_trains:
        print("警告: 输入的Spike trains列表为空")
        return []

    # 确定统一的时间范围
    all_start_times = [train.t_start for train in spike_trains]
    all_stop_times = [train.t_stop for train in spike_trains]

    uniform_t_start = min(all_start_times)
    uniform_t_stop = uniform_t_start + window_seconds * pq.s

    # 创建统一时间范围的spike train
    uniform_trains = []
    for train in spike_trains:
        # 获取在新时间范围内的spikes
        valid_spikes = train.times[
            (train.times >= uniform_t_start) & (train.times <= uniform_t_stop)
        ]
        uniform_train = neo.SpikeTrain(
            valid_spikes, t_start=uniform_t_start, t_stop=uniform_t_stop
        )
        uniform_trains.append(uniform_train)

    print(f"统一时间范围: {uniform_t_start} 到 {uniform_t_stop}")
    return uniform_trains


def convert_to_binned_array(spike_trains, bin_size=0.05 * pq.s):
    """
    将SpikeTrain对象转换为binned numpy数组

    参数:
    spike_trains: 统一时间范围的SpikeTrain对象列表
    bin_size: 时间箱大小

    返回:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    bin_size: 实际使用的时间箱大小
    n_bins: 时间箱数量
    """
    if not spike_trains:
        print("警告: Spike trains list is empty")
        return np.array([]), bin_size, 0

    # 使用统一的时间范围
    t_start = float(spike_trains[0].t_start)
    t_stop = float(spike_trains[0].t_stop)

    # 验证所有spike train的时间范围是否一致
    for train in spike_trains:
        if float(train.t_start) != t_start or float(train.t_stop) != t_stop:
            raise ValueError("All spike trains must have the same time range")

    # 获取 bin_size 的值（秒）
    if hasattr(bin_size, 'units'):
        bin_size_val = float(bin_size.magnitude)
    else:
        bin_size_val = float(bin_size)

    # 计算总时长和精确的 bin 数量
    duration = t_stop - t_start
    n_bins = int(round(duration / bin_size_val))

    # 手动分箱以确保精确的 bin 数量
    binned_arrays = []
    for train in spike_trains:
        # 获取 spike 时间（秒）
        times = np.array(train.times.magnitude) if hasattr(train.times, 'magnitude') else np.array(train.times)

        # 统计每个 bin 中的 spike 数量
        bin_counts = np.zeros(n_bins, dtype=int)
        for t in times:
            if t < t_start or t > t_stop:
                continue
            # 计算 bin 索引
            bin_idx = int((t - t_start) / bin_size_val)
            # 确保索引在有效范围内
            if bin_idx >= n_bins:
                bin_idx = n_bins - 1
            if bin_idx < 0:
                bin_idx = 0
            bin_counts[bin_idx] += 1

        binned_arrays.append(bin_counts)

    # 创建MxN数组 (M=神经元数, N=时间箱数)
    binned_array = np.array(binned_arrays, dtype=int)

    print(f"Binned数组形状: {binned_array.shape}")
    print(f"时间箱大小: {bin_size_val}s ({bin_size_val * 1000}ms)")
    print(f"时间箱数量: {binned_array.shape[1]}")
    print(f"总时长: {duration}s ({duration * 1000}ms)")

    return binned_array, bin_size, binned_array.shape[1]


def plot_style1_heatmap(binned_array, spike_trains, bin_size, channel_ids=None):
    """
    绘制参照图1风格的热力图

    参数:
    binned_array: MxN numpy数组
    spike_trains: 统一时间范围的SpikeTrain对象列表
    bin_size: 时间箱大小 (毫秒Magnitude量)
    channel_ids: 通道ID列表，如果提供则用于y轴标签
    """
    # 设置中文字体和样式
    try:
        plt.style.use("seaborn-v0_8")
    except OSError:
        plt.style.use("default")

    # 直接使用所有神经元
    selected_binned_array = binned_array
    selected_spike_trains = spike_trains
    n_neurons = len(spike_trains)
    n_time_points = selected_binned_array.shape[1]

    # 从 spike_trains 获取实际的起始和结束时间
    if spike_trains and len(spike_trains) > 0:
        t_start = float(spike_trains[0].t_start)
        t_stop = float(spike_trains[0].t_stop)
        total_duration_ms = (t_stop - t_start) * 1000  # 转换为毫秒
    else:
        # fallback: 根据 bin_size 计算总时长
        bin_size_seconds = parse_bin_size_to_seconds(bin_size)
        bin_size_ms = bin_size_seconds * 1000
        total_duration_ms = n_time_points * bin_size_ms

    # 计算 bin_size 毫秒值
    bin_size_seconds = parse_bin_size_to_seconds(bin_size)
    bin_size_ms = bin_size_seconds * 1000

    # 创建参照图1风格的热力图
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # 使用pcolormesh代替imshow，更精确地控制单元格边界
    # x轴：时间（毫秒），每个bin宽度为bin_size_ms
    # y轴：神经元索引
    x_coords = np.linspace(t_start * 1000, t_stop * 1000, n_time_points + 1)  # n_time_points+1个边界点
    y_coords = np.arange(0, n_neurons + 1, 1)  # n_neurons+1个边界点

    # 使用pcolormesh绘制网格
    im = ax.pcolormesh(x_coords, y_coords, selected_binned_array, cmap='Reds', shading='flat')

    # 设置坐标轴标签
    ax.set_ylabel(tr('electrodes'))
    ax.set_xlabel(tr('Time (ms)'))

    # 设置x轴范围
    ax.set_xlim(t_start * 1000, t_stop * 1000)
    ax.set_ylim(0, n_neurons)

    # 计算时间轴刻度 - 使用合适数量的刻度点
    if n_time_points <= 20:
        n_ticks = min(n_time_points, 10)
    elif n_time_points <= 40:
        n_ticks = 6
    elif n_time_points <= 80:
        n_ticks = 9
    else:
        n_ticks = 11

    # 计算刻度位置（时间值，单位毫秒）
    tick_times_ms = np.linspace(t_start * 1000, t_stop * 1000, n_ticks)
    ax.set_xticks(tick_times_ms)
    ax.set_xticklabels([f"{int(x)}" for x in tick_times_ms])

    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(tr('Spike Count ({}ms bins)').format(int(bin_size_ms)), rotation=270, labelpad=15)

    # 打印时间窗详情用于调试
    print(f"时间窗详情: {n_time_points} 个时间点, 每个 {int(bin_size_ms)} ms, 总时长 {int(total_duration_ms)} ms")

    # 设置y轴刻度 - 每个神经元一行
    y_tick_positions = np.arange(0, n_neurons, 1) + 0.5  # tick在每个单元格的中心
    ax.set_yticks(y_tick_positions)
    if channel_ids is not None and len(channel_ids) == n_neurons:
        ax.set_yticklabels([f"{ch_id}" for ch_id in channel_ids])
    else:
        ax.set_yticklabels([f"{j+1}" for j in range(n_neurons)])

    # 绘制精准的网格线 - 与pcolormesh单元格边界完全对齐
    # 垂直网格线：每个时间窗的边界（时间值毫秒）
    for i in range(n_time_points + 1):
        ax.axvline(x=x_coords[i], color='white', linewidth=0.5, alpha=0.8)
    # 水平网格线：每个神经元的边界
    for j in range(n_neurons + 1):
        ax.axhline(y=j, color='white', linewidth=0.5, alpha=0.8)

    # 设置标题
    fig.suptitle(tr('Neural Activity Heatmap'), fontsize=16, fontweight='bold')

    # 调整布局
    plt.tight_layout()
    plt.show()


def process_file_for_analysis(filepath, bin_size=0.05 * pq.s):
    """
    处理文件（.mat或.nwb）并绘制参照图1风格的热力图

    参数:
    filepath: 文件路径（.mat或.nwb）
    bin_size: 时间箱大小(秒)，默认0.05秒=50毫秒
    """
    nwb_io = None  # 用于存储NWB的IO对象，以便最后关闭
    try:
        # 检查文件是否存在
        if not os.path.exists(filepath):
            print(f"错误: 文件 '{filepath}' 不存在")
            return None

        # 根据文件扩展名确定处理方式
        _, ext = os.path.splitext(filepath)
        
        if ext.lower() == '.mat':
            # 处理.mat文件
            print("Loading .mat file...")
            mat_data = load_spike_data_from_mat(filepath)
            
            # 准备spike train数据
            print("Preparing spike trains...")
            spike_trains = prepare_spike_trains(mat_data)
        elif ext.lower() == '.nwb':
            # 处理.nwb文件
            print("Loading .nwb file...")
            nwb_data = load_spike_data_from_nwb(filepath)
            nwbfile, nwb_io = nwb_data  # 分离nwbfile和io对象
            
            # 准备spike train数据
            print("Preparing spike trains...")
            spike_trains = prepare_spike_trains_from_nwb(nwb_data)
        else:
            print(f"错误: 不支持的文件格式 '{ext}'")
            return None

        print(f"准备完成，共创建 {len(spike_trains)} 个spike train")

        if len(spike_trains) == 0:
            print("错误: 没有从文件中提取到有效的spike数据")
            return None

        # 创建统一时间范围的spike train
        print("Creating uniform time spike trains...")
        uniform_trains = create_uniform_time_spike_trains(spike_trains)
        print(f"创建统一时间范围spike trains完成，共 {len(uniform_trains)} 个")

        if len(uniform_trains) == 0:
            print("错误: 没有创建统一时间范围的spike trains")
            return None

        # 转换为binned数组
        print("Converting to binned array...")
        binned_array, actual_bin_size, n_bins = convert_to_binned_array(
            uniform_trains, bin_size
        )
        print(f"转换完成，binned数组形状: {binned_array.shape}")

        if binned_array.size == 0:
            print("错误: binned数组为空")
            return None

        # 绘制参照图1风格的热力图
        print("Plotting style-1 heatmap...")
        plot_style1_heatmap(binned_array, uniform_trains, actual_bin_size)

        return binned_array, actual_bin_size

    except Exception as e:
        print(f"Error processing file: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        # 确保NWB IO对象在所有路径下都被关闭
        if nwb_io is not None:
            nwb_io.close()


# 主程序
if __name__ == "__main__":
    # 支持处理.mat或.nwb文件
    file_path = input("请输入.nwb或.mat文件路径: ").strip()
    
    if os.path.exists(file_path):
        result = process_file_for_analysis(file_path)
    else:
        print(f"文件 {file_path} 不存在，请检查文件路径是否正确。")