import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider
import time
from .utils import parse_bin_size_to_seconds, get_time_in_seconds, validate_neuron_indices
from util.i18n import tr


def to_binary(binned_array, threshold=1):
    """
    将binned数据转换为二值矩阵

    参数:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    threshold: 阈值，默认1表示有spike则为1

    返回:
    binary_array: 二值矩阵
    """
    return (binned_array >= threshold).astype(int)


def compute_intersection_matrix(spike_trains, bin_size, t_start, t_stop, n_bins):
    """
    计算交集矩阵 (Intersection Matrix)

    参数:
    spike_trains: neo.SpikeTrain对象列表
    bin_size: 时间箱大小（秒）
    t_start: 起始时间（秒）
    t_stop: 结束时间（秒）
    n_bins: 期望的时间箱数量（与binned_array一致）

    返回:
    intersection_matrix: MxN 交集矩阵 (M=神经元数, N=时间箱数)
    """
    try:
        import quantities as pq
        import elephant.assemble as assemble
        # 使用elephant的intersection_matrix函数
        intersection_matrix = assemble.intersection_matrix(spike_trains, bin_size=bin_size * pq.s, t_start=t_start * pq.s, t_stop=t_stop * pq.s)
        result = np.array(intersection_matrix.magnitude)
        # 确保维度一致
        if result.shape[1] != n_bins:
            print(f"[DEBUG] intersection_matrix shape mismatch: {result.shape[1]} vs {n_bins}, adjusting...")
            result = adjust_matrix_shape(result, n_bins)
        return result
    except Exception as e:
        print(f"[DEBUG] intersection_matrix failed: {e}, using fallback")
        # fallback: 简单二值化
        n_neurons = len(spike_trains)
        intersection_matrix = np.zeros((n_neurons, n_bins))
        for i, train in enumerate(spike_trains):
            spike_times = np.array(train.times.magnitude)
            for spike in spike_times:
                if t_start <= spike <= t_stop:
                    bin_idx = int((spike - t_start) / bin_size)
                    if 0 <= bin_idx < n_bins:
                        intersection_matrix[i, bin_idx] = 1
        return intersection_matrix


def adjust_matrix_shape(matrix, target_n_bins):
    """调整矩阵的时间维度以匹配目标bins数"""
    if matrix.shape[1] == target_n_bins:
        return matrix

    _, current_bins = matrix.shape
    result = np.zeros((matrix.shape[0], target_n_bins))

    # 按比例映射
    for t in range(target_n_bins):
        old_t = int(t * current_bins / target_n_bins)
        if old_t >= current_bins:
            old_t = current_bins - 1
        result[:, t] = matrix[:, old_t]

    return result


def compute_probability_matrix(intersection_matrix, min_neurons=2):
    """
    解析概率矩阵 (Probability Matrix)

    参数:
    intersection_matrix: 交集矩阵
    min_neurons: 同步的最少神经元数，默认2

    返回:
    prob_matrix: 概率矩阵，表示每个时间点至少有min_neurons个神经元同步放电的概率
    """
    n_neurons, n_time_bins = intersection_matrix.shape
    prob_matrix = np.zeros(n_time_bins)

    for t in range(n_time_bins):
        # 计算当前时间点有多少神经元有spike
        n_spikes = np.sum(intersection_matrix[:, t])
        # 概率 = 同步神经元数 >= min_neurons 的概率
        # 这里简化为：如果同步神经元数 >= min_neurons，则概率为1，否则为0
        # 在实际ASSET中，这应该通过surrogate分析得到
        prob_matrix[t] = 1.0 if n_spikes >= min_neurons else 0.0

    return prob_matrix


def compute_joint_probability_matrix(intersection_matrix):
    """
    计算联合概率矩阵 (Joint Probability Matrix)

    参数:
    intersection_matrix: 交集矩阵

    返回:
    joint_prob_matrix: NxN 联合概率矩阵，joint_prob_matrix[i,j] 表示神经元i和j同时放电的概率
    """
    n_neurons = intersection_matrix.shape[0]
    joint_prob = np.zeros((n_neurons, n_neurons))
    n_bins = intersection_matrix.shape[1]

    for i in range(n_neurons):
        for j in range(i, n_neurons):
            # 计算i和j同时放电的时间点数
            if i == j:
                joint_prob[i, j] = np.sum(intersection_matrix[i, :]) / n_bins
            else:
                joint_prob[i, j] = np.sum(intersection_matrix[i, :] * intersection_matrix[j, :]) / n_bins
                joint_prob[j, i] = joint_prob[i, j]

    return joint_prob


def compute_mask_matrix(intersection_matrix, min_neurons=2, threshold_factor=1.5):
    """
    计算掩膜矩阵 (Mask Matrix) - 基于同步事件检测

    参数:
    intersection_matrix: 交集矩阵
    min_neurons: 同步事件最少神经元数，默认2
    threshold_factor: 阈值因子，默认1.5

    返回:
    mask_matrix: 掩膜矩阵，为1表示该时间点有显著同步事件
    """
    n_neurons, n_time_bins = intersection_matrix.shape
    mask_matrix = np.zeros_like(intersection_matrix)

    # 计算每个时间点的同步神经元数
    sync_counts = np.sum(intersection_matrix, axis=0)

    # 打印调试信息
    print(f"[DEBUG mask] n_neurons={n_neurons}, n_time_bins={n_time_bins}, min_neurons={min_neurons}")
    print(f"[DEBUG mask] sync_counts min={np.min(sync_counts)}, max={np.max(sync_counts)}, mean={np.mean(sync_counts):.2f}")
    print(f"[DEBUG mask] significant bins (>= {min_neurons}): {np.sum(sync_counts >= min_neurons)}")

    # 标记有显著同步的时间点
    significant_bins = sync_counts >= min_neurons

    # 应用掩膜 - 直接使用交集矩阵的值
    mask_matrix[:, significant_bins] = intersection_matrix[:, significant_bins]

    return mask_matrix


def find_sequences_in_mask(mask_matrix, min_neurons=2, min_length=3):
    """
    在掩膜矩阵中寻找序列/簇 (Find Sequences/Clusters)

    参数:
    mask_matrix: 掩膜矩阵
    min_neurons: 序列最少神经元数
    min_length: 序列最短长度（时间箱）

    返回:
    sequences: 序列列表，每个元素为(start_time, end_time, neuron_mask)
    """
    sequences = []
    n_neurons, T = mask_matrix.shape

    in_sequence = False
    seq_start = None
    seq_neurons = None

    for t in range(T):
        # 计算当前时间点的同步神经元
        current_neurons = mask_matrix[:, t]
        active_count = np.sum(current_neurons)

        if active_count >= min_neurons:
            if not in_sequence:
                in_sequence = True
                seq_start = t
                seq_neurons = current_neurons.copy()
            else:
                # 扩展序列
                seq_neurons = np.logical_or(seq_neurons, current_neurons)
        else:
            if in_sequence:
                seq_end = t - 1
                seq_length = seq_end - seq_start + 1
                if seq_length >= min_length:
                    sequences.append((seq_start, seq_end, seq_neurons))
                in_sequence = False
                seq_start = None
                seq_neurons = None

    # 处理最后一个序列
    if in_sequence:
        seq_end = T - 1
        seq_length = seq_end - seq_start + 1
        if seq_length >= min_length:
            sequences.append((seq_start, seq_end, seq_neurons))

    return sequences


def plot_asset_heatmap(binned_array, spike_trains=None, selected_neurons=None, bin_size=1.0, min_neurons=2, min_sequence_length=3):
    """
    绘制完整ASSET (Analysis of Sequences of Synchronous Events in Massively Parallel Spike Trains) 热力图

    参数:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    spike_trains: neo.SpikeTrain对象列表（可选，用于计算交集矩阵）
    selected_neurons: 选中的神经元索引列表
    bin_size: 时间箱大小（秒）
    min_neurons: 同步事件最少神经元数
    min_sequence_length: 序列最短长度
    """
    if selected_neurons is None:
        selected_binned_array = binned_array
        neuron_labels = [f"N{i+1}" for i in range(binned_array.shape[0])]
        if spike_trains is not None:
            selected_spike_trains = spike_trains
        else:
            selected_spike_trains = None
    else:
        selected_binned_array = binned_array[selected_neurons, :]
        neuron_labels = [f"N{i+1}" for i in selected_neurons]
        if spike_trains is not None:
            validate_neuron_indices(selected_neurons, len(spike_trains))
            selected_spike_trains = [spike_trains[i] for i in selected_neurons]
        else:
            selected_spike_trains = None

    n_neurons, n_bins = selected_binned_array.shape

    # 步骤1: 转换为二值矩阵
    binary_array = to_binary(selected_binned_array)

    print(f"[DEBUG ASSET full] binned_array shape: {selected_binned_array.shape}")
    print(f"[DEBUG ASSET full] binary_array min={binary_array.min()}, max={binary_array.max()}, sum={binary_array.sum()}")

    # 步骤2: 计算交集矩阵
    if selected_spike_trains is not None and len(selected_spike_trains) > 0:
        t_start = get_time_in_seconds(selected_spike_trains[0].t_start)
        t_stop = get_time_in_seconds(selected_spike_trains[0].t_stop)
        bin_size_seconds = parse_bin_size_to_seconds(bin_size)
        print(f"[DEBUG ASSET full] Using spike_trains, t_start={t_start}, t_stop={t_stop}")
        intersection_matrix = compute_intersection_matrix(selected_spike_trains, bin_size_seconds, t_start, t_stop, n_bins)
    else:
        print(f"[DEBUG ASSET full] Using binary_array as intersection_matrix")
        intersection_matrix = binary_array.copy()

    print(f"[DEBUG ASSET full] intersection_matrix min={intersection_matrix.min()}, max={intersection_matrix.max()}")

    # 步骤3: 计算概率矩阵
    prob_matrix = compute_probability_matrix(intersection_matrix, min_neurons=min_neurons)

    # 步骤4: 计算联合概率矩阵
    joint_prob_matrix = compute_joint_probability_matrix(intersection_matrix)

    # 步骤5: 计算掩膜矩阵
    mask_matrix = compute_mask_matrix(intersection_matrix, min_neurons=min_neurons)

    # 步骤6: 在掩膜矩阵中寻找序列
    sequences = find_sequences_in_mask(mask_matrix, min_neurons=min_neurons, min_length=min_sequence_length)

    # 计算时间轴（秒）
    time_axis = np.arange(n_bins) * bin_size

    # 创建图形 (2行2列)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 子图1: 原始二值热力图 (Raster-like)
    im1 = axes[0, 0].imshow(binary_array, cmap="binary", aspect="auto", interpolation="nearest",
                            extent=[time_axis[0], time_axis[-1] + bin_size, n_neurons - 0.5, -0.5])
    axes[0, 0].set_title(tr('1. Raster (Binary Spike Matrix)'), fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel(tr('Time (s)'))
    axes[0, 0].set_ylabel(tr('Neuron'))
    axes[0, 0].set_yticks(range(n_neurons))
    axes[0, 0].set_yticklabels(neuron_labels, fontsize=8)
    plt.colorbar(im1, ax=axes[0, 0], shrink=0.8)

    # 子图2: 交集矩阵热力图
    im2 = axes[0, 1].imshow(intersection_matrix, cmap="hot", aspect="auto", interpolation="nearest",
                           extent=[time_axis[0], time_axis[-1] + bin_size, n_neurons - 0.5, -0.5])
    axes[0, 1].set_title(tr('2. Intersection Matrix'), fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel(tr('Time (s)'))
    axes[0, 1].set_ylabel(tr('Neuron'))
    axes[0, 1].set_yticks(range(n_neurons))
    axes[0, 1].set_yticklabels(neuron_labels, fontsize=8)
    plt.colorbar(im2, ax=axes[0, 1], shrink=0.8)

    # 子图3: 联合概率矩阵
    im3 = axes[1, 0].imshow(joint_prob_matrix, cmap="hot", aspect="auto", interpolation="nearest")
    axes[1, 0].set_title(tr('3. Joint Probability Matrix'), fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel(tr('Neuron'))
    axes[1, 0].set_ylabel(tr('Neuron'))
    axes[1, 0].set_xticks(range(n_neurons))
    axes[1, 0].set_yticks(range(n_neurons))
    axes[1, 0].set_xticklabels(neuron_labels, fontsize=7, rotation=45)
    axes[1, 0].set_yticklabels(neuron_labels, fontsize=7)
    plt.colorbar(im3, ax=axes[1, 0], shrink=0.8)

    # 子图4: 掩膜矩阵 + 序列标记
    im4 = axes[1, 1].imshow(mask_matrix, cmap="hot", aspect="auto", interpolation="nearest",
                            extent=[time_axis[0], time_axis[-1] + bin_size, n_neurons - 0.5, -0.5])
    axes[1, 1].set_title(tr('4. Mask Matrix + Sequences (n={})').format(len(sequences)), fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel(tr('Time (s)'))
    axes[1, 1].set_ylabel(tr('Neuron'))
    axes[1, 1].set_yticks(range(n_neurons))
    axes[1, 1].set_yticklabels(neuron_labels, fontsize=8)

    # 在序列上添加标记
    for seq_start, seq_end, seq_neurons in sequences:
        seq_start_time = seq_start * bin_size
        seq_end_time = (seq_end + 1) * bin_size
        for i, is_active in enumerate(seq_neurons):
            if is_active:
                rect = plt.Rectangle((seq_start_time, i - 0.5),
                                    seq_end_time - seq_start_time, 1,
                                    fill=False, edgecolor='cyan', linewidth=2)
                axes[1, 1].add_patch(rect)

    plt.colorbar(im4, ax=axes[1, 1], shrink=0.8)

    plt.suptitle(tr('ASSET: Analysis of Sequences of Synchronous Events in Massively Parallel Spike Trains'),
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()

    # 打印统计信息
    print(f"\n=== ASSET Analysis Results ===")
    print(f"Total time: {n_bins * bin_size:.2f}s ({n_bins} bins, bin_size={bin_size}s)")
    print(f"Total neurons: {n_neurons}")
    print(f"Synchronous event bins (>= {min_neurons} neurons): {np.sum(np.sum(mask_matrix, axis=0) >= min_neurons)}")
    print(f"Detected sequences (length >= {min_sequence_length}): {len(sequences)}")
    if sequences:
        seq_lengths = [seq[1] - seq[0] + 1 for seq in sequences]
        print(f"Sequence length range: {min(seq_lengths)} - {max(seq_lengths)} bins")
        print(f"Average sequence length: {np.mean(seq_lengths):.2f} bins")


def plot_asset_single_heatmap(binned_array, spike_trains=None, selected_neurons=None, bin_size=1.0,
                               min_neurons=2, min_sequence_length=3, window_duration=10.0):
    """
    绘制单个ASSET同步事件热力图（带时间滑块和完整ASSET流程）

    参数:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    spike_trains: neo.SpikeTrain对象列表（可选）
    selected_neurons: 选中的神经元索引列表
    bin_size: 时间箱大小（秒）
    min_neurons: 同步事件最少神经元数
    min_sequence_length: 序列最短长度
    window_duration: 显示窗口时长（秒）
    """
    # 统一处理bin_size转换
    bin_size_sec = parse_bin_size_to_seconds(bin_size)

    if selected_neurons is None:
        selected_binned_array = binned_array
        neuron_labels = [f"N{i+1}" for i in range(binned_array.shape[0])]
        if spike_trains is not None:
            selected_spike_trains = spike_trains
        else:
            selected_spike_trains = None
    else:
        selected_binned_array = binned_array[selected_neurons, :]
        neuron_labels = [f"N{i+1}" for i in selected_neurons]
        if spike_trains is not None:
            validate_neuron_indices(selected_neurons, len(spike_trains))
            selected_spike_trains = [spike_trains[i] for i in selected_neurons]
        else:
            selected_spike_trains = None

    n_neurons, n_bins = selected_binned_array.shape

    # 步骤1: 转换为二值矩阵
    binary_array = to_binary(selected_binned_array)

    # 步骤2: 计算交集矩阵
    if selected_spike_trains is not None and len(selected_spike_trains) > 0:
        t_start = get_time_in_seconds(selected_spike_trains[0].t_start)
        t_stop = get_time_in_seconds(selected_spike_trains[0].t_stop)
        print(f"[DEBUG ASSET single] Using spike_trains, t_start={t_start}, t_stop={t_stop}")
        intersection_matrix = compute_intersection_matrix(selected_spike_trains, bin_size_sec, t_start, t_stop, n_bins)
    else:
        print(f"[DEBUG ASSET single] Using binary_array as intersection_matrix")
        intersection_matrix = binary_array.copy()

    print(f"[DEBUG ASSET single] intersection_matrix shape={intersection_matrix.shape}")
    print(f"[DEBUG ASSET single] intersection_matrix min={intersection_matrix.min()}, max={intersection_matrix.max()}")

    # 步骤3: 计算概率矩阵
    prob_matrix = compute_probability_matrix(intersection_matrix, min_neurons=min_neurons)

    # 步骤4: 计算联合概率矩阵
    joint_prob_matrix = compute_joint_probability_matrix(intersection_matrix)

    # 步骤5: 计算掩膜矩阵
    mask_matrix = compute_mask_matrix(intersection_matrix, min_neurons=min_neurons)

    print(f"[DEBUG ASSET single] mask_matrix min={mask_matrix.min()}, max={mask_matrix.max()}, sum={mask_matrix.sum()}")
    print(f"[DEBUG ASSET single] mask_matrix non-zero bins: {np.any(mask_matrix > 0, axis=0).sum()}")

    # 步骤6: 在掩膜矩阵中寻找序列
    sequences = find_sequences_in_mask(mask_matrix, min_neurons=min_neurons, min_length=min_sequence_length)
    print(f"[DEBUG ASSET single] found {len(sequences)} sequences")

    # 计算总时长
    total_duration = n_bins * bin_size_sec

    # 如果总时长小于窗口时长，调整窗口时长
    if total_duration < window_duration:
        window_duration = total_duration

    # 确保window_duration至少有一个bin
    if window_duration < bin_size_sec:
        window_duration = bin_size_sec

    # 初始显示范围
    t_start_init = 0.0
    t_end_init = min(window_duration, total_duration)

    # 计算初始窗口的bin索引
    n_bins_init = max(1, int(round(window_duration / bin_size_sec)))
    n_bins_init = min(n_bins_init, n_bins)

    print(f"[DEBUG ASSET single] n_bins_init={n_bins_init}, init_data shape={mask_matrix[:, :n_bins_init].shape}")

    # 创建图形和轴
    fig, ax = plt.subplots(figsize=(14, 8))
    plt.subplots_adjust(bottom=0.15)  # 为滑块留出空间

    # 初始绘图数据 - 使用掩膜矩阵显示显著同步事件
    # mask_matrix: 1=该神经元参与了该时间点的显著同步事件，0=背景
    init_data = mask_matrix[:, :n_bins_init]
    init_time_range = n_bins_init * bin_size_sec

    print(f"[DEBUG ASSET single] init_data min={init_data.min()}, max={init_data.max()}, sum={init_data.sum()}")

    # extent: [left, right, bottom, top]
    # 使用gray colormap: 0=深色(背景), 1=白色(同步事件)
    im = ax.imshow(init_data, cmap="gray", aspect="auto",
                   interpolation="nearest",
                   extent=[0, init_time_range, -0.5, n_neurons - 0.5])

    ax.set_title(tr('ASSET: Synchronous Events\nTime: {}s - {}s').format(f"{t_start_init:.2f}", f"{t_end_init:.2f}"),
                 fontsize=12, fontweight="bold")
    ax.set_xlabel(tr('Time (s)'))
    ax.set_ylabel(tr('Neuron'))
    ax.set_yticks(range(n_neurons))
    ax.set_yticklabels(neuron_labels, fontsize=8)
    ax.set_xlim(t_start_init, t_end_init)

    # 节流控制
    last_update_time = [0]
    update_interval = 0.15
    pending_update = [False]

    def update_plot(t_start, t_end, force=False):
        """更新绘图内容"""
        current_time = time.time()
        if not force and (current_time - last_update_time[0] < update_interval):
            pending_update[0] = True
            return

        last_update_time[0] = current_time
        pending_update[0] = False

        # 使用round避免浮点数精度问题
        start_idx = int(round(t_start / bin_size_sec))
        end_idx = int(round(t_end / bin_size_sec))
        start_idx = max(0, min(start_idx, n_bins))
        end_idx = max(0, min(end_idx, n_bins))

        if end_idx <= start_idx:
            end_idx = start_idx + 1
        if end_idx > n_bins:
            end_idx = n_bins

        # 提取当前窗口的数据 - 使用掩膜矩阵
        window_data = mask_matrix[:, start_idx:end_idx]

        # 更新图像
        im.set_data(window_data)
        im.set_extent([t_start, t_end, -0.5, n_neurons - 0.5])

        ax.set_title(tr('ASSET: Synchronous Events\nTime: {}s - {}s').format(f"{t_start:.2f}", f"{t_end:.2f}"),
                     fontsize=12, fontweight="bold")
        ax.set_xlim(t_start, t_end)

        fig.canvas.draw_idle()

    # 初始绘图
    print("正在渲染ASSET初始视图...")
    update_plot(t_start_init, t_end_init, force=True)
    print("初始视图渲染完成！现在可以使用滑块浏览数据。")

    # 计算滑块最大值
    slider_max = max(0.0, total_duration - window_duration)

    if slider_max <= 0:
        plt.show()
        print(f"\n=== ASSET Synchronous Events ===")
        print(f"Total time: {n_bins * bin_size_sec:.2f}s ({n_bins} bins, bin_size={bin_size_sec}s)")
        print(f"Total neurons: {n_neurons}")
        print(f"Synchronous event bins (>= {min_neurons} neurons): {np.sum(np.sum(mask_matrix, axis=0) >= min_neurons)}")
        print(f"Detected sequences: {len(sequences)}")
        return

    # 创建滑块轴
    slider_ax = plt.axes([0.15, 0.05, 0.7, 0.03], facecolor='lightgoldenrodyellow')

    # 根据总时长动态调整滑块步进
    if total_duration > 600:
        valstep = 5.0
    elif total_duration > 300:
        valstep = 2.0
    elif total_duration > 120:
        valstep = 1.0
    elif total_duration > 60:
        valstep = 0.5
    else:
        valstep = 0.2

    if valstep > slider_max:
        valstep = slider_max if slider_max > 0 else 0.1

    time_slider = Slider(
        ax=slider_ax,
        label='Start Time (s)',
        valmin=0,
        valmax=slider_max,
        valinit=t_start_init,
        valstep=valstep
    )

    def on_slider_change(val):
        t_start_new = time_slider.val
        t_end_new = min(t_start_new + window_duration, total_duration)
        update_plot(t_start_new, t_end_new)

    time_slider.on_changed(on_slider_change)

    def on_mouse_release(event):
        if pending_update[0]:
            t_start_new = time_slider.val
            t_end_new = min(t_start_new + window_duration, total_duration)
            update_plot(t_start_new, t_end_new, force=True)

    fig.canvas.mpl_connect('button_release_event', on_mouse_release)

    plt.show()

    # 打印统计信息
    print(f"\n=== ASSET Synchronous Events ===")
    print(f"Total time: {n_bins * bin_size_sec:.2f}s ({n_bins} bins, bin_size={bin_size_sec}s)")
    print(f"Total neurons: {n_neurons}")
    print(f"Synchronous event bins (>= {min_neurons} neurons): {np.sum(np.sum(mask_matrix, axis=0) >= min_neurons)}")
    print(f"Detected sequences: {len(sequences)}")