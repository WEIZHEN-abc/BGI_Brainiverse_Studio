import matplotlib.pyplot as plt
import numpy as np
from .utils import parse_bin_size_to_seconds
from util.i18n import tr

def plot_firing_rate_time_series(binned_array, bin_size, selected_neurons=None, window_duration=60.0):
    """
    绘制发放率时间序列图（显示全部记录时长）
    
    参数:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    bin_size: 时间箱大小
    selected_neurons: 选中的神经元索引列表，默认为None表示选择所有神经元
    window_duration: 保留参数（未使用），兼容旧调用
    """
    if selected_neurons is None:
        selected_binned_array = binned_array
        neuron_labels = [f"Neuron {i + 1}" for i in range(binned_array.shape[0])]
    else:
        selected_binned_array = binned_array[selected_neurons, :]
        neuron_labels = [f"Neuron {i + 1}" for i in selected_neurons]
    
    # 计算时间轴
    bin_size_seconds = parse_bin_size_to_seconds(bin_size)
    time_axis = np.arange(selected_binned_array.shape[1]) * bin_size_seconds
    total_duration = time_axis[-1] if len(time_axis) > 0 else 0
    
    if total_duration <= 0:
        print("No data available")
        return
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(14, 8))
    
    num_neurons = selected_binned_array.shape[0]
    colors = plt.cm.tab10(np.linspace(0, 1, num_neurons))
    
    # 绘制每个神经元的归一化发放率
    for i in range(num_neurons):
        # 归一化处理以便于可视化比较
        row_max = np.max(selected_binned_array[i, :])
        if row_max > 0:
            normalized_data = selected_binned_array[i, :] / row_max
        else:
            normalized_data = selected_binned_array[i, :]
        
        ax.plot(time_axis, normalized_data,
                label=neuron_labels[i] if num_neurons <= 10 else None,
                alpha=0.8, linewidth=1.5, color=colors[i])
    
    # 标题和标签
    ax.set_title(
        tr('Firing Rate Time Series (Normalized)\nTime: 0.00s - {}s').format(f"{total_duration:.2f}"),
        fontsize=12, fontweight="bold"
    )
    ax.set_xlabel(tr('Time (s)'))
    ax.set_ylabel(tr('Normalized Spike Count per Bin'))
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, total_duration)
    ax.grid(True, alpha=0.3)
    
    # 图例
    if num_neurons <= 10:
        ax.legend(fontsize=8, loc="upper right")
    else:
        ax.text(
            0.05, 0.95,
            tr('Total: {} neurons').format(num_neurons),
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
    
    plt.tight_layout()
    plt.show()