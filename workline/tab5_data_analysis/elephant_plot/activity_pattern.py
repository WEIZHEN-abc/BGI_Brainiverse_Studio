import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
from .utils import validate_neuron_indices
from util.i18n import tr

def channel_to_rowcol(channel, grid_size):
    """将通道号转换为'行-列'格式，与通道网格显示一致"""
    row = (channel - 1) // grid_size + 1
    col = (channel - 1) % grid_size + 1
    return f"{row}-{col}"

def plot_activity_pattern(binned_array, selected_neurons=None, channel_ids=None, grid_size=16):
    """
    绘制活动模式聚类分析树状图
    
    参数:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    selected_neurons: 选中的神经元索引列表，默认为None表示选择所有神经元
    channel_ids: 通道号列表，用于x轴标签显示。如果为None则使用序号
    grid_size: 网格大小，用于将通道号转换为行-列格式（默认16）
    """
    if binned_array is None or not isinstance(binned_array, np.ndarray):
        raise ValueError("binned_array 必须是 numpy 数组")
    if binned_array.ndim != 2:
        raise ValueError(f"binned_array 必须是 2D 数组, 当前维度: {binned_array.ndim}")

    if selected_neurons is not None:
        validate_neuron_indices(selected_neurons, binned_array.shape[0])

    if selected_neurons is None:
        selected_binned_array = binned_array
    else:
        selected_binned_array = binned_array[selected_neurons, :]

    n_neurons = selected_binned_array.shape[0]

    # 构建标签：优先使用通道号转换为行-列格式，否则使用序号
    if channel_ids is not None and len(channel_ids) == n_neurons:
        labels = [channel_to_rowcol(ch, grid_size) for ch in channel_ids]
    else:
        labels = [f"{i+1}" for i in range(n_neurons)]

    fig, ax = plt.subplots(figsize=(max(10, n_neurons * 0.6), 8))

    if n_neurons >= 2:
        # 对每个神经元的活动模式进行z-score标准化
        # 消除不同神经元发放率尺度差异，使子树高度分布更均匀
        row_means = selected_binned_array.mean(axis=1, keepdims=True)
        row_stds = selected_binned_array.std(axis=1, keepdims=True)
        # 避免除以0（静默神经元的标准差为0）
        row_stds[row_stds == 0] = 1.0
        normalized_array = (selected_binned_array - row_means) / row_stds

        # 计算欧几里得距离（基于标准化后的数据）
        distances = pdist(normalized_array, metric="euclidean")

        # 层次聚类（Ward方法）
        linkage_matrix = linkage(distances, method="ward")

        # 绘制树状图，使用通道号（行-列格式）作为标签
        # leaf_rotation=90 使标签垂直显示，确保所有标签在同一高度对齐
        dendrogram(
            linkage_matrix,
            labels=labels,
            ax=ax,
            leaf_rotation=90,
            leaf_font_size=10,
        )

        ax.set_title(
            tr('Activity Pattern Clustering (Hierarchical Clustering Dendrogram)'),
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel(tr('Channel ID (Row-Column)'))
        ax.set_ylabel(tr('Ward Distance'))

        plt.tight_layout()
    else:
        ax.text(
            0.5,
            0.5,
            tr('Need at least 2 neurons\nfor clustering analysis'),
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
        )
        ax.set_title(tr('Activity Pattern Clustering'))

    plt.show()