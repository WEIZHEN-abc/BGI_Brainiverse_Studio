import matplotlib.pyplot as plt
import numpy as np
from .utils import validate_neuron_indices
from util.i18n import tr

def plot_pairwise_correlation(binned_array, corr_matrix, selected_neurons=None):
    """
    绘制神经元间相关性热力图
    
    参数:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    corr_matrix: Pearson相关系数矩阵
    selected_neurons: 选中的神经元索引列表，默认为None表示选择所有神经元
    """
    if corr_matrix is None:
        fig = plt.figure(figsize=(8, 6))
        plt.text(
            0.5,
            0.5,
            tr('Correlation Analysis\nNot Available'),
            ha="center",
            va="center",
            transform=plt.gca().transAxes,
            fontsize=12,
        )
        plt.title(tr('Neuron Pairwise Correlation'))
        plt.show()
        return
    
    if selected_neurons is not None:
        validate_neuron_indices(selected_neurons, corr_matrix.shape[0])

    if selected_neurons is None:
        selected_corr_matrix = corr_matrix
        neuron_labels = [f"{i+1}" for i in range(binned_array.shape[0])]
    else:
        selected_corr_matrix = corr_matrix[np.ix_(selected_neurons, selected_neurons)]
        neuron_labels = [f"{i+1}" for i in selected_neurons]
    
    fig = plt.figure(figsize=(6, 6))
    im = plt.imshow(selected_corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    plt.title(tr('Neuron Pairwise Correlation'), fontsize=14, fontweight="bold", pad=20)
    plt.xlabel(tr('Neuron ID'), fontsize=12)
    plt.ylabel(tr('Neuron ID'), fontsize=12)
    
    # 根据神经元数量决定是否显示所有标签或仅显示部分标签
    n_neurons = len(neuron_labels)
    if n_neurons <= 30:
        # 神经元较少时显示所有标签
        plt.xticks(range(len(neuron_labels)), neuron_labels, fontsize=10)
        plt.yticks(range(len(neuron_labels)), neuron_labels, fontsize=10)
    else:
        # 神经元较多时每隔一定间隔显示标签，避免过于拥挤
        step = max(1, n_neurons // 20)  # 最多显示20个标签
        tick_positions = list(range(0, n_neurons, step))
        tick_labels = [neuron_labels[i] for i in tick_positions]
        plt.xticks(tick_positions, tick_labels, fontsize=8)
        plt.yticks(tick_positions, tick_labels, fontsize=8)
    
    cbar = plt.colorbar(im, shrink=0.8)
    cbar.set_label(tr('Correlation Coefficient'), rotation=270, labelpad=20, fontsize=12)
    
    # 添加网格线以更好地区分单元格
    plt.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # 调整布局以防止标签被截断
    plt.tight_layout()
    plt.show()