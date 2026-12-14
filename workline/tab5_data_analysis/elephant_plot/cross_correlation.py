import matplotlib.pyplot as plt
import numpy as np
from util.i18n import tr

def plot_cross_correlation(cch_matrix, selected_neurons=None, neuron1_idx=0, neuron2_idx=1, grid_size=16):
    """
    绘制交叉相关热力图

    参数:
    cch_matrix: 交叉相关矩阵
    selected_neurons: 选中的神经元索引列表，默认为None表示选择所有神经元
    neuron1_idx: 第一个神经元的索引
    neuron2_idx: 第二个神经元的索引
    grid_size: 网格大小（默认16），用于将通道号转换为行-列格式
    """
    if cch_matrix is None or cch_matrix.size == 0:
        fig = plt.figure(figsize=(10, 6))
        plt.text(
            0.5,
            0.5,
            tr('Cross-Correlation\nNot Available'),
            ha="center",
            va="center",
            transform=plt.gca().transAxes,
            fontsize=12,
        )
        plt.title(tr('Cross-Correlation Analysis'))
        plt.show()
        return

    if selected_neurons is None:
        neuron1_original = neuron1_idx
        neuron2_original = neuron2_idx
    else:
        neuron1_original = selected_neurons[neuron1_idx] if neuron1_idx < len(selected_neurons) else selected_neurons[0]
        neuron2_original = selected_neurons[neuron2_idx] if neuron2_idx < len(selected_neurons) else selected_neurons[min(1, len(selected_neurons)-1)]

    # 将通道号转换为"行-列"格式
    def channel_to_rowcol(channel, grid_size):
        row = (channel - 1) // grid_size + 1
        col = (channel - 1) % grid_size + 1
        return f"{row}-{col}"

    neuron1_label = channel_to_rowcol(neuron1_original, grid_size)  # neuron1_original is 1-based channel number
    neuron2_label = channel_to_rowcol(neuron2_original, grid_size)

    # 使用位置索引(idx)访问cch_matrix，因为矩阵大小是基于selected_neurons的长度，而非通道号
    cch_slice = cch_matrix[neuron1_idx, neuron2_idx, :]

    # 创建更美观且更小的图形
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw={'height_ratios': [2, 1.5]})
    fig.suptitle(tr('Cross-Correlation: Neuron {} vs Neuron {}').format(neuron1_label, neuron2_label),
                 fontsize=14, fontweight='bold')
    
    # 上部图形：热力图显示交叉相关性
    # 使用更美观的配色方案 'seismic'，它有更好的对比度和视觉效果
    # 根据cch_slice实际长度动态计算lag范围
    n_lags = len(cch_slice)
    half_lags = n_lags // 2
    lags = np.arange(-half_lags, half_lags + 1)
    lag_min = lags[0]
    lag_max = lags[-1]

    im = ax1.imshow(cch_slice.reshape(1, -1), cmap="seismic", aspect="auto", extent=[lag_min, lag_max, 0, 1])
    ax1.set_title(tr('Cross-Correlation Heatmap'), fontsize=12)
    ax1.set_xlabel(tr('Lag (bins)'), fontsize=10)
    ax1.set_ylabel(tr('Neuron Pair'), fontsize=10)
    ax1.set_yticks([])  # 移除y轴刻度
    cbar1 = plt.colorbar(im, ax=ax1, shrink=0.7)
    cbar1.set_label(tr('Correlation'), rotation=270, labelpad=15, fontsize=10)
    
    # 下部图形：线图显示交叉相关性（使用上方已计算的动态lags）
    line = ax2.plot(lags, cch_slice, linewidth=2, color='#1f77b4', marker='o', markersize=3)
    ax2.set_title(tr('Cross-Correlation Function'), fontsize=12)
    ax2.set_xlabel(tr('Lag (bins)'), fontsize=10)
    ax2.set_ylabel(tr('Correlation'), fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 标记最大相关性的点
    max_corr_idx = np.argmax(cch_slice)
    max_corr_value = cch_slice[max_corr_idx]
    max_corr_lag = lags[max_corr_idx]
    
    # 在图上标记最大值点
    ax2.plot(max_corr_lag, max_corr_value, 'ro', markersize=8, markeredgecolor='darkred', markeredgewidth=1)
    
    # 添加零滞后线
    ax2.axvline(x=0, color='k', linestyle='--', alpha=0.5, linewidth=1)
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.5, linewidth=0.5)
    
    # 启用图形界面的放大缩小功能
    plt.tight_layout()
    
    # 显示图形界面
    plt.show()
    
    # 创建独立的统计信息弹窗（在新窗口中显示）
    _show_statistics_window(neuron1_label, neuron2_label, max_corr_value,
                          max_corr_lag, cch_slice)

def _show_statistics_window(neuron1_label, neuron2_label, max_corr, max_lag, cch_slice):
    """
    在独立窗口中显示统计信息
    """
    # 创建新的图形窗口用于显示统计信息
    stats_fig = plt.figure(figsize=(6, 4))
    stats_fig.suptitle(tr('Cross-Correlation Statistics'), fontsize=14, fontweight='bold')

    # 添加统计信息文本
    stats_text = (
        f"Neuron Pair: {neuron1_label} - {neuron2_label}\n"
        f"Maximum Correlation: {max_corr:.4f}\n"
        f"Lag at Maximum: {max_lag} bins\n"
        f"Mean Correlation: {np.mean(cch_slice):.4f}\n"
        f"Std Deviation: {np.std(cch_slice):.4f}"
    )
    
    # 在图形中添加文本
    plt.text(0.5, 0.5, stats_text, transform=stats_fig.transFigure, 
             ha='center', va='center', fontsize=11,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    # 隐藏坐标轴
    plt.axis('off')
    
    # 显示统计信息窗口
    plt.show()