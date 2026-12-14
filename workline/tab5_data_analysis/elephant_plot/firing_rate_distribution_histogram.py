import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from .utils import parse_bin_size_to_seconds
from util.i18n import tr

def plot_firing_rate_distribution(binned_array, bin_size, selected_neurons=None):
    """
    绘制发放率分布直方图
    
    参数:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    bin_size: 时间箱大小
    selected_neurons: 选中的神经元索引列表，默认为None表示选择所有神经元
    """
    if selected_neurons is None:
        selected_binned_array = binned_array
    else:
        selected_binned_array = binned_array[selected_neurons, :]
    
    fig = plt.figure(figsize=(12, 8))

    # 计算每个选中神经元的平均发放率 (Hz)
    bin_size_seconds = parse_bin_size_to_seconds(bin_size)
    neuron_mean_rates = (
        np.mean(selected_binned_array, axis=1) / bin_size_seconds
    )  # 每个神经元的平均发放率

    if len(neuron_mean_rates) > 0 and np.sum(neuron_mean_rates) > 0:
        # 创建子图布局 (2x2)
        gs = plt.GridSpec(2, 2, figure=fig, height_ratios=[3, 1], width_ratios=[3, 1])

        # 主图：发放率分布直方图
        ax_main = fig.add_subplot(gs[0, 0])
        bins = min(20, max(5, len(neuron_mean_rates)))  # 自适应bins数量
        n, bins_edges, patches = ax_main.hist(
            neuron_mean_rates,
            bins=bins,
            alpha=0.7,
            color="lightblue",
            edgecolor="black",
            linewidth=0.8,
        )
        ax_main.set_title(
            tr('Distribution of Mean Firing Rates'),
            fontsize=12,
            fontweight="bold",
        )
        ax_main.set_xlabel(tr('Mean Firing Rate (Hz)'))
        ax_main.set_ylabel(tr('Number of Neurons'))
        ax_main.grid(True, alpha=0.3)

        # 添加统计线
        mean_rate = np.mean(neuron_mean_rates)
        median_rate = np.median(neuron_mean_rates)
        std_rate = np.std(neuron_mean_rates)

        ax_main.axvline(
            mean_rate,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {mean_rate:.2f} Hz",
        )
        ax_main.axvline(
            median_rate,
            color="orange",
            linestyle="-.",
            linewidth=2,
            label=f"Median: {median_rate:.2f} Hz",
        )
        ax_main.legend()

        # 上方图：累积分布函数
        ax_top = fig.add_subplot(gs[0, 1], sharex=ax_main)
        sorted_rates = np.sort(neuron_mean_rates)
        cum_probs = np.arange(1, len(sorted_rates) + 1) / len(sorted_rates)
        
        # 绘制CDF曲线（使用更平滑的样式）
        if len(sorted_rates) > 50:
            # 数据点多时，只显示线条，不显示圆点
            ax_top.plot(sorted_rates, cum_probs, "-", color="steelblue", linewidth=2)
        else:
            # 数据点少时，显示圆点和线条
            ax_top.plot(sorted_rates, cum_probs, "o-", color="steelblue", markersize=4, linewidth=1.5)
        
        # 添加关键百分位参考线（25%, 50%, 75%）
        percentiles = [25, 50, 75]
        colors_percentile = ['gray', 'orange', 'gray']
        linestyles = [':', '--', ':']
        labels_percentile = ['25th percentile', 'Median (50%)', '75th percentile']
        
        for p, color, ls, label in zip(percentiles, colors_percentile, linestyles, labels_percentile):
            rate_at_p = np.percentile(neuron_mean_rates, p)
            prob_at_p = p / 100.0
            # 垂直线：从X轴到曲线
            ax_top.axvline(x=rate_at_p, color=color, linestyle=ls, linewidth=1.2, alpha=0.7)
            # 水平线：从Y轴到曲线
            ax_top.axhline(y=prob_at_p, color=color, linestyle=ls, linewidth=1.2, alpha=0.7)
            # 在交点处标记
            ax_top.plot(rate_at_p, prob_at_p, 'o', color=color, markersize=6, zorder=5)
        
        # 添加均值参考线（与主图呼应）
        ax_top.axvline(x=mean_rate, color='red', linestyle='--', linewidth=1.5, alpha=0.8, label=f'Mean: {mean_rate:.2f} Hz')
        
        ax_top.set_title(tr('Cumulative Distribution'), fontsize=10)
        ax_top.set_xlabel(tr('Mean Firing Rate (Hz)'))
        ax_top.set_ylabel(tr('Cumulative Probability'))
        ax_top.set_ylim(0, 1.05)  # 限制Y轴范围，留出一点空间
        ax_top.set_yticks([0, 0.25, 0.5, 0.75, 1.0])  # 清晰的Y轴刻度
        ax_top.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])  # 百分比标签
        ax_top.grid(True, alpha=0.3)
        ax_top.legend(fontsize=8, loc='lower right')

        # 下方图：箱线图
        ax_right = fig.add_subplot(gs[1, 0], sharex=ax_main)
        box_plot = ax_right.boxplot(neuron_mean_rates, vert=False, patch_artist=True)
        box_plot["boxes"][0].set_facecolor("lightblue")
        ax_right.set_yticks([1])
        ax_right.set_yticklabels(["All Neurons"])  # 更清晰的标签
        ax_right.set_title(tr('Box Plot'), fontsize=10)
        ax_right.grid(True, alpha=0.3)

        # 添加统计信息文本框
        # 计算四分位数
        q1 = np.percentile(neuron_mean_rates, 25)
        q3 = np.percentile(neuron_mean_rates, 75)
        iqr = q3 - q1
        
        stats_text = (
            f"Statistics:\n"
            f"Number of Neurons: {len(neuron_mean_rates)}\n"
            f"Mean Rate: {mean_rate:.2f} Hz\n"
            f"Median Rate: {median_rate:.2f} Hz\n"
            f"Std Dev: {std_rate:.2f} Hz\n"
            f"Q1 (25%): {q1:.2f} Hz\n"
            f"Q3 (75%): {q3:.2f} Hz\n"
            f"IQR: {iqr:.2f} Hz\n"
            f"Min Rate: {np.min(neuron_mean_rates):.2f} Hz\n"
            f"Max Rate: {np.max(neuron_mean_rates):.2f} Hz"
        )

        ax_info = fig.add_subplot(gs[1, 1])
        ax_info.text(
            0.1,
            0.9,
            stats_text,
            transform=ax_info.transAxes,
            fontsize=9,
            verticalalignment="top",
            horizontalalignment="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
        )
        ax_info.axis("off")
        ax_info.set_title(tr('Summary Statistics'), fontsize=10)

        fig.suptitle(
            tr('Neuron Firing Rate Statistical Analysis'), fontsize=14, fontweight="bold"
        )
        plt.tight_layout()
    else:
        plt.text(
            0.5,
            0.5,
            tr('No firing rate data available'),
            ha="center",
            va="center",
            transform=plt.gca().transAxes,
            fontsize=12,
        )
        plt.title(tr('Firing Rate Distribution'))

    plt.show()