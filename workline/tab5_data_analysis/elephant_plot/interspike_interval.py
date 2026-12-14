import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from .utils import get_spike_times_in_seconds, validate_neuron_indices
from util.i18n import tr

def plot_interspike_interval(selected_spike_trains, selected_neurons, neuron_idx=0):
    """
    绘制神经元的ISI（interspike interval）分布
    
    参数:
    selected_spike_trains: 选中的SpikeTrain对象列表
    selected_neurons: 选中的神经元索引列表
    neuron_idx: 要分析的神经元索引
    """
    if len(selected_spike_trains) > 0:
        # 验证neuron_idx边界
        validate_neuron_indices([neuron_idx], len(selected_spike_trains))

        # 获取选定神经元的spike时间
        selected_train = selected_spike_trains[neuron_idx]
        spike_times_sec = get_spike_times_in_seconds(selected_train)

        if len(spike_times_sec) > 1:
            # 计算ISI（间隔时间）
            isi = np.diff(spike_times_sec)
            
            # 创建图形窗口用于显示图表
            fig = plt.figure(figsize=(14, 12))

            # 创建子图布局 (2x2)
            gs = plt.GridSpec(
                2,
                2,
                figure=fig,
                width_ratios=[3, 1],
                height_ratios=[1, 3],
                hspace=0.35,
                wspace=0.35,
            )

            # 主图：ISI分布
            ax_main = fig.add_subplot(gs[1, 0])
            bins = min(50, max(10, len(isi) // 5))

            # 使用更平滑的核密度估计替代直方图
            try:
                kde = gaussian_kde(isi)
                x_range = np.linspace(np.min(isi), np.max(isi), 300)
                kde_values = kde(x_range)
                ax_main.plot(
                    x_range,
                    kde_values,
                    "b-",
                    linewidth=2,
                    label="Kernel Density Estimate",
                )
                ax_main.fill_between(x_range, kde_values, alpha=0.3, color="lightblue")
            except Exception:
                # 如果KDE失败，则使用传统直方图
                n, bins_edges, patches = ax_main.hist(
                    isi,
                    bins=bins,
                    alpha=0.7,
                    color="lightblue",
                    edgecolor="black",
                    linewidth=0.5,
                )

            ax_main.set_xlabel(tr('Interspike Interval (s)'), fontsize=12)
            ax_main.set_ylabel(tr('Probability Density'), fontsize=12)
            ax_main.set_title(
                tr('ISI Distribution - Neuron {}').format(selected_neurons[neuron_idx]+1),
                fontsize=14,
                fontweight="bold",
            )
            ax_main.grid(True, alpha=0.3)

            # 添加统计线
            mean_isi = np.mean(isi)
            median_isi = np.median(isi)
            ax_main.axvline(
                mean_isi,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {mean_isi:.3f}s",
            )
            ax_main.axvline(
                median_isi,
                color="orange",
                linestyle="-.",
                linewidth=2,
                label=f"Median: {median_isi:.3f}s",
            )
            ax_main.legend()

            # 累积分布函数
            ax_top = fig.add_subplot(gs[0, 0])
            sorted_isi = np.sort(isi)
            cum_probs = np.arange(1, len(sorted_isi) + 1) / len(sorted_isi)

            # 使用平滑曲线而不是点线
            if len(sorted_isi) > 50:
                ax_top.plot(sorted_isi, cum_probs, color="steelblue", linewidth=2)
            else:
                ax_top.plot(sorted_isi, cum_probs, "o-", color="steelblue", markersize=3, linewidth=1.5)
            
            # 添加关键百分位参考线（25%, 50%, 75%）
            percentiles = [25, 50, 75]
            colors_percentile = ['gray', 'orange', 'gray']
            linestyles = [':', '--', ':']
            
            for p, color, ls in zip(percentiles, colors_percentile, linestyles):
                isi_at_p = np.percentile(isi, p)
                prob_at_p = p / 100.0
                ax_top.axvline(x=isi_at_p, color=color, linestyle=ls, linewidth=1.2, alpha=0.7)
                ax_top.axhline(y=prob_at_p, color=color, linestyle=ls, linewidth=1.2, alpha=0.7)
                ax_top.plot(isi_at_p, prob_at_p, 'o', color=color, markersize=5, zorder=5)
            
            # 添加均值参考线
            ax_top.axvline(x=mean_isi, color='red', linestyle='--', linewidth=1.5, alpha=0.8, label=f'Mean: {mean_isi:.3f}s')
            
            ax_top.set_xlabel(tr('Interspike Interval (s)'), fontsize=10)
            ax_top.set_ylabel(tr('Cumulative Probability'), fontsize=10)
            ax_top.set_ylim(0, 1.05)
            ax_top.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax_top.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
            ax_top.set_title(
                tr('Cumulative Distribution Function'), fontsize=12, fontweight="bold"
            )
            ax_top.grid(True, alpha=0.3)
            ax_top.legend(fontsize=8, loc='lower right')

            # 自相关分析
            ax_right = fig.add_subplot(gs[0, 1])
            if len(isi) > 10:  # 需要有足够的数据点
                # 计算ISI的自相关
                max_lag = min(50, len(isi) // 4)
                lags = np.arange(-max_lag, max_lag + 1)
                autocorr = np.correlate(
                    isi - np.mean(isi), isi - np.mean(isi), mode="full"
                )
                autocorr = autocorr[
                    len(autocorr) // 2 - max_lag : len(autocorr) // 2 + max_lag + 1
                ]
                # 归一化（添加零检查）
                max_autocorr = np.max(autocorr)
                if max_autocorr > 0:
                    autocorr = autocorr / max_autocorr

                ax_right.plot(
                    lags, autocorr, "o-", color="purple", markersize=4, linewidth=1.5
                )
                ax_right.axhline(y=0, color="k", linestyle="-", alpha=0.3)
                ax_right.set_xlabel(tr('Lag (ISI index)'), fontsize=10)
                ax_right.set_ylabel(tr('Autocorrelation'), fontsize=10)
                ax_right.set_title(
                    tr('ISI Autocorrelation'), fontsize=12, fontweight="bold"
                )
                ax_right.grid(True, alpha=0.3)
            else:
                ax_right.text(
                    0.5,
                    0.5,
                    tr('Insufficient data\nfor autocorrelation'),
                    ha="center",
                    va="center",
                    transform=ax_right.transAxes,
                )
                ax_right.set_title(
                    tr('ISI Autocorrelation'), fontsize=12, fontweight="bold"
                )

            # 添加统计信息面板
            cv_isi = np.std(isi) / np.mean(isi) if np.mean(isi) > 0 else 0
            stats_text = (
                f"Statistics:\n"
                f"Spikes: {len(spike_times_sec)}\n"
                f"Mean ISI: {mean_isi:.4f}s\n"
                f"Median ISI: {median_isi:.4f}s\n"
                f"CV: {cv_isi:.3f}\n"
                f"Min: {np.min(isi):.4f}s\n"
                f"Max: {np.max(isi):.4f}s"
            )
            
            ax_stats = fig.add_subplot(gs[1, 1])
            ax_stats.text(
                0.05, 0.95, stats_text,
                transform=ax_stats.transAxes,
                fontsize=8.5,
                verticalalignment="top",
                horizontalalignment="left",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.9),
                family="monospace"
            )
            ax_stats.set_xlim(0, 1)
            ax_stats.set_ylim(0, 1)
            ax_stats.axis("off")
            ax_stats.set_title(tr('Summary Statistics'), fontsize=10, pad=5)

            # 添加主标题
            fig.suptitle(
                tr('Interspike Interval (ISI) Analysis - Neuron {}').format(selected_neurons[neuron_idx]+1),
                fontsize=16,
                fontweight="bold",
                y=0.995,
            )
            
            # 使用 tight_layout 并为主标题留出空间
            plt.tight_layout(rect=[0, 0, 1, 0.97])
            plt.show()
        else:
            fig = plt.figure(figsize=(10, 6))
            plt.text(
                0.5,
                0.5,
                tr('Insufficient spike data\nfor ISI analysis'),
                ha="center",
                va="center",
                transform=plt.gca().transAxes,
                fontsize=12,
            )
            plt.title(tr('ISI Analysis'))
            plt.show()
    else:
        fig = plt.figure(figsize=(10, 6))
        plt.text(
            0.5,
            0.5,
            tr('No spike train data available'),
            ha="center",
            va="center",
            transform=plt.gca().transAxes,
            fontsize=12,
        )
        plt.title(tr('ISI Analysis'))
        plt.show()