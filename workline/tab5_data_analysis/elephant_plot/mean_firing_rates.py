import matplotlib.pyplot as plt
import numpy as np
from .utils import parse_bin_size_to_seconds, validate_neuron_indices
from util.i18n import tr

def plot_firing_rates(binned_array, bin_size, selected_neurons=None):
    """
    绘制发放率分布图
    
    参数:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    bin_size: 时间箱大小
    selected_neurons: 选中的神经元索引列表，默认为None表示选择所有神经元
    """
    if selected_neurons is not None:
        validate_neuron_indices(selected_neurons, binned_array.shape[0])

    if selected_neurons is None:
        selected_binned_array = binned_array
        neuron_labels = [f"{i+1}" for i in range(binned_array.shape[0])]
    else:
        selected_binned_array = binned_array[selected_neurons, :]
        neuron_labels = [f"{i+1}" for i in selected_neurons]
    
    fig = plt.figure(figsize=(12, 8))
    bin_size_seconds = parse_bin_size_to_seconds(bin_size)
    firing_rates = np.mean(selected_binned_array, axis=1) / bin_size_seconds
    
    # 使用tab20 colormap以获得更好看且更易区分的颜色
    # 如果神经元数量超过20个，我们会循环使用颜色
    num_neurons = len(firing_rates)
    colors = plt.cm.tab20(np.linspace(0, 1, min(20, num_neurons)))
    if num_neurons > 20:
        # 循环使用颜色
        colors = np.vstack([colors, plt.cm.tab20(np.linspace(0, 1, min(20, num_neurons-20)))])
        if num_neurons > 40:
            colors = np.vstack([colors, plt.cm.Set3(np.linspace(0, 1, num_neurons-40))])
    
    bars = plt.bar(
        range(1, len(firing_rates) + 1),
        firing_rates,
        color=colors[:num_neurons]
    )
    plt.title(tr('Mean Firing Rates'), fontsize=12, fontweight="bold")
    plt.xlabel(tr('Neuron ID'))
    plt.ylabel(tr('Firing Rate (Hz)'))
    # 设置x轴刻度
    plt.xticks(range(1, len(firing_rates) + 1), neuron_labels, rotation=45 if num_neurons > 10 else 0)
    plt.tight_layout()
    plt.show()