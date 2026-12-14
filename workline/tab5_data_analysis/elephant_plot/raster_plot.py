import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider
import time
from .utils import get_spike_times_in_seconds, validate_neuron_indices
from util.i18n import tr

def plot_raster(spike_trains, selected_neurons=None, window_duration=10.0):
    """
    绘制所有神经元的spike活动-raster图，带时间滑块
    
    参数:
    spike_trains: 原始SpikeTrain对象列表
    selected_neurons: 选中的神经元索引列表，默认为None表示选择所有神经元
    window_duration: 显示窗口时长（秒），默认10秒
    """
    if selected_neurons is None:
        selected_neurons = list(range(len(spike_trains)))
    
    validate_neuron_indices(selected_neurons, len(spike_trains))

    selected_spike_trains = [spike_trains[i] for i in selected_neurons]
    num_neurons = len(selected_spike_trains)
    
    # 预计算：提取所有spike时间并排序
    all_spike_data = []
    for train in selected_spike_trains:
        spike_times = get_spike_times_in_seconds(train)
        all_spike_data.append(spike_times)
    
    # 计算总时长和总spike数
    all_times = np.concatenate(all_spike_data) if len(all_spike_data) > 0 else np.array([])
    
    if len(all_times) == 0:
        return
    
    total_duration = np.max(all_times)
    total_spikes = len(all_times)
    
    # 如果总时长为0，无法创建raster图
    if total_duration == 0:
        return

    # 如果总时长小于窗口时长，调整窗口时长
    if total_duration < window_duration:
        window_duration = total_duration
    
    # 初始显示范围
    t_start_init = 0.0
    t_end_init = min(window_duration, total_duration)
    
    # 创建图形和轴
    fig, ax = plt.subplots(figsize=(14, 8))
    plt.subplots_adjust(bottom=0.15)  # 为滑块留出空间
    
    colors = plt.cm.tab10(np.linspace(0, 1, num_neurons))
    
    # 设置固定的轴属性
    ax.set_title(tr('Neural Spike Activity (Raster Plot)\nTime: {}s - {}s').format(f"{t_start_init:.2f}", f"{t_end_init:.2f}"), 
                 fontsize=12, fontweight="bold")
    ax.set_xlabel(tr('Time (s)'))
    ax.set_ylabel(tr('Neuron ID'))
    ax.grid(True, alpha=0.3)
    ax.set_xlim(t_start_init, t_end_init)
    ax.set_ylim(0.5, num_neurons + 0.5)
    ax.set_yticks(range(1, num_neurons + 1))
    ax.set_yticklabels([f"{i+1}" for i in selected_neurons])
    
    # scatter可以高效地通过set_offsets更新数据
    scatter_obj = ax.scatter([], [], s=50, marker='|', c=[], linewidths=1.5)
    
    # 节流控制
    last_update_time = [0]
    update_interval = 0.15  # 150毫秒，更流畅
    pending_update = [False]  # 标记是否有待处理的更新
    
    def update_plot(t_start, t_end, force=False):
        """更新绘图内容（极致优化版 - 使用scatter）"""
        # 节流检查
        current_time = time.time()
        if not force and (current_time - last_update_time[0] < update_interval):
            pending_update[0] = True  # 标记有待处理更新
            return
        
        last_update_time[0] = current_time
        pending_update[0] = False
        
        # 收集当前窗口的所有spike数据
        all_x = []
        all_y = []
        all_colors = []
        
        for i, spike_times in enumerate(all_spike_data):
            # 使用searchsorted快速查找范围内的spike（比布尔索引快）
            left_idx = np.searchsorted(spike_times, t_start, side='left')
            right_idx = np.searchsorted(spike_times, t_end, side='right')
            
            if left_idx < right_idx:
                spike_window = spike_times[left_idx:right_idx]
                all_x.extend(spike_window)
                all_y.extend([i + 1] * len(spike_window))
                all_colors.extend([colors[i]] * len(spike_window))
        
        # 转换为numpy数组
        if len(all_x) > 0:
            all_x = np.array(all_x)
            all_y = np.array(all_y)
            # 更新scatter数据
            scatter_obj.set_offsets(np.column_stack([all_x, all_y]))
            scatter_obj.set_facecolors(all_colors)
            scatter_obj.set_edgecolors(all_colors)
        else:
            # 空数据
            scatter_obj.set_offsets(np.empty((0, 2)))
        
        # 只更新标题和xlim
        ax.set_title(tr('Neural Spike Activity (Raster Plot)\nTime: {}s - {}s').format(f"{t_start:.2f}", f"{t_end:.2f}"), 
                     fontsize=12, fontweight="bold")
        ax.set_xlim(t_start, t_end)
        
        # 使用draw_idle
        fig.canvas.draw_idle()
    
    # 初始绘图
    update_plot(t_start_init, t_end_init, force=True)
    
    # 创建滑块轴
    slider_ax = plt.axes([0.15, 0.05, 0.7, 0.03], facecolor='lightgoldenrodyellow')
    
    # 根据总时长动态调整滑块步进（更大的步进 = 更少的更新 = 更流畅）
    if total_duration > 600:  # 超过10分钟
        valstep = 5.0
    elif total_duration > 300:  # 超过5分钟
        valstep = 2.0
    elif total_duration > 120:  # 超过2分钟
        valstep = 1.0
    elif total_duration > 60:  # 超过1分钟
        valstep = 0.5
    else:
        valstep = 0.2
    
    # 创建滑块
    time_slider = Slider(
        ax=slider_ax,
        label='Start Time (s)',
        valmin=0,
        valmax=max(0, total_duration - window_duration),
        valinit=t_start_init,
        valstep=valstep
    )
    
    # 滑块回调函数 - 简化逻辑
    def on_slider_change(val):
        t_start_new = time_slider.val
        t_end_new = min(t_start_new + window_duration, total_duration)
        update_plot(t_start_new, t_end_new)
    
    time_slider.on_changed(on_slider_change)
    
    # 添加鼠标释放事件，确保最终状态正确更新
    def on_mouse_release(event):
        if pending_update[0]:
            t_start_new = time_slider.val
            t_end_new = min(t_start_new + window_duration, total_duration)
            update_plot(t_start_new, t_end_new, force=True)
    
    fig.canvas.mpl_connect('button_release_event', on_mouse_release)
    
    plt.show()