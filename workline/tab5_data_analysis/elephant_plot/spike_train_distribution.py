import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider
import time
from .utils import parse_bin_size_to_seconds
from util.i18n import tr

def plot_spike_train_distribution(binned_array, bin_size, selected_neurons=None, window_duration=60.0):
    """
    绘制脉冲序列(spike train)分布图，带时间滑块
    
    参数:
    binned_array: MxN numpy数组 (M=神经元数, N=时间箱数)
    bin_size: 时间箱大小，quantities 对象（代码内部使用其 .magnitude 属性，单位为毫秒）
    selected_neurons: 选中的神经元索引列表，默认为None表示选择所有神经元
    window_duration: 显示窗口时长（秒），默认60秒
    """
    if selected_neurons is None:
        selected_binned_array = binned_array
    else:
        selected_binned_array = binned_array[selected_neurons, :]
    
    # 计算总时长
    total_activity = np.sum(selected_binned_array, axis=0)
    bin_size_seconds = parse_bin_size_to_seconds(bin_size)
    time_bins_full = np.arange(len(total_activity)) * bin_size_seconds
    total_duration = time_bins_full[-1] if len(time_bins_full) > 0 else 0
    
    if total_duration <= 0:
        print("No data available")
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
    
    # 设置固定的轴属性
    ax.set_title(tr('Spike Train Distribution\nTime: {}s - {}s').format(f"{t_start_init:.2f}", f"{t_end_init:.2f}"), 
                 fontsize=12, fontweight="bold")
    ax.set_xlabel(tr('Time (s)'))
    ax.set_ylabel(tr('Total Spikes per Bin'))
    ax.grid(True, alpha=0.3)
    ax.set_xlim(t_start_init, t_end_init)
    
    # 使用plot绘制，可以通过set_data更新
    line_obj, = ax.plot([], [], linewidth=2, color="deepskyblue")
    fill_obj = None
    
    # 节流控制
    last_update_time = [0]
    update_interval = 0.15  # 150毫秒
    pending_update = [False]
    
    def update_plot(t_start, t_end, force=False):
        """更新绘图内容"""
        nonlocal fill_obj
        # 节流检查
        current_time = time.time()
        if not force and (current_time - last_update_time[0] < update_interval):
            pending_update[0] = True
            return
        
        last_update_time[0] = current_time
        pending_update[0] = False
        
        # 找到时间窗口内的数据索引
        start_idx = int(t_start / bin_size_seconds)
        end_idx = int(t_end / bin_size_seconds) + 1
        
        # 确保索引在有效范围内
        start_idx = max(0, start_idx)
        end_idx = min(len(total_activity), end_idx)
        
        if start_idx < end_idx:
            # 提取窗口内的数据
            time_window = time_bins_full[start_idx:end_idx]
            activity_window = total_activity[start_idx:end_idx]
            
            # 更新线条数据
            line_obj.set_data(time_window, activity_window)
            
            # 移除旧的填充对象
            if fill_obj is not None:
                fill_obj.remove()
            fill_obj = ax.fill_between(time_window, activity_window, alpha=0.3, color="skyblue")
        else:
            line_obj.set_data([], [])
        
        # 更新标题和xlim
        ax.set_title(tr('Spike Train Distribution\nTime: {}s - {}s').format(f"{t_start:.2f}", f"{t_end:.2f}"), 
                     fontsize=12, fontweight="bold")
        ax.set_xlim(t_start, t_end)
        
        # 自动调整y轴范围
        if start_idx < end_idx:
            ax.set_ylim(0, np.max(activity_window) * 1.1 if np.max(activity_window) > 0 else 10)
        
        fig.canvas.draw_idle()
    
    # 初始绘图
    print("正在渲染初始视图...")
    update_plot(t_start_init, t_end_init, force=True)
    print("初始视图渲染完成！现在可以使用滑块浏览数据。")
    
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
    
    # 创建滑块
    time_slider = Slider(
        ax=slider_ax,
        label='Start Time (s)',
        valmin=0,
        valmax=max(0, total_duration - window_duration),
        valinit=t_start_init,
        valstep=valstep
    )
    
    # 滑块回调函数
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