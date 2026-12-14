from util.i18n import tr

def generate_16x16_probe_layout():
    """
    生成16x16的256通道布局
    """
    import numpy as np
    
    # 创建16x16网格
    rows, cols = 16, 16
    n_chan = rows * cols
    
    # 生成通道坐标和通道号
    xc = []
    yc = []
    channels = []

    idx = 0
    for y in range(15, -1, -1):  # y从15到0（从上到下）
        for x in range(0, 16):    # x从0到15（从左到右）
            # 这样第一个点是(0,15)，最后一个点是(15,0)
            # 分配通道号从1到256
            xc.append(x)
            yc.append(y)
            channels.append(idx + 1)  # 通道号从1开始递增
            idx += 1
    
    chanmap = np.array(channels)
    kcoords = np.zeros(n_chan, dtype=int)
    diameter_um = 0.5

    return {
        "chanMap": chanmap,
        "xc": xc,
        "yc": yc,
        "kcoords": kcoords,
        "n_chan": n_chan,
        "diameter_um": float(diameter_um),
    }


def load_good_channels_from_nwb(nwb_file_path):
    """
    从NWB文件中加载标记为good的通道

    Parameters:
    nwb_file_path (str): NWB文件路径

    Returns:
    list: 标记为good的通道列表
    """
    from pynwb import NWBHDF5IO
    import numpy as np

    def _decode(val):
        if isinstance(val, bytes):
            return val.decode('utf-8')
        return str(val)

    def _get_channel(units, i):
        if 'channel' in units.colnames:
            return int(units['channel'][i]) + 1
        if 'ch' in units.colnames:
            return int(units['ch'][i]) + 1
        return None

    try:
        # 打开NWB文件
        io = NWBHDF5IO(nwb_file_path, 'r')
        nwbfile = io.read()

        good_channels = []

        # 检查units是否存在
        if hasattr(nwbfile, 'units') and nwbfile.units:
            units = nwbfile.units
            n_units = len(units)

            # 1) 优先使用明确的质量标签列，要求该列确实包含 'good' 标记
            quality_col = None
            for col_name in units.colnames:
                if col_name.lower() == 'quality':
                    quality_col = col_name
                    break

            if quality_col is not None:
                qualities = units[quality_col][:]
                has_real_good = any(_decode(q).lower() == 'good' for q in qualities)
                if has_real_good:
                    for i, quality in enumerate(qualities):
                        if _decode(quality).lower() == 'good':
                            ch = _get_channel(units, i)
                            if ch is not None:
                                good_channels.append(ch)

            # 2) 如果 quality 列不存在或没有有效的 'good' 标记，回退到 KSLabel
            if not good_channels:
                kslabel_col = None
                for col_name in units.colnames:
                    if col_name.lower() == 'kslabel':
                        kslabel_col = col_name
                        break

                if kslabel_col is not None:
                    labels = units[kslabel_col][:]
                    for i, label in enumerate(labels):
                        decoded = _decode(label).lower()
                        # Kilosort 的 good/mua 均视为可用单元
                        if decoded in ('good', 'mua'):
                            ch = _get_channel(units, i)
                            if ch is not None:
                                good_channels.append(ch)

            # 3) 如果仍然没有，则尝试 legacy 'group' 列
            if not good_channels and 'group' in units.colnames:
                groups = units['group'][:]
                for i, group in enumerate(groups):
                    decoded = _decode(group).lower()
                    if decoded in ('good', 'mua'):
                        ch = _get_channel(units, i)
                        if ch is not None:
                            good_channels.append(ch)

            # 4) 最后兜底：使用所有带通道号的单元
            if not good_channels:
                for i in range(n_units):
                    ch = _get_channel(units, i)
                    if ch is not None:
                        good_channels.append(ch)

        io.close()
        return sorted(set(good_channels))
    except Exception as e:
        print(f"读取NWB文件时出错: {e}")
        return []


def calculate_pearson_correlation_for_good_channels(nwb_file_path, good_channels, time_range=None, bin_size=0.01):
    """
    使用皮尔逊相关系数计算NWB文件中good通道间的相关性
    基于时间分箱(binning)方法：将spike train离散化为固定时间窗口的计数向量，再计算相关系数

    Parameters:
    nwb_file_path (str): NWB文件路径
    good_channels (list): good通道列表
    time_range (tuple): 时间范围 (start_time, end_time) in seconds, None表示使用全部时间
    bin_size (float): 分箱时间窗口大小（秒），默认10ms

    Returns:
    tuple: (皮尔逊相关性矩阵, 通道ID列表)
    """    
    try:
        from pynwb import NWBHDF5IO
        import numpy as np
        from scipy.stats import pearsonr
        
        # 打开NWB文件
        io = NWBHDF5IO(nwb_file_path, 'r')
        nwbfile = io.read()
        
        # 按通道分组收集spike时间
        channel_spike_data = {}
        all_spike_times = []
        
        if hasattr(nwbfile, 'units') and nwbfile.units:
            unit_ids = nwbfile.units.id[:]
            
            for i, unit_id in enumerate(unit_ids):
                if 'channel' in nwbfile.units.colnames:
                    channel = int(nwbfile.units['channel'][i]) + 1
                elif 'ch' in nwbfile.units.colnames:
                    channel = int(nwbfile.units['ch'][i]) + 1
                else:
                    continue
                
                if channel in good_channels:
                    if 'spike_times' in nwbfile.units:
                        spike_times = nwbfile.units['spike_times'][i]
                    else:
                        possible_cols = [col for col in nwbfile.units.colnames if 'spike' in col.lower() or 'time' in col.lower()]
                        if possible_cols:
                            spike_times = nwbfile.units[possible_cols[0]][i]
                        else:
                            continue
                    
                    if not isinstance(spike_times, np.ndarray):
                        spike_times = np.array(spike_times)
                    
                    if time_range is not None:
                        start_time, end_time = time_range
                        spike_times = spike_times[(spike_times >= start_time) & (spike_times <= end_time)]
                    
                    if len(spike_times) > 0:
                        all_spike_times.extend(spike_times)
                        if channel not in channel_spike_data:
                            channel_spike_data[channel] = []
                        channel_spike_data[channel].append(spike_times)
        
        io.close()
        
        if not channel_spike_data:
            print("没有找到有效的spike train数据")
            return None, []
        
        # 确定统一的时间窗口
        if time_range is not None:
            t_start, t_stop = time_range
        else:
            t_start = 0.0
            t_stop = np.max(all_spike_times) + 1.0
        
        # 生成分箱边界
        bin_edges = np.arange(t_start, t_stop + bin_size, bin_size)
        n_bins = len(bin_edges) - 1
        
        # 为每个通道构建binned spike count向量
        channel_ids = sorted(channel_spike_data.keys())
        binned_counts = []
        
        for channel in channel_ids:
            merged_spikes = np.concatenate(channel_spike_data[channel])
            merged_spikes = np.sort(merged_spikes)
            counts, _ = np.histogram(merged_spikes, bins=bin_edges)
            binned_counts.append(counts.astype(float))
        
        binned_matrix = np.array(binned_counts)  # shape: (n_channels, n_bins)
        n_channels = len(channel_ids)
        
        # 计算皮尔逊相关系数矩阵
        pearson_matrix = np.zeros((n_channels, n_channels))
        
        for i in range(n_channels):
            for j in range(n_channels):
                if i == j:
                    pearson_matrix[i][j] = 1.0
                else:
                    try:
                        corr, _ = pearsonr(binned_matrix[i], binned_matrix[j])
                        pearson_matrix[i][j] = corr if not np.isnan(corr) else 0.0
                    except Exception as e:
                        print(f"计算通道 {channel_ids[i]} 和 {channel_ids[j]} 之间的皮尔逊相关系数时出错: {e}")
                        pearson_matrix[i][j] = 0.0
        
        return pearson_matrix, channel_ids
    except Exception as e:
        print(f"计算皮尔逊相关系数时出错: {e}")
        return None, []


def calculate_sttc_for_good_channels(nwb_file_path, good_channels, progress_callback=None, max_channels=50, time_range=None):
    """
    使用Elephant库计算NWB文件中good通道间的STTC相关性

    Parameters:
    nwb_file_path (str): NWB文件路径
    good_channels (list): good通道列表
    progress_callback (function): 进度回调函数，接收当前进度百分比(float)和消息(str)
    max_channels (int): 最大处理通道数，超过此数会随机选择通道进行计算
    time_range (tuple): 时间范围 (start_time, end_time) in seconds, None表示使用全部时间

    Returns:
    numpy.ndarray: STTC相关性矩阵
    """
    try:
        from pynwb import NWBHDF5IO
        import numpy as np
        import neo
        import quantities as pq
        from elephant.spike_train_correlation import spike_time_tiling_coefficient
        import time

        # 验证时间范围有效性
        if time_range is not None:
            t_start, t_stop = time_range
            if t_start >= t_stop:
                print(f"警告: 时间范围无效 ({t_start:.3f}s >= {t_stop:.3f}s)，无法计算STTC")
                return None, []

        # 报告初始进度
        if progress_callback:
            progress_callback(0, "开始读取NWB文件...")

        # 打开NWB文件
        io = NWBHDF5IO(nwb_file_path, 'r')
        nwbfile = io.read()
        
        # 提取good通道的spike train
        spike_trains = []
        channel_ids = []
        all_spike_times = []  # 收集所有spike时间以确定统一的时间窗口
        
        # 按通道分组spike trains
        channel_spike_data = {}
        
        if hasattr(nwbfile, 'units') and nwbfile.units:
            unit_ids = nwbfile.units.id[:]
            
            for i, unit_id in enumerate(unit_ids):
                # 获取通道号
                if 'channel' in nwbfile.units.colnames:
                    channel = int(nwbfile.units['channel'][i]) + 1
                elif 'ch' in nwbfile.units.colnames:
                    channel = int(nwbfile.units['ch'][i]) + 1
                else:
                    continue
                
                # 只处理good通道
                if channel in good_channels:
                    # 获取spike时间
                    if 'spike_times' in nwbfile.units:
                        spike_times = nwbfile.units['spike_times'][i]
                    else:
                        # 尝试其他可能的列名
                        possible_cols = [col for col in nwbfile.units.colnames if 'spike' in col.lower() or 'time' in col.lower()]
                        if possible_cols:
                            spike_times = nwbfile.units[possible_cols[0]][i]
                        else:
                            continue
                    
                    # 确保spike_times是numpy数组
                    if not isinstance(spike_times, np.ndarray):
                        spike_times = np.array(spike_times)
                    
                    # 如果指定了时间范围，则过滤spike时间
                    if time_range is not None:
                        start_time, end_time = time_range
                        spike_times = spike_times[(spike_times >= start_time) & (spike_times <= end_time)]
                    
                    # 收集所有spike时间
                    if len(spike_times) > 0:
                        all_spike_times.extend(spike_times)
                        
                        # 按通道分组存储spike时间
                        if channel not in channel_spike_data:
                            channel_spike_data[channel] = []
                        channel_spike_data[channel].append(spike_times)
        else:
            print("NWB文件中没有units数据")
            io.close()
            return None, []

        io.close()

        # 确定时间窗口
        if time_range is not None:
            # 使用指定的时间范围
            global_t_start = time_range[0] * pq.s
            global_t_stop = time_range[1] * pq.s
        else:
            # 使用完整的时间范围
            if len(all_spike_times) > 0:
                global_t_stop = np.max(all_spike_times) + 1.0  # 增加1秒作为缓冲
            else:
                global_t_stop = 10.0  # 默认10秒
            global_t_start = 0.0 * pq.s
            global_t_stop = global_t_stop * pq.s
        
        # 确保时间窗口有效
        if global_t_start.rescale(pq.s).magnitude >= global_t_stop.rescale(pq.s).magnitude:
            print(f"警告: 时间窗口无效 (t_start={global_t_start.rescale(pq.s).magnitude:.3f}s >= t_stop={global_t_stop.rescale(pq.s).magnitude:.3f}s)")
            return None, []
        
        # 为每个通道合并所有的spike trains
        for channel in sorted(channel_spike_data.keys()):
            # 合并同一通道的所有spike时间
            if channel in channel_spike_data and len(channel_spike_data[channel]) > 0:
                merged_spikes = np.concatenate(channel_spike_data[channel])
                merged_spikes = np.sort(merged_spikes)  # 排序
                
                # 过滤指定时间范围内的spikes
                if time_range is not None:
                    start_time, end_time = time_range
                    merged_spikes = merged_spikes[(merged_spikes >= start_time) & (merged_spikes <= end_time)]
                
                # 转换为Neo SpikeTrain对象（使用指定的时间窗口）
                if len(merged_spikes) > 0:
                    times = merged_spikes * pq.s
                    train = neo.SpikeTrain(times, t_start=global_t_start, t_stop=global_t_stop)
                    
                    spike_trains.append(train)
                    channel_ids.append(channel)
        
        if len(spike_trains) == 0:
            print("没有找到有效的spike train数据")
            if time_range is not None:
                print(f"  当前时间段: {time_range[0]:.3f}s - {time_range[1]:.3f}s")
                print(f"  请检查该时间段内是否有足够的spike数据")
            return None, []
            
        # 检查通道数，如果太多则随机选择一部分
        n_channels = len(spike_trains)
        print(f"发现 {n_channels} 个good通道")
        
        # 输出每个通道的spike数量（诊断信息）
        for idx, (train, ch) in enumerate(zip(spike_trains, channel_ids)):
            print(f"  通道 {ch}: {len(train)} 个spikes (t_start={train.t_start.rescale(pq.s).magnitude:.3f}s, t_stop={train.t_stop.rescale(pq.s).magnitude:.3f}s)")
        
        if n_channels < 3:
            print(f"警告: 只有 {n_channels} 个通道有spike数据，STTC相关性分析结果可能不可靠")
            if time_range is not None:
                print(f"  时间段: {time_range[0]:.3f}s - {time_range[1]:.3f}s")
        
        if n_channels > max_channels:
            print(f"通道数({n_channels})超过限制({max_channels})，随机选择{max_channels}个通道进行计算")
            if progress_callback:
                progress_callback(0, f"通道数过多({n_channels})，随机选择{max_channels}个进行计算...")
            
            # 随机选择通道
            selected_indices = np.random.choice(n_channels, max_channels, replace=False)
            selected_indices = np.sort(selected_indices)  # 排序以保持一致的顺序
            
            spike_trains = [spike_trains[i] for i in selected_indices]
            channel_ids = [channel_ids[i] for i in selected_indices]
            n_channels = len(spike_trains)

        print("正在计算STTC矩阵...")
        print(n_channels)
        sttc_matrix = np.zeros((n_channels, n_channels))
        
        # 设置时间窗 (默认5ms)
        dt = 0.005 * pq.s

        # 报告计算开始
        if progress_callback:
            progress_callback(0, f"开始计算STTC相关性矩阵 ({n_channels}x{n_channels})...")

        # 计算所有通道对之间的STTC
        import warnings
        total_comparisons = n_channels * n_channels
        completed_comparisons = 0

        for i in range(n_channels):
            for j in range(n_channels):
                if progress_callback and completed_comparisons % max(1, total_comparisons // 100) == 0:
                    # 每完成1%报告一次进度
                    progress = (completed_comparisons / total_comparisons) * 100
                    progress_callback(progress, f"计算STTC: {progress:.1f}% ({i+1}/{n_channels}, {j+1}/{n_channels})")

                if i == j:
                    sttc_matrix[i][j] = 1.0  # 自身相关性为1
                else:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            sttc_value = spike_time_tiling_coefficient(spike_trains[i], spike_trains[j], dt)
                        # 处理NaN和Inf：spike数据稀疏时elephant可能返回NaN
                        if np.isnan(sttc_value) or np.isinf(sttc_value):
                            sttc_matrix[i][j] = 0.0
                        else:
                            sttc_matrix[i][j] = sttc_value
                    except Exception as e:
                        print(f"计算通道 {channel_ids[i]} 和 {channel_ids[j]} 之间的STTC时出错: {e}")
                        sttc_matrix[i][j] = 0.0  # 出错时设为0

                completed_comparisons += 1

        # 最终清理：确保矩阵中没有NaN/Inf
        sttc_matrix = np.nan_to_num(sttc_matrix, nan=0.0, posinf=1.0, neginf=-1.0)

        if progress_callback:
            progress_callback(100, "STTC计算完成!")

        return sttc_matrix, channel_ids
    except Exception as e:
        print(f"计算STTC时出错: {e}")
        if progress_callback:
            progress_callback(0, f"计算STTC时出错: {str(e)}")
        return None, []


def calculate_network_metrics(correlation_matrix, threshold=0.1, compute_small_worldness=True):
    """
    计算神经网络的聚类系数、平均路径长度和小世界属性

    Parameters:
    correlation_matrix (numpy.ndarray): 相关性矩阵
    threshold (float): 用于确定连接的阈值
    compute_small_worldness (bool): 是否计算小世界属性

    Returns:
    tuple: (聚类系数, 平均路径长度) 或 (聚类系数, 平均路径长度, 小世界系数)
    """
    import networkx as nx
    import numpy as np

    # 创建阈值化后的邻接矩阵
    # 只保留绝对值大于阈值的相关性连接（NaN比较结果为False，自动排除）
    clean_matrix = np.nan_to_num(correlation_matrix, nan=0.0, posinf=1.0, neginf=-1.0)
    thresholded_matrix = np.abs(clean_matrix) > threshold
    np.fill_diagonal(thresholded_matrix, 0)  # 移除自环

    # 创建无向图
    G = nx.from_numpy_array(thresholded_matrix.astype(int))

    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        print("警告: 图中没有节点或边，无法计算网络指标")
        if compute_small_worldness:
            return 0.0, float('inf'), 0.0
        else:
            return 0.0, float('inf')

    # 计算聚类系数（全局聚类系数）
    clustering_coefficient = nx.average_clustering(G)
    
    # 计算平均路径长度
    # 检查图是否连通
    if nx.is_connected(G):
        # 如果图是连通的，计算平均最短路径长度
        avg_path_length = nx.average_shortest_path_length(G)
    else:
        # 如果图不连通，计算连通子图的平均路径长度
        # 只考虑最大的连通子图
        largest_cc = max(nx.connected_components(G), key=len)
        subgraph = G.subgraph(largest_cc)
        avg_path_length = nx.average_shortest_path_length(subgraph)
        print(f"图不连通，计算最大连通子图（{len(largest_cc)}个节点）的平均路径长度")

    if compute_small_worldness:
        # 计算小世界系数
        # 小世界系数 = (C/C_rand) / (L/L_rand)，其中C和L是实际网络的聚类系数和平均路径长度
        # C_rand和L_rand是相应随机网络的值
        
        # 生成与原图具有相同节点数和边数的随机图（Erdős-Rényi随机图）
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        
        # 计算随机图的边连接概率
        if n_nodes > 1:
            p = (2.0 * n_edges) / (n_nodes * (n_nodes - 1))  # 无向图
            # 生成随机图
            rand_G = nx.erdos_renyi_graph(n_nodes, p, seed=42)  # 固定种子以获得可重现结果
            
            # 如果随机图不连通，使用最大连通子图
            if nx.number_of_nodes(rand_G) > 0 and nx.number_of_edges(rand_G) > 0:
                if nx.is_connected(rand_G):
                    rand_avg_path_length = nx.average_shortest_path_length(rand_G)
                else:
                    largest_rand_cc = max(nx.connected_components(rand_G), key=len)
                    rand_subgraph = rand_G.subgraph(largest_rand_cc)
                    rand_avg_path_length = nx.average_shortest_path_length(rand_subgraph)
                
                rand_clustering = nx.average_clustering(rand_G)
                
                # 计算小世界系数
                if rand_clustering > 0 and rand_avg_path_length > 0:
                    sigma = (clustering_coefficient / rand_clustering) / (avg_path_length / rand_avg_path_length)
                else:
                    sigma = 0.0
            else:
                sigma = 0.0
            
        else:
            sigma = 0.0
        
        return clustering_coefficient, avg_path_length, sigma
    else:
        return clustering_coefficient, avg_path_length


def plot_probe_layout_with_good_channels_and_correlation(nwb_file_path, correlation_type='sttc', progress_callback=None, max_channels=50, time_range=None, selected_channels=None, segment_boundaries=None):
    """
    绘制16x16的256通道布局，并高亮显示NWB文件中标记为good的通道，用连线表示通道间相关性

    Parameters:
    nwb_file_path (str): NWB文件路径
    correlation_type (str): 相关性类型，'sttc' 或 'pearson'
    progress_callback (function): 进度回调函数，接收当前进度百分比(float)和消息(str)
    max_channels (int): 最大处理通道数，超过此数会随机选择通道进行计算
    time_range (tuple): 时间范围 (start_time, end_time) in seconds, None表示使用全部时间
    selected_channels (list): 用户选择的通道列表，如果提供则使用此列表而非从NWB加载
    segment_boundaries (list): 合并数据的分段边界时间点列表（秒），用于在图标题中标注
    """
    import matplotlib.pyplot as plt
    import matplotlib
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

    # 生成16x16探针布局
    probe_info = generate_16x16_probe_layout()

    # 获取坐标数据
    x_coords = probe_info["xc"]
    y_coords = probe_info["yc"]
    channels = probe_info["chanMap"]

    # 使用用户选择的通道或从NWB文件加载good通道
    if progress_callback:
        progress_callback(0, "正在加载通道...")
    if selected_channels is not None and len(selected_channels) > 0:
        good_channels = sorted(selected_channels)
        print(f"使用用户选择的 {len(good_channels)} 个通道: {good_channels}")
    else:
        good_channels = load_good_channels_from_nwb(nwb_file_path)
        print(f"从NWB文件中找到 {len(good_channels)} 个good通道: {good_channels}")

    # 根据指定类型计算相关性矩阵
    if correlation_type == 'pearson':
        correlation_name = "皮尔逊"
        if progress_callback:
            progress_callback(10, f"正在计算{correlation_name}相关性矩阵...")
        correlation_result = calculate_pearson_correlation_for_good_channels(nwb_file_path, good_channels, time_range=time_range)
    else:  # 默认使用STTC
        correlation_name = "STTC"
        if progress_callback:
            progress_callback(10, f"正在计算{correlation_name}相关性矩阵...")
        correlation_result = calculate_sttc_for_good_channels(nwb_file_path, good_channels, progress_callback, max_channels=max_channels, time_range=time_range)
    
    if correlation_result is None or correlation_result[0] is None:
        print(f"无法计算{correlation_name}相关性矩阵")
        if progress_callback:
            progress_callback(0, f"无法计算{correlation_name}相关性矩阵")
        return False
    
    correlation_matrix, correlation_channel_ids = correlation_result

    if progress_callback:
        progress_callback(90, "正在计算网络指标...")
    # 计算网络指标：聚类系数、平均路径长度和小世界系数
    clustering_coefficient, avg_path_length, small_worldness = calculate_network_metrics(correlation_matrix, threshold=0.1)
    print(f"\n网络分析结果:")
    print(f"聚类系数: {clustering_coefficient:.4f}")
    print(f"平均路径长度: {avg_path_length:.4f}")
    print(f"小世界系数: {small_worldness:.4f}")

    # 创建图形
    if progress_callback:
        progress_callback(95, "正在绘制图形...")
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # 绘制所有通道（灰色，透明度较低）
    ax.scatter(x_coords, y_coords, c='lightgray', s=30, alpha=0.4)
    
    # 创建通道号到坐标的映射
    channel_to_coord = {}
    for i, chan in enumerate(channels):
        channel_to_coord[chan] = (x_coords[i], y_coords[i])
    
    # 筛选出在16x16布局中存在的good通道
    valid_good_channels = []
    valid_good_x = []
    valid_good_y = []
    
    for chan in good_channels:
        if chan in channel_to_coord:
            x, y = channel_to_coord[chan]
            valid_good_channels.append(chan)
            valid_good_x.append(x)
            valid_good_y.append(y)
    
    # 绘制valid good通道（黑色）
    if valid_good_x:
        scatter = ax.scatter(valid_good_x, valid_good_y, c='black', s=60, alpha=1.0, zorder=3)
    else:
        # 如果没有匹配的good通道，创建一个空的scatter用于悬停功能
        scatter = ax.scatter([], [], c='black')
        print("警告：NWB文件中的good通道与16x16布局中的通道没有匹配项")
        
    # 如果需要显示所有通道之间的相关性，可以选择取消下面的注释
    # 显示所有good通道编号
    # for i, (x, y, ch) in enumerate(zip(valid_good_x, valid_good_y, valid_good_channels)):
    #     ax.text(x, y, str(ch), fontsize=8, ha='center', va='center', color='white')

    # 定义自定义颜色映射：从深棕色（低值）到深黄色到橙色再到红色（高值）
    # 为了解决弱连接颜色太浅的问题，使用更深的颜色
    colors = ['#330000', '#996600', '#FFCC00', '#FF9900', '#FF6600', '#FF3300', '#FF0000']  # 深棕色到深黄色到橙色再到红色
    n_bins = 256
    cmap = LinearSegmentedColormap.from_list('custom', colors, N=n_bins)

    # 添加颜色条（显示相关性强度）
    if correlation_matrix is not None and len(correlation_channel_ids) > 1:
        # 创建一个空的散点图用于颜色条
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        
        # 定义相关性范围，遵循规范使用-1到1的范围
        norm = Normalize(vmin=-1, vmax=1)
        
        scalar_mappable = ScalarMappable(norm=norm, cmap=cmap)
        scalar_mappable.set_array([])
        
        cbar = plt.colorbar(scalar_mappable, ax=ax)
        cbar.set_label(tr('STTC Correlation'))

    # 绘制相关性连线
    # 先清理矩阵中的NaN/Inf
    if correlation_matrix is not None:
        correlation_matrix = np.nan_to_num(correlation_matrix, nan=0.0, posinf=1.0, neginf=-1.0)
    
    print(len(correlation_channel_ids))
    if correlation_matrix is not None and len(correlation_channel_ids) > 1:
        # 只显示相关性大于阈值的连线 (例如大于0.1)
        threshold = 0.1
        connections_drawn = 0

        # 计算需要绘制的连接总数
        total_connections = len(correlation_channel_ids) * (len(correlation_channel_ids) - 1) // 2

        for i in range(len(correlation_channel_ids)):
            for j in range(i+1, len(correlation_channel_ids)):
                corr_value = correlation_matrix[i, j]
                if not np.isnan(corr_value) and abs(corr_value) > threshold:
                    # 获取两个通道在16x16布局中的坐标
                    try:
                        if correlation_channel_ids[i] in channel_to_coord and correlation_channel_ids[j] in channel_to_coord:
                            x1, y1 = channel_to_coord[correlation_channel_ids[i]]
                            x2, y2 = channel_to_coord[correlation_channel_ids[j]]
                            
                            # 线的粗细与相关性成正比（调整倍数，使线条更美观）
                            line_width = max(0.5, abs(corr_value) * 5)  # 最小线宽0.5，减小倍数使线条更细更美观
                            
                            # 根据相关性强度确定线的颜色，使用自定义颜色映射：深棕色到深黄色到橙色再到红色
                            from matplotlib.colors import Normalize
                            # 遵循规范使用-1到1的范围
                            norm = Normalize(vmin=-1, vmax=1)
                            color = cmap(norm(corr_value))  # 使用原始值而非绝对值
                            
                            # 绘制连线
                            ax.plot([x1, x2], [y1, y2], color=color, alpha=0.8, linewidth=line_width, zorder=1)  # 增加alpha值提高可见度
                            connections_drawn += 1
                    except ValueError:
                        # 如果通道不在16x16布局中，跳过
                        continue

                # 每绘制一定数量的连接就更新进度
                if progress_callback and (i * len(correlation_channel_ids) + j) % max(1, total_connections // 20) == 0:
                    connection_progress = min(100, 95 + (i * len(correlation_channel_ids) + j) / total_connections * 5)
                    progress_callback(connection_progress, f"正在绘制相关性连线... {connections_drawn} 条已绘制")
        
        print(f"显示了 {connections_drawn} 条good通道间的{correlation_name}相关性连线 (阈值: {threshold})")

    # 设置固定的x轴范围从0到15
    ax.set_xlim(-0.5, 15.5)
    
    # 设置固定的y轴范围从0到15
    ax.set_ylim(-0.5, 15.5)

    # 设置图表属性
    ax.set_xlabel(tr('X Coordinate'))
    ax.set_ylabel(tr('Y Coordinate'))
    
    # 构建标题，合并数据时标注分段信息
    title = f'16x16 Probe Channel Layout with Good Channels and {correlation_name} Correlations'
    if segment_boundaries:
        n_segments = len(segment_boundaries) - 1
        title += f'\n(Merged Data: {n_segments} segments, boundaries: {", ".join(f"{b:.1f}s" for b in segment_boundaries)})'
    ax.set_title(title, fontsize=11)
    
    # 不添加图例

    # 创建注释框，初始时不可见
    annot = ax.annotate("", xy=(0,0), xytext=(20,20),
                        textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"),
                        arrowprops=dict(arrowstyle="->"))
    annot.set_visible(False)

    # 更新注释内容的函数
    def update_annot(ind):
        # 找到最接近的通道
        if len(valid_good_x) > 0:
            # 计算距离
            distances = [(valid_good_x[i] - annot.xy[0])**2 + (valid_good_y[i] - annot.xy[1])**2 for i in range(len(valid_good_x))]
            closest_idx = distances.index(min(distances))
            
            # 获取good通道的信息
            channel_val = valid_good_channels[closest_idx]
            x_val = valid_good_x[closest_idx]
            y_val = valid_good_y[closest_idx]
                
            annot.xy = (x_val, y_val)
            # 同时显示通道号和坐标信息
            channel_text = tr('Channel: {}\nX: {}\nY: {}').format(channel_val, f"{x_val:.2f}", f"{y_val:.2f}")
            annot.set_text(channel_text)
            annot.get_bbox_patch().set_alpha(0.4)

    # 鼠标悬停事件处理函数
    def on_hover(event):
        vis = annot.get_visible()
        if event.inaxes == ax:
            # 寻找最近的点
            if len(valid_good_x) > 0:
                # 计算当前鼠标位置到所有点的距离
                mouse_x, mouse_y = event.xdata, event.ydata
                if mouse_x is not None and mouse_y is not None:
                    distances = [(valid_good_x[i] - mouse_x)**2 + (valid_good_y[i] - mouse_y)**2 for i in range(len(valid_good_x))]
                    min_dist = min(distances)
                    # 如果距离足够近，则认为选中了点
                    if min_dist < 0.5:  # 阈值
                        closest_idx = distances.index(min_dist)
                        update_annot(None)  # 更新注释
                        annot.xy = (valid_good_x[closest_idx], valid_good_y[closest_idx])
                        annot.set_visible(True)
                        fig.canvas.draw_idle()
                    else:
                        if vis:
                            annot.set_visible(False)
                            fig.canvas.draw_idle()
                else:
                    if vis:
                        annot.set_visible(False)
                        fig.canvas.draw_idle()
            else:
                if vis:
                    annot.set_visible(False)
                    fig.canvas.draw_idle()

    # 连接鼠标移动事件
    fig.canvas.mpl_connect("motion_notify_event", on_hover)

    if progress_callback:
        progress_callback(100, "绘图完成！")
    # 显示图形
    plt.tight_layout()
    plt.show()
    return True


def plot_probe_layout_with_good_channels(nwb_file_path):
    """
    绘制16x16的256通道布局，并高亮显示NWB文件中标记为good的通道

    Parameters:
    nwb_file_path (str): NWB文件路径
    """
    import matplotlib.pyplot as plt
    import matplotlib
    import numpy as np
    
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

    # 生成16x16探针布局
    probe_info = generate_16x16_probe_layout()

    # 获取坐标数据
    x_coords = probe_info["xc"]
    y_coords = probe_info["yc"]
    channels = probe_info["chanMap"]

    # 从NWB文件加载good通道
    good_channels = load_good_channels_from_nwb(nwb_file_path)
    print(f"从NWB文件中找到 {len(good_channels)} 个good通道: {good_channels}")

    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # 绘制所有通道（灰色，透明度较低）
    ax.scatter(x_coords, y_coords, c='lightgray', s=30, alpha=0.4)
    
    # 创建通道号到坐标的映射
    channel_to_coord = {}
    for i, chan in enumerate(channels):
        channel_to_coord[chan] = (x_coords[i], y_coords[i])
    
    # 筛选出在16x16布局中存在的good通道
    valid_good_channels = []
    valid_good_x = []
    valid_good_y = []
    
    for chan in good_channels:
        if chan in channel_to_coord:
            x, y = channel_to_coord[chan]
            valid_good_channels.append(chan)
            valid_good_x.append(x)
            valid_good_y.append(y)
    
    # 绘制valid good通道（彩色）
    if valid_good_x:
        scatter = ax.scatter(valid_good_x, valid_good_y, c=range(len(valid_good_channels)), cmap='viridis', s=50, alpha=1.0)
    else:
        # 如果没有匹配的good通道，创建一个空的scatter用于悬停功能
        scatter = ax.scatter([], [], c=[], cmap='viridis')
        print("警告：NWB文件中的good通道与16x16布局中的通道没有匹配项")

    # 添加颜色条（如果有good通道）
    if valid_good_x:
        cbar = plt.colorbar(scatter)
        cbar.set_label(tr('Channel Index'))

    # 设置固定的x轴范围从0到15
    ax.set_xlim(-0.5, 15.5)
    
    # 设置固定的y轴范围从0到15
    ax.set_ylim(-0.5, 15.5)

    # 设置图表属性
    ax.set_xlabel(tr('X Coordinate'))
    ax.set_ylabel(tr('Y Coordinate'))
    ax.set_title(tr('16x16 Probe Channel Layout with Good Channels Highlighted'))
    
    # 不添加图例

    # 创建注释框，初始时不可见
    annot = ax.annotate("", xy=(0,0), xytext=(20,20),
                        textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"),
                        arrowprops=dict(arrowstyle="->"))
    annot.set_visible(False)

    # 更新注释内容的函数
    def update_annot(ind):
        # 找到最接近的通道
        if len(valid_good_x) > 0:
            # 计算距离
            distances = [(valid_good_x[i] - annot.xy[0])**2 + (valid_good_y[i] - annot.xy[1])**2 for i in range(len(valid_good_x))]
            closest_idx = distances.index(min(distances))
            
            # 获取good通道的信息
            channel_val = valid_good_channels[closest_idx]
            x_val = valid_good_x[closest_idx]
            y_val = valid_good_y[closest_idx]
                
            annot.xy = (x_val, y_val)
            # 同时显示通道号和坐标信息
            channel_text = tr('Channel: {}\nX: {}\nY: {}').format(channel_val, f"{x_val:.2f}", f"{y_val:.2f}")
            annot.set_text(channel_text)
            annot.get_bbox_patch().set_alpha(0.4)

    # 鼠标悬停事件处理函数
    def on_hover(event):
        vis = annot.get_visible()
        if event.inaxes == ax:
            # 寻找最近的点
            if len(valid_good_x) > 0:
                # 计算当前鼠标位置到所有点的距离
                mouse_x, mouse_y = event.xdata, event.ydata
                if mouse_x is not None and mouse_y is not None:
                    distances = [(valid_good_x[i] - mouse_x)**2 + (valid_good_y[i] - mouse_y)**2 for i in range(len(valid_good_x))]
                    min_dist = min(distances)
                    # 如果距离足够近，则认为选中了点
                    if min_dist < 0.5:  # 阈值
                        closest_idx = distances.index(min_dist)
                        update_annot(None)  # 更新注释
                        annot.xy = (valid_good_x[closest_idx], valid_good_y[closest_idx])
                        annot.set_visible(True)
                        fig.canvas.draw_idle()
                    else:
                        if vis:
                            annot.set_visible(False)
                            fig.canvas.draw_idle()
                else:
                    if vis:
                        annot.set_visible(False)
                        fig.canvas.draw_idle()
            else:
                if vis:
                    annot.set_visible(False)
                    fig.canvas.draw_idle()

    # 连接鼠标移动事件
    fig.canvas.mpl_connect("motion_notify_event", on_hover)

    # 显示图形
    plt.tight_layout()
    plt.show()


def plot_probe_layout(nwb_file_path=None):
    """
    绘制16x16的256通道布局，使用鼠标悬停显示通道信息
    如果提供了NWB文件路径，则只显示标记为good的通道

    Parameters:
    nwb_file_path (str, optional): NWB文件路径，默认为None
    """
    import matplotlib.pyplot as plt
    import matplotlib
    import numpy as np
    
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

    # 生成16x16探针布局
    probe_info = generate_16x16_probe_layout()

    # 获取坐标数据
    x_coords = probe_info["xc"]
    y_coords = probe_info["yc"]
    channels = probe_info["chanMap"]

    # 创建通道号到坐标的映射
    channel_to_coord = {}
    for i, chan in enumerate(channels):
        channel_to_coord[chan] = (x_coords[i], y_coords[i])

    # 如果提供了NWB文件路径，则加载good通道
    if nwb_file_path:
        good_channels = load_good_channels_from_nwb(nwb_file_path)
        print(f"从NWB文件中找到 {len(good_channels)} 个good通道: {good_channels}")
        
        # 筛选出在16x16布局中存在的good通道
        valid_good_channels = []
        valid_good_x = []
        valid_good_y = []
        
        for chan in good_channels:
            if chan in channel_to_coord:
                x, y = channel_to_coord[chan]
                valid_good_channels.append(chan)
                valid_good_x.append(x)
                valid_good_y.append(y)
        
        if len(valid_good_channels) == 0:
            print("警告: 没有找到任何good通道!")
            return
        
        # 使用筛选后的有效good通道坐标
        x_coords = valid_good_x
        y_coords = valid_good_y
        channels = valid_good_channels

    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # 绘制通道
    scatter = ax.scatter(x_coords, y_coords, c=channels, cmap='viridis', s=50, alpha=0.7)

    # 添加颜色条
    cbar = plt.colorbar(scatter)
    cbar.set_label(tr('Channel Number'))

    # 设置固定的x轴范围从0到15
    ax.set_xlim(-0.5, 15.5)
    
    # 设置固定的y轴范围从0到15
    ax.set_ylim(-0.5, 15.5)

    # 设置图表属性
    ax.set_xlabel(tr('X Coordinate'))
    ax.set_ylabel(tr('Y Coordinate'))
    ax.set_title(tr('16x16 Probe Channel Layout') + (tr(' (Good Channels Only)') if nwb_file_path else ''))

    # 创建注释框，初始时不可见
    annot = ax.annotate("", xy=(0,0), xytext=(20,20),
                        textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"),
                        arrowprops=dict(arrowstyle="->"))
    annot.set_visible(False)

    # 更新注释内容的函数
    def update_annot(ind):
        if nwb_file_path:
            # 当显示good通道时，使用good通道的坐标
            if len(x_coords) > 0:
                # 计算距离
                distances = [(x_coords[i] - annot.xy[0])**2 + (y_coords[i] - annot.xy[1])**2 for i in range(len(x_coords))]
                closest_idx = distances.index(min(distances))
                
                pos = (x_coords[closest_idx], y_coords[closest_idx])
                annot.xy = pos
                # 同时显示通道号和坐标信息
                channel_text = tr('Channel: {}\nX: {}\nY: {}').format(channels[closest_idx], f"{x_coords[closest_idx]:.2f}", f"{y_coords[closest_idx]:.2f}")
                annot.set_text(channel_text)
                annot.get_bbox_patch().set_alpha(0.4)
        else:
            # 当显示所有通道时，使用正常逻辑
            index = ind["ind"][0]
            pos = scatter.get_offsets()[index]
            annot.xy = pos
            # 同时显示通道号和坐标信息
            channel_text = tr('Channel: {}\nX: {}\nY: {}').format(channels[index], f"{x_coords[index]:.2f}", f"{y_coords[index]:.2f}")
            annot.set_text(channel_text)
            annot.get_bbox_patch().set_alpha(0.4)

    # 鼠标悬停事件处理函数
    def on_hover(event):
        vis = annot.get_visible()
        if event.inaxes == ax:
            if nwb_file_path:
                # 当显示good通道时，寻找最近的点
                if len(x_coords) > 0:
                    # 计算当前鼠标位置到所有点的距离
                    mouse_x, mouse_y = event.xdata, event.ydata
                    if mouse_x is not None and mouse_y is not None:
                        distances = [(x_coords[i] - mouse_x)**2 + (y_coords[i] - mouse_y)**2 for i in range(len(x_coords))]
                        min_dist = min(distances)
                        # 如果距离足够近，则认为选中了点
                        if min_dist < 0.5:  # 阈值
                            update_annot(None)  # 更新注释
                            closest_idx = distances.index(min_dist)
                            annot.xy = (x_coords[closest_idx], y_coords[closest_idx])
                            annot.set_visible(True)
                            fig.canvas.draw_idle()
                        else:
                            if vis:
                                annot.set_visible(False)
                                fig.canvas.draw_idle()
                    else:
                        if vis:
                            annot.set_visible(False)
                            fig.canvas.draw_idle()
            else:
                # 当显示所有通道时，使用正常逻辑
                cont, ind = scatter.contains(event)
                if cont:
                    update_annot(ind)
                    annot.set_visible(True)
                    fig.canvas.draw_idle()
                else:
                    if vis:
                        annot.set_visible(False)
                        fig.canvas.draw_idle()

    # 连接鼠标移动事件
    fig.canvas.mpl_connect("motion_notify_event", on_hover)

    # 显示图形
    plt.tight_layout()
    plt.show()