# -*- coding: utf-8 -*-
"""轻量级中英文国际化支持。

用法:
    from util.i18n import tr, install

    app = QApplication(sys.argv)
    install(app)          # 安装事件过滤器，窗口首次显示时自动翻译

词典为 (英文, 中文) 对照表；tr() 按当前语言返回对应形态，
未收录的文本原样返回。默认语言为中文，可用 QSettings 持久化。
"""

import re

from pathlib import Path

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import QEvent, QObject, QSettings, Signal

ZH = "zh"
EN = "en"

# 专有名词/品牌名：任何语言下都原样显示，不查词典、不套模板。
# 由来：'{}s'→'{}秒' 时长模板曾把品牌名 "BoC Systems" 误译成 "BoC System秒"（品牌已改为 BGI Brainiverse Studio）。
PROTECTED_TERMS = {"BGI Brainiverse Studio"}

# (英文, 中文) 对照表
_PAIRS = [
    ('Activity Pattern Clustering', '神经元活动模式聚类分析'),
    ('ISI Analysis', 'ISI分析'),
    ('Text Files (*.txt);;All Files (*.*)', '文本文件 (*.txt);;所有文件 (*.*)'),
    ('None', '无'),
    ('{} - Time: {}s-{}s', '{} - 时间：{}s-{}s'),
    ('time:s', '时间：s'),
    ('null', '无'),
    ('Data Source:', '数据源：'),
    ('Display Mode:', '显示模式：'),
    ('Activity Pattern Clustering (Hierarchical Clustering Dendrogram)', '活动模式聚类（层次聚类树状图）'),
    ('Channel ID (Row-Column)', '通道 ID（行-列）'),
    ('Ward Distance', 'Ward 距离'),
    ('Need at least 2 neurons for clustering analysis', '聚类分析至少需要 2 个神经元'),
    ('Activity Pattern Clustering', '活动模式聚类'),
    ('1. Raster (Binary Spike Matrix)', '1. 光栅图（二值脉冲矩阵）'),
    ('Time (s)', '时间 (s)'),
    ('Neuron', '神经元'),
    ('2. Intersection Matrix', '2. 交集矩阵'),
    ('3. Joint Probability Matrix', '3. 联合概率矩阵'),
    ('4. Mask Matrix + Sequences (n={})', '4. 掩码矩阵 + 序列（n={}）'),
    ('ASSET: Analysis of Sequences of Synchronous Events in Massively Parallel Spike Trains', 'ASSET：大规模并行脉冲序列中的同步事件序列分析'),
    ('ASSET: Synchronous Events Time: {}s - {}s', 'ASSET：同步事件 时间：{}s - {}s'),
    ('Cross-Correlation: Neuron {} vs Neuron {}', '互相关：神经元 {} 与神经元 {}'),
    ('Cross-Correlation Heatmap', '互相关热力图'),
    ('Lag (bins)', '滞后量 (bins)'),
    ('Neuron Pair', '神经元对'),
    ('Cross-Correlation Function', '互相关函数'),
    ('Correlation', '相关系数'),
    ('Cross-Correlation Statistics', '互相关统计'),
    ('Cross-Correlation Not Available', '互相关分析不可用'),
    ('Cross-Correlation Analysis', '互相关分析'),
    ('Distribution of Mean Firing Rates', '平均发放率分布'),
    ('Mean Firing Rate (Hz)', '平均发放率 (Hz)'),
    ('Number of Neurons', '神经元数量'),
    ('Cumulative Distribution', '累积分布'),
    ('Cumulative Probability', '累积概率'),
    ('Box Plot', '箱线图'),
    ('Summary Statistics', '统计摘要'),
    ('Neuron Firing Rate Statistical Analysis', '神经元发放率统计分析'),
    ('No firing rate data available', '无发放率数据'),
    ('Firing Rate Distribution', '发放率分布'),
    ('Firing Rate Time Series (Normalized) Time: 0.00s - {}s', '发放率时间序列（归一化）时间：0.00s - {}s'),
    ('Normalized Spike Count per Bin', '归一化脉冲计数 / 时间窗'),
    ('Total: {} neurons', '共 {} 个神经元'),
    ('electrodes', '电极'),
    ('Time (ms)', '时间 (ms)'),
    ('Neural Activity Heatmap', '神经活动热力图'),
    ('No spike train data available', '无脉冲序列数据'),
    ('ISI Analysis', 'ISI 分析'),
    ('Interspike Interval (s)', '峰间间隔 (s)'),
    ('Probability Density', '概率密度'),
    ('ISI Distribution - Neuron {}', 'ISI 分布 - 神经元 {}'),
    ('Cumulative Distribution Function', '累积分布函数'),
    ('Interspike Interval (ISI) Analysis - Neuron {}', '峰间间隔 (ISI) 分析 - 神经元 {}'),
    ('Insufficient spike data for ISI analysis', '脉冲数据不足，无法进行 ISI 分析'),
    ('Lag (ISI index)', '滞后量 (ISI 序号)'),
    ('Autocorrelation', '自相关'),
    ('ISI Autocorrelation', 'ISI 自相关'),
    ('Insufficient data for autocorrelation', '数据不足，无法计算自相关'),
    ('Mean Firing Rates', '平均发放率'),
    ('Neuron ID', '神经元 ID'),
    ('Firing Rate (Hz)', '发放率 (Hz)'),
    ('Neuron Pairwise Correlation', '神经元成对相关性'),
    ('Correlation Analysis Not Available', '相关性分析不可用'),
    ('Neural Spike Activity (Raster Plot) Time: {}s - {}s', '神经脉冲活动（光栅图）时间：{}s - {}s'),
    ('Spike Train Distribution Time: {}s - {}s', '脉冲序列分布 时间：{}s - {}s'),
    ('Total Spikes per Bin', '每个时间窗的脉冲总数'),
    ('X Coordinate', 'X 坐标'),
    ('Y Coordinate', 'Y 坐标'),
    ('16x16 Probe Channel Layout with Good Channels Highlighted', '16x16 电极阵列通道布局（高亮良好通道）'),
    ('Analysis Tools', '分析工具'),
    ('{} TOOLS AVAILABLE', '共 {} 个可用工具'),
    ('Electrode Array Grid', '电极阵列网格'),
    ('Select active electrodes for analysis', '选择用于分析的活动电极'),
    ('⊞ Select All', '⊞ 全选'),
    ('⊘ Deselect All', '⊘ 取消全选'),
    ('✕ Switch 32×32', '✕ 切换 32×32'),
    ('✓ Finish Selection', '✓ 完成选择'),
    ('⟳ Reset Selection', '⟳ 重置选择'),
    ('↓ Load New NWB File', '↓ 加载新 NWB 文件'),
    ('Open NWB File', '打开 NWB 文件'),
    ('NWB Files (*.nwb)', 'NWB 文件 (*.nwb)'),
    ("Please load an NWB file first using 'Load NWB File' button", '请先点击“加载 NWB 文件”按钮加载 NWB 文件'),
    ('Please select channels on the right grid before clicking analysis tools', '请先在右侧网格中选择通道，再点击分析工具'),
    ('Processing segment {}/{}: {}ms - {}ms', '正在处理时间段 {}/{}：{}ms - {}ms'),
    ('Loaded merged NWB file. {} good channels enabled. Found {} time segments.', '已加载合并 NWB 文件，启用 {} 个良好通道，发现 {} 个时间段。'),
    ('Loaded NWB file. {} good channels enabled.', '已加载 NWB 文件，启用 {} 个良好通道。'),
    ('Error loading NWB file: {}', '加载 NWB 文件失败：{}'),
    ('{} Analysis Complete', '{} 分析完成'),
    ('Segmented {} analysis completed. Successfully processed: {} segments Failed: {} segments', '分段 {} 分析完成。成功：{} 段；失败：{} 段'),
    ('No NWB File Loaded', '未加载 NWB 文件'),
    ("Please load an NWB file first using 'Load NWB File' button.", '请先点击“加载 NWB 文件”按钮加载 NWB 文件。'),
    ('No Channels Selected', '未选择通道'),
    ('Please select at least one channel before finishing selection.', '完成选择前请至少选择一个通道。'),
    ('Please select channels first.', '请先选择通道。'),
    ('ASSET Synchronous Events', 'ASSET 同步事件'),
    ('Invalid Parameters', '参数无效'),
    ('No NWB File', '未找到 NWB 文件'),
    ('Spike Train Distribution', '脉冲序列分布'),
    ('Invalid Parameter', '参数无效'),
    ('No Neurons', '无神经元'),
    ('Invalid Selection', '选择无效'),
    ('Firing Rate Time Series', '发放率时间序列'),
    ('No Neuron Selected', '未选择神经元'),
    ('Interspike Interval', '峰间间隔（ISI）'),
    ('No Data', '无数据'),
    ('No Segment Info', '无时间段信息'),
    ('No segment information found for {} analysis.', '未找到 {} 分析的时间段信息。'),
    ('Import Error', '导入错误'),
    ('Error', '错误'),
    ('One or both selected channels have no spike data.', '所选通道中有一个或两个没有脉冲数据。'),
    ('STTC Warning', 'STTC 警告'),
    ('No sufficient spike data found for STTC analysis. Please check if the selected channels have enough spikes.', '脉冲数据不足，无法进行 STTC 分析。请检查所选通道是否有足够的脉冲。'),
    ('STTC Analysis', 'STTC 分析'),
    ('STTC analysis has been completed successfully!', 'STTC 分析已成功完成！'),
    ('An error occurred while plotting STTC: {}', '绘制 STTC 时出错：{}'),
    ('{} Analysis Cancelled', '{} 分析已取消'),
    ('{} analysis was cancelled by user.', '{} 分析已被用户取消。'),
    ('No Spike Data', '无脉冲数据'),
    ('NWB file contains no spike data (units).', 'NWB 文件中不包含脉冲数据（units）。'),
    ('No Spike Times', '无脉冲时间'),
    ('Cannot find spike times column in NWB file.', '在 NWB 文件中找不到脉冲时间列。'),
    ('No spike data found in NWB file.', 'NWB 文件中未找到脉冲数据。'),
    ('No spike data found for selected channels.', '所选通道未找到脉冲数据。'),
    ('No spike data found for selected channels in time range {}ms - {}ms.', '在时间范围 {}ms - {}ms 内，所选通道未找到脉冲数据。'),
    ('No spike data found for selected channels in the specified time range.', '在指定时间范围内，所选通道未找到脉冲数据。'),
    ('Need at least 2 channels with spike data.', '至少需要 2 个具有脉冲数据的通道。'),
    ('No spike data found for selected neurons.', '所选神经元未找到脉冲数据。'),
    ('Invalid Neuron', '神经元无效'),
    ('Text Files (*.txt);;All Files (*)', '文本文件 (*.txt);;所有文件 (*)'),
    ('raw_data', '原始数据'),
    ('band_pass', '带通滤波'),
    ('pre_process', '去共模噪声'),
    ('All', '全部'),
    ('map', '热力图'),
    ('line', '折线图'),
    ('Raster Plot', '放电光栅图'),
    ('File', '文件'),
    ('Help', '帮助'),
    ('Settings', '设置'),
    ('Language', '语言'),
    ('New Project', '新建项目'),
    ('Open Project', '打开项目'),
    ('Batch Processing', '批量处理'),
    ('Copyright', '版权信息'),
    ('Create New Project', '创建新项目'),
    ('Open Existing Project', '打开已有项目'),
    ('Multi-Channel Neurophysiology Offline Analysis Platform | V2.16.4', '多通道神经电生理离线分析平台 | V2.16.4'),
    ('Raw Data', '原始数据'),
    ('Data Preview', '数据预览'),
    ('Spike Sorting', '尖峰分类'),
    ('Manual Curation', '人工矫正'),
    ('Data Visualization', '数据可视化'),
    ('Start ID', '起始ID'),
    ('End ID', '结束ID'),
    ('Info', '提示'),
    ('Warning', '警告'),
    ('Confirm', '确认'),
    ('Completed', '已完成'),
    ('Operation successful', '操作成功'),
    ('Yes', '是'),
    ('No', '否'),
    ('OK', '确定'),
    ('Cancel', '取消'),
    ('Confirm Plot', '确认画图'),
    ('Individual Firing Rate Bar Chart', '神经元个体FiringRate柱状图'),
    ('Population Firing Rate Line Chart', '神经元群体FiringRate折线图'),
    ('Pairwise Correlation', '成对相关性'),
    ('Cross-Correlation Histogram', '互相关直方图'),
    ('Individual Firing Rate Time Series', '神经元个体FiringRate折线图'),
    ('Population Firing Rate Distribution', '神经元群体发放率分布分析图'),
    ('Population Spatiotemporal Heatmap', '神经元群体活动时空分布热力图'),
    ('Spike Count ({}ms bins)', '脉冲计数（{}ms 时间窗）'),
    ('Correlation Coefficient', '相关系数'),
    ('STTC Correlation', 'STTC 相关系数'),
    ('Channel Index', '通道索引'),
    ('Channel Number', '通道编号'),
    ('16x16 Probe Channel Layout', '16x16 电极阵列通道布局'),
    ('(Good Channels Only)', '（仅良好通道）'),
    ('Channel: {} X: {} Y: {}', '通道：{} X：{} Y：{}'),
    ('Feature Limitation', '功能限制'),
    ('All data source does not support heatmap display yet', '暂不支持绘制All数据源的map图'),
    ('Select .txt File', '选择 .txt 文件'),
    ('Save Log', '保存日志'),
    ('Please enter or select a .txt file path first!', '请先输入或选择 .txt 文件路径！'),
    ('Absolute path of the batch data clipping config file (any .txt file, e.g. clip_order.txt)', '批量数据切片配置文件（任意 .txt 文件，如 clip_order.txt）的绝对路径'),
    ('Absolute path of the batch data conversion config file (any .txt file, e.g. conversion_order.txt)', '批量数据转换配置文件（任意 .txt 文件，如 conversion_order.txt）的绝对路径'),
    ('Absolute path of the batch artifact removal config file (any .txt file, e.g. artifact_removal.txt)', '批量伪迹去除配置文件（任意 .txt 文件，如 artifact_removal.txt）的绝对路径'),
    ('Absolute path of the spike sorting config file (any .txt file, e.g. kilosort_order.txt)', '尖峰分类配置文件（任意 .txt 文件，如 kilosort_order.txt）的绝对路径'),
    ('Any .txt config file path, e.g. clip_order.txt', '任意 .txt 配置文件路径，如 clip_order.txt'),
    ('Any .txt config file path, e.g. conversion_order.txt', '任意 .txt 配置文件路径，如 conversion_order.txt'),
    ('Any .txt config file path, e.g. artifact_removal.txt', '任意 .txt 配置文件路径，如 artifact_removal.txt'),
    ('Any .txt config file path, e.g. kilosort_order.txt', '任意 .txt 配置文件路径，如 kilosort_order.txt'),
    ('Data Format:', '数据格式：'),
    ('(Global — not format-specific)', '（全局 — 不按格式）'),
    ('Select a .txt config file (any file name)', '选择 .txt 配置文件（文件名不限）'),
    ('Please load an NWB file first, then complete channel selection to plot', '请先加载NWB文件，然后完成通道选择进行画图'),
    ('NWB file auto-loaded. {} good channels enabled. Please complete channel selection to plot.', '自动加载NWB文件成功，启用 {} 个good通道。请完成通道选择进行画图。'),
    ('Merged NWB file auto-loaded. {} good channels enabled. Found {} time segments. Please complete channel selection to plot.', '自动加载合并NWB文件成功，启用 {} 个good通道。找到 {} 个时间段。请完成通道选择进行画图。'),
    ('Failed to auto-load NWB file: {}', '自动加载NWB文件失败: {}'),
    ('NWB file loaded: {}. Please select channels to analyze', '已加载NWB文件: {}，请选择需要分析的通道'),
    ('Please load an NWB file first.', '请先加载NWB文件。'),
    ('Error reading NWB data: {}', '读取NWB数据时出错: {}'),
    ('Please enter a valid analysis bin size (ms).', '请输入有效的分析时间窗大小（ms）。'),
    ("No .dat data files under {}. Please import data on the 'Raw Data' page first!", '{}下没有.dat数据文件，请在“原始数据”页面进行数据导入！'),
    ('No .dat data files under {}. Please import data first!', '{}目录下没有.dat数据文件，请先进行数据导入！'),
    ('No .dat data file found under {}. Please import data first', '路径{}下缺少.dat数据文件, 请先进行数据导入'),
    ("'output' folder not found in the selected project: {}", "在所选项目中未找到 'output' 文件夹: {}"),
    ("No NWB file found in the 'output' folder: {}", "'output' 文件夹中未找到NWB文件: {}"),
    ('Please enter valid numeric IDs: {} or {}', '请输入有效的数字ID: {} 或 {}'),
    ('Failed to launch Phy: {}', '无法启动 Phy: {}'),
    ('Curation was not saved in the Phy window. Please save in Phy first', '在phy界面完成校正后未保存，请进入phy界面中保存'),
    ('Raw data file does not exist: {}. Please check whether the data has been moved, or manually edit dat_path in {}/params.py.', '原始数据文件不存在: {} 请检查数据是否已迁移，或手动修改 {}/params.py 中的 dat_path。'),
    ('e.g.: Exp_202311_S1', '例如：Exp_202311_S1'),
    ('About This Software', '关于本软件'),
    ('Developed by: Brain-on-Chip team (BGI Group)', '开发机构：华大智惠脑团队（华大集团旗下）'),
    ('Free software under GNU GPL v3.0 — no warranty; see LICENSE', '本程序为自由软件，依 GNU GPL v3.0 分发，不提供任何担保；许可全文见 LICENSE'),
    # ===== 启动窗口 / 新建项目 / 打开项目 =====
    ('+ Add Input Data', '+ 添加输入数据'),
    ('Browse', '浏览'),
    ('Experiment Label:', '实验标签:'),
    ('Name this data', '命名此数据'),
    ('At least one data input path is required', '至少需要一个数据输入路径'),
    ('Data Format Error', '数据格式错误'),
    ('Path Error', '路径错误'),
    ('The current folder does not exist. Please check the file path', '当前文件夹不存在，请检查文件路径'),
    ('Path does not exist: {}', '路径不存在：{}'),
    ('Input Error', '输入错误'),
    ('All fields must be filled in, with at least one valid input path', '所有字段必须填写，且至少有一个有效的输入路径'),
    ('Duplicate Name', '命名重复'),
    ('Data names must be unique. Please rename the duplicated names', '数据名称必须唯一，请修改重复的名称'),
    ('Folder Already Exists', '文件夹已存在'),
    ('Folder {} already exists. Please choose another name.', '文件夹 {} 已存在，请选择其他名称。'),
    ('Project Name', '项目名称'),
    ('Raw Data Path', '原始数据路径'),
    ('Output Folder Path', '输出文件夹路径'),
    ('Confirm Create', '确认创建'),
    ('Select Folder Path', '选择文件夹路径'),
    ('Confirm & Open', '确认并打开'),
    ('Input cannot be empty', '输入内容不能为空'),
    # ===== 批量处理窗口 / 任务监控 =====
    ('Batch Processing Projects', '批量处理项目'),
    ('Data Clipping', '数据切片'),
    ('Data Conversion', '数据转换'),
    ('Artifact Removal', '伪迹去除'),
    ('Confirm Duplicate Submission', '重复提交确认'),
    ('Config file is already running:\n{}\n\nSubmit another identical task?', '配置文件已在运行中： {} 确定要再提交一个相同任务吗？'),
    ('Submit Anyway', '仍然提交'),
    ('Task Completed', '任务完成'),
    ('Cancelled', '已取消'),
    ('Task Failed', '任务失败'),
    ('Runtime error:\n{}', '运行出错： {}'),
    ('File not found:\n{}', '文件不存在： {}'),
    ('Batch Data Conversion', '批量数据转换'),
    ('Batch Spike Sorting', '批量尖峰分类'),
    ('Batch Artifact Removal', '批量伪迹去除'),
    ('Batch Data Clipping', '批量数据切片'),
    ('Cancelling Slurm job {} ...', '正在取消 Slurm 作业 {} ...'),
    ('Slurm job {} cancelled and finished', 'Slurm job {} 已取消并结束'),
    ('Could not confirm Slurm job {} finished within timeout. Please check squeue or run manually: scancel {}', '未能在超时内确认 Slurm job {} 结束，请检查 squeue 或手动执行：scancel {}'),
    ('Failed to cancel Slurm job {}: {}. Please run manually: scancel {}', '取消 Slurm job {} 失败：{}，请手动执行：scancel {}'),
    ('Slurm job {} submitted ({} tasks)', 'Slurm job {} 已提交（{} tasks）'),
    ('Task List', '任务列表'),
    ('Follow Current Task', '跟随当前任务'),
    ('Show Log', '显示日志'),
    ('Stop All', '全部终止'),
    ('Refresh', '刷新'),
    ('Open Log Directory', '打开日志目录'),
    ('Task Log (select a task above)', '任务日志（请选择上方任务）'),
    ('Slurm Job Cancellation Unconfirmed', 'Slurm 作业取消未确认'),
    ('Could not confirm that Slurm job {} has been cancelled.\n\nResidual tasks may still exist on compute nodes. Please log in to the cluster and run manually:\n\n    scancel {}\n\nThen use squeue -j {} to confirm the job is gone, to avoid the node being drained.', '未能确认 Slurm 作业 {} 已被取消。 计算节点上可能仍有残留任务，请登录集群手动执行： scancel {} 并用 squeue -j {} 确认作业已消失，避免节点被 drain。'),
    ('Stop', '终止'),
    ('Stopping...', '终止中...'),
    ('Task Log: {} / {}', '任务日志：{} / {}'),
    ('[INFO] Log is large, showing only the last {} lines ({} total)', '[INFO] 日志较多，仅显示最后 {} 行（共 {} 行）'),
    ('Confirm Stop', '确认终止'),
    ('Stop task {}?\nUnsaved progress will be lost.', '确定要终止任务 {} 吗？ 未保存的进度将丢失。'),
    ('Confirm Stop All', '确认全部终止'),
    ('Stop {} running tasks?', '确定要终止 {} 个运行中的任务吗？'),
    ('Type', '类型'),
    ('Config File', '配置文件'),
    ('Status', '状态'),
    ('Progress', '进度'),
    ('Elapsed', '耗时'),
    ('Actions', '操作'),
    ('Pending', '等待中'),
    ('Running', '运行中'),
    ('Stopping', '终止中'),
    ('Failed', '失败'),
    ('Some tasks of Slurm job {} failed ({}). Log directory: {}', 'Slurm job {} 部分 task 失败（{}）。日志目录：{}'),
    ('Slurm job {} fully completed. Log directory: {}', 'Slurm job {} 全部完成。日志目录：{}'),
    ('Some Slurm tasks failed ({}). Log root directory: {}', 'Slurm 部分 task 失败（{}）。日志根目录：{}'),
    ('All Slurm tasks completed. Log root directory: {}', 'Slurm 全部完成。日志根目录：{}'),
    (' (Running...)', ' (运行中...)'),
    # ===== 入口 / 版权窗口 / 工具 =====
    ('Application Error', '程序错误'),
    ('The application encountered an error and has stopped:', '程序遇到错误，已停止运行：'),
    ('BGI Brainiverse Studio - Copyright', 'BGI Brainiverse Studio - 版权信息'),
    ("Acknowledgements: This software uses the <a href='https://github.com/SpikeInterface/spikeinterface' style='color: #19c5ab; text-decoration: none; font-weight: 600;'>spikeinterface</a> open-source package for data analysis", "致谢：本软件使用 <a href='https://github.com/SpikeInterface/spikeinterface' style='color: #19c5ab; text-decoration: none; font-weight: 600;'>spikeinterface</a> 开源包进行数据分析"),
    ('{} does not exist, creation failed', '{}不存在，创建失败'),
    ('{} already exists, creation failed', '{}已经存在，创建失败'),
    ('Copy Failed', '复制失败'),
    ('Error during copy: {}', '复制过程中发生错误: {}'),
    ('Run Log', '运行日志'),
    ('Auto Scroll', '自动滚动'),
    ('Clear Log', '清屏'),
    ('Save', '保存'),
    ('Hide', '隐藏'),
    ('[ERROR] Failed to save log: {}', '[ERROR] 保存日志失败：{}'),
    ('[{}] Starting subprocess...', '[{}] 启动子进程...'),
    ('Command: {}', '命令：{}'),
    ('Command not found: {}', '无法找到命令：{}'),
    ('Failed to start subprocess: {}', '无法启动子进程：{}'),
    ('Failed to start subprocess: {}', '启动子进程失败：{}'),
    ('[{}] Stop request detected, finishing read...', '[{}] 检测到停止请求，结束读取...'),
    ('Error reading subprocess output: {}', '读取子进程输出时出错：{}'),
    ('[{}] Cancelled. {}', '[{}] 已取消。{}'),
    ('Task cancelled. {}', '任务已取消。{}'),
    ('[{}] Completed. {}', '[{}] 完成。{}'),
    ('Completed. {}', '完成。{}'),
    ('[{}] Failed, return code: {}', '[{}] 失败，返回码：{}'),
    ('Run failed, return code: {}', '运行失败，返回码：{}'),
    ('Error terminating subprocess: {}', '终止子进程时出错：{}'),
    ('Task cancelled', '任务被取消'),
    ('[{}] Stop request received...', '[{}] 收到停止请求...'),
    # ===== 主工作区（UI_workline） =====
    ('Data Selection:', '数据选择：'),
    ('Load Data', '加载数据'),
    ('Exporting selected data types...', '正在导出选中数据类型...'),
    ('Artifact Removal:', '伪迹去除：'),
    ('+ Add Data', '+ 添加数据'),
    ('Initializing Phy data...', '正在初始化 Phy 数据...'),
    ('Writing NWB file...', '正在写入 NWB 文件...'),
    ('Sorting Mode:', '分类模式：'),
    ('Independent', '独立'),
    ('Merged', '合并'),
    ('Export Completed', '导出完成'),
    ('Cannot find conda command or Python interpreter:\n{}', '无法找到 conda 命令或 Python 解释器： {}'),
    ('Error during export:\n{}', '导出过程中出错： {}'),
    ('Export task cancelled', '导出任务已取消'),
    ('Spike sorting takes a long time, please be patient', '尖峰分类耗时较长，请耐心等待'),
    ('Data Selection', '数据选择'),
    ('Export failed, return code: {}', '导出失败，返回码：{}'),
    ('Prepare data and open the interactive curation interface', '准备数据并开启交互式修正界面'),
    ('Data Filtering', '数据过滤'),
    ('Project: {}\tPath: {}', '项目名称：{} 路径：{}'),
    ('Parameter Settings', '参数设置'),
    ('Sampling Rate (Hz)', '采样率 (Hz)'),
    ('Electrode Layout', '电极布局'),
    ('Data Precision', '数据精度'),
    ('Data Import', '数据导入'),
    ('Preview', '预览'),
    ('Excluded Channels:', '排除的通道号：'),
    ('Auto Sorting', '自动分类'),
    ('Start Manual Curation', '开始人工矫正'),
    ('Export Selected Data Types', '导出选中数据类型'),
    ('Please select the data folder to analyze', '请选择需要分析的数据文件夹'),
    ('Unknown Project', '未知项目'),
    ('No Projects', '暂无项目'),
    ('No data folder available in the current project', '当前项目中没有可用的数据文件夹'),
    ('Select Project Folder', '选择项目文件夹'),
    ('Error: File not found - {}', '错误: 文件未找到 - {}'),
    ('Error: Invalid JSON format - {}', '错误: JSON格式无效 - {}'),
    ('Error: Cannot read file - {}', '错误: 无法读取文件 - {}'),
    ('Parameter Error', '参数错误'),
    ('Please check whether the sampling rate setting is correct:\n{}', '请检查采样率设置是否正确： {}'),
    ('Cleaned up unfinished files: {}', '已清理未完成文件：{}'),
    ('Failed to clean up unfinished files: {}', '清理未完成文件失败：{}'),
    ('Requesting cancellation of data conversion...', '正在请求取消数据转换...'),
    ('Starting data conversion...', '开始数据转换...'),
    ('Read {} sub-projects from DATA_information.txt', '从 DATA_information.txt 读取到 {} 个子项目'),
    ('DATA_information.txt not found, falling back to current src_data_path', '未找到 DATA_information.txt，回退到使用当前 src_data_path'),
    ('Data conversion cancelled', '数据转换已取消'),
    ('[SKIP] .dat already exists, skipping conversion: {}', '[SKIP] dat 已存在，跳过转换：{}'),
    ('Raw data path does not exist, skipped: {} (label={})', '原始数据路径不存在，跳过：{} (label={})'),
    ('Processing: {}, please wait patiently...', '正在处理：{}，请耐心等待...'),
    ('Starting conversion: {}', '开始转换：{}'),
    ('Data conversion completed, elapsed {} seconds', '数据转换完成，耗时 {} 秒'),
    ('Data conversion error: {}', '数据转换出错：{}'),
    ('{}min {}s', '{}分{}秒'),
    ('{}s', '{}秒'),
    ('Data import successful! Total: {}', '数据导入成功！共计{}'),
    ('Data Conversion Completed', '数据转换完成'),
    ('Data conversion has been cancelled.', '数据转换已被取消。'),
    ('Error during data conversion: {}', '数据转换过程中发生错误：{}'),
    ('Terminate data conversion?\nUnfinished sub-projects will be cleaned up.', '确定要终止数据转换吗？ 当前未完成的子项目将被清理。'),
    ('Processing Data...', '数据处理中...'),
    ('Import Completed', '导入完成'),
    ('Data already imported, no need to import again!', '数据已导入，无需重新导入！'),
    ('Please check whether the sampling rate setting on the "Raw Data" page is correct:\n{}', '请检查“原始数据”页面中的采样率设置是否正确： {}'),
    ('Path does not exist: {}. Please import data first!', '路径不存在：{}，请先进行数据导入！'),
    ('Probe config file not found: {}. Please check the probe file setting on the "Raw Data" page', '找不到探针配置文件：{}，请检查“原始数据”页面中的探针文件设置'),
    ('Failed to load probe config: {}. The file may be corrupted. Please re-import data on the "Raw Data" page!', '加载探针配置失败：{}，该文件可能损坏，请重新在“原始数据”界面中进行数据导入！'),
    ('Running, please wait...', '程序正在运行中请稍候...'),
    ('Data preview failed: {}', '数据预览失败：{}'),
    ('Failed to get file list: {}', '获取文件列表失败: {}'),
    ('Batch Channel Selection:', '批量通道选择：'),
    ('Select All', '全选'),
    ('Clear', '清除'),
    ('Sort Order {}: ', '分类顺序 {}: '),
    ('Remove', '移除'),
    ('Data {}: ', '数据 {}: '),
    ('Time Range:', '时间范围:'),
    ('Pre Duration', '前置时长'),
    ('μs (pre)', 'μs (前)'),
    ('Post Duration', '后置时长'),
    ('μs (post)', 'μs (后)'),
    ('Please check whether the parameter settings on the "Raw Data" page are correct:\n{}', '请检查“原始数据”页面中参数设置是否正确： {}'),
    ('  • {}: raw directory does not exist', '  • {}：raw 目录不存在'),
    ('  • {}: no .dat data files under raw directory', '  • {}：raw 目录下没有 .dat 数据文件'),
    ('  • {}: UI selected [{}], but actual data format is [{}]', '  • {}：UI 选择了 [{}]，但实际数据格式为 [{}]'),
    ('  • {}: probe config file not found', '  • {}：找不到探针配置文件'),
    ('Data Format Mismatch', '数据格式不匹配'),
    ('Skipping Invalid Data', '跳过无效数据'),
    ('Starting Phy manual curation interface...', '正在启动 Phy 人工矫正界面...'),
    ('Please run spike sorting first!', '请先进行尖峰分类！'),
    ('Phy started: {}', 'Phy 已启动：{}'),
    ('[ERROR] Failed to start Phy: {}', '[ERROR] 启动 Phy 失败：{}'),
    ('The curation interface will open shortly, please wait!', '即将生成矫正界面，请稍等！'),
    ('Cannot find export script: {}', '无法找到导出脚本：{}'),
    ('Manual curation data is being exported, please wait...', '人工矫正数据正在导出中，请等待完成...'),
    ('Exporting Selected Data', '导出选中数据中'),
    ('Preparing manual curation export task...', '正在准备人工矫正导出任务...'),
    ('Export Completed!', '导出完成！'),
    ('Terminate export?\nUnsaved export progress will be lost.', '确定要终止导出吗？ 未保存的导出进度将丢失。'),
    ('Starting export task...', '正在启动导出任务...'),
    ('Current Project:', '当前项目:'),
    ('Do you want to continue?', '是否继续？'),
    # ===== 尖峰分类（run_sorting_cli / sorting_data_core） =====
    ('Processing {} sub-experiments in parallel...', '正在并行处理 {} 个子实验...'),
    ('Overall Progress', '总进度'),
    ('Initializing', '初始化'),
    ('Starting Kilosort...', '正在启动 Kilosort...'),
    ('Cannot find conda command or Python interpreter.\nPlease make sure Anaconda/Miniconda is installed and added to the system PATH.\nError details: {}', '无法找到 conda 命令或 Python 解释器。 请确保已安装 Anaconda/Miniconda 并添加到系统 PATH。 错误详情：{}'),
    ('Kilosort is running...', 'Kilosort 正在运行中...'),
    ('Error waiting for subprocess to exit: {}', '等待子进程退出时出错: {}'),
    ('Kilosort Terminated', 'Kilosort 已终止'),
    ('Task Terminated', '任务已终止'),
    ('Kilosort Execution Completed', 'Kilosort 执行完成'),
    ('Kilosort execution failed, return code: {}', 'Kilosort 执行失败，返回码: {}'),
    ('Cannot find sorting script: {}', '无法找到排序脚本：{}'),
    ('Kilosort is running, please wait for completion...', 'Kilosort 正在运行中，请等待完成...'),
    ('Failed to initialize Kilosort:\n{}', '初始化 Kilosort 失败： {}'),
    ('Preparing data...', '数据准备中...'),
    ('Spike Sorting in Progress', '尖峰分类中'),
    ('Failed to start Kilosort thread:\n{}', '无法启动 Kilosort 线程： {}'),
    ('Terminate Kilosort?\nUnsaved progress will be lost.', '确定要终止 Kilosort 吗？ 未保存的进度将丢失。'),
    ('Terminating Kilosort, please wait...', '正在终止 Kilosort，请稍候...'),
    ('Kilosort Execution Completed!', 'Kilosort 执行完成！'),
    ('Spike sorting algorithm completed successfully! Total: {}', '尖峰分类算法运行成功！，共计{}'),
    ('Processing: {}, please wait patiently... ({}%)', '正在处理：{}，请耐心等待... ({}%)'),
    ('Terminated', '已终止'),
    ('Kilosort has been terminated.', 'Kilosort 已被终止。'),
    ('Sorting failed (return code: {})', '分类失败（返回码：{}）'),
    ('⏱ Elapsed 00min00s', '⏱ 已运行 00分00秒'),
    ('⏱ Elapsed {}min{}s', '⏱ 已运行 {}分{}秒'),
    ('Task Complete', '任务已完成'),
    ('All sub-experiments failed sorting: {}', '所有子实验排序失败: {}'),
    ('raw directory does not exist: {}', 'raw 目录不存在: {}'),
    ('no .dat data files under raw directory: {}', 'raw 目录下没有 .dat 数据文件: {}'),
    ('All sub-experiments do not meet sorting criteria', '所有子实验均不符合排序条件'),
    ('Done', '完成'),
    ('Post-processing', '后处理'),
    ("Only good channels", "仅显示 good 通道"),
    ("Unchecked: all channels with units. Checked: only good channels.", "未勾选：显示所有有单元的通道；勾选：仅显示 good 通道"),
    ("No channel is labelled 'good' in this file; showing all {} channels with units.", "本文件没有任何通道被标为 good，已显示全部 {} 个有单元的通道。"),
    ("Showing only good channels: {} of {} channels with units.", "仅显示 good 通道：{} / {} 个有单元的通道。"),
    ("Showing all {} channels with units ({} good).", "显示全部 {} 个有单元的通道（其中 {} 个 good）。"),
    ('Clustering', '聚类'),
    ('Spike Detection', 'spike检测'),
    ('Preprocessing', '预处理'),
    ('Enter Manual Curation', '进入人工矫正'),
    ('Operation failed', '操作失败'),
    ('Spike sorting algorithm ran successfully!\nYou can now enter the manual curation interface for calibration.', '尖峰分类算法运行成功！ 您可以立即进入人工矫正界面进行校准。'),
    # ===== 数据可视化（UI_postprocessing / STTC 进度） =====
    ('Hierarchical clustering bin size (s)', '层次聚类算法时间箱大小(s)'),
    ('{} channels selected | Avg duration per channel: {}s | Max duration per channel: {}s', '已选择 {} 个通道 | 单个通道平均时长: {}s | 单个通道最大时长: {}s'),
    ('{} channels selected', '已选择 {} 个通道'),
    ('Missing required library: {}', '缺少必要的库: {}'),
    ('Analysis bin size must be greater than 0.', '分析时间窗大小必须大于0。'),
    ('Please enter valid numeric parameters (statistics start and end time).', '请输入有效的数字参数（统计起始时间和结束时间）。'),
    ('Statistics end time ({}s) must be greater than statistics start time ({}s).', '统计结束时间({}s)必须大于统计起始时间({}s)。'),
    ('Bin size must be greater than 0.', '时间窗大小必须大于0。'),
    ('Please enter a valid bin size (s).', '请输入有效的时间窗大小（s）。'),
    ('Please enter valid neuron indices (e.g. 1-1, 2-3).', '请输入有效的神经元索引（如1-1, 2-3）。'),
    ('Neuron {} is not in the selected channel list.', '神经元 {} 不在选中通道列表中。'),
    ('Neuron {} is out of valid range.', '神经元 {} 超出有效范围。'),
    ('Format Error', '格式错误'),
    ('Cannot parse neuron format: {}. Please use format like 1-1.', '无法解析神经元格式: {}。请使用格式如 1-1。'),
    ('Invalid neuron format: {}. Please use format like 1-1.', '无效的神经元格式: {}。请使用格式如 1-1。'),
    ('No neurons selected.', '未选择任何神经元。'),
    ('Selected neuron {} is not in the enabled channels. Please select these channels in the grid first.', '所选神经元 {} 不在已启用的通道中。请先在网格中选择这些通道。'),
    ('Time bin size must be greater than 0.', '时间箱大小必须大于0。'),
    ('Please enter a valid time bin size (s).', '请输入有效的时间箱大小（s）。'),
    ('Data Visualization', '数据可视化界面'),
    ('Please enter neuron index (format like 1-1).', '请输入神经元序号（格式如1-1）。'),
    ('Invalid neuron index format, please use format like 1-1.', '神经元序号格式错误，请使用格式如1-1。'),
    ('Channel Not Selected', '通道未选择'),
    ('Channel {} is not in the selected channel list. Please select this channel in the grid on the right first.', '通道 {} 不在已选中的通道列表中。请先在右侧方格矩阵中选择该通道。'),
    ('Please enter valid numeric parameters.', '请输入有效的数字参数。'),
    ('Plot end time ({}s) must be greater than plot start time ({}s).', '绘图终止时间({}s)必须大于绘图起始时间({}s)。'),
    ('Parameter Mismatch', '参数不一致'),
    ('Plot time range / single bin size = {}s / {}s = {}\ndoes not match the number of bins {}.\n\nRecalculate the end time using end time = {}s?', '绘图时间范围 / 单个时间窗大小 = {}s / {}s = {} 与时间窗个数 {} 不一致。 是否使用 终止时间={}s 重新计算终止时间？'),
    ('Duration Exceeds Selected Channel Data Range', '时长超出选中通道数据范围'),
    ('The end time you entered, {}s, exceeds the longest spike time {}s of the selected channels.\nThe end time will be automatically adjusted to the longest spike time of the selected channels.\n\nContinue?', '您输入的终止时间 {}s 超过了选中通道的最长 spike 时间 {}s。 将自动调整终止时间为选中通道的最长 spike 时间。 是否继续？'),
    ('Switching...', '切换中...'),
    ('Switching... {}%', '切换中... {}%'),
    ('Select Chart Type', '选择画图类型'),
    ('Neuron index (format like 1-1)', '神经元序号(格式如1-1)'),
    ('Reading NWB file...', '开始读取NWB文件...'),
    ('Too many channels ({}), randomly selecting {} for computation...', '通道数过多({})，随机选择{}个进行计算...'),
    ('Computing STTC correlation matrix ({}x{})...', '开始计算STTC相关性矩阵 ({}x{})...'),
    ('Computing STTC: {}% ({}/{}, {}/{})', '计算STTC: {}% ({}/{}, {}/{})'),
    ('STTC computation completed!', 'STTC计算完成!'),
    ('Error computing STTC: {}', '计算STTC时出错: {}'),
    ('Loading channels...', '正在加载通道...'),
    ('Pearson', '皮尔逊'),
    ('Computing {} correlation matrix...', '正在计算{}相关性矩阵...'),
    ('Cannot compute {} correlation matrix', '无法计算{}相关性矩阵'),
    ('Computing network metrics...', '正在计算网络指标...'),
    ('Plotting...', '正在绘制图形...'),
    ('Drawing correlation links... {} drawn', '正在绘制相关性连线... {} 条已绘制'),
    ('Plotting completed!', '绘图完成！'),
    ('[INFO] Progress: {}% ({}/{})', '[INFO] 进度：{}% ({}/{})'),
    # ===== 图表描述与参数占位符 =====
    ('Raster plot shows spike events of each neuron as a dot matrix, where each row is a neuron and each vertical line is a spike event.', 'Raster图以点阵形式展示每个神经元的spike事件，每行代表一个神经元，纵线代表一次放电事件。'),
    ('Count and compare the mean firing rates (Hz) of selected neurons within the specified time range. Parameters: statistics start time (ms), statistics end time (ms).', '统计并对比各选中神经元在指定时间范围内的平均放电频率（Hz）。参数：统计起始时间（ms）、统计结束时间（ms）。'),
    ('Show the statistical features of the spike train time distribution of each neuron.', '展示各神经元spike序列时间分布的统计特征。'),
    ('Compute and visualize the Pearson correlation coefficient matrix between all selected neuron pairs. Parameter: bin size (ms) for spike firing rate statistics.', '计算并可视化所有选中神经元对之间的皮尔逊相关系数矩阵。参数：统计spike发放率时间窗大小（ms）。'),
    ('Analyze the temporal relationship between two neurons, revealing the delay pattern of their coordinated firing. Parameters: neuron 1 (format like 1-1), neuron 2 (format like 2-3).', '分析两个神经元之间的时间关系，揭示它们协同放电的延迟模式。参数：神经元1（格式如1-1）、神经元2（格式如2-3）。'),
    ("Show the dynamics of each neuron's firing rate over time.", '以时间轴展示各神经元发放率随时间的动态变化。'),
    ('Use hierarchical clustering to analyze the similarity of neuronal activity patterns, showing functional grouping relationships between neurons via a dendrogram.', '使用层次聚类方法分析神经元的活动模式相似性，通过树状图展示神经元之间的功能分组关系。'),
    ('Comprehensively show the distribution features of neuron firing rates, including histogram, cumulative distribution, box plot and summary statistics.', '综合展示神经元发放率的分布特征，包括直方图、累积分布、箱线图和统计摘要。'),
    ('Analyze the interspike interval (ISI) between adjacent spikes, revealing the regular firing patterns of neurons.', '分析相邻spike之间的时间间隔（ISI），揭示神经元的规律性放电模式。'),
    ('Spike Time Tiling Coefficient (STTC) quantifies the functional connection strength between neuron pairs.', '时间同步spike相关系数（STTC）量化神经元对之间的功能连接强度。'),
    ('Show the time-bin distribution pattern of neuronal population activity as a heatmap. Parameters: number of bins, single bin size (ms), plot start time (ms), plot end time (ms).', '以热力图形式展示神经元活动的时间窗分布模式。参数：时间窗个数、单个时间窗大小（毫秒）、绘图起始时间（毫秒）、绘图终止时间（毫秒）。'),
    ('Number of bins', '时间窗个数'),
    ('Single bin size (ms)', '单个时间窗大小(ms)'),
    ('Single bin size (s)', '单个时间窗大小(s)'),
    ('Plot start time (ms)', '绘图起始时间(ms)'),
    ('Plot start time (s)', '绘图起始时间(s)'),
    ('Plot end time (ms)', '绘图终止时间(ms)'),
    ('Plot end time (s)', '绘图终止时间(s)'),
    ('Statistics start time (s)', '统计起始时间(s)'),
    ('Statistics end time (s)', '统计结束时间(s)'),
    ('Bin size (s) for spike firing rate statistics', '统计spike发放率时间窗大小(s)'),
    ('Neuron 1 (format like 1-1)', '神经元1(格式如1-1)'),
    ('Neuron 2 (format like 2-3)', '神经元2(格式如2-3)'),
    ('Select neurons (format like 1-1, 4-3, 5-5, separated by commas)', '选择神经元(格式如1-1、4-3、5-5，用顿号或逗号分隔)'),
    ('Average spike frequency', '平均放电频率'),
    ('Statistical distribution analysis', '统计分布特征分析'),
    # Kilosort 高级参数面板
    ('Advanced (Kilosort)', '高级参数（Kilosort）'),
    ('MEA-optimized', '已按 MEA 优化'),
    ('Global', '全局生效'),
    ('Reset', '恢复默认'),
    ('Templates & Drift', '模板与漂移校正'),
    ('Detection & Clustering', '检测与聚类'),
    ('Postprocessing & Range', '后处理与范围'),
    ('Auto-derived (read-only)', '自动推导（只读）'),
    ('Common average reference', '公共平均参考'),
    ('Enable CAR', '启用 CAR'),
    ('Enable', '启用'),
    ('High-pass cutoff (Hz)', '高通滤波截止 (Hz)'),
    ('Whitening range (channels)', '白化范围 (通道数)'),
    ('Avoids over-whitening across all channels', '避免全局过度白化'),
    ('Artifact threshold (optional)', '伪迹阈值 (可选)'),
    ('Empty = disabled', '留空 = 不启用'),
    ('Set when stimulation artifacts are present, e.g. 50', '有刺激伪迹时设置，如 50'),
    ('Template length (samples, must be odd)', '模板长度 (采样点，需为奇数)'),
    ('Drift correction blocks (0 = off)', '漂移校正块数 (0 = 关闭)'),
    ('Min template spacing (μm)', '最小模板间距 (μm)'),
    ('Min horizontal spacing (μm)', '横向最小间距 (μm)'),
    ('Min template size (μm)', '最小模板尺寸 (μm)'),
    ('Universal threshold', '通用检测阈值'),
    ('Learned threshold', '学习检测阈值'),
    ('Nearest channels', '邻近通道数'),
    ('Nearest templates', '邻近模板数'),
    ('Principal components', '主成分数'),
    ('Templates from data', '从数据学习模板'),
    ('Duplicate spike window (ms)', '重复尖峰剔除窗口 (ms)'),
    ('ACG contamination threshold', 'ACG 污染阈值'),
    ('CCG contamination threshold', 'CCG 污染阈值'),
    ('Start time (s)', '起始时间 (s)'),
    ('End time (s)', '结束时间 (s)'),
    ('inf = end of recording', 'inf = 到数据末尾'),
    ('Channel count', '通道数'),
    ('Sampling rate', '采样率'),
    ('Batch size', '批大小'),
    ('From probe file', '由探针文件决定'),
    ('= sampling rate from Data Source page', '= 原始数据页设置的采样率'),
    ('~2 s of data per batch (auto)', '≈ 2 秒数据/批（自动）'),
    # ===== 2026-12-01 补收（EN 模式中文残留全面修复）=====
    ('Unsupported data format: {}', '不支持的数据格式：{}'),
    ('Last output:', '最后输出:'),
    ('Export Failed', '导出失败'),
    ('Click to collapse', '点击折叠'),
    ('Click to expand', '点击展开'),
    ('Excludes 36 stimulation electrodes by default for BGI format (every 3rd row × every 3rd column); enter none to keep all; or enter a custom channel list', 'BGI 格式默认排除 36 个刺激电极（每3行×每3列）；填 none 保留全部；或填自定义通道列表'),
    ('Detected that all sub-projects do not meet sorting criteria:', '检测到所有子项目均不符合排序条件：'),
    ('Please select the correct data format on the "Raw Data" page and re-import.', '请在「原始数据」页面选择正确的数据格式后重新导入。'),
    ('The following sub-projects do not meet sorting criteria and will be skipped:', '以下子项目不符合排序条件，将被跳过：'),
    ('Continue sorting {}?', '继续对 {} 进行排序。'),
    ('Cannot read path contents: {}', '无法读取路径内容：{}'),
    ('The selected folder does not contain valid raw data (must contain a Raw subfolder, .h5 or .brw files). Please select again.', '所选文件夹不包含有效的原始数据（需包含 Raw 子文件夹、.h5 或 .brw 文件），请重新选择。'),
    ('Max channel distance (μm)', '通道最大距离 (μm)'),
    ('Kilosort default 32 targets Neuropixels; ~125 recommended for 100 μm MEA', 'Kilosort 默认 32 针对 Neuropixels，100 μm MEA 建议 125 左右'),
    ('Number of x-direction cluster centers', 'x方向聚类中心数'),
    ('For 2D arrays set to the number of array columns: BGI 16 / MaxWell 32 / MCS 8; empty = auto-estimated', '2D 阵列设为阵列列数：BGI 16 / MaxWell 32 / MCS 8；留空 = 自动估计'),
    ('Empty = auto-estimated', '留空 = 自动估计'),
    ('Advanced parameter {} must be an integer, current value is “{}”.', '高级参数 {} 需要整数，当前为 “{}”。'),
    ('Advanced parameter {} must be a number, current value is “{}”.', '高级参数 {} 需要数字，当前为 “{}”。'),
    ('Click OK to start applying', '点击 ok 后开始应用'),
    ('Kilosort is extracting neural spike features...', 'Kilosort 正在提取神经脉冲特征...'),
    ('An operation may have problems', '操作可能存在问题'),]

_EN2ZH = {' '.join(en.split()): zh for en, zh in _PAIRS}
_ZH2EN = {' '.join(zh.split()): en for en, zh in _PAIRS}


def _compile_template(template, numeric=False):
    """把包含 {} 占位的模板编译为正则，用于匹配 f-string 求值后的文本。

    numeric=True 时占位只匹配数字（可含 . , : ，如 "300"、"12.5"），
    用于时长类模板；避免贪婪的 (.+?)s 把任何以 s 结尾的普通文本
    （如品牌名 "BoC Systems" ——后改名为 BGI Brainiverse Studio）误判为时长（曾译成 "BoC System秒"）。
    """
    ph = r"([\d.,:]+?)" if numeric else "(.+?)"
    parts = [re.escape(p) for p in template.split("{}")]
    return re.compile(ph.join(parts) if len(parts) > 1 else parts[0])


# 时长/耗时类模板：占位值恒为数字（"300s"→"300秒"、"5min 30s"→"5分30秒"），
# 按数字约束编译，防止误吞普通英文单词或中文日志行。
_NUMERIC_TEMPLATES = {("{}s", "{}秒"), ("{}min {}s", "{}分{}秒"),
                      ("⏱ Elapsed {}min{}s", "⏱ 已运行 {}分{}秒")}


# 带 {} 占位的模板，用于翻译 f-string 求值后的动态文本（按归一化后的 key 编译）
_TEMPLATES_EN = [(en, _compile_template(' '.join(en.split()), (en, zh) in _NUMERIC_TEMPLATES), zh) for en, zh in _PAIRS if "{}" in en]
_TEMPLATES_ZH = [(zh, _compile_template(' '.join(zh.split()), (en, zh) in _NUMERIC_TEMPLATES), en) for en, zh in _PAIRS if "{}" in zh]
# 按字面量长度降序匹配，保证具体模板优先于泛化模板（如 “数据导入成功！共计{}” 优先于 “{}秒”）
_TEMPLATES_EN.sort(key=lambda t: len(t[0].replace("{}", "")), reverse=True)
_TEMPLATES_ZH.sort(key=lambda t: len(t[0].replace("{}", "")), reverse=True)


def _apply_template(template, values):
    parts = template.split("{}")
    out = parts[0]
    for value, tail in zip(values, parts[1:]):
        out += value + tail
    return out


def _match_templates(text, templates):
    """用模板匹配动态文本并按位替换占位值；失败返回 None。"""
    for template, pattern, target in templates:
        m = pattern.fullmatch(text)
        if m and m.groups():
            return _apply_template(target, m.groups())
    return None


class LanguageManager(QObject):
    """全局语言管理器（单例）。"""

    language_changed = Signal(str)
    _instance = None

    def __init__(self):
        super().__init__()
        lang = QSettings("BoC-Lab", "Brainiverse").value("language", ZH)
        self._lang = lang if lang in (ZH, EN) else ZH

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def language(self):
        return self._lang

    def set_language(self, lang):
        if lang not in (ZH, EN) or lang == self._lang:
            return
        self._lang = lang
        QSettings("BoC-Lab", "Brainiverse").setValue("language", lang)
        self.language_changed.emit(lang)


def manager():
    return LanguageManager.instance()


def current_language():
    return manager().language


def tr(text):
    """按当前语言翻译文本；未收录的文本原样返回（保留换行等格式）。"""
    if not isinstance(text, str) or not text:
        return text
    norm = " ".join(text.split())
    if norm in PROTECTED_TERMS:
        return text
    if current_language() == ZH:
        hit = _EN2ZH.get(norm)
        if hit is not None:
            return hit
        hit = _match_templates(norm, _TEMPLATES_EN)
        return hit if hit is not None else text
    hit = _ZH2EN.get(norm)
    if hit is not None:
        return hit
    hit = _match_templates(norm, _TEMPLATES_ZH)
    return hit if hit is not None else text


def _translate_widget(w):
    """翻译单个控件上显示的文字（不改变任何 userData）。"""
    if isinstance(w, QtWidgets.QComboBox):
        for i in range(w.count()):
            w.setItemText(i, tr(w.itemText(i)))
        return
    if isinstance(w, QtWidgets.QAbstractButton):
        t = w.text()
        if t:
            w.setText(tr(t))
    elif isinstance(w, QtWidgets.QLabel):
        t = w.text()
        if t and "<" not in t:  # 跳过富文本/HTML
            w.setText(tr(t))
    elif isinstance(w, QtWidgets.QGroupBox):
        w.setTitle(tr(w.title()))
    if isinstance(w, QtWidgets.QLineEdit):
        ph = w.placeholderText()
        if ph:
            w.setPlaceholderText(tr(ph))
    tt = w.toolTip()
    if tt and "<" not in tt:
        w.setToolTip(tr(tt))


def apply_language(root):
    """递归翻译 root 及其全部子控件。"""
    if root is None:
        return
    if root.windowTitle():
        root.setWindowTitle(tr(root.windowTitle()))
    widgets = [root] + root.findChildren(QtWidgets.QWidget)
    tabs = [w for w in widgets if isinstance(w, QtWidgets.QTabWidget)]
    for tab in tabs:
        for i in range(tab.count()):
            tab.setTabText(i, tr(tab.tabText(i)))
    # 菜单与 QAction（QMenu 是 QWidget 子类，会被 findChildren 覆盖）
    for menu in [w for w in widgets if isinstance(w, QtWidgets.QMenu)]:
        if menu.title():
            menu.setTitle(tr(menu.title()))
        for action in menu.actions():
            t = action.text()
            if t:
                action.setText(tr(t))
    # 表格：表头与单元格文本
    for tbl in [w for w in widgets if isinstance(w, QtWidgets.QTableWidget)]:
        for i in range(tbl.columnCount()):
            it = tbl.horizontalHeaderItem(i)
            if it and it.text():
                it.setText(tr(it.text()))
        for i in range(tbl.rowCount()):
            it = tbl.verticalHeaderItem(i)
            if it and it.text():
                it.setText(tr(it.text()))
        for r in range(tbl.rowCount()):
            for c in range(tbl.columnCount()):
                it = tbl.item(r, c)
                if it and it.text():
                    it.setText(tr(it.text()))
    for w in widgets:
        _translate_widget(w)


def apply_to_top_level_windows():
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    for w in app.topLevelWidgets():
        if w.isVisible():
            apply_language(w)


class _I18nEventFilter(QObject):
    """窗口每次显示时自动套用当前语言。

    每次都重译而非仅首次：窗口隐藏期间语言可能被切换
    （language_changed 只重译可见窗口），重新显示时必须按新语言重译。
    tr() 两方向各自单向查词典，重复应用严格幂等，
    代价仅为一次毫秒级控件树扫描。
    """

    def eventFilter(self, obj, event):
        if (event.type() == QEvent.Type.Show
                and isinstance(obj, QtWidgets.QWidget) and obj.isWindow()):
            apply_language(obj)
        return False


def install(app):
    """在 QApplication 上安装语言支持；语言切换时重译所有可见窗口。"""
    mgr = manager()
    filt = _I18nEventFilter()
    app.installEventFilter(filt)
    mgr.language_changed.connect(lambda _lang: apply_to_top_level_windows())
    app._i18n_filter = filt  # 防止被垃圾回收
    return filt


class SettingsDialog(QtWidgets.QDialog):
    """设置对话框：目前包含界面语言切换。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("设置"))
        self.setMinimumSize(360, 250)
        self.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            QtCore.Qt.WindowType.Dialog |
            QtCore.Qt.WindowType.FramelessWindowHint |
            QtCore.Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)

        # 主布局
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 顶部标题栏
        header = QtWidgets.QWidget()
        header.setFixedHeight(60)
        header.setStyleSheet("background-color: #f7fafc; border-top-left-radius: 16px; border-top-right-radius: 16px;")
        header_layout = QtWidgets.QHBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)

        title_label = QtWidgets.QLabel(tr("设置"))
        title_label.setStyleSheet("font-size: 10pt; font-weight: 500; color: #1a2035; background: transparent;")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        close_btn = QtWidgets.QPushButton("×")
        close_btn.setFixedSize(32, 32)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                color: #718096;
                font-size: 18pt;
                border-radius: 16px;
            }
            QPushButton:hover {
                background-color: #e2e8f0;
                color: #4a5568;
            }
        """)
        close_btn.clicked.connect(self.close)
        header_layout.addWidget(close_btn)
        main_layout.addWidget(header)

        # 内容区域
        content = QtWidgets.QWidget()
        content.setStyleSheet("background-color: #ffffff; border-bottom-left-radius: 16px; border-bottom-right-radius: 16px;")
        content_layout = QtWidgets.QVBoxLayout(content)
        content_layout.setContentsMargins(32, 24, 32, 24)
        content_layout.setSpacing(12)

        lang_label = QtWidgets.QLabel(tr("语言"))
        lang_label.setStyleSheet("font-size: 10pt; font-weight: 500; color: #374151; background: transparent;")
        content_layout.addWidget(lang_label)

        self.lang_combo = QtWidgets.QComboBox()
        self.lang_combo.addItem("中文", ZH)
        self.lang_combo.addItem("English", EN)
        self.lang_combo.setCurrentIndex(0 if current_language() == ZH else 1)
        self.lang_combo.setFixedHeight(40)
        from util.resource_path import pic_path
        _arrow_pic = pic_path("下拉箭头.png").replace("\\", "/")
        self.lang_combo.setStyleSheet("""
            QComboBox {
                padding: 0 12px;
                border: 1px solid #e5e7eb;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover {
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus {
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: url("@ARROW@");
                border: none;
                width: 16px;
                height: 16px;
                margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #e5e7eb;
                background-color: #ffffff;
                selection-background-color: #e0f7f4;
                selection-color: #0d9484;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 8px 12px;
                min-height: 30px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #e0f7f4;
                color: #0d9484;
            }
        """.replace("@ARROW@", _arrow_pic))
        content_layout.addWidget(self.lang_combo)

        content_layout.addSpacing(8)

        # 按钮行
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(12)

        self.cancel_btn = QtWidgets.QPushButton(tr("取消"))
        self.cancel_btn.setFixedHeight(40)
        self.cancel_btn.setStyleSheet("""
            QPushButton {
                background-color: #ffffff;
                color: #4a5568;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                font-size: 11pt;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #f7fafc; }
            QPushButton:pressed { background-color: #edf2f7; }
        """)
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn, stretch=1)

        self.ok_btn = QtWidgets.QPushButton(tr("确定"))
        self.ok_btn.setFixedHeight(40)
        self.ok_btn.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                color: #ffffff;
                border: none;
                border-radius: 8px;
                font-size: 11pt;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #14b8a6; }
            QPushButton:pressed { background-color: #0d9488; }
        """)
        self.ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.ok_btn, stretch=1)

        content_layout.addLayout(btn_row)
        main_layout.addWidget(content)

        self.setStyleSheet("QDialog { background-color: #ffffff; border-radius: 16px; }")

    def accept(self):
        manager().set_language(self.lang_combo.currentData())
        super().accept()
