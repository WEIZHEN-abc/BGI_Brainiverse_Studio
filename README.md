<p align="center">
  <img src="docs/images/logo.png" alt="华大智惠脑 · BGI Brainiverse Studio" width="460">
</p>

# BGI Brainiverse Studio

[简体中文](README.md) | [English](README.en.md)

**面向多通道细胞外电生理（MEA）记录的离线分析桌面软件** —— 在同一个图形界面中完成数据转换、可视化、尖峰分类、人工矫正与后处理。

BGI Brainiverse Studio（开发代号 *brainiverse*）是一款独立、跨平台（Windows / Linux）的工具，面向多电极阵列及其他高通道数记录，支持 BGI、3Brain BioCAM、Multi Channel Systems（MCS）与 Maxwell 平台采集的视网膜 / 神经组织数据，将其从厂商原始文件处理为经过整理、可分析的 spike train。

本中文版为维护主版本；如与英文译文有出入，以中文版为准。

BGI Brainiverse Studio 由 **华大集团（BGI Group）旗下华大智惠脑团队（Brain-on-Chip team）** 开发，以 GNU 通用公共许可证第 3 版（GPL-3.0）开源发布。

项目官网：<https://brainiverse.genomics.cn/>

## 1. 简介

| 标签页 | 功能 |
|---|---|
| 1 · 原始数据（数据转换） | BGI `.dat`（256 通道）、3Brain BioCAM `.brw`、MCS、Maxwell → 统一的 `combined_*.dat` + 探针几何 JSON |
| 2 · 数据预览 | 原始波形浏览、通道选择与质量检查 |
| 3 · 尖峰分类 | Kilosort 4（CPU 或 GPU），支持分块参数设置、批处理与可选的 Slurm 提交 |
| 4 · 人工矫正 | 一键对 Kilosort 输出启动 Phy |
| 5 · 数据可视化（后处理） | 基于 spikeinterface 的分析、Elephant 绘图（放电率、ISI、CCG、STTC、ASSET 等）、NWB 导出、通道质量过滤 |

其他特性：

- **两种工作方式** —— 交互式图形界面（创建新项目 / 打开已有项目），以及由配置文件驱动的批处理模式，可提交至 Slurm 集群。
- **中英双语界面** —— 运行时可切换。
- **独立打包发行** —— PyInstaller *onedir* 安装包内嵌 Python 运行时，终端用户无需安装任何环境。

有两部分流程*不*打进安装包，而是在各自独立的 conda 环境中以子进程方式调用：Kilosort 4 尖峰分类、Phy 人工矫正与 NWB 导出（见 2.1 节）。

## 2. 环境配置

### 2.1 创建三个工作流环境

尖峰分类、人工矫正与 NWB 导出均在各自独立的 conda 环境中以子进程方式执行，程序按环境名称查找。完整工作流需要在运行机器上准备以下三个环境：

| 功能 | Conda 环境 |
|---|---|
| 尖峰分类（Kilosort 4） | `kilosort` |
| 人工矫正（Phy） | `phy2` |
| NWB 导出（neuroconv） | `neuroconv` |

```bash
# 尖峰分类
conda create -n kilosort python=3.10 -y && conda activate kilosort
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install kilosort==4.1.7 numpy scipy matplotlib natsort tqdm psutil
pip install spikeinterface==0.104.8 probeinterface

# 人工矫正
conda create -n phy2 python=3.10 -y && conda activate phy2
pip install phy==2.0b6 PyQt5 PyQt6 numpy scipy matplotlib

# NWB 导出
conda create -n neuroconv python=3.10 -y && conda activate neuroconv
pip install neuroconv==0.9.3 pynwb==4.0.0 spikeinterface==0.104.8 probeinterface neo==0.14.5
pip install numpy scipy pandas h5py zarr tqdm psutil
```

没有 NVIDIA GPU 时改用 CPU 版 PyTorch（`--index-url https://download.pytorch.org/whl/cpu`）；尖峰分类仍可运行，但耗时显著增加。三个环境合计约占 16 GB 磁盘空间。

程序自身的 GUI 依赖已内嵌在发行包中，仅在重新打包时才需要（2.2 节）。锁定版本、功能与依赖对照表及推荐硬件见 **[docs/zh/environment-setup.md](docs/zh/environment-setup.md)**。

**厂商压缩库（专有，不随软件分发）。** Maxwell（`.h5`）与 MCS 转换器需要厂商的 HDF5 压缩滤波器。对于 Maxwell 数据，`spikeinterface` 可在运行时获取（`auto_install_maxwell_hdf5_compression_plugin()`），转换器会优先尝试这种方式；否则请将厂商提供的 `compression.dll` / `libcompression.so` / `libcompression.dylib` 放到 `util/maxwell_plugins/<Windows|Linux|MacOS>/` 目录下。这些二进制文件不在本仓库及安装包内，须按厂商许可自行获取。该目录已在 `.gitignore` 中——切勿提交。

### 2.2 构建独立安装包（`.spec`）

构建需要单独的环境：PyInstaller 只会冻结其所在环境中已安装的包，因此 GUI 依赖栈必须与它安装在同一个环境里。请用 Python 3.10 以及发行版测试所用的锁定版本创建该环境：

```bash
conda create -n boc-build python=3.10 -y
conda activate boc-build
pip install pyinstaller==6.21.0 \
    numpy==2.2.6 scipy==1.15.3 h5py==3.16.0 PySide6==6.11.1 \
    spikeinterface==0.104.8 probeinterface==0.3.2 neo==0.14.5 \
    quantities==0.16.4 elephant==1.2.1 pynwb==4.0.0 hdmf==6.1.0
```

然后按平台选择对应的 spec 文件构建：

| 平台 | Spec 文件 |
|---|---|
| Windows | `brainiverse.spec` |
| Linux | `brainiverse_linux.spec` |

```bash
python -m PyInstaller --noconfirm --clean \
    --distpath dist --workpath build brainiverse.spec        # Windows
python -m PyInstaller --noconfirm --clean \
    --distpath dist --workpath build brainiverse_linux.spec  # Linux
```

产物为 *onedir* 目录 `dist/brainiverse/`（约 470 MB、约 2600 个文件）：onedir 方式让 Qt 及其他共享库保持可替换（满足 LGPL 的要求），并且比单文件模式启动更快。

构建环境有意只保留上述依赖栈：三个外部 conda 环境**不会**被冻结进安装包——打包后的程序在目标机器上仍会调用 `kilosort` / `phy2` / `neuroconv`，因此目标机器上同样需要按 2.1 节安装。两个 spec 均以 `SPECPATH` 相对定位资源；仅 docstring 中的构建命令是示例路径，请按本机情况替换。

## 3. 使用说明

两种模式的流程一致：**转换 →（预览）→ 分类 → 矫正 → 可视化**。
完整的分步说明（菜单名称、参数含义、配置模板）见 **[docs/zh/user-manual.md](docs/zh/user-manual.md)**；PDF 版随二进制发行包提供。

### 3.1 图形界面模式 —— 交互操作

启动程序后，**创建新项目**（项目名称、原始数据路径、输出文件夹路径）或**打开已有项目**（包含 `DATA_information.txt` 的项目文件夹）。随后从左到右依次完成五个标签页：

1. **原始数据（数据转换）** —— 选择采样率、电极布局与数据类型（例如 BGI：20000 Hz、`BGI_16x16_100um`、`float32`），然后点击 *数据导入*。
2. **数据预览** —— 可选的波形检查：热力图 / 折线图模式、原始数据 / 带通滤波 / 去共模噪声 / 全部四种数据源、通道网格与时间滑块。
3. **尖峰分类** —— 排除坏通道、可选地去除刺激伪迹（前置 / 后置置零时间窗）、选择独立或合并模式、按需调整按 MEA 优化的 Kilosort 参数，然后点击 *自动分类*。
4. **人工矫正** —— 启动 Phy，在 Phy 中完成矫正并**在 Phy 内保存**，再勾选 `good` / `mua` / `noise` / `unsorted` 并导出选中数据类型为 NWB。
5. **数据可视化** —— 加载 NWB 文件，在电极网格上选择 `good` 单元并绘图：光栅图、放电率柱状 / 折线图、成对相关性、互相关直方图、层次聚类、放电率分布、ISI、STTC、群体活动热图。

### 3.2 批处理模式 —— 一次处理多个项目

批处理窗口通过纯文本配置文件驱动相同流程，可在本地或 Slurm 集群运行。填入各配置文件的路径并点击对应按钮：

| 步骤 | 任务 | 配置文件 | 是否必需 |
|---|---|---|---|
| 1 | 数据切片 | `clip_order.txt` | 可选 |
| 2 | 数据转换 | `conversion_order.txt` | 必需 |
| 3 | 伪迹去除 | `artifact_removal.txt` | 可选 |
| 4 | 尖峰分类 | `kilosort_order.txt` | 必需 |

配置模板位于 [`util/batch_txt/`](util/batch_txt/)：每个文件由全局参数头和 `@BEGIN` / `@END` 任务块组成，一个文件即可描述整批实验。需要集群运行时，取消 `@SCHEDULER=SLURM` 的注释，并设置分区、GPU 类型、CPU / 内存 / 时长上限与 `@CONDA_ENV`；每条任务会成为一个独立的 array job。右侧监控面板按任务显示状态、进度、已用时间与作业 ID，支持查看日志与全部终止。

批处理到尖峰分类为止——后续的人工矫正、NWB 导出与绘图请在图形界面中打开生成的项目文件夹继续完成。

## 作者

BGI Brainiverse Studio 由深圳华大灵枢科技有限公司（Shenzhen BGI Lingshu Technology Co., Ltd.，华大集团旗下公司）华大智惠脑团队（Brain-on-Chip team）开发与维护：

- 卫桢（Zhen Wei）
- 孙健腾（Jianteng Sun）
- 代民（Min Dai）

本软件服务于团队 256 通道类脑器官 / MEA 采集与分析流程；更多信息见项目官网 <https://brainiverse.genomics.cn/>。

GPL-3.0 许可不授予使用 BGI 名称、华大智惠脑名称或项目 logo 的任何权利，上述标识仍为华大集团的商标。欢迎 fork 与衍生作品，但它们与本团队或华大集团不属于关联、赞助或背书关系。

## 许可

本项目以 **GNU 通用公共许可证第 3 版（GPL-3.0）** 发布 —— 见 [LICENSE](LICENSE)。

Copyright (c) 2026 Shenzhen BGI Lingshu Technology Co., Ltd. (BGI Group).

您可以（包括出于商业目的）使用、修改与再分发本软件，前提是衍生作品以相同许可分发，并按 GPL 要求提供完整的对应源码。

第三方组件及其许可：

| 组件 | 许可 |
|---|---|
| PySide6 / Qt | LGPL-3.0（另有 GPL-3.0 / 商业许可可选） |
| spikeinterface, probeinterface | MIT |
| numpy, scipy, h5py | BSD |
| neo, quantities, elephant, pynwb, hdmf | BSD-3-Clause |

整体项目按 GPL-3.0 分发；各第三方组件仍遵循上表所列的自身许可。

Qt 以动态加载的系统库方式使用；*onedir* 打包保持 Qt 共享库可替换，符合 LGPL 的要求。
