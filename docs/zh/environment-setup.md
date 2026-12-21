# 环境配置

[简体中文](environment-setup.md) | [English](../en/environment-setup.md)

打包后的程序（PyInstaller *onedir*）内嵌了 Python 运行时与 GUI 依赖，因此数据导入 / 格式转换、波形查看以及后处理分析模块**无需配置任何环境**。

有三个功能通过**外部 conda 环境**以子进程方式执行：

| 功能 | Conda 环境（默认名称） |
|---|---|
| Kilosort4 尖峰分类 | `kilosort` |
| Phy 人工矫正 | `phy2` |
| NWB 导出 | `neuroconv` |

程序按上述确切名称查找环境（名称在代码中固定），**必须使用这三个名称创建环境**。conda 安装根目录由程序自动探测（`CONDA_HOME` / `_CONDA_ROOT` / `CONDA_EXE` 或常见安装路径）；如安装位置特殊，可通过这些环境变量指定。

---

## 1. 安装 Miniconda（或 Anaconda）

安装 Miniconda（推荐）或 Anaconda，打开终端确认 `conda` 命令可用。若不可用，请把安装目录下的 `Scripts` 文件夹加入系统 `PATH`。

## 2. 创建 `kilosort` 环境

```bash
conda create -n kilosort python=3.10 -y
conda activate kilosort
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install kilosort==4.1.7
pip install numpy scipy matplotlib natsort tqdm psutil
pip install spikeinterface==0.104.8 probeinterface
```

没有 NVIDIA GPU 时，将 PyTorch 安装命令换成 CPU 版本：

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

## 3. 创建 `phy2` 环境

```bash
conda create -n phy2 python=3.10 -y
conda activate phy2
pip install phy==2.0b6 PyQt5 PyQt6 numpy scipy matplotlib
```

## 4. 创建 `neuroconv` 环境

```bash
conda create -n neuroconv python=3.10 -y
conda activate neuroconv
pip install neuroconv==0.9.3
pip install pynwb==4.0.0 spikeinterface==0.104.8 probeinterface neo==0.14.5
pip install numpy scipy pandas h5py zarr tqdm psutil
```

---

## 功能与依赖对照表

| 功能 | 是否需要额外环境 |
|---|---|
| 图形界面、数据导入 / 格式转换 | 不需要（已内嵌在程序中） |
| 数据可视化、后处理 | 不需要（已内嵌在程序中） |
| Kilosort4 尖峰分类 | `kilosort` |
| Phy 人工矫正 | `phy2` |
| NWB 导出 | `neuroconv` |

## Maxwell / MCS 压缩插件（专有，不随软件分发）

Maxwell（`.h5`）与 MCS 转换器需要厂商的 HDF5 压缩滤波器。它**不在**本仓库中，也**没有**打进二进制发行包：

- **自动** —— 对于 Maxwell 数据，`spikeinterface` 可在运行时获取官方插件（`auto_install_maxwell_hdf5_compression_plugin()`），转换器会优先调用它。
- **手动** —— 将厂商提供的库放到 `util/maxwell_plugins/<Windows|Linux|MacOS>/` 目录下：
  `compression.dll`（Windows）、`libcompression.so`（Linux）、`libcompression.dylib`（macOS）。
  该目录已在 `.gitignore` 中——绝不能把这些二进制文件提交到仓库。

## 硬件要求

| 项目 | 最低配置 | 推荐配置 |
|---|---|---|
| CPU | Intel Core i5 或同等性能 | Intel Core i7 / i9 或同等性能 |
| 内存 | 8 GB | 32 GB 及以上 |
| 显存 | 8 GB 及以上 | 12 GB 及以上 |
| 操作系统 | Windows / Linux | Windows / Linux |

说明：

- Kilosort4 在配有 NVIDIA GPU 时性能提升明显；也可在 CPU 上运行，但处理时间可能从几分钟延长到数小时。
- 三个 conda 环境合计约占 **16 GB** 磁盘空间。
- 仅做格式转换与可视化时，既不需要 GPU，也不需要任何额外环境。

> 上述锁定版本对应 **V2.16.4** 版使用手册中的测试组合。更新或更旧版本的第三方包可能也能用，但这里列出的是经过验证的组合。
