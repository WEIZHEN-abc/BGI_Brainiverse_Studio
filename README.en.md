<p align="center">
  <img src="docs/images/logo.png" alt="华大智惠脑 · BGI Brainiverse Studio" width="460">
</p>

# BGI Brainiverse Studio

[简体中文](README.md) | [English](README.en.md)

**Open-source desktop application for offline analysis of multichannel extracellular electrophysiology (MEA) recordings** — data conversion, visualization, spike sorting, curation and post-processing in a single GUI pipeline.

BGI Brainiverse Studio (developed as *brainiverse*) is a standalone, cross-platform (Windows / Linux) tool for multi-electrode-array and other high-channel-count recordings. It targets retina / neural-tissue datasets recorded with BGI, 3Brain BioCAM, Multi Channel Systems (MCS) and Maxwell platforms, and takes them from raw vendor files to curated, analyzable spike trains.

*This is the English translation; the Chinese [README.md](README.md) is the authoritative version.*

BGI Brainiverse Studio is developed by the **Brain-on-Chip team (华大智惠脑) at BGI Group** and released as open source under the GNU General Public License v3.0 (GPL-3.0).

Project website: <https://brainiverse.genomics.cn/>

## 1. Introduction

| Tab | Function |
|---|---|
| 1 · Raw Data (Data conversion) | BGI `.dat` (256-ch), 3Brain BioCAM `.brw`, MCS, Maxwell → unified `combined_*.dat` + probe geometry JSON |
| 2 · Data Preview | Raw-trace browser, channel selection and quality inspection |
| 3 · Spike Sorting | Kilosort 4 (CPU or GPU), per-block parameters, batch mode, optional Slurm submission |
| 4 · Manual Curation | One-click launch of Phy on Kilosort output |
| 5 · Data Visualization (Post-processing) | spikeinterface-based analysis, Elephant plots (firing rate, ISI, CCG, STTC, ASSET, …), NWB export, channel-quality filtering |

Additional features:

- **Two ways to work** — an interactive GUI (create or open a project) and a configuration-file driven batch mode that can also be submitted to a Slurm cluster.
- **Bilingual interface** — Chinese / English, switchable at runtime.
- **Bundled builds** — PyInstaller *onedir* packages embed their own Python runtime; end users install nothing.

Two parts of the workflow are *not* bundled and are invoked as subprocesses in their own conda environments: Kilosort 4 sorting, Phy curation and NWB export (see section 2.1).

## 2. Setup

### 2.1 Create the three workflow environments

Spike sorting, manual curation and NWB export are executed as subprocesses in their own conda environments, located by name. A complete workflow therefore needs these three environments on the machine that runs it:

| Feature | Conda environment |
|---|---|
| Kilosort 4 spike sorting | `kilosort` |
| Phy manual curation | `phy2` |
| NWB export | `neuroconv` |

```bash
# spike sorting
conda create -n kilosort python=3.10 -y && conda activate kilosort
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install kilosort==4.1.7 numpy scipy matplotlib natsort tqdm psutil
pip install spikeinterface==0.104.8 probeinterface

# manual curation
conda create -n phy2 python=3.10 -y && conda activate phy2
pip install phy==2.0b6 PyQt5 PyQt6 numpy scipy matplotlib

# NWB export
conda create -n neuroconv python=3.10 -y && conda activate neuroconv
pip install neuroconv==0.9.3 pynwb==4.0.0 spikeinterface==0.104.8 probeinterface neo==0.14.5
pip install numpy scipy pandas h5py zarr tqdm psutil
```

Without an NVIDIA GPU, use the CPU PyTorch build (`--index-url https://download.pytorch.org/whl/cpu`); sorting still works but takes far longer. The three environments occupy roughly 16 GB.

The application's own GUI stack is embedded in the released binaries and is only needed when rebuilding a package (section 2.2). Pinned versions, the feature → dependency map and recommended hardware are in **[docs/en/environment-setup.md](docs/en/environment-setup.md)**.

**Vendor compression libraries (proprietary — not redistributed).** The Maxwell (`.h5`) and MCS converters need the vendor's HDF5 compression filter. For Maxwell data `spikeinterface` can fetch it at runtime (`auto_install_maxwell_hdf5_compression_plugin()`), which the converter tries first; otherwise place the vendor-supplied `compression.dll` / `libcompression.so` / `libcompression.dylib` under `util/maxwell_plugins/<Windows|Linux|MacOS>/`. These binaries are not part of this repository or its packages and must be obtained under the vendor's license. That directory is `.gitignore`d — never commit them.

### 2.2 Build a standalone package (`.spec`)

Building needs its own environment: PyInstaller only freezes the packages installed in the environment it runs in, so the GUI stack has to sit next to it. Create it with Python 3.10 and the pinned versions the release is tested against — an unpinned install pulls newer `numpy` / `spikeinterface` and produces a different bundle:

```bash
conda create -n boc-build python=3.10 -y
conda activate boc-build
pip install pyinstaller==6.21.0 \
    numpy==2.2.6 scipy==1.15.3 h5py==3.16.0 PySide6==6.11.1 \
    spikeinterface==0.104.8 probeinterface==0.3.2 neo==0.14.5 \
    quantities==0.16.4 elephant==1.2.1 pynwb==4.0.0 hdmf==6.1.0
```

Then build with the spec for your platform:

| Platform | Spec file |
|---|---|
| Windows | `brainiverse.spec` |
| Linux | `brainiverse_linux.spec` |

```bash
python -m PyInstaller --noconfirm --clean \
    --distpath dist --workpath build brainiverse.spec        # Windows
python -m PyInstaller --noconfirm --clean \
    --distpath dist --workpath build brainiverse_linux.spec  # Linux
```

The result is a *onedir* bundle in `dist/brainiverse/` (≈470 MB, ~2600 files): an `onedir` package keeps Qt and the other shared libraries replaceable, as the LGPL requires, and starts faster than a one-file build.

The build environment is deliberately kept to that stack: the three external conda environments are **not** frozen into the package — a packaged build still calls `kilosort` / `phy2` / `neuroconv` on the target machine, so install them there too (section 2.1). Both specs resolve their resources relative to `SPECPATH`; only the example build commands in the specs' docstrings contain placeholder paths — replace them with your own.

## 3. Usage

The pipeline is the same in both modes: **convert → (preview) → sort → curate → visualize**.
Full step-by-step instructions (menu names, parameters, templates) are in **[docs/en/user-manual.md](docs/en/user-manual.md)**; a PDF version ships with the binary release.

### 3.1 GUI mode — interactive

Start the application and either **create a new project** (name, raw data folder, output folder) or **open an existing one** (the folder containing `DATA_information.txt`). The five tabs are then walked left to right:

1. **Data conversion (Raw Data)** — choose sampling rate, electrode layout and data type (e.g. BGI: 20000 Hz, `BGI_16x16_100um`, `float32`), then *Data Import*.
2. **Data preview** — optional trace inspection: map / line mode, raw / band-pass / pre-processed sources, channel grid and time slider.
3. **Spike sorting** — exclude bad channels, optionally remove stimulation artifacts (pre / post zeroing windows), pick separate or merged mode, tune the MEA-optimised Kilosort parameters if needed, then *Auto Sorting*.
4. **Manual curation** — launch Phy, curate, **save inside Phy**, then tick `good` / `mua` / `noise` / `unsorted` and export the selection to NWB.
5. **Data visualization** — load the NWB file, select `good` units on the electrode grid and plot: raster, firing-rate bar / line, pairwise correlation, cross-correlogram, hierarchical clustering, firing-rate distribution, ISI, STTC, population heat map.

### 3.2 Batch mode — many projects at once

The batch window drives the same steps from plain-text configuration files, locally or on Slurm. Fill in the path of each file and press the matching button:

| Step | Task | Configuration file | Required |
|---|---|---|---|
| 1 | Slice | `clip_order.txt` | optional |
| 2 | Convert | `conversion_order.txt` | yes |
| 3 | Artifact removal | `artifact_removal.txt` | optional |
| 4 | Spike sorting | `kilosort_order.txt` | yes |

Templates live in [`util/batch_txt/`](util/batch_txt/); each is a global-parameter header plus `@BEGIN` / `@END` task blocks, so one file describes a whole experiment set. To use the cluster, uncomment `@SCHEDULER=SLURM` and set partition, GPU type, CPU / memory / time limits and `@CONDA_ENV`; each task line becomes an independent array job. The right-hand monitor shows state, progress, elapsed time and job ID per task, with log access and abort-all.

Batch mode stops after sorting — open the resulting project folder in GUI mode for curation, NWB export and plotting.

## Authors

BGI Brainiverse Studio is developed and maintained by the Brain-on-Chip (华大智惠脑) team of
Shenzhen BGI Lingshu Technology Co., Ltd. (深圳华大灵枢科技有限公司), a BGI Group company:

- Zhen Wei (卫桢)
- Jianteng Sun (孙健腾)
- Min Dai (代民)

The software serves the team's 256-channel brain-on-chip / MEA acquisition and analysis pipeline; see <https://brainiverse.genomics.cn/> for more information.

The GPL-3.0 license grants no rights to the BGI name, the 华大智惠脑 name or the project logo, which remain trademarks of BGI Group. Forks and derivative works are welcome, but they are not affiliated with, sponsored by, or endorsed by the team or BGI Group.

## License

This project is released under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).

Copyright (c) 2026 Shenzhen BGI Lingshu Technology Co., Ltd. (BGI Group).

You may use, modify and redistribute this software, including for commercial purposes, provided that derivative works are distributed under the same license and the complete corresponding source code is made available as required by the GPL.

Third-party components and their licenses:

| Component | License |
|---|---|
| PySide6 / Qt | LGPL-3.0 (GPL-3.0 / commercial alternatives available) |
| spikeinterface, probeinterface | MIT |
| numpy, scipy, h5py | BSD |
| neo, quantities, elephant, pynwb, hdmf | BSD-3-Clause |

The project as a whole is distributed under GPL-3.0; each third-party component remains under its own license listed above.

Qt is used as a dynamically loaded system library; the *onedir* packaging keeps the Qt shared libraries replaceable, as required by the LGPL.
