# BoC Systems

**Open-source desktop application for offline analysis of multichannel extracellular electrophysiology (MEA) recordings** — data conversion, visualization, spike sorting, curation and post-processing in a single GUI pipeline.

BoC Systems (developed as *brainiverse*) is a standalone, cross-platform (Windows / Linux) tool for multi-electrode-array and other high-channel-count recordings. It targets retina / neural-tissue datasets recorded with BGI, 3Brain BioCAM, Multi Channel Systems (MCS) and Maxwell platforms, and takes them from raw vendor files to curated, analyzable spike trains.

## Pipeline

| Tab | Function |
|---|---|
| 1 · Data conversion | BGI `.dat` (256-ch), 3Brain BioCAM `.brw`, MCS, Maxwell → unified `combined_*.dat` + probe geometry JSON |
| 2 · Data display | Raw-trace browser, channel selection and quality inspection |
| 3 · Spike sorting | Kilosort 4 (CPU or GPU), per-block parameters, batch mode, optional Slurm submission |
| 4 · Curation | One-click launch of Phy on Kilosort output |
| 5 · Post-processing | spikeinterface-based analysis, Elephant plots (firing rate, ISI, CCG, STTC, ASSET, …), NWB export, channel-quality filtering |

Additional features:

- **Batch processing** — configuration is driven by plain `.txt` templates (`util/batch_txt/`) with global parameters and per-block sections; batch workers can also be run headless from the command line.
- **Bilingual interface** — Chinese / English, switchable at runtime.
- **Bundled builds** — PyInstaller *onedir* packages embed their own Python runtime; no installation required for end users.

## Running from source

```bash
# Python 3.10 recommended
pip install numpy scipy h5py PySide6 spikeinterface[full] probeinterface \
            neo quantities elephant pynwb hdmf

python __init__.py
```

## Environment setup

The packaged build needs nothing beyond the download — its Python runtime and GUI dependencies are embedded, and data conversion / visualization / post-processing work out of the box.

**Three features** require extra conda environments, invoked as subprocesses. The application looks them up by these exact names:

| Feature | Conda environment |
|---|---|
| Kilosort 4 spike sorting | `kilosort` |
| Phy manual curation | `phy2` |
| NWB export | `neuroconv` |

Install Miniconda (or Anaconda) first and make sure `conda` is on the `PATH`, then create the three environments:

### `kilosort` — spike sorting

```bash
conda create -n kilosort python=3.10 -y
conda activate kilosort
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install kilosort==4.1.7
pip install numpy scipy matplotlib natsort tqdm psutil
pip install spikeinterface==0.104.8 probeinterface
```

Without an NVIDIA GPU, replace the PyTorch line with the CPU build:
`pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`

### `phy2` — manual curation

```bash
conda create -n phy2 python=3.10 -y
conda activate phy2
pip install phy==2.0b6 PyQt5 PyQt6 numpy scipy matplotlib
```

### `neuroconv` — NWB export

```bash
conda create -n neuroconv python=3.10 -y
conda activate neuroconv
pip install neuroconv==0.9.3
pip install pynwb==4.0.0 spikeinterface==0.104.8 probeinterface neo==0.14.5
pip install numpy scipy pandas h5py zarr tqdm psutil
```

Notes:

- The three environments occupy roughly **16 GB** of disk space.
- Kilosort 4 runs on CPU but strongly benefits from an NVIDIA GPU; without one, sorting time can grow from minutes to hours.
- Format conversion and visualization alone need neither a GPU nor any of these environments.
- Recommended hardware (CPU / RAM / GPU memory) is listed in **[docs/environment-setup.md](docs/environment-setup.md)**.

### Vendor compression libraries (proprietary — not redistributed)

The Maxwell (`.h5`) and MCS converters need the vendor's HDF5 compression filter:

- **Automatic** — for Maxwell data, `spikeinterface` fetches the official plugin at runtime (`auto_install_maxwell_hdf5_compression_plugin()`), which the converter calls first.
- **Manual** — put the vendor-supplied library under `util/maxwell_plugins/<Windows|Linux|MacOS>/`: `compression.dll` (Windows), `libcompression.so` (Linux), `libcompression.dylib` (macOS).

These binaries are **not** part of this repository or its packaged builds and must be obtained from the vendor under their own license. The directory is `.gitignore`d — never commit them.

## Packaging

- Windows: `brainiverse.spec`
- Linux: `brainiverse_linux.spec`

```bash
python -m PyInstaller --noconfirm --clean \
    --distpath dist --workpath build brainiverse.spec
```

## License

This project is released under the **MIT License** — see [LICENSE](LICENSE).

Third-party components and their licenses:

| Component | License |
|---|---|
| PySide6 / Qt | LGPL-3.0 (GPL-3.0 / commercial alternatives available) |
| spikeinterface, probeinterface | MIT |
| numpy, scipy, h5py | BSD |
| neo, quantities, elephant, pynwb, hdmf | BSD-3-Clause |

Qt is used as a dynamically loaded system library; the *onedir* packaging keeps the Qt shared libraries replaceable, as required by the LGPL.
