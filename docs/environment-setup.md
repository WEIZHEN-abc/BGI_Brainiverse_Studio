# Environment setup

The packaged application (PyInstaller *onedir*) embeds its own Python runtime and GUI dependencies,
so **no environment setup is required** for data import / format conversion, trace visualization,
or the post-processing analysis module.

Three features are executed through **external conda environments** invoked as subprocesses:

| Feature | Conda environment (default name) |
|---|---|
| Kilosort4 spike sorting | `kilosort` |
| Phy manual curation | `phy2` |
| NWB export | `neuroconv` |

The application looks for environments by these exact names. If you create them under different
names, point the application at the correct interpreter in its settings.

---

## 1. Install Miniconda (or Anaconda)

Install Miniconda (recommended) or Anaconda, then open a terminal and confirm that `conda` is
available. If it is not, add the `Scripts` folder of the installation directory to the system `PATH`.

## 2. Create the application environment (running from source)

Only needed when running from source or rebuilding a package — the released binaries embed these
packages. Python 3.10 is recommended:

```bash
conda create -n brainiverse python=3.10 -y
conda activate brainiverse
pip install numpy scipy h5py PySide6 "spikeinterface[full]" probeinterface \
            neo quantities elephant pynwb hdmf
```

Start the application from the repository root:

```bash
python __init__.py
```

## 3. Create the `kilosort` environment

```bash
conda create -n kilosort python=3.10 -y
conda activate kilosort
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install kilosort==4.1.7
pip install numpy scipy matplotlib natsort tqdm psutil
pip install spikeinterface==0.104.8 probeinterface
```

Without an NVIDIA GPU, replace the PyTorch line with the CPU build:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

## 4. Create the `phy2` environment

```bash
conda create -n phy2 python=3.10 -y
conda activate phy2
pip install phy==2.0b6 PyQt5 PyQt6 numpy scipy matplotlib
```

## 5. Create the `neuroconv` environment

```bash
conda create -n neuroconv python=3.10 -y
conda activate neuroconv
pip install neuroconv==0.9.3
pip install pynwb==4.0.0 spikeinterface==0.104.8 probeinterface neo==0.14.5
pip install numpy scipy pandas h5py zarr tqdm psutil
```

---

## Feature → dependency map

| Feature | Extra environment needed |
|---|---|
| GUI, data import / format conversion | none (bundled in the executable) |
| Data visualization, post-processing | none (bundled in the executable) |
| Running from source / rebuilding a package | application environment (section 2) |
| Kilosort4 spike sorting | `kilosort` |
| Phy manual curation | `phy2` |
| NWB export | `neuroconv` |

## Maxwell / MCS compression plugins (proprietary — not redistributed)

The MaxWell (`.h5`) and MCS converters need the vendor's HDF5 compression filter. It is **not**
part of this repository and is **not** bundled in the binary packages:

- **Automatic** — for MaxWell data, `spikeinterface` can fetch the official plugin at runtime
  (`auto_install_maxwell_hdf5_compression_plugin()`); the converter calls this first.
- **Manual** — place the vendor-supplied library under `util/maxwell_plugins/<Windows|Linux|MacOS>/`:
  `compression.dll` (Windows), `libcompression.so` (Linux), `libcompression.dylib` (macOS).
  That directory is `.gitignore`d — the binaries must never be committed.

## Hardware requirements

| Item | Minimum | Recommended |
|---|---|---|
| CPU | Intel Core i5 or equivalent | Intel Core i7 / i9 or equivalent |
| RAM | 8 GB | 32 GB or more |
| GPU memory | 8 GB or more | 12 GB or more |
| OS | Windows / macOS / Ubuntu | Windows / macOS / Ubuntu |

Notes:

- Kilosort4 strongly benefits from an NVIDIA GPU. It also runs on CPU, but sorting time can grow
  from minutes to hours.
- The three conda environments together occupy roughly **16 GB** of disk space.
- Format conversion and visualization alone require neither a GPU nor any extra environment.

> The pinned versions above correspond to the software manual for **v2.16.0**. Newer/older versions
> of the third-party packages may work, but the combinations listed here are the tested ones.
