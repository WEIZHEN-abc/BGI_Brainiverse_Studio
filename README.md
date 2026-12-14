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

## External environments (not bundled)

Two parts of the workflow rely on separately installed software and are **not** shipped inside this repository or its binary packages:

- **Spike sorting / curation / NWB export** — Kilosort 4, Phy and Neuroconv run in their own conda environments (`kilosort`, `phy2`, `neuroconv`), invoked as subprocesses. Step-by-step commands, pinned versions and hardware requirements are in **[docs/environment-setup.md](docs/environment-setup.md)**.
- **Vendor compression libraries** — the MCS and Maxwell converters require the proprietary `compression.dll` (Windows) / `libcompression.so` (Linux) that ships with the respective vendor acquisition software. Place it as instructed by the converter; it is **not** redistributed here and must be obtained under its own license.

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
