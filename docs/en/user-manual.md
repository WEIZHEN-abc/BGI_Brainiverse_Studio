# User manual

[简体中文](../zh/user-manual.md) | [English](user-manual.md)

Workflow guide for BGI Brainiverse Studio. The interface is bilingual (English / Chinese); this document uses
the English labels. Behaviour and parameters are the same in both languages.

Two ways to work:

- **GUI mode** — interactive, one project at a time. Create a new project, or open an existing one.
- **Batch mode** — configuration-file driven, many projects at once, local or Slurm cluster.

Both run the same pipeline: **data conversion → (preview) → spike sorting → curation → visualization**.

---

## 1. GUI mode — new project

### 1.1 Create the project

Start window → **Create New Project**.

1. **Project Name** — any name you choose.
2. **Raw Data Path** — click **Browse** and select the folder that *contains* the raw data. The level
   to select depends on the format:

   | Format | Select this folder |
   |---|---|
   | BGI | the `BOC_XXXXXXXX` recording directory itself |
   | Maxwell | the folder *above* the `.h5` file |
   | MCS | the folder *above* the `.h5` / `.hdf5` file |

   Example (BGI): `/path/to/experiment/BOC_20250325113745`

   Then name the dataset (label). If the project holds several recordings, click
   **+ Add Input Data** and repeat.
3. **Output Folder Path** — where the project is stored.
4. **Confirm Create** — the application validates that the raw path contains a `Raw` subfolder or a
   `.h5` / `.hdf5` file, that dataset names are unique and that the output folder does not exist yet.
   On success it creates `<output>/<project>/<label>/raw/` and initialises `DATA_information.txt`.

### 1.2 Data conversion (Raw Data page)

Set the parameters **correctly** — wrong values propagate as errors through the rest of the pipeline.

| Format | Sampling Rate (Hz) | Electrode Layout | Data Type |
|---|---|---|---|
| BGI | 20000 | `BGI_16x16_100um` | `float32` |
| Maxwell | 20000 | `MaxWell_1024_100um` | `int16` |
| MCS | 20000 | `MCS_8x8_100um` | `float32` |

Click **Data Import** and watch the run log. The output is a unified `combined_*.dat` plus the
probe-geometry JSON for the chosen layout.

### 1.3 Data preview (optional)

Pick a dataset in the drop-down → **Preview**. Skipping this step is fine.

- **Display Mode** — `map` (heat map) or `line` (traces).
- **Data Source** — `raw_data`, `band_pass` (300–6000 Hz), `pre_process` (band-pass plus
  common-median noise removal) and `All` (overlay of the three). `All` does not support the
  heat-map mode.
- Channel grid on the right for selection (click or drag), time-scale drop-down
  (0.1 / 0.5 / 1 / 5 s) and a time slider to move through the recording.

Preview operations are temporary and never modify the raw data.

### 1.4 Spike sorting

1. **Excluded Channels** — channels left out of sorting. `-` denotes a range, `,` separates groups,
   e.g. `23-34,49-89`. Leave empty to use every channel.
2. **Artifact Removal** — set to *Yes* to zero the stimulation artifact per dataset; **+ Add Data**
   sets the time range, **pre-duration** (default 80 µs) and **post-duration** (default 2500 µs) for
   each one.
3. **Sorting Mode**
   - **Independent** — sort each dataset on its own (optionally only a chosen subset, added with
     **+ Add Data**).
   - **Merged** — concatenate the chosen datasets in a specified order, then sort once.
4. **Advanced (Kilosort)** — collapsed by default and pre-tuned for MEA data (badge
   **MEA-optimized**); **Reset** restores the recommended values. Four groups:
   - preprocessing — `do_CAR` (on), `highpass_cutoff` 300 Hz, `whitening_range` 16,
     `artifact_threshold` (set to ~50 when stimulation artifacts are present)
   - templates / drift correction — `nt` 61, `nblocks` 0 (off), `dmin` 100 µm, `dminx` 100 µm,
     `min_template_size` 40 µm
   - detection / clustering — `Th_universal` 9, `Th_learned` 8, `nearest_chans` 8,
     `nearest_templates` 16, `n_pcs` 8, `templates_from_data` (on)
   - post-processing / range — `duplicate_spike_ms` 0.25, `acg_threshold` 0.2,
     `ccg_threshold` 0.25, `tmin` 0 s, `tmax` inf

   Read-only fields below the panel report channel count, sampling rate and batch size. Edits are
   saved automatically to `kilosort_settings.json` in the project directory.
5. **Auto Sorting** — starts Kilosort 4 in the background with a progress dialog (initialise →
   preprocess → detect → cluster → post-process). Sorting takes a long time; the run can be
   cancelled with **Stop**.

### 1.5 Manual curation

Select the dataset → **Start Manual Curation** → Phy opens as a separate window.

Click **Save** inside Phy before closing it; if you close without saving, the application warns you
that the curation result has not been saved.

Then tick the unit qualities to keep in **Data Filtering** — `good` (green), `mua` (blue),
`noise` (orange), `unsorted` (red) — and click **Export Selected Data Types**. The result is written
as NWB through the `neuroconv` environment to `<label>/output/<project>.nwb`, which is the input of
the visualization tab.

### 1.6 Visualization

**Data Visualization** tab:

**Load NWB File** → select channels in the electrode grid (only `good` units are clickable; above
256 channels the grid switches to 32×32, or click **Switch 32×32**) → **Finish Selection** → choose a
tool → fill in parameters if any → **Confirm Plot**.

| # | Tool | Parameters | Purpose |
|---|---|---|---|
| 1 | Raster plot | — | spike raster, one row per unit, a vertical line per spike |
| 2 | Population firing-rate bar plot | start / end time (s) | mean firing rate per selected unit over a given window |
| 3 | Population firing-rate line plot | — | temporal distribution of the population spike train |
| 4 | Pairwise correlation | window size (s) | Pearson correlation matrix over all selected unit pairs |
| 5 | Cross-correlogram | unit 1, unit 2 (e.g. `1-1`, `2-3`) | temporal relation / co-firing delay between two units |
| 6 | Individual firing-rate line plot | unit list (e.g. `1-1,4-3,5-5`) | firing rate of each unit over time |
| 7 | Activity-pattern clustering | bin size (s) | hierarchical clustering of activity patterns, dendrogram of functional groups |
| 8 | Population firing-rate distribution | — | histogram, cumulative distribution, box plot and summary |
| 9 | ISI analysis | unit (e.g. `1-1`) | inter-spike interval distribution |
| 10 | STTC | — (16×16 grid only) | spike-train synchrony / functional connectivity |
| 11 | Population activity heat map | number of windows, window size (s), start / end time (s) | spatio-temporal distribution of population activity |

### 1.7 Opening an existing project

Start window → **Open Existing Project** → **Browse** to the project folder (the one containing
`DATA_information.txt`) → **Open**. The workflow is then identical to sections 1.2–1.6; conversion
can be skipped if it was already done for that project.

---

## 2. Batch mode

**Batch Processing** handles many projects in one go, either locally or on a Slurm cluster. The left
panel holds the four task types, the right panel monitors jobs (type, configuration file, state,
progress, elapsed time, job ID) with **Follow Current Task**, **Show Log**, **Stop All**,
**Refresh** and **Open Log Directory**. The **Advanced (Kilosort)** panel here applies to every
batch job.

Each task is driven by a plain-text configuration file; fill in its path and click the matching
button. Templates are in [`util/batch_txt/`](../../util/batch_txt/) and are also printed in the appendix
of the PDF manual.

| Step | Task | Configuration file | Required |
|---|---|---|---|
| 1 | Data Clipping | `clip_order.txt` | optional |
| 2 | Data Conversion | `conversion_order.txt` | yes |
| 3 | Artifact Removal | `artifact_removal.txt` | optional |
| 4 | Batch Spike Sorting | `kilosort_order.txt` | yes |

- **`clip_order.txt`** — one line per slice:
  `path<TAB>start<TAB>end<TAB>label<TAB>project`, times in seconds (`245s`, `245.5s`).
  Set the output directory once as a global parameter.
- **`conversion_order.txt`** — global defaults (`@FORMAT`, `@PROJECT_ROOT`, `@SAMPLING_RATE`,
  `@DATA_TYPE`, `@CHUNK_GB`, `@ALLOW_OVERWRITE`, …) plus `@BEGIN` / `@END` blocks, each with
  `@PROJECT_NAME` and one `path<TAB>label` line per recording.
- **`artifact_removal.txt`** — `STIM_ARTIFACT_ENABLE`, `SYNC_CHANNEL`, `TIME_PRE_US`, `TIME_LAG_US`,
  followed by one label path per line.
- **`kilosort_order.txt`** — global `@PROBE_JSON`, `@PROJECT_ROOT`, `@MODE` (`SINGLE` / `MERGED`),
  `@IGNORE_CHANNELS`, plus `@BEGIN` / `@END` blocks with `@PROJECT_NAME`, `@GROUP_NAME` and the
  optional `@USE_TMPFS` / `@CLEANUP_TMPFS`.

To run on the cluster, uncomment the `@SCHEDULER=SLURM` entry in the template and set the resources:
`@SLURM_PARTITION`, `@SLURM_GPUS`, `@SLURM_GPU_TYPE`, `@SLURM_CPUS_PER_TASK`, `@SLURM_MEM`,
`@SLURM_TIME`, `@SLURM_JOB_NAME`, `@SLURM_ARRAY_LIMIT`, and `@CONDA_ENV` for sorting. Every task
line or block becomes an independent array task, so the cluster needs its own conda environments
(see [environment-setup.md](environment-setup.md)).

Batch mode stops after sorting. Open the resulting project folder in GUI mode for curation, NWB
export and plotting — section 1.5 onwards.
