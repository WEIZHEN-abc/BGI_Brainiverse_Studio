# User manual

Workflow guide for BoC Systems. The GUI is bilingual (Chinese / English); this document follows the
Chinese manual distributed with the binary release (v2.16.0). Menu names are given as shown in the
interface.

Two ways to work:

- **GUI mode** — interactive, one project at a time. Create a new project, or open an existing one.
- **Batch mode** — configuration-file driven, many projects at once, local or Slurm cluster.

Both run the same pipeline: **data conversion → (preview) → spike sorting → curation → visualization**.

---

## 1. GUI mode — new project

### 1.1 Create the project

Start window → **创建新项目 / Create new project**.

1. **项目名称 / Project name** — any name you choose.
2. **原始数据路径 / Raw data path** — click **浏览 / Browse** and select the folder that *contains*
   the raw data. The level to select depends on the format:

   | Format | Select this folder |
   |---|---|
   | BGI | the `BOC_XXXXXXXX` recording directory itself |
   | Maxwell | the folder *above* the `.h5` file |
   | MCS | the folder *above* the `.h5` / `.hdf5` file |

   Example (BGI): `/path/to/experiment/BOC_20250325113745`

   Then name the dataset (label). If the project holds several recordings, click **+ 添加输入数据 / Add input data**
   and repeat.
3. **输出文件夹路径 / Output folder** — where the project is stored.
4. **确认创建 / Create** — the application validates that the raw path contains a `Raw` subfolder or a
   `.h5` / `.hdf5` file, that dataset names are unique and that the output folder does not exist yet.
   On success it creates `<output>/<project>/<label>/raw/` and initialises `DATA_information.txt`.

### 1.2 Data conversion

Set the parameters **correctly** — wrong values propagate as errors through the rest of the pipeline.

| Format | Sampling rate (Hz) | Electrode layout | Data type |
|---|---|---|---|
| BGI | 20000 | `BGI_16x16_100um` | `float32` |
| Maxwell | 20000 | `MaxWell_1024_100um` | `int16` |
| MCS | 20000 | `MCS_8x8_100um` | `float32` |

Click **数据导入 / Import data** and watch the run log. Output is a unified `combined_*.dat`
plus the probe-geometry JSON for the chosen layout.

### 1.3 Data preview (optional)

Pick a dataset in the drop-down → **预览 / Preview**. Skipping this step is fine.

- **Display mode** — `map` (heat map) or `line` (traces).
- **Data source** — `raw_data`, `band_pass` (300–6000 Hz), `pre_process` (band-pass + common-median
  noise removal), `All` (overlay of the three). `All` does not support the heat-map mode.
- Channel grid on the right for selection (click or drag), time-scale drop-down (0.1 / 0.5 / 1 / 5 s)
  and a time slider for navigation.

Preview operations are temporary and do not modify the raw data.

### 1.4 Spike sorting

1. **排除的通道号 / Excluded channels** — channels left out of sorting, `-` for a range, `,` between
   groups, e.g. `23-34,49-89`. Leave empty to use every channel.
2. **伪迹去除 / Artifact removal** — set to *是 / Yes* to zero the stimulation artifact per dataset;
   **+ 添加数据** sets the time range, **前置时长 / pre-duration** (default 80 µs) and
   **后置时长 / post-duration** (default 2500 µs).
3. **分类模式 / Sorting mode**
   - **独立 / Separate** — sort each dataset independently (optionally only a chosen subset).
   - **合并 / Merged** — concatenate the chosen datasets in a specified order, then sort once.
4. **高级参数（Kilosort）/ Advanced parameters** — collapsed by default, pre-tuned for MEA
   ("已按 MEA 优化"); **恢复默认 / Restore defaults** reverts. Four groups:
   - preprocessing — `do_CAR` (on), `highpass_cutoff` 300 Hz, `whitening_range` 16,
     `artifact_threshold` (set ~50 when stimulation artifacts are present)
   - templates / drift — `nt` 61, `nblocks` 0 (off), `dmin` 100 µm, `dminx` 100 µm,
     `min_template_size` 40 µm
   - detection / clustering — `Th_universal` 9, `Th_learned` 8, `nearest_chans` 8,
     `nearest_templates` 16, `n_pcs` 8, `templates_from_data` (on)
   - post-processing — `duplicate_spike_ms` 0.25, `acg_threshold` 0.2, `ccg_threshold` 0.25,
     `tmin` 0 s, `tmax` inf

   Edits are saved automatically to `kilosort_settings.json` in the project directory.
5. **自动分类 / Auto sort** — starts Kilosort4 in the background with a progress dialog
   (initialise → preprocess → detect → cluster → post-process). Long runs can be cancelled with
   **终止 / Abort**.

### 1.5 Manual curation

Select the dataset → **开始人工矫正 / Start curation** → Phy opens as a separate window.

Click **保存 / Save** inside Phy before closing; if you close without saving the application warns you.

Then tick the unit qualities to keep in **数据过滤 / Data filter** — `good` (green), `mua` (blue),
`noise` (orange), `unsorted` (red) — and click **导出选中数据类型 / Export selected**. The result is
written as NWB through the `neuroconv` environment to `<label>/output/<project>.nwb`, which is the
input of the visualization tab.

### 1.6 Visualization

**数据可视化 / Data visualization** tab:

**加载 NWB 文件 / Load NWB file** → select channels in the electrode grid (only `good` units are
clickable; above 256 channels the grid switches to 32×32, or click **切换 32×32**) →
**完成选择 / Finish selection** → choose a tool → fill parameters if any → **确认画图 / Plot**.

| # | Tool | Parameters | Purpose |
|---|---|---|---|
| 1 | Raster plot | — | spike raster, one row per unit |
| 2 | Population firing-rate bar plot | start / end time (s) | compare mean firing rate per selected unit |
| 3 | Population firing-rate line plot | — | time distribution of the population spike train |
| 4 | Pairwise correlation | window size (s) | Pearson correlation matrix over all unit pairs |
| 5 | Cross-correlogram | unit 1, unit 2 (e.g. `1-1`, `2-3`) | temporal relation / co-firing delay between two units |
| 6 | Individual firing-rate line plot | unit list (e.g. `1-1,4-3,5-5`) | firing rate of each unit over time |
| 7 | Activity-pattern clustering | bin size (s) | hierarchical clustering of activity patterns, dendrogram |
| 8 | Population firing-rate distribution | — | histogram, cumulative distribution, box plot, summary |
| 9 | ISI analysis | unit (e.g. `1-1`) | inter-spike interval distribution |
| 10 | STTC | — (16×16 grid only) | spike-train synchrony / functional connectivity |
| 11 | Population activity heat map | number of windows, window size (s), start / end time (s) | spatio-temporal distribution of population activity |

### 1.7 Opening an existing project

Start window → **打开已有项目 / Open existing project** → **浏览 / Browse** to the project folder
(the one containing `DATA_information.txt`) → **确认并打开 / Open**. The workflow is then identical
to sections 1.2–1.6; conversion can be skipped if it was already done for that project.

---

## 2. Batch mode

**批处理 / Batch processing** handles many projects in one go, either locally or on a Slurm cluster.
The left panel holds the four task types, the right panel monitors jobs (type, configuration file,
state, progress, elapsed time, job ID) with **跟随当前任务 / Follow current job**,
**显示日志 / Show log**, **全部终止 / Abort all**, **刷新 / Refresh** and
**打开日志目录 / Open log folder**. The Kilosort advanced-parameter panel here applies to every
batch job.

Each task is driven by a plain-text configuration file; fill in its path and click the matching
button. Templates are in [`util/batch_txt/`](../util/batch_txt/) and are also printed in the appendix
of the PDF manual.

| Step | Task | Configuration file | Required |
|---|---|---|---|
| 1 | 数据切片 / Slice | `clip_order.txt` | optional |
| 2 | 数据转换 / Convert | `conversion_order.txt` | yes |
| 3 | 伪迹去除 / Artifact removal | `artifact_removal.txt` | optional |
| 4 | 尖峰分类 / Spike sorting | `kilosort_order.txt` | yes |

- **`clip_order.txt`** — one line per slice: `path<TAB>start<TAB>end<TAB>label<TAB>project`,
  times in seconds (`245s`, `245.5s`). Global `OUTPUT_DIR`.
- **`conversion_order.txt`** — global defaults (`@FORMAT`, `@PROJECT_ROOT`, `@SAMPLING_RATE`,
  `@DATA_TYPE`, `@CHUNK_GB`, `@ALLOW_OVERWRITE`, …) plus `@BEGIN` / `@END` blocks with
  `@PROJECT_NAME` and one `path<TAB>label` line per recording.
- **`artifact_removal.txt`** — `STIM_ARTIFACT_ENABLE`, `SYNC_CHANNEL`, `TIME_PRE_US`, `TIME_LAG_US`,
  followed by one label path per line.
- **`kilosort_order.txt`** — global `@PROBE_JSON`, `@PROJECT_ROOT`, `@MODE` (`SINGLE` / `MERGED`),
  `@IGNORE_CHANNELS`, plus `@BEGIN` / `@END` blocks with `@PROJECT_NAME`, `@GROUP_NAME`,
  optional `@USE_TMPFS`, `@CLEANUP_TMPFS`.

To run on the cluster, uncomment the `@SCHEDULER=SLURM` block in the template and set the resources:
`@SLURM_PARTITION`, `@SLURM_GPUS`, `@SLURM_GPU_TYPE`, `@SLURM_CPUS_PER_TASK`, `@SLURM_MEM`,
`@SLURM_TIME`, `@SLURM_JOB_NAME`, `@SLURM_ARRAY_LIMIT`, and `@CONDA_ENV` for sorting.
Every task line / block becomes an independent array task; the cluster needs its own conda
environments (see [environment-setup.md](environment-setup.md)).

After sorting finishes, continue in GUI mode (open the project folder) for curation, NWB export and
plotting — section 1.5 onwards.
