import os

# kilosort 是后台无头排序任务，诊断图仅 savefig 存盘、不弹窗。
# 必须在 import matplotlib（经下方 `from kilosort import run_kilosort` 间接触发）
# 之前强制 Agg 后端，否则 matplotlib 默认的 qtagg 后端会尝试加载 Qt 绑定；
# 打包环境下 kilosort 环境没有 PySide6，会错误加载 _internal 里为冻结 Python
# 编译的 PySide6/shiboken6，触发
#   Fatal Python error: libshiboken/signature: could not initialize part 2
os.environ["MPLBACKEND"] = "Agg"

import json
import re
import shutil
import sys
import subprocess
import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

import numpy as np
from kilosort import run_kilosort

try:
    import Startwindow.batch_process.slurm_scheduler as slurm_scheduler
except ImportError:
    # 容错：当 PYTHONPATH 未包含项目根目录时，自动加入，import 完再移除。
    # 开发环境 _project_root 为项目根目录；打包环境为 _internal。若把
    # _internal 留在 sys.path，外部 conda python 会把其下无 __init__.py 的
    # 目录（PySide6/shiboken6 等，仅含为冻结 Python 编译的 .so）当作
    # namespace package 导入，误加载 libshiboken6.abi3.so 等扩展，触发
    #   Fatal Python error: libshiboken/signature: could not initialize part 2
    # slurm_scheduler 仅依赖标准库，import 后即可安全移除临时路径
    # （模块已缓存进 sys.modules，后续 slurm_scheduler.xxx 不受影响）。
    _here = Path(__file__).resolve().parent
    _project_root = _here.parent.parent
    _project_root_s = str(_project_root)
    _inserted = _project_root_s not in sys.path
    if _inserted:
        sys.path.insert(0, _project_root_s)
    import Startwindow.batch_process.slurm_scheduler as slurm_scheduler
    if _inserted:
        sys.path.remove(_project_root_s)

# =========== 显存预留配置 ===========
VRAM_PER_SORT_GB = {
    "MaxWell": 11,
    "BGI": 6,
    "MCS": 6,
    "3Brain": 10,   # CorePlate 1W 27/42: 4096 通道。经显存优化（小 batch/小模板），10G 内可跑
}


def _process_pool_kwargs(max_workers: int) -> dict:
    """ProcessPoolExecutor 参数；max_tasks_per_child 仅 Python 3.11+ 支持。"""
    kw = {"max_workers": max_workers}
    if sys.version_info >= (3, 11):
        kw["max_tasks_per_child"] = 1
    return kw


def auto_detect_gpu_slots(data_format: str) -> int:
    """检测 GPU 剩余显存，返回可并行的 sorting 槽位数。

    在 Slurm 环境下优先根据 CUDA_VISIBLE_DEVICES / SLURM_GPUS_ON_NODE
    判断分配的 GPU 数量，避免超配。
    """
    fmt_upper = str(data_format).upper()
    if "MAXWELL" in fmt_upper:
        vram_per_sort = VRAM_PER_SORT_GB["MaxWell"]
    elif "MCS" in fmt_upper:
        vram_per_sort = VRAM_PER_SORT_GB["MCS"]
    elif "BGI" in fmt_upper:
        vram_per_sort = VRAM_PER_SORT_GB["BGI"]
    elif "3BRAIN" in fmt_upper:
        vram_per_sort = VRAM_PER_SORT_GB["3Brain"]
    else:
        vram_per_sort = 8

    # Slurm 环境优先使用分配的 GPU 数
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda is not None:
        if cuda.strip() == "":
            return 0
        assigned = len([x for x in cuda.split(",") if x.strip() != ""])
        return max(1, assigned)
    slurm_gpus = os.environ.get("SLURM_GPUS_ON_NODE")
    if slurm_gpus:
        try:
            assigned = int(slurm_gpus)
            return max(1, assigned)
        except ValueError:
            pass

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        free_mb = sum(int(line.strip()) for line in result.stdout.strip().split("\n") if line.strip())
        free_gb = free_mb / 1024
        usable_gb = free_gb * 0.75
        return max(1, int(usable_gb // vram_per_sort))
    except Exception:
        return 1


# =========== 电刺激伪迹去除配置 ===========
# 旧版阈值常量保留以兼容外部引用；2026-11-19 起 build_stim_intervals 不再使用
# （分位数归一化在稀疏 TTL 上 q1=q99=0 会直接抛错，且「低电平段」语义是反的）。
STIM_PERCENT_FIXED = 12.0
SYNC_LOW_QUANTILE_FIXED = 1.0
SYNC_HIGH_QUANTILE_FIXED = 99.0
SYNC_SMOOTH_MS_FIXED = 0.2
MIN_STIM_MS_FIXED = 0.1

# 置零前的熔断阈值：段数/比例超限即拒绝执行（写盘之前抛出）
ARTIFACT_MAX_FRACTION = 0.05     # 一次最多置零全记录的 5%
ARTIFACT_MAX_INTERVALS = 1000    # 一次最多 1000 段（正常脉冲式同步远小于此）
SYNC_UINT32_DTYPE = np.dtype('<u4')   # BGI 同步字是 uint32，不是 float32

# ==================== BGI 刺激电极默认排除 ====================
# BGI 16x16_100um 芯片：每 3 行×每 3 列（0 基行、列 ∈ {0,3,6,9,12,15}）共 36 个电极
# 带刺激电路，噪声地板 ~30µV（普通记录电极 ~5µV；实测 2026-11-19，
# BOC_20261111170317：噪声地图呈规律 3×3 格点，且该 36 通道承载了 43% 的
# sorting"单元"——密度富集 3 倍，均为噪声模板）。
# 默认交给 kilosort 的 bad_channels 排除，不参与模板检测/白化；
# 用户显式传入 ignore_channels 时以用户列表为准；传 "none" 表示明确全保留。
BGI_STIM_ELECTRODE_CHANNELS = [
    r * 16 + c for r in range(0, 16, 3) for c in range(0, 16, 3)
]


def bgi_default_ignore(ignore_channels):
    """BGI 格式默认排除刺激电极。返回 (最终值, 是否应用了默认)。

    用户显式列表优先；字符串 "none"/"keep-all" 表示明确不排除任何通道。"""
    if isinstance(ignore_channels, str) and \
            ignore_channels.strip().lower() in ("none", "keep-all"):
        return None, False
    if ignore_channels:
        return ignore_channels, False
    return ",".join(map(str, BGI_STIM_ELECTRODE_CHANNELS)), True

# 旧格式参数（多dat文件，每个通道一个）
DEFAULT_SYNC_CHANNEL_OLD = 'channel01_01'
# 新格式参数（单dat文件，所有通道合并）
DEFAULT_SYNC_CHANNEL_NEW = 0  # 同步通道索引（从0开始）
DEFAULT_TIME_PRE_US = 80.0
DEFAULT_TIME_LAG_US = 2500.0

def natural_key(text):
    """自然排序key"""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', text)]


def find_channel_output_dat(channel_dir):
    """查找通道目录中的dat文件"""
    dat_files = [f for f in os.listdir(channel_dir) if f.lower().endswith('.dat')]
    dat_files.sort(key=natural_key)
    if not dat_files:
        raise FileNotFoundError(f'目录下未找到 .dat 文件: {channel_dir}')

    datname = os.path.basename(channel_dir)
    preferred = f'{datname}_0.dat'
    if preferred in dat_files:
        return os.path.join(channel_dir, preferred)
    if len(dat_files) == 1:
        return os.path.join(channel_dir, dat_files[0])
    raise ValueError(f'目录下存在多个 .dat，无法确定目标文件: {channel_dir}')


def moving_average(x, win):
    """移动平均"""
    if win <= 1:
        return x
    kernel = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(x, kernel, mode='same')


def mask_runs(mask):
    """计算mask的起始和结束位置"""
    edge = np.diff(mask.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(edge == 1)
    ends = np.flatnonzero(edge == -1)
    return starts, ends


def list_dat_segments(channel_dir):
    """列出通道/同步目录下全部 .dat 分段（自然排序 = 拼接顺序）。

    BGI 的长记录会把每个通道切成 channelXX_YY_0.dat, _1.dat, ...（0916 是 9 段）。
    原实现 find_channel_output_dat 只返回 _0.dat，等于只处理第一段且区间索引错位。
    """
    dat_files = [f for f in os.listdir(channel_dir) if f.lower().endswith('.dat')]
    dat_files.sort(key=natural_key)
    if not dat_files:
        raise FileNotFoundError(f'目录下未找到 .dat 文件: {channel_dir}')
    return [os.path.join(channel_dir, f) for f in dat_files]


def read_sync_uint32(sync_dir):
    """读 BGI 同步通道：按 <u4 读并拼接全部分段，返回 (信号, 分段路径列表)。

    BGI 的同步字是 32 位无符号整数（0x0/0x1 = TTL 电平，或 1..N = 帧计数器）。
    按 float32 读会把 0x1 读成 1.4e-45（次正规数），4 点平滑即下溢为 0，
    归一化分母为 0 —— 所以必须按 <u4 读。
    """
    segs = list_dat_segments(sync_dir)
    parts = [np.fromfile(p, dtype=SYNC_UINT32_DTYPE) for p in segs]
    sig = parts[0] if len(parts) == 1 else np.concatenate(parts)
    return sig, segs


def classify_sync(sync_signal):
    """判定同步信号形态：'ttl'（0/1 电平）/ 'counter'（帧计数器）/ 'levels'（多电平）。

    计数器判据：只增不减，唯一的下降是「刺激结束回落 0（或复位到小值）」。
    这样 1112 的 syncOLEDLight（刺激期 1..90000，之后回到 0）能正确识别；
    神经信号则几乎每个下降都落在正常幅值上，会立刻判为 'levels'。
    分块 + 单样本重叠，避免对 7000 万点数组一次性 diff。
    """
    if sync_signal.size == 0:
        return 'empty'
    sig = np.asarray(sync_signal)
    vmax = float(sig.max())
    if vmax <= 1.0:
        return 'ttl'
    thresh = max(1.0, 0.01 * vmax)     # 下降后的落点高于此值 ⇒ 不是计数器复位
    prev = None
    n_neg = 0
    for s in range(0, int(sig.size), 10_000_000):
        seg = np.asarray(sig[s:s + 10_000_000], dtype=np.int64)
        if prev is not None:
            seg = np.concatenate(([prev], seg))
        d = np.diff(seg)
        neg = d < 0
        if np.any(neg):
            if np.any(seg[1:][neg] > thresh):
                return 'levels'
            n_neg += int(neg.sum())
            if n_neg > 100_000:
                return 'levels'
        prev = int(seg[-1])
    return 'counter'


def build_stim_intervals(sync_signal, fs, time_pre_us, time_lag_us):
    """构建伪迹区间：以**刺激脉冲的跳变沿**为触发点，前后各扩 pre/lag。

    2026-11-19 修正（原实现的问题见下）：
      原版取 ``sync_rel <= 12%`` 即「低电平游程」并整段置零 —— 常规 TTL 下这是
      把休息期当伪迹、把刺激期当正常，方向反了；对 1112 的帧计数器更会把计数器
      前 12%（≈355 s 真实刺激）当成低电平抹掉。参数本意（time_pre_us 前置、
      time_lag_us 后置）描述的是**每个脉冲沿前后的窗口**，现按此实现。

    - 'ttl'    : 0/1 电平，上升沿与下降沿各触发一次；
    - 'levels' : 多电平/模拟同步，以 (min+max)/2 判高电平后取跳变沿；
    - 'counter': 帧计数器（1112 的 syncOLEDLight，刺激期 1..90000）只标记刺激
                 窗口、没有逐帧伪迹触发点 —— 不置零，返回空区间（调用方据此跳过）。
    """
    if sync_signal.size == 0:
        return [], 0
    sig = np.asarray(sync_signal)
    mode = classify_sync(sig)
    if mode == 'counter':
        print(f'[伪迹去除] 同步信号是帧计数器（{int(sig.min())}..{int(sig.max())}）：'
              f'只能标记刺激窗口，没有逐帧伪迹触发点 → 跳过置零')
        return [], 0

    n = int(sig.size)
    pre = max(0, int(round(time_pre_us * fs / 1_000_000.0)))
    lag = max(0, int(round(time_lag_us * fs / 1_000_000.0)))

    if mode == 'ttl':
        high = sig > 0
    else:
        lo, hi = float(sig.min()), float(sig.max())
        if hi <= lo:
            return [], 0
        win = max(1, int(round(SYNC_SMOOTH_MS_FIXED * fs / 1000.0)))
        high = moving_average(sig.astype(np.float32), win) > (lo + hi) / 2.0

    trans = np.flatnonzero(np.diff(high.astype(np.int8), prepend=0) != 0)
    intervals = []
    for t in trans:
        s2 = max(0, int(t) - pre)
        e2 = min(n, int(t) + lag)
        if e2 > s2:
            intervals.append((s2, e2))
    if not intervals:
        return [], 0

    intervals.sort(key=lambda x: x[0])
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    merged_intervals = [(int(s), int(e)) for s, e in merged if e > s]
    total_masked = int(sum(e - s for s, e in merged_intervals))
    return merged_intervals, total_masked


def check_interval_safety(intervals, n_samples, fs):
    """置零前熔断：段数或置零比例超限即拒绝执行（在写盘之前抛出）。

    实测把默认 sync（channel01_01 神经电极）喂进旧算法会得到 46 万段 / 50% 置零，
    所以「先算区间、查上限、再动数据」是这套功能必须的顺序。
    """
    total = int(sum(e - s for s, e in intervals))
    frac = total / float(n_samples) if n_samples else 0.0
    if len(intervals) > ARTIFACT_MAX_INTERVALS or frac > ARTIFACT_MAX_FRACTION:
        raise ValueError(
            f'拒绝执行伪迹去除：将置零 {len(intervals)} 段 / {total} 点（{frac:.2%}），'
            f'超过安全上限 {ARTIFACT_MAX_INTERVALS} 段 / '
            f'{ARTIFACT_MAX_FRACTION:.0%}。多半是同步信号选错'
            f'（如误用神经通道）或形态不符，已中止且未修改任何数据。'
        )
    return total, frac


_SYNC_DIR_PREFIX = 'sync'
_CHANNEL_DIR_RE = re.compile(r'^channel\d{2}_\d{2}$')


def resolve_sync_dir(raw_dir, sync_channel):
    """定位同步信号目录，返回 (目录路径, 是否 BGI)。

    BGI 的神经通道叫 channelRR_CC，同步信号在**独立的 sync* 目录**
    （syncOLEDLight / syncPlugin*）。旧默认值 channel01_01 在 BGI 上就是神经
    电极，实测它会得到 46 万段 / 50% 置零 —— 所以 BGI 一律走 sync* 目录，
    没有 sync* 就报错，绝不回退到神经通道。其它格式沿用旧行为。
    """
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f'Raw 目录不存在: {raw_dir}')
    entries = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))]
    sync_dirs = sorted([d for d in entries if d.lower().startswith(_SYNC_DIR_PREFIX)],
                       key=natural_key)
    is_bgi = bool(sync_dirs) or any(_CHANNEL_DIR_RE.match(d) for d in entries)

    if not is_bgi:
        path = os.path.join(raw_dir, str(sync_channel))
        if not os.path.isdir(path):
            raise FileNotFoundError(f'未找到同步通道目录: {path}')
        return path, False

    if isinstance(sync_channel, str) and sync_channel in sync_dirs:
        return os.path.join(raw_dir, sync_channel), True
    if not sync_dirs:
        raise ValueError('BGI 记录没有 sync* 同步目录：不能把神经通道当同步信号，'
                         '已中止（未修改任何数据）。')
    preferred = [d for d in sync_dirs if 'oled' in d.lower()]
    chosen = (preferred or sync_dirs)[0]
    print(f'[伪迹去除] BGI 记录：同步信号使用 {chosen}'
          f'（sync_channel={sync_channel!r} 是神经通道，已忽略）')
    return os.path.join(raw_dir, chosen), True


def resolve_sync_path(sync_path):
    """把「原始记录的 Raw 目录」或「sync 子目录」统一成 sync 目录。"""
    p = Path(str(sync_path))
    if not p.exists():
        raise FileNotFoundError(f'sync_path 不存在: {p}')
    if p.is_file():
        raise ValueError(f'sync_path 应为 Raw 目录或 sync 子目录，不应是文件: {p}')
    dat_files = [f for f in p.iterdir() if f.is_file() and f.name.lower().endswith('.dat')]
    if dat_files:
        if p.name.lower().startswith(_SYNC_DIR_PREFIX) or \
                any(f.name.lower().startswith(_SYNC_DIR_PREFIX) for f in dat_files):
            return p                                # 已经是 sync 目录
        raise ValueError(
            f'sync_path 目录 {p} 里有 .dat 但不像同步通道（文件名/目录名应以 sync 开头）；'
            f'请传原始记录的 Raw 目录或其中的 sync 子目录'
        )
    cands = sorted([d for d in p.iterdir()
                    if d.is_dir() and d.name.lower().startswith(_SYNC_DIR_PREFIX)],
                   key=lambda d: natural_key(d.name))
    if not cands:
        raise ValueError(f'在 {p} 下找不到 sync* 同步目录')
    oled = [d for d in cands if 'oled' in d.name.lower()]
    return (oled or cands)[0]


def auto_find_sync_path(raw_dir):
    """自动定位同步信号来源；找不到返回 None（调用方据此跳过置零）。

    查找顺序：
      1. 环境变量 ``BOC_SYNC_PATH``（临时覆盖用）；
      2. ``<raw_dir>/bgi_source.json`` —— 数据整合（tab1 BGI 转换）时写入，
         里面存着原始记录的 ``raw_dir`` 与 ``source_dir``；
      3. ``<raw_dir>`` 本身就是 BGI 原始 Raw 目录（含 sync*/channel* 子目录）。

    老工程（补丁之前转换的）没有 bgi_source.json，此时返回 None：
    伪迹去除会被跳过而不是乱猜一个目录。
    """
    env = os.environ.get('BOC_SYNC_PATH')
    if env and os.path.exists(env):
        try:
            return str(resolve_sync_path(env))
        except Exception as e:
            print(f'[伪迹去除] [WARN] BOC_SYNC_PATH 不可用: {e}')

    meta_path = os.path.join(raw_dir, 'bgi_source.json')
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
        except Exception as e:
            print(f'[伪迹去除] [WARN] 读取 {meta_path} 失败: {e}')
            meta = {}
        for key in ('raw_dir', 'source_dir'):
            cand = meta.get(key)
            if not cand:
                continue
            if os.path.isdir(os.path.join(cand, 'Raw')):
                cand = os.path.join(cand, 'Raw')
            if os.path.isdir(cand):
                try:
                    return str(resolve_sync_path(cand))
                except Exception as e:
                    print(f'[伪迹去除] [WARN] {key}={cand} 不是有效 sync 来源: {e}')

    entries = [d for d in os.listdir(raw_dir)
               if os.path.isdir(os.path.join(raw_dir, d))]
    if entries and (any(d.lower().startswith(_SYNC_DIR_PREFIX) for d in entries)
                    or any(_CHANNEL_DIR_RE.match(d) for d in entries)):
        try:
            return str(resolve_sync_path(raw_dir))
        except Exception:
            pass
    return None


def artifact_backup_enabled():
    """置零前是否做整文件备份；BOC_ARTIFACT_NO_BACKUP=1 可显式关闭。"""
    return str(os.environ.get('BOC_ARTIFACT_NO_BACKUP', '')).strip().lower() \
        not in ('1', 'true', 'yes', 'on')


def backup_before_modify(path):
    """整文件备份为 <path>.pre_artifact.bak；成功后**保留**，保证可回滚。"""
    bak = path + '.pre_artifact.bak'
    if os.path.exists(bak):
        print(f'[伪迹去除] 备份已存在，复用: {bak}')
        return bak
    need = os.path.getsize(path)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
    if free < need * 1.1:
        raise OSError(
            f'备份空间不足：需 {need / 1e9:.1f} GB，剩余 {free / 1e9:.1f} GB；'
            f'已在置零前中止（未修改数据）。可清理空间或设 BOC_ARTIFACT_NO_BACKUP=1。'
        )
    shutil.copy2(path, bak)
    print(f'[伪迹去除] 已备份: {bak}')
    return bak


def zero_channel_segments(ch_files, intervals):
    """按全段时间轴置零一个通道的全部分段；返回实际置零点数。"""
    sizes = [os.path.getsize(f) // 4 for f in ch_files]
    total = int(sum(sizes))
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    masked = 0
    for s, e in intervals:
        if s >= total:
            break
        e2 = min(int(e), total)
        if e2 <= s:
            continue
        for i, f in enumerate(ch_files):
            a = max(int(s), int(offs[i]))
            b = min(e2, int(offs[i + 1]))
            if b <= a:
                continue
            arr = np.memmap(f, mode='r+', dtype=np.float32)
            arr[a - int(offs[i]):b - int(offs[i])] = 0.0
            arr.flush()
            del arr
            masked += b - a
    return masked


def apply_stim_artifact_removal(raw_dir, sync_channel, time_pre_us, time_lag_us, fs=20000):
    """对原始数据应用刺激伪迹去除（旧版多dat目录格式）。

    安全顺序：定位 sync → 构建区间 → 熔断检查 → 全通道备份 → 置零。
    任何一步失败都在写盘之前中止。同步目录本身不参与置零。
    """
    sync_dir, is_bgi = resolve_sync_dir(raw_dir, sync_channel)
    if is_bgi:
        sync_signal, _ = read_sync_uint32(sync_dir)
    else:
        sync_file = find_channel_output_dat(sync_dir)
        sync_signal = np.fromfile(sync_file, dtype=np.float32)
    if sync_signal.size == 0:
        raise ValueError(f'同步通道数据为空: {sync_dir}')
    print(f'[伪迹去除] 同步源: {sync_dir}'
          f'（{classify_sync(sync_signal)}，{sync_signal.size / fs:.1f}s）')

    intervals, _ = build_stim_intervals(
        sync_signal=sync_signal,
        fs=fs,
        time_pre_us=time_pre_us,
        time_lag_us=time_lag_us,
    )
    if not intervals:
        return {
            'channels': 0,
            'events': 0,
            'masked_points': 0,
            'total_points': int(sync_signal.size),
        }

    total_masked, frac = check_interval_safety(intervals, sync_signal.size, fs)
    print(f'[伪迹去除] 待置零 {len(intervals)} 段 / {total_masked} 点（{frac:.2%}）')

    channel_dirs = [
        ch for ch in sorted(os.listdir(raw_dir), key=natural_key)
        if os.path.isdir(os.path.join(raw_dir, ch))
        and not ch.lower().startswith(_SYNC_DIR_PREFIX)   # 同步目录保持原样
    ]

    segment_map = {}
    skipped = 0
    for ch in channel_dirs:
        try:
            segment_map[ch] = list_dat_segments(os.path.join(raw_dir, ch))
        except FileNotFoundError:
            skipped += 1

    MAX_WORKERS = slurm_scheduler.get_io_worker_count()

    # 阶段一：备份（先全部备份完，再开始改数据）
    if artifact_backup_enabled():
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            list(executor.map(backup_before_modify,
                              [f for files in segment_map.values() for f in files]))
    else:
        print('[伪迹去除] [WARN] BOC_ARTIFACT_NO_BACKUP 已设置：本次不备份，置零不可逆')

    # 阶段二：置零（多线程并行处理各通道）
    def _process_channel(item):
        ch_name, files = item
        try:
            return ch_name, zero_channel_segments(files, intervals), 'processed'
        except Exception as e:              # 单通道失败不影响其它通道的进度统计
            return ch_name, e, 'failed'

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(executor.map(_process_channel, segment_map.items()))

    processed = 0
    failed = 0
    masked_all = 0
    for idx, (_ch_name, payload, status) in enumerate(results, start=1):
        if status == 'processed':
            processed += 1
            masked_all += int(payload)
        else:
            failed += 1
            print(f'  [WARN] {_ch_name} 置零失败: {payload}')
        print(f'[伪迹去除] 通道进度 {idx}/{len(results)} ({idx * 100.0 / max(len(results), 1):5.1f}%)')

    print(f'[伪迹去除] 完成: 通道={processed}, 跳过={skipped}, 失败={failed}, '
          f'事件段={len(intervals)}, 置零点数={masked_all}')

    return {
        'channels': processed,
        'skipped_channels': skipped + failed,
        'events': len(intervals),
        'masked_points': int(masked_all),
        'total_points': int(sync_signal.size),
    }


# ==================== dat 文件合并工具 ====================

def merge_dat_files(source_paths, output_path, delete_sources=False):
    """将多个 dat 文件按顺序合并为一个

    Args:
        source_paths: 源 dat 文件路径列表
        output_path: 合并后的输出路径
        delete_sources: 合并完成后是否删除源文件

    Returns:
        合并后的文件路径
    """
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    if os.path.exists(output_path):
        print(f'[INFO] 合并文件已存在，跳过: {output_path}')
        return output_path

    expected_size = sum(os.path.getsize(p) for p in source_paths)

    with open(output_path, 'wb') as fout:
        for src in source_paths:
            with open(src, 'rb') as fin:
                shutil.copyfileobj(fin, fout)
            print(f'[INFO] 已合并: {os.path.basename(src)}')

    actual_size = os.path.getsize(output_path)
    if expected_size != actual_size:
        raise ValueError(f'合并文件大小不匹配: 预期{expected_size}, 实际{actual_size}')

    print(f'[INFO] 合并完成: {output_path} ({actual_size / 1024**3:.2f} GB)')

    # 删除源文件以节省空间
    if delete_sources:
        for src in source_paths:
            try:
                os.remove(src)
                print(f'[INFO] 已删除源文件: {src}')
            except Exception as e:
                print(f'[WARN] 删除源文件失败: {src}, {e}')

    return output_path


# ==================== 合并 dat 文件复用/重建工具 ====================

MERGED_DAT_META = "merged_dat_meta.json"


def _build_source_entries(project, labels, dat_filename):
    """根据 label 列表构造源文件元数据。

    Returns:
        sources: 源文件元数据列表
        all_exist: 是否全部源文件都存在
        expected_size: 源文件大小之和（字节）
    """
    sources = []
    all_exist = True
    expected_size = 0
    for lbl in labels:
        p = Path(project) / lbl / "raw" / dat_filename
        exists = p.exists()
        size = p.stat().st_size if exists else 0
        try:
            rel_path = str(p.relative_to(project))
        except ValueError:
            rel_path = str(p)
        sources.append({
            "label": lbl,
            "rel_path": rel_path,
            "size": size,
        })
        if not exists:
            all_exist = False
        expected_size += size
    return sources, all_exist, expected_size


def _sources_match_meta(sources, meta_sources):
    """比较当前源文件列表与元数据记录是否一致。

    允许源文件已被删除（此时 size 为 0），但不允许存在但大小改变。
    """
    if len(sources) != len(meta_sources):
        return False
    for s, ms in zip(sources, meta_sources):
        if s["label"] != ms.get("label"):
            return False
        if s["rel_path"] != ms.get("rel_path"):
            return False
        current_size = s["size"]
        meta_size = ms.get("size")
        if current_size != 0 and current_size != meta_size:
            return False
    return True


def write_merged_dat_meta(merged_raw_dir, dat_filename, sources, expected_size, data_type):
    """写合并 dat 的元数据文件。"""
    meta = {
        "dat_filename": dat_filename,
        "data_type": data_type,
        "expected_size": expected_size,
        "sources": sources,
        "created_at": datetime.datetime.now().isoformat(),
    }
    meta_path = Path(merged_raw_dir) / MERGED_DAT_META
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta_path


def load_merged_dat_meta(merged_raw_dir):
    """读合并 dat 的元数据文件，不存在或损坏时返回 None。"""
    meta_path = Path(merged_raw_dir) / MERGED_DAT_META
    if not meta_path.exists():
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN] 读取合并元数据失败: {meta_path}, {e}", flush=True)
        return None


def check_merged_dat_reusable(
    project_path,
    labels,
    dat_filename="combined_float32.dat",
    probe_filename=None,
    copy_probe=True,
    data_type="float32",
):
    """检查 sort_merged/raw/<dat_filename> 是否已存在且可用。

    Returns:
        (merged_dat_path, reusable, source_files, expected_size, meta)
        - reusable: bool，True 表示可以直接复用
        - expected_size: int or None，None 表示源文件不全无法计算
    """
    project = Path(project_path)
    merged_raw_dir = project / "sort_merged" / "raw"
    merged_raw_dir.mkdir(parents=True, exist_ok=True)
    merged_dat_path = merged_raw_dir / dat_filename

    # 复制探针配置
    if copy_probe and probe_filename and labels:
        probe_src = project / labels[0] / "raw" / probe_filename
        if probe_src.exists():
            shutil.copy2(probe_src, merged_raw_dir)

    sources, sources_all_exist, expected_size = _build_source_entries(project, labels, dat_filename)
    source_files = [project / s["rel_path"] for s in sources]
    meta = load_merged_dat_meta(merged_raw_dir)

    if not merged_dat_path.exists():
        return merged_dat_path, False, source_files, (expected_size if sources_all_exist else None), meta

    actual_size = merged_dat_path.stat().st_size

    # 1) 有元数据且完全匹配
    if meta and meta.get("dat_filename") == dat_filename:
        meta_size = meta.get("expected_size")
        if meta_size == actual_size and _sources_match_meta(sources, meta.get("sources", [])):
            print(f"[INFO] 使用已有合并文件（元数据校验通过）: {merged_dat_path}", flush=True)
            return merged_dat_path, True, source_files, actual_size, meta

    # 2) 无元数据或元数据不匹配，但源文件都在且大小匹配 -> 复用并补写元数据
    if sources_all_exist and actual_size == expected_size:
        print(f"[INFO] 使用已有合并文件（按源文件大小校验）: {merged_dat_path}", flush=True)
        write_merged_dat_meta(merged_raw_dir, dat_filename, sources, expected_size, data_type)
        return merged_dat_path, True, source_files, expected_size, meta

    # 3) 有元数据但校验不通过，且源文件缺失 -> 无法恢复
    if meta and not sources_all_exist:
        raise ValueError(
            f"合并文件 {merged_dat_path} 已存在但元数据校验失败，且源文件已缺失，无法重新合并。"
        )

    # 4) 无元数据且源文件缺失 -> 按用户要求直接复用（带警告）
    if not sources_all_exist:
        print(f"[WARN] 合并文件已存在但缺少源文件和元数据，将直接复用: {merged_dat_path}", flush=True)
        return merged_dat_path, True, source_files, actual_size, meta

    # 5) 源文件都在但大小不匹配 -> 删除旧文件重新合并
    print(f"[WARN] 已有合并文件大小不匹配或元数据异常，将重新合并: {merged_dat_path}", flush=True)
    merged_dat_path.unlink()
    return merged_dat_path, False, source_files, expected_size, meta


def merge_source_files_with_meta(source_files, output_path, data_type="float32"):
    """将多个源 dat 文件物理合并为一个，并写元数据文件。

    Args:
        source_files: 源 dat 文件 Path 列表
        output_path: 合并后的输出路径
        data_type: 数据类型字符串，写入元数据

    Returns:
        合并后的文件路径
    """
    output_path = Path(output_path)
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    expected_size = sum(p.stat().st_size for p in source_files)

    with open(output_path, 'wb') as fout:
        for src in source_files:
            with open(src, 'rb') as fin:
                shutil.copyfileobj(fin, fout)
            print(f'[INFO] 已合并: {src.name}')

    actual_size = output_path.stat().st_size
    if expected_size != actual_size:
        try:
            output_path.unlink()
        except Exception:
            pass
        raise ValueError(f'合并文件大小不匹配: 预期{expected_size}, 实际{actual_size}')

    # 构造并写入元数据
    project = output_dir.parent.parent  # sort_merged/raw -> project
    labels = []
    for src in source_files:
        try:
            rel = src.relative_to(project)
            # rel 形如 "label/raw/xxx.dat"
            labels.append(rel.parts[0])
        except ValueError:
            labels.append(src.parent.parent.name)
    sources, _, _ = _build_source_entries(project, labels, output_path.name)
    write_merged_dat_meta(output_dir, output_path.name, sources, expected_size, data_type)

    print(f'[INFO] 合并完成: {output_path} ({actual_size / 1024**3:.2f} GB)')
    return output_path


def prepare_merged_dat(
    project_path,
    labels,
    dat_filename="combined_float32.dat",
    probe_filename=None,
    copy_probe=True,
    data_type="float32",
):
    """对无需伪迹去除的场景，直接保证合并 dat 存在且有效。

    返回 dict:
        merged_dat_path: Path
        reused: bool
        source_files: List[Path]
        expected_size: int
    """
    merged_dat_path, reusable, source_files, expected_size, meta = check_merged_dat_reusable(
        project_path, labels, dat_filename, probe_filename, copy_probe, data_type
    )

    if reusable:
        return {
            "merged_dat_path": merged_dat_path,
            "reused": True,
            "source_files": source_files,
            "expected_size": expected_size,
        }

    if expected_size is None:
        missing = [p for p in source_files if not p.exists()]
        raise FileNotFoundError(f"合并文件不存在且以下源文件缺失: {missing}")

    print("[CURRENT] 合并数据", flush=True)
    merge_source_files_with_meta(source_files, merged_dat_path, data_type)
    actual_size = merged_dat_path.stat().st_size

    return {
        "merged_dat_path": merged_dat_path,
        "reused": False,
        "source_files": source_files,
        "expected_size": actual_size,
    }


# ==================== 新格式单dat文件伪迹去除 ====================

def find_combined_dat(raw_dir):
    """在raw目录下查找合并的dat文件"""
    dat_files = [f for f in os.listdir(raw_dir) if f.lower().endswith('.dat')]
    dat_files.sort(key=natural_key)
    if not dat_files:
        raise FileNotFoundError(f'目录下未找到 .dat 文件: {raw_dir}')

    # 优先选择 combined/merged/all 关键字的文件
    for name in ['combined', 'merged', 'all']:
        for f in dat_files:
            if name in f.lower():
                return os.path.join(raw_dir, f)

    # 否则选择最大的文件
    files_with_size = [(f, os.path.getsize(os.path.join(raw_dir, f))) for f in dat_files]
    files_with_size.sort(key=lambda x: x[1], reverse=True)
    return os.path.join(raw_dir, files_with_size[0][0])


def find_json_config(raw_dir):
    """在raw目录下查找JSON配置文件"""
    json_files = [f for f in os.listdir(raw_dir) if f.lower().endswith('.json')]
    if not json_files:
        return None

    # 优先选择包含chanMap的文件
    for f in json_files:
        try:
            full_path = os.path.join(raw_dir, f)
            with open(full_path, 'r', encoding='utf-8') as jf:
                data = json.load(jf)
                if 'chanMap' in data or 'n_chan' in data:
                    return full_path
        except:
            continue

    return os.path.join(raw_dir, json_files[0])


def _infer_dat_dtype(dat_path):
    """从 dat 文件名推断数据类型（转换产物命名为 combined_<dtype>.dat）。

    无法识别时回退 float32 并打印警告。
    """
    m = re.match(r'^combined_(.+)\.dat$', os.path.basename(dat_path), re.IGNORECASE)
    if m:
        try:
            return np.dtype(m.group(1))
        except TypeError:
            pass
    print(f'  [WARN] 无法从文件名推断数据类型，按 float32 处理: {dat_path}')
    return np.dtype('float32')


def apply_stim_artifact_removal_single_dat(raw_dir, sync_channel, time_pre_us, time_lag_us,
                                           fs=20000, sync_path=None):
    """
    对单dat文件格式（combined_*.dat）应用刺激伪迹去除

    Args:
        raw_dir: raw目录路径（含 combined_*.dat）
        sync_channel: 兼容参数。combined 文件里**没有**同步通道（BGI 只有 256 个
                      神经通道，第 0 列 = channel01_01），因此该参数不再用于取信号。
        time_pre_us: 刺激前额外置零时间（微秒）
        time_lag_us: 刺激后额外置零时间（微秒）
        fs: 采样率
        sync_path: 原始记录的 Raw 目录或其中的 sync 子目录；**可省略**。
                   省略时自动查找：环境变量 BOC_SYNC_PATH →
                   <raw_dir>/bgi_source.json（数据整合时写入）→ raw_dir 本身。
                   仍找不到就跳过置零（不修改数据）。

    Returns:
        dict: 处理结果
    """
    # 查找dat文件
    dat_path = find_combined_dat(raw_dir)
    print(f'  [伪迹去除] 数据文件: {dat_path}')

    # 查找JSON配置获取通道数
    json_path = find_json_config(raw_dir)
    n_chan = 256  # 默认值

    if json_path:
        print(f'  [伪迹去除] 配置文件: {json_path}')
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
            n_chan = int(cfg.get('n_chan', 256))
            print(f'  [伪迹去除] 通道数: {n_chan}')
        except Exception as e:
            print(f'  [WARN] JSON配置读取失败，使用默认值: {e}')
    else:
        print(f'  [WARN] 未找到JSON配置文件，使用默认通道数: {n_chan}')

    # 从文件名推断数据类型（转换产物命名为 combined_<dtype>.dat）
    dat_dtype = _infer_dat_dtype(dat_path)
    print(f'  [伪迹去除] 数据类型: {dat_dtype.name}')

    # 获取文件大小并计算数据维度
    file_size = os.path.getsize(dat_path)
    total_samples = file_size // dat_dtype.itemsize

    if total_samples % n_chan != 0:
        raise ValueError(
            f'数据文件大小不匹配: 文件大小={file_size}, 通道数={n_chan}'
        )

    n_samples = total_samples // n_chan
    print(f'  [伪迹去除] 数据维度: {n_chan} 通道 x {n_samples} 采样点 ({n_samples / fs:.2f}秒)')

    # ── 同步信号：必须来自原始记录的 sync* 目录 ──
    # 原实现在 combined 里取第 sync_channel 列当同步（默认 0 = channel01_01 神经
    # 电极），实测会导致 46 万段 / 50% 置零。combined 文件本身不含同步通道，
    # 因此这里要求显式提供 sync_path，找不到就中止（不写盘）。
    if not sync_path:
        sync_path = auto_find_sync_path(raw_dir)
    if not sync_path:
        print('  [伪迹去除] 未找到同步信号来源（未配置 SYNC_PATH，且本工程没有 '
              'bgi_source.json）→ 跳过置零，数据保持原样')
        return {
            'channels': n_chan,
            'events': 0,
            'masked_points': 0,
            'total_points': int(n_samples * n_chan),
        }
    sync_dir = resolve_sync_path(sync_path)
    sync_signal, _ = read_sync_uint32(sync_dir)
    print(f'  [伪迹去除] 同步源: {sync_dir}'
          f'（{classify_sync(sync_signal)}，{sync_signal.size / fs:.1f}s）')
    if sync_signal.size != n_samples:
        print(f'  [WARN] 同步长度 {sync_signal.size} ≠ 数据长度 {n_samples} 采样点，'
              f'区间将按较小者截断')

    # 构建伪迹区间 + 熔断检查（都在写盘之前）
    intervals, _ = build_stim_intervals(
        sync_signal=sync_signal,
        fs=fs,
        time_pre_us=time_pre_us,
        time_lag_us=time_lag_us,
    )

    if not intervals:
        return {
            'channels': n_chan,
            'events': 0,
            'masked_points': 0,
            'total_points': int(n_samples * n_chan),
        }

    total_masked, frac = check_interval_safety(intervals, n_samples, fs)
    print(f'  [伪迹去除] 待置零 {len(intervals)} 段 / {total_masked} 点（{frac:.2%}）')

    # 备份（成功后保留，保证可回滚）
    if artifact_backup_enabled():
        backup_before_modify(dat_path)
    else:
        print('  [伪迹去除] [WARN] BOC_ARTIFACT_NO_BACKUP 已设置：本次不备份，置零不可逆')

    # 内存映射文件 (n_samples, n_channels)，所有通道同时置零
    arr = np.memmap(dat_path, dtype=dat_dtype, mode='r+', shape=(n_samples, n_chan))
    progress_len = 0
    total_masked_all = 0
    for s, e in intervals:
        if s >= n_samples:
            break
        e2 = min(int(e), n_samples)
        if e2 <= s:
            continue
        arr[s:e2, :] = 0.0
        total_masked_all += (e2 - s) * n_chan

        progress_text = (
            f'[伪迹去除] 区间 {len(intervals)} 个 '
            f'({(e2 / n_samples * 100):5.1f}%)'
        )
        progress_len = refresh_status_line(progress_text, progress_len)

    arr.flush()
    del arr

    if progress_len > 0:
        print()  # 换行

    return {
        'channels': n_chan,
        'events': len(intervals),
        'masked_points': int(total_masked_all),
        'total_points': int(n_samples * n_chan),
    }


def refresh_status_line(text, last_len):
    """刷新状态行"""
    pad = ''
    if last_len > len(text):
        pad = ' ' * (last_len - len(text))
    sys.stdout.write('\r' + text + pad)
    sys.stdout.flush()
    return len(text)


class _KilosortProgressReporter:
    """
    Kilosort4 子进程进度报告器。

    Kilosort4 内部通过 .emit(int) 报告每个 batch/center 的局部进度（0-100）。
    本类检测步骤切换，将局部进度映射为整体进度 10%-95%，
    并通过 [PROGRESS] 消息输出给父进程解析。
    """

    # 各 emit 步骤的预估时间权重（spikedetect, cluster1, extract, cluster2）
    _EMIT_STEP_WEIGHTS = [0.20, 0.08, 0.30, 0.12]
    _START = 10
    _END = 95
    _PRE_EMIT = 0.15   # 预处理 + 漂移校正（无 emit，先占 15% 进度）
    _POST_EMIT = 0.15  # 合并 + 保存（无 emit，最后占 15% 进度）

    def __init__(self, silent=False, sub_name=None, progress_file=None, start_pct=10, end_pct=95):
        self._silent = silent
        self._sub_name = sub_name
        self._progress_file = progress_file
        self._start_pct = start_pct
        self._end_pct = end_pct
        self._step = 0
        self._prev_local = 0
        self._last_overall = self._start_pct
        self._last_file_pct = -1  # 上次写入进度文件的值，避免重复写
        self._emit_total = sum(self._EMIT_STEP_WEIGHTS)
        self._total = self._PRE_EMIT + self._emit_total + self._POST_EMIT

    def emit(self, pct: int):
        """Kilosort4 回调：报告当前步骤内的局部进度（0-100）。"""
        pct = max(0, min(100, int(pct)))

        # 检测步骤切换：局部进度从高位回落到低位
        if pct < self._prev_local - 50:
            self._step += 1
        self._prev_local = pct

        # 将步骤内进度映射为整体进度
        if self._step < len(self._EMIT_STEP_WEIGHTS):
            cum = self._PRE_EMIT + sum(self._EMIT_STEP_WEIGHTS[:self._step])
            step_w = self._EMIT_STEP_WEIGHTS[self._step]
            frac = (cum + step_w * pct / 100.0) / self._total
            overall = int(self._start_pct + frac * (self._end_pct - self._start_pct))
        else:
            overall = max(self._last_overall, self._end_pct - 5)

        overall = min(self._end_pct, max(self._start_pct, overall))

        # 进度值变化时才写入文件，避免 Kilosort hot path 上的重复磁盘 I/O
        if self._progress_file and overall != self._last_file_pct:
            self._last_file_pct = overall
            try:
                with open(self._progress_file, 'w') as f:
                    f.write(str(overall))
            except Exception:
                pass

        if self._silent:
            # 并行模式：输出 [SUB_PROGRESS] 供父进程解析
            if self._sub_name and overall - self._last_overall >= 3:
                self._last_overall = overall
                print(f"[SUB_PROGRESS] {self._sub_name}:{overall}", flush=True)
            return

        # 串行模式：输出 [PROGRESS]
        if overall - self._last_overall >= 3:
            self._last_overall = overall
            print(f"[PROGRESS] {overall}%", flush=True)


class sorting_data():

    def __init__(self, project_path, sub_path, data_dtype, sampling_rate, data_format,
                 ignore_channels=None, artifact_removal_data=None, max_workers=0, kilosort_settings=None):
        """
        初始化排序数据

        Args:
            project_path: 项目路径
            sub_path: 子项目名称列表
            data_dtype: 数据类型
            sampling_rate: 采样率
            data_format: 数据格式
            ignore_channels: 排除的通道号
            artifact_removal_data: 伪迹去除数据列表，格式:
                [
                    {
                        'data_label': 'sti',       # 标签名称（必须）
                        'time_pre_us': 80,         # 刺激前置零时间（微秒），可选，默认80
                        'time_lag_us': 2500,        # 刺激后置零时间（微秒），可选，默认2500
                        'sync_channel': 0,          # 同步通道索引（从0开始），可选，默认0
                    },
                    ...
                ]
            max_workers: 并行排序最大并发数，0=自动检测（默认），1=串行
        """
        self.project_path = project_path
        self.sub_name = sub_path
        self.sampling_rate = sampling_rate
        self.dtype = data_dtype
        self.data_format = data_format
        self.ignore_channels = ignore_channels
        # BGI 格式默认排除 36 个刺激电极通道（详见 BGI_STIM_ELECTRODE_CHANNELS 注释）
        if str(self.data_format or "").upper() == "BGI":
            self.ignore_channels, _applied = bgi_default_ignore(ignore_channels)
            if _applied:
                print(f"[INFO] BGI 格式默认排除 {len(BGI_STIM_ELECTRODE_CHANNELS)} 个刺激电极通道"
                      f"（bad_channels={BGI_STIM_ELECTRODE_CHANNELS}）。")
                print("[INFO] 如需保留刺激电极：ignore_channels 传 none；"
                      "或自行指定通道列表覆盖默认。")
        self.artifact_removal_data = artifact_removal_data or []
        self.max_workers = max_workers
        self.kilosort_settings = kilosort_settings or {}

    def _detect_data_format(self, raw_path):
        """
        检测数据格式

        Returns:
            'single_dat': 单dat文件格式（combined_*.dat）
            'multi_dat': 多dat文件格式（每个通道一个dat）
            None: 无法确定
        """
        if not os.path.exists(raw_path):
            return None

        dat_files = [f for f in os.listdir(raw_path) if f.lower().endswith('.dat')]
        if not dat_files:
            return None

        # 检查是否有combined/merged等关键字的文件
        for f in dat_files:
            if 'combined' in f.lower() or 'merged' in f.lower():
                return 'single_dat'

        # 检查是否是多dat格式（channel*_*.dat）
        for f in dat_files:
            if '_' in f and f.lower().startswith('channel'):
                return 'multi_dat'

        # 如果只有一个dat文件，检查是否为单文件格式
        if len(dat_files) == 1:
            return 'single_dat'

        return 'multi_dat'

    def _parse_ignore_channels(self, ignore_channels):
        """
        解析 ignore_channels 参数，支持多种格式

        Args:
            ignore_channels: 字符串格式的通道号，如 "32" 或 "3,5,10"

        Returns:
            list[int] 或 None: 解析后的通道号列表，如果为空或无效则返回 None
        """
        if not ignore_channels:
            return None

        if isinstance(ignore_channels, (list, tuple)):
            return list(ignore_channels)

        ignore_channels = str(ignore_channels).strip()
        if not ignore_channels:
            return None

        # 尝试解析为逗号分隔的数字列表
        result = []
        for item in ignore_channels.split(','):
            item = item.strip()
            if item:
                try:
                    result.append(int(item))
                except ValueError:
                    pass

        return result if result else None

    def _do_artifact_removal(self, sub_dir_name, main_path=None):
        """
        对指定数据执行伪迹去除

        Args:
            sub_dir_name: 子目录名称
            main_path: 父目录路径（合并模式下需要）
        """
        if not self.artifact_removal_data:
            return

        for artifact_item in self.artifact_removal_data:
            label = artifact_item.get('data_label', '')

            # 检查是否匹配当前子项目
            if label != sub_dir_name:
                continue

            # 确定raw路径
            if main_path:
                # 合并模式
                raw_path = os.path.join(main_path, sub_dir_name, 'raw')
            else:
                # 独立模式
                raw_path = os.path.join(self.project_path, sub_dir_name, 'raw')

            if not os.path.exists(raw_path):
                print(f'[WARN] Raw目录不存在: {raw_path}')
                continue

            # 获取伪迹去除参数
            time_pre_us = float(artifact_item.get('time_pre_us', DEFAULT_TIME_PRE_US))
            time_lag_us = float(artifact_item.get('time_lag_us', DEFAULT_TIME_LAG_US))
            sync_channel = artifact_item.get('sync_channel', DEFAULT_SYNC_CHANNEL_NEW)
            sync_path = artifact_item.get('sync_path')      # 原始 Raw 目录 / sync 子目录

            print(f'[INFO] 执行伪迹去除: {sub_dir_name}')
            print(f'  [参数] PRE_US={time_pre_us}, LAG_US={time_lag_us}, '
                  f'SYNC_PATH={sync_path or "(未提供)"}')

            try:
                # 检测数据格式
                data_format = self._detect_data_format(raw_path)
                print(f'  [检测] 数据格式: {data_format}')

                if data_format == 'single_dat':
                    # 单dat文件格式：combined 里没有同步通道，必须显式给 sync_path
                    ar = apply_stim_artifact_removal_single_dat(
                        raw_dir=raw_path,
                        sync_channel=sync_channel,
                        time_pre_us=time_pre_us,
                        time_lag_us=time_lag_us,
                        fs=self.sampling_rate,
                        sync_path=sync_path,
                    )
                    ratio = 100.0 * ar['masked_points'] / ar['total_points'] if ar['total_points'] > 0 else 0.0
                    print(
                        f'  [伪迹去除] 已执行: 通道={ar["channels"]}, '
                        f'事件段={ar["events"]}, 置零点数={ar["masked_points"]} ({ratio:.3f}%)'
                    )
                elif data_format == 'multi_dat':
                    # 多dat文件格式（旧格式）：BGI 会自动改用 Raw/sync* 目录
                    ar = apply_stim_artifact_removal(
                        raw_dir=raw_path,
                        sync_channel=artifact_item.get('sync_channel',
                                                       DEFAULT_SYNC_CHANNEL_OLD),
                        time_pre_us=time_pre_us,
                        time_lag_us=time_lag_us,
                        fs=self.sampling_rate,
                    )
                    ratio = 100.0 * ar['masked_points'] / ar['total_points'] if ar['total_points'] > 0 else 0.0
                    print(
                        f'  [伪迹去除] 已执行: 通道={ar["channels"]}, 跳过={ar.get("skipped_channels", 0)}, '
                        f'事件段={ar["events"]}, 置零点数={ar["masked_points"]} ({ratio:.3f}%)'
                    )
                else:
                    print(f'  [WARN] 无法确定数据格式，跳过伪迹去除')
            except Exception as e:
                print(f'  [WARN] 伪迹去除失败: {e}')

    def run_sorting(self):
        """执行排序"""

        # 判断是否为合并项目
        judge_merger = os.path.basename(self.project_path)

        if judge_merger == "sort_merged":
            # ========== 合并模式 ==========
            results_dir = os.path.join(self.project_path, "sort")
            os.makedirs(results_dir, exist_ok=True)
            print(f"[INFO] 输出路径：{results_dir}")

            main_path = os.path.dirname(self.project_path)
            total_subs = len(self.sub_name)
            dat_filename = f"combined_{self.dtype}.dat"
            merged_raw_dir = os.path.join(self.project_path, "raw")
            merged_dat_path = os.path.join(merged_raw_dir, dat_filename)

            # 先判断合并文件是否已存在且有效；若有效则跳过伪迹去除与物理合并
            # 注意：self.project_path 是 .../sort_merged，而源文件在父目录下，因此传父目录
            merged_dat_path_obj, reusable, source_files, expected_size, meta = check_merged_dat_reusable(
                project_path=main_path,
                labels=self.sub_name,
                dat_filename=dat_filename,
                probe_filename=f"{self.data_format}.json",
                copy_probe=True,
                data_type=self.dtype,
            )

            if reusable:
                print("[CURRENT] Kilosort 排序（复用已有合并数据）", flush=True)
                print("[PROGRESS] 35%", flush=True)
                self.run_sorting_main(results_dir, merged_raw_dir, str(merged_dat_path_obj),
                                      start_pct=35, end_pct=100)
            else:
                # 需要重新合并：先并行执行伪迹去除
                data_files = [None] * total_subs
                MAX_WORKERS = slurm_scheduler.get_io_worker_count()

                def _artifact_removal_task(sub_dir_name):
                    import sys
                    sys.stdout.flush()
                    self._do_artifact_removal(sub_dir_name, main_path=main_path)
                    # 获取dat文件路径
                    raw_path = os.path.join(main_path, sub_dir_name, "raw")
                    dat_files_list = [f for f in os.listdir(raw_path) if f.lower().endswith('.dat')]
                    dat_path = os.path.join(raw_path, dat_files_list[0])
                    return dat_path

                print("[CURRENT] 伪迹去除", flush=True)
                print("[PROGRESS] 0%", flush=True)
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                    futures = {
                        executor.submit(_artifact_removal_task, name): i
                        for i, name in enumerate(self.sub_name)
                    }
                    completed = 0
                    for future in as_completed(futures):
                        idx = futures[future]
                        data_files[idx] = future.result()
                        completed += 1
                        pct = int(25 * completed / total_subs)
                        print(f"[PROGRESS] {pct}%", flush=True)

                print("[CURRENT] 合并数据", flush=True)
                print("[PROGRESS] 25%", flush=True)
                # 物理合并并写元数据
                merge_source_files_with_meta(
                    [Path(p) for p in data_files], merged_dat_path, data_type=self.dtype
                )
                print("[PROGRESS] 35%", flush=True)

                # 用合并后的 dat 运行 Kilosort（进度 35% → 100%）
                print("[CURRENT] Kilosort 排序", flush=True)
                self.run_sorting_main(results_dir, merged_raw_dir, merged_dat_path,
                                      start_pct=35, end_pct=100)

            # Kilosort 完成后删除源 dat 文件（避免 NFS .nfs 残留）
            for src in source_files:
                try:
                    if src.exists():
                        src.unlink()
                        print(f'[INFO] 已删除源文件: {src}')
                except Exception as e:
                    print(f'[WARN] 删除源文件失败: {src}, {e}')

        else:
            # ========== 独立模式 ==========
            if len(self.sub_name) > 1 and self.max_workers != 1:
                self._run_sorting_parallel()
            else:
                self._run_sorting_sequential()

    def _run_sorting_sequential(self):
        """串行处理独立模式下的所有子实验（向后兼容）"""
        failed = []
        for sub_dir_name in self.sub_name:
            try:
                print(f"[CURRENT] {sub_dir_name}")
                results_dir = os.path.join(self.project_path, sub_dir_name, "sort")
                os.makedirs(results_dir, exist_ok=True)
                print(f"[INFO] 输出路径：{results_dir}")

                self._do_artifact_removal(sub_dir_name)

                raw_path = os.path.join(self.project_path, sub_dir_name, "raw")
                if not os.path.isdir(raw_path):
                    raise FileNotFoundError(f"raw 目录不存在: {raw_path}")
                dat_files_list = [f for f in os.listdir(raw_path) if f.lower().endswith('.dat')]
                if not dat_files_list:
                    raise FileNotFoundError(f"raw 目录下没有 .dat 数据文件: {raw_path}")
                dat_path = os.path.join(self.project_path, sub_dir_name, "raw", dat_files_list[0])

                self.run_sorting_main(results_dir, raw_path, dat_path)
            except Exception as e:
                failed.append((sub_dir_name, str(e)))
                print(f"[ERROR] 失败：{sub_dir_name} - {e}")

        if failed:
            print(f"\n[SUMMARY] 总计：{len(self.sub_name)} | 失败：{len(failed)}")
            for sub_name, err in failed:
                print(f"  [FAILED] {sub_name}: {err}")
            if len(failed) == len(self.sub_name):
                raise Exception(f"所有子实验排序失败: {failed[0][1]}")

    class _TaskSkip:
        """用于 _run_sorting_parallel 标识需要跳过的子实验"""
        def __init__(self, name, reason):
            self.name = name
            self.reason = reason

    def _run_sorting_parallel(self):
        """并行处理独立模式下的所有子实验（带子实验进度文件轮询）"""
        import tempfile
        import threading
        import time

        # Step 1: 并行执行伪迹去除（层面2：多子目录间并行）
        MAX_WORKERS = slurm_scheduler.get_io_worker_count()

        def _artifact_task(sub_dir_name):
            try:
                print(f"[CURRENT] {sub_dir_name}")
                self._do_artifact_removal(sub_dir_name)
                results_dir = os.path.join(self.project_path, sub_dir_name, "sort")
                raw_path = os.path.join(self.project_path, sub_dir_name, "raw")
                if not os.path.isdir(raw_path):
                    return sorting_data._TaskSkip(sub_dir_name, f"raw 目录不存在: {raw_path}")
                dat_files_list = [f for f in os.listdir(raw_path) if f.lower().endswith('.dat')]
                if not dat_files_list:
                    return sorting_data._TaskSkip(sub_dir_name, f"raw 目录下没有 .dat 数据文件: {raw_path}")
                dat_path = os.path.join(raw_path, dat_files_list[0])
                return (sub_dir_name, results_dir, raw_path, dat_path)
            except Exception as e:
                return sorting_data._TaskSkip(sub_dir_name, str(e))

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            _artifact_results = list(executor.map(_artifact_task, self.sub_name))

        sort_tasks = []
        skipped_tasks = []
        for item in _artifact_results:
            if isinstance(item, sorting_data._TaskSkip):
                skipped_tasks.append((item.name, item.reason))
                print(f"[SKIP] {item.name}: {item.reason}")
            else:
                sort_tasks.append(item)

        # Step 2: 计算并发数
        if not sort_tasks:
            print(f"\n[ERROR] 所有子实验均不符合排序条件，无法继续并行排序。")
            for sub_name, reason in skipped_tasks:
                print(f"  [SKIP] {sub_name}: {reason}")
            raise Exception("所有子实验均不符合排序条件")

        slots = auto_detect_gpu_slots(self.data_format) if self.max_workers == 0 else self.max_workers
        max_workers = min(len(sort_tasks), slots)
        print(f"[INFO] 并行排序：{len(sort_tasks)} 个子实验，并发数={max_workers} (GPU slots={slots})")

        # Step 3: 为每个子实验创建进度文件
        progress_files = {}
        for task in sort_tasks:
            sub_name = task[0]
            progress_files[sub_name] = os.path.join(
                tempfile.gettempdir(), f"sort_progress_{sub_name}_{os.getpid()}.txt"
            )

        # Step 4: 启动轮询线程，读取子进程进度文件并输出 [SUB_PROGRESS]
        stop_polling = threading.Event()
        last_pcts = {}

        def _poll_progress():
            while not stop_polling.is_set():
                for sub_name, pf in progress_files.items():
                    if os.path.exists(pf):
                        try:
                            with open(pf, 'r') as f:
                                pct_str = f.read().strip()
                                if pct_str:
                                    pct = int(pct_str)
                                    if pct != last_pcts.get(sub_name, -1):
                                        last_pcts[sub_name] = pct
                                        print(f"[SUB_PROGRESS] {sub_name}:{pct}", flush=True)
                        except Exception:
                            pass
                time.sleep(0.5)

        poll_thread = threading.Thread(target=_poll_progress, daemon=True)
        poll_thread.start()

        # Step 5: 并行排序
        completed = 0
        failed = []

        with ProcessPoolExecutor(**_process_pool_kwargs(max_workers)) as executor:
            futures = {
                executor.submit(self._worker_sort, task, self.dtype, self.sampling_rate,
                              self.data_format, self.ignore_channels, progress_files[task[0]], max_workers,
                              self.kilosort_settings): task[0]
                for task in sort_tasks
            }
            _SORT_TIMEOUT = 7200  # 单任务最长等待 2 小时
            try:
                for future in as_completed(futures, timeout=_SORT_TIMEOUT):
                    sub_name = futures[future]
                    try:
                        result = future.result()
                        if result.get("success"):
                            completed += 1
                            print(f"[INFO] 完成：{sub_name} ({completed}/{len(sort_tasks)})")
                        else:
                            failed.append((sub_name, result.get("error")))
                            print(f"[ERROR] 失败：{sub_name} - {result.get('error')}")
                    except Exception as e:
                        failed.append((sub_name, str(e)))
                        print(f"[ERROR] 异常：{sub_name} - {e}")

                    overall_pct = int(100 * completed / len(sort_tasks))
                    print(f"[PROGRESS] {overall_pct}%")
                    sys.stdout.flush()
            except TimeoutError:
                unfinished = [n for f, n in futures.items() if not f.done()]
                print(f"[ERROR] 并行排序超时（>{_SORT_TIMEOUT}s），强制终止 {len(unfinished)} 个未完成任务：{unfinished}", flush=True)
                for f in futures:
                    f.cancel()
                for n in unfinished:
                    failed.append((n, f"排序超时（>{_SORT_TIMEOUT}s）"))

        # Step 6: 停止轮询并清理进度文件
        stop_polling.set()
        poll_thread.join(timeout=2.0)
        for pf in progress_files.values():
            try:
                if os.path.exists(pf):
                    os.remove(pf)
            except Exception:
                pass

        # 汇总
        total_count = len(sort_tasks) + len(skipped_tasks)
        print(f"\n[SUMMARY] 总计：{total_count} | 成功：{completed} | 失败：{len(failed)} | 跳过：{len(skipped_tasks)}")
        for sub_name, err in failed:
            print(f"  [FAILED] {sub_name}: {err}")
        for sub_name, reason in skipped_tasks:
            print(f"  [SKIP] {sub_name}: {reason}")

    @staticmethod
    def _worker_sort(task_tuple, dtype, sampling_rate, data_format, ignore_channels, progress_file=None, max_workers: int = 1, kilosort_settings=None):
        """Worker 函数：在独立进程中执行单个子实验的 sorting"""
        sub_name, results_dir, raw_path, dat_path = task_tuple

        # 限制子进程 CPU 线程数：本地总预算 os.cpu_count()//4，按并行任务数平分
        t = slurm_scheduler.get_kilosort_cpu_threads(max_workers)
        for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
            os.environ[k] = str(t)
        # 强制 matplotlib 使用 Agg 后端，避免 fork 后 Qt 死锁
        os.environ["MPLBACKEND"] = "Agg"

        sorter = sorting_data.__new__(sorting_data)
        sorter.dtype = np.dtype(dtype)
        sorter.sampling_rate = sampling_rate
        sorter.data_format = data_format
        sorter.ignore_channels = ignore_channels
        sorter.kilosort_settings = kilosort_settings or {}

        try:
            sorter.run_sorting_main(results_dir, raw_path, dat_path, silent=True, sub_name=sub_name, progress_file=progress_file)
            return {"success": True, "sub_name": sub_name}
        except Exception as e:
            import traceback
            return {"success": False, "sub_name": sub_name, "error": str(e) + "\n" + traceback.format_exc()}

    def run_sorting_main(self, results_dir, raw_path, dat_path, silent=False, sub_name=None, progress_file=None, start_pct=10, end_pct=95):
        """执行Kilosort排序

        Args:
            results_dir: 结果输出目录
            raw_path: raw 数据目录
            dat_path: dat 文件路径
            silent: 若为 True，不输出 [PROGRESS]（用于并行子进程）
            sub_name: 子实验名称（用于并行模式输出 [SUB_PROGRESS]）
            progress_file: 进度文件路径（并行模式供父进程轮询）
        """

        def load_probe_json(filename):
            """从 JSON 文件加载 probe 配置"""
            with open(filename, 'r', encoding='utf-8') as f:
                loaded_dict = json.load(f)
            return loaded_dict

        probe_path = os.path.join(raw_path, f"{self.data_format}.json")
        if not os.path.exists(probe_path):
            # 尝试找出实际存在的 probe 文件，给用户更明确的提示
            actual_probes = [f for f in os.listdir(raw_path) if f.endswith('.json')] if os.path.isdir(raw_path) else []
            if actual_probes:
                actual_format = actual_probes[0].replace('.json', '')
                raise FileNotFoundError(
                    f"探针配置文件不匹配：期望 [{self.data_format}.json]，"
                    f"但实际找到 [{actual_probes[0]}]。"
                    f"请在 UI 的「原始数据」页面选择正确的数据格式 [{actual_format}] 后重新导入数据。"
                )
            else:
                raise FileNotFoundError(
                    f"找不到探针配置文件：{probe_path}。"
                    f"请先在「原始数据」页面完成数据导入。"
                )

        raw_probe = load_probe_json(probe_path)

        probe = {
            "chanMap": np.array(raw_probe.get("chanMap", []), dtype=np.int64),
            "xc": np.array(raw_probe.get("xc", []), dtype=np.float32),
            "yc": np.array(raw_probe.get("yc", []), dtype=np.float32),
            "kcoords": np.array(raw_probe.get("kcoords", []), dtype=np.int64),
            "n_chan": int(raw_probe.get("n_chan", 0)),
            "diameter_um": float(raw_probe.get("diameter_um", 12.0)),
        }

        # Kilosort settings
        fmt_upper = str(self.data_format).upper()
        batch_size = 40000 if "MAXWELL" in fmt_upper else int(round(2 * float(self.sampling_rate)))
        settings = {
            'nt': 61,
            "n_chan_bin": probe["n_chan"],
            "fs": self.sampling_rate,
            "batch_size": batch_size,
            
            # === MEA 核心修改 ===
            'highpass_cutoff': 300,     # 你已设
            'nblocks': 0,
            'dmin': 100,
            'dminx': 100,
            'min_template_size': 40,
            'whitening_range': 16,      # 新增：避免全局过度白化
            
            # 检测阈值（先默认，Phy 后迭代）
            'Th_universal': 9,
            'Th_learned': 8,
            
            'nearest_chans': 8,
            'nearest_templates': 16,
            'max_channel_distance': 125,  # 默认 32 针对 Neuropixels，100 μm MEA 需覆盖相邻电极间距
            # x_centers 与探针相关（阵列列数：BGI 16 / MaxWell 32 / MCS 8），
            # 在高级参数中按需设置；未设置时由 Kilosort 自动估计
            'templates_from_data': True,
            'n_pcs': 8,
            
            # 伪迹与范围（按需启用）
            # 'artifact_threshold': 50,   # 有刺激伪迹时取消注释
            'tmin': 0,
            'tmax': float('inf'),
            'duplicate_spike_ms': 0.25,
            'acg_threshold': 0.2,
            'ccg_threshold': 0.25,
        }

        # GUI 高级参数覆盖默认值；do_CAR 单独提取传给 run_kilosort
        user_settings = dict(self.kilosort_settings or {})
        do_car = bool(user_settings.pop('do_CAR', True))
        for key, value in user_settings.items():
            if value is None:
                continue  # 例如 artifact_threshold 留空 = 不启用
            settings[key] = value
        print(f"[INFO] Kilosort settings: {settings}", flush=True)
        print(f"[INFO] do_CAR: {do_car}", flush=True)



        print("[INFO] 开始运行 Kilosort4 ...")
        sys.stdout.flush()
        if not silent:
            print("[PROGRESS] 10%")
            sys.stdout.flush()

        # 创建进度报告器，Kilosort4 内部通过 .emit() 逐 batch 更新进度
        prog_reporter = _KilosortProgressReporter(silent=silent, sub_name=sub_name, progress_file=progress_file, start_pct=start_pct, end_pct=end_pct)

        ops, st, clu, tF, Wall, similar_templates, is_ref, \
            est_contam_rate, kept_spikes = run_kilosort(
                settings=settings,
                probe=probe,
                filename=dat_path,
                results_dir=results_dir,
                data_dtype=self.dtype,
                do_CAR=do_car,
                invert_sign=False,
                device=None,
                progress_bar=prog_reporter,
                verbose_console=True,
                verbose_log=True,
                bad_channels=self._parse_ignore_channels(self.ignore_channels),
            )

        # 完成时写入 100% 到进度文件，确保并行弹窗显示完成状态
        if progress_file:
            try:
                with open(progress_file, 'w') as f:
                    f.write("100")
            except Exception:
                pass

        if not silent:
            print("[PROGRESS] 100%")
            sys.stdout.flush()
        print("\n[DONE] Kilosort4 排序完成！")
        print(f"[INFO] 结果文件位于：{results_dir}")
        print("[INFO] 使用 phy 打开展示：")

        # 显式释放 GPU 显存（Python 3.10 下 worker 进程复用，此处为主要清理手段；3.11+ 另有 max_tasks_per_child=1 兜底）
        try:
            import torch
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass

        # 修复 params.py 中的 dat_path：指向真实数据文件
        params_py = os.path.join(results_dir, "params.py")
        if os.path.exists(params_py):
            with open(params_py, 'r', encoding='utf-8') as f:
                content = f.read()
            target = str(dat_path).replace("\\", "/")
            new_content, n = re.subn(
                r"(?m)^(\s*dat_path\s*=\s*)(?:\[[^\]]*\]|'[^']*'|\"[^\"]*\")",
                rf"\1'{target}'",
                content,
            )
            if n > 0 and new_content != content:
                with open(params_py, 'w', encoding='utf-8') as f:
                    f.write(new_content)
                print(f"[INFO] 已修复 {params_py} 中的 dat_path 为：{dat_path}")

        return


if __name__ == "__main__":

    import ast
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--sub_path")
    parser.add_argument("--project_path")
    parser.add_argument("--dtype")
    parser.add_argument("--sampling_rate")
    parser.add_argument("--data_format")
    parser.add_argument("--ignore_channels",
                        help="排除的通道号（逗号分隔）。留空且 data_format=BGI 时"
                             "默认排除 36 个刺激电极（每 3 行×每 3 列）；"
                             "传 none 表示明确不排除任何通道")
    parser.add_argument("--artifact_removal_data")  # JSON格式的伪迹去除数据
    parser.add_argument("--kilosort_settings")  # JSON格式的Kilosort高级参数
    parser.add_argument("--max_workers", type=int, default=1,
                        help="并行排序最大并发数，0=自动检测，1=串行（默认）")
    args = parser.parse_args()

    # 处理sub_path参数
    try:
        sub_path = ast.literal_eval(args.sub_path)
        if isinstance(sub_path, str):
            sub_path = [sub_path]
    except (ValueError, SyntaxError):
        sub_path = [args.sub_path]

    # 处理ignore_channels参数
    ignore_channels = args.ignore_channels.strip() if args.ignore_channels else None

    # 处理artifact_removal_data参数
    artifact_removal_data = None
    if args.artifact_removal_data:
        try:
            import json as json_module
            artifact_removal_data = json_module.loads(args.artifact_removal_data)
        except Exception as e:
            print(f"[WARN] 伪迹去除数据解析失败: {e}")

    # 处理kilosort_settings参数
    kilosort_settings = None
    if args.kilosort_settings:
        try:
            import json as json_module
            kilosort_settings = json_module.loads(args.kilosort_settings)
        except Exception as e:
            print(f"[WARN] Kilosort高级参数解析失败，使用默认值: {e}")

    sorting = sorting_data(
        args.project_path, sub_path,
        args.dtype, int(args.sampling_rate), args.data_format,
        ignore_channels=ignore_channels,
        artifact_removal_data=artifact_removal_data,
        max_workers=args.max_workers,
        kilosort_settings=kilosort_settings,
    )

    sorting.run_sorting()
