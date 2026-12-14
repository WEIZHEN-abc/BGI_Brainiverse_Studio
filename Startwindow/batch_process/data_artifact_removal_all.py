
import os
import re
import sys
import json
import dataclasses
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import slurm_scheduler
except ImportError:
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import slurm_scheduler

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise SystemExit(
        "缺少依赖 numpy。请先安装：\n"
        "  pip install numpy"
    ) from exc

# =========== 配置 ===========
SAMPLE_RATE = 20000  # 20 kHz
# ============================

# 电刺激伪迹去除（固定算法参数）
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

DEFAULT_SYNC_CHANNEL = 0  # 兼容参数；combined 文件里没有同步通道，不再用于取信号
DEFAULT_TIME_PRE_US = 80.0
DEFAULT_TIME_LAG_US = 2500.0


def _is_stop_requested():
    """检查是否设置了停止标志文件。"""
    path = os.environ.get("BOC_STOP_FLAG_FILE")
    if not path:
        return False
    return Path(path).exists()


def _install_sigterm_handler() -> None:
    """注册 SIGTERM/SIGINT 处理器，把"收到终止信号"转换为"协作式停止"。

    Slurm 的 scancel 会向作业发送 SIGTERM；默认行为是立即终止进程，导致
    正在写入的 dat 输出/子线程无法被清理。这里在收到信号时只做最轻量操作——
    触碰停止标志文件并打印日志；真正的退出由主循环的 _is_stop_requested()
    检查点接管。由于同一作业的父子进程共享同一个 BOC_STOP_FLAG_FILE
    （经 sbatch 环境继承），触碰该文件即可让整个作业协作退出。
    """
    import signal as _signal

    def _handle(signum, frame):  # noqa: ARG001 - 信号处理器签名固定
        flag = os.environ.get("BOC_STOP_FLAG_FILE")
        if flag:
            try:
                Path(flag).touch()
            except Exception:
                pass
        print("[STATUS] 收到终止信号(SIGTERM/SIGINT)，已设置停止标志，正在安全退出...", flush=True)

    try:
        _signal.signal(_signal.SIGTERM, _handle)
        _signal.signal(_signal.SIGINT, _handle)
    except (ValueError, OSError):
        # 非主线程或不支持该信号的平台（如部分 Windows 环境）则忽略
        pass


def _backup_dat(dat_path: str) -> str:
    """置零前整文件备份为 <dat>.pre_artifact.bak（成功后**保留**，可回滚）。

    已存在备份时直接复用 —— 覆盖备份会把「已经被置零的数据」当成原件，
    那才是真正不可逆的。
    """
    backup = dat_path + ".pre_artifact.bak"
    if os.path.exists(backup):
        print(f'  [INFO] 备份已存在，复用（可能是上次运行的原始副本）：{backup}',
              flush=True)
        return backup
    need = os.path.getsize(dat_path)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(dat_path))).free
    if free < need * 1.1:
        raise OSError(
            f'备份空间不足：需 {need / 1e9:.1f} GB，剩余 {free / 1e9:.1f} GB；'
            f'已在置零前中止（未修改数据）。可清理空间或设 BOC_ARTIFACT_NO_BACKUP=1。'
        )
    shutil.copy2(dat_path, backup)
    print(f'  [INFO] 已创建备份：{backup}', flush=True)
    return backup


def _restore_dat(dat_path: str, backup: str | None) -> None:
    """取消或失败时从备份恢复 dat 文件。"""
    if not backup or not os.path.exists(backup):
        return
    try:
        shutil.copy2(backup, dat_path)
        print(f'  [INFO] 已从备份恢复：{dat_path}', flush=True)
    except Exception as e:
        print(f'  [WARN] 恢复备份失败：{e}', flush=True)


def _remove_backup(backup: str | None) -> None:
    if backup and os.path.exists(backup):
        try:
            os.remove(backup)
        except Exception:
            pass


def get_runtime_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


ORDER_TXT = os.path.join(get_runtime_dir(), 'artifact_removal.txt')


def parse_bool(v, key):
    text = str(v).strip().lower()
    if text in {'1', 'true', 'yes', 'y', 'on'}:
        return True
    if text in {'0', 'false', 'no', 'n', 'off'}:
        return False
    raise ValueError(f'{key} 只能是 0/1 或 true/false，当前值: {v}')


def parse_nonneg_float(v, key):
    try:
        x = float(str(v).strip())
    except Exception as e:
        raise ValueError(f'{key} 不是合法数字: {v}') from e
    if x < 0:
        raise ValueError(f'{key} 不能为负数: {v}')
    return x


def parse_nonneg_int(v, key):
    try:
        x = int(str(v).strip())
    except Exception as e:
        raise ValueError(f'{key} 不是合法整数: {v}') from e
    if x < 0:
        raise ValueError(f'{key} 不能为负数: {v}')
    return x


def natural_key(text):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', text)]


def load_json_config(json_path):
    """加载JSON配置文件"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def read_order(path):
    """读取artifact_removal.txt配置"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f'未找到任务文件: {path}')

    cfg = {
        'stim_artifact_enable': False,
        'sync_channel': DEFAULT_SYNC_CHANNEL,
        'sync_path': None,       # 原始记录的 Raw 目录或 sync 子目录（BGI 必填）
        'time_pre_us': DEFAULT_TIME_PRE_US,
        'time_lag_us': DEFAULT_TIME_LAG_US,
        'data_paths': [],  # 要处理的标签路径列表
        'scheduler': 'LOCAL',
        'slurm_job_name': None,
    }

    # 判断是否为路径标题行的函数
    def is_path_header(text):
        text_lower = text.strip().lower()
        # 中英文路径标题
        if text_lower in {'路径', 'path', 'paths', '数据路径', 'data_path', 'data_paths'}:
            return True
        # 包含路径但整体是标题（如"路径名称"）
        if '路径' in text and '名称' in text:
            return True
        return False

    with open(path, 'r', encoding='utf-8') as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue

            # 跳过路径标题行
            if is_path_header(line):
                continue

            # 全局参数（支持 = 或 Tab 分隔）
            # 先去掉行尾注释，避免 # 后面的内容被当作值
            kv_line = line.split('#', 1)[0].rstrip() if '#' in line else line
            match = re.match(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\t)\s*(.+?)\s*$', kv_line, re.IGNORECASE)
            if match:
                key_raw, value_raw = match.group(1), match.group(2)
                key = str(key_raw).strip().lower()
                value = str(value_raw).strip()

                if key in {'stim_artifact_enable', 'artifact_remove_enable', '执行刺激伪迹去除'}:
                    cfg['stim_artifact_enable'] = parse_bool(value, 'STIM_ARTIFACT_ENABLE')
                elif key in {'sync_channel', '同步通道'}:
                    # 支持数字索引或字符串名称
                    try:
                        cfg['sync_channel'] = parse_nonneg_int(value, 'SYNC_CHANNEL')
                    except ValueError:
                        cfg['sync_channel'] = value  # 可能是通道名称
                elif key in {'sync_path', 'sync_dir', '同步路径'}:
                    cfg['sync_path'] = value
                elif key in {'time_pre_us', 'time_pre'}:
                    cfg['time_pre_us'] = parse_nonneg_float(value, 'TIME_PRE_US')
                elif key in {'time_lag_us', 'time_lag'}:
                    cfg['time_lag_us'] = parse_nonneg_float(value, 'TIME_LAG_US')
                elif key in {'scheduler'}:
                    cfg['scheduler'] = value.upper()
                elif key.startswith('slurm_') or key in {'conda_env', 'conda_base'}:
                    cfg[key] = value
                continue

            # 非参数行视为数据路径
            if line:
                cfg['data_paths'].append(line)

    return cfg


def format_seconds(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'


def refresh_status_line(text, last_len):
    pad = ''
    if last_len > len(text):
        pad = ' ' * (last_len - len(text))
    sys.stdout.write('\r' + text + pad)
    sys.stdout.flush()
    return len(text)


def moving_average(x, win):
    if win <= 1:
        return x
    kernel = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(x, kernel, mode='same')


def mask_runs(mask):
    edge = np.diff(mask.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(edge == 1)
    ends = np.flatnonzero(edge == -1)
    return starts, ends


def list_dat_segments(channel_dir):
    """列出通道/同步目录下全部 .dat 分段（自然排序 = 拼接顺序）。"""
    dat_files = [f for f in os.listdir(channel_dir) if f.lower().endswith('.dat')]
    dat_files.sort(key=natural_key)
    if not dat_files:
        raise FileNotFoundError(f'目录下未找到 .dat 文件: {channel_dir}')
    return [os.path.join(channel_dir, f) for f in dat_files]


def read_sync_uint32(sync_dir):
    """读 BGI 同步通道：按 <u4 读并拼接全部分段。

    BGI 的同步字是 32 位无符号整数（0x0/0x1 = TTL 电平，或 1..N = 帧计数器）。
    按 float32 读会把 0x1 读成 1.4e-45（次正规数），4 点平滑即下溢为 0，
    归一化分母为 0 —— 所以必须按 <u4 读。
    """
    segs = list_dat_segments(sync_dir)
    parts = [np.fromfile(p, dtype=SYNC_UINT32_DTYPE) for p in segs]
    return (parts[0] if len(parts) == 1 else np.concatenate(parts)), segs


def classify_sync(sync_signal):
    """判定同步信号形态：'ttl'（0/1 电平）/ 'counter'（帧计数器）/ 'levels'（多电平）。

    计数器判据：只增不减，唯一的下降是「刺激结束回落 0（或复位到小值）」。
    神经信号几乎每个下降都落在正常幅值上，会立刻判为 'levels'。
    分块 + 单样本重叠，避免对 7000 万点数组一次性 diff。
    """
    if sync_signal.size == 0:
        return 'empty'
    sig = np.asarray(sync_signal)
    vmax = float(sig.max())
    if vmax <= 1.0:
        return 'ttl'
    thresh = max(1.0, 0.01 * vmax)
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

    2026-11-19 修正：原实现取 ``sync_rel <= 12%`` 即「低电平游程」并整段置零 ——
    常规 TTL 下这是把休息期当伪迹、把刺激期当正常，方向反了；对 1112 的帧计数器
    更会把计数器前 12%（≈355 s 真实刺激）当成低电平抹掉。参数本意（time_pre_us
    前置、time_lag_us 后置）描述的是**每个脉冲沿前后的窗口**，现按此实现。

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
    """置零前熔断：段数或置零比例超限即拒绝执行（在写盘之前抛出）。"""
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


def resolve_sync_path(sync_path):
    """把「原始记录的 Raw 目录」或「sync 子目录」统一成 sync 目录。"""
    p = Path(str(sync_path))
    if not p.exists():
        raise FileNotFoundError(f'sync_path 不存在: {p}')
    if p.is_file():
        raise ValueError(f'sync_path 应为 Raw 目录或 sync 子目录，不应是文件: {p}')
    dat_files = [f for f in p.iterdir() if f.is_file() and f.name.lower().endswith('.dat')]
    if dat_files:
        if p.name.lower().startswith('sync') or \
                any(f.name.lower().startswith('sync') for f in dat_files):
            return p                                # 已经是 sync 目录
        raise ValueError(
            f'sync_path 目录 {p} 里有 .dat 但不像同步通道（文件名/目录名应以 sync 开头）；'
            f'请传原始记录的 Raw 目录或其中的 sync 子目录'
        )
    cands = sorted([d for d in p.iterdir()
                    if d.is_dir() and d.name.lower().startswith('sync')],
                   key=lambda d: natural_key(d.name))
    if not cands:
        raise ValueError(f'在 {p} 下找不到 sync* 同步目录')
    oled = [d for d in cands if 'oled' in d.name.lower()]
    return (oled or cands)[0]


def auto_find_sync_path(raw_dir):
    """自动定位同步信号来源；找不到返回 None（调用方据此跳过置零）。

    查找顺序：
      1. 环境变量 BOC_SYNC_PATH（临时覆盖用）；
      2. <raw_dir>/bgi_source.json —— 数据整合（tab1 BGI 转换）时写入；
      3. <raw_dir> 本身就是 BGI 原始 Raw 目录（含 sync*/channel* 子目录）。
    老工程没有 bgi_source.json 时返回 None，跳过而不是乱猜目录。
    """
    env = os.environ.get('BOC_SYNC_PATH')
    if env and os.path.exists(env):
        try:
            return str(resolve_sync_path(env))
        except Exception as e:
            print(f'  [WARN] BOC_SYNC_PATH 不可用: {e}')

    meta_path = os.path.join(raw_dir, 'bgi_source.json')
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
        except Exception as e:
            print(f'  [WARN] 读取 {meta_path} 失败: {e}')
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
                    print(f'  [WARN] {key}={cand} 不是有效 sync 来源: {e}')

    entries = [d for d in os.listdir(raw_dir)
               if os.path.isdir(os.path.join(raw_dir, d))]
    if entries and (any(d.lower().startswith('sync') for d in entries)
                    or any(re.match(r'^channel\d{2}_\d{2}$', d) for d in entries)):
        try:
            return str(resolve_sync_path(raw_dir))
        except Exception:
            pass
    return None


def artifact_backup_enabled():
    """置零前是否做整文件备份；BOC_ARTIFACT_NO_BACKUP=1 可显式关闭。"""
    return str(os.environ.get('BOC_ARTIFACT_NO_BACKUP', '')).strip().lower() \
        not in ('1', 'true', 'yes', 'on')


def find_dat_file(raw_dir):
    """在raw目录下查找dat文件"""
    dat_files = [f for f in os.listdir(raw_dir) if f.lower().endswith('.dat')]
    dat_files.sort(key=natural_key)
    if not dat_files:
        raise FileNotFoundError(f'目录下未找到 .dat 文件: {raw_dir}')
    if len(dat_files) > 1:
        # 优先选择 combined 或最大的文件
        for name in ['combined', 'merged', 'all']:
            for f in dat_files:
                if name in f.lower():
                    return os.path.join(raw_dir, f)
        # 如果没有明确的首选文件，选择最大的
        files_with_size = [(f, os.path.getsize(os.path.join(raw_dir, f))) for f in dat_files]
        files_with_size.sort(key=lambda x: x[1], reverse=True)
        return os.path.join(raw_dir, files_with_size[0][0])
    return os.path.join(raw_dir, dat_files[0])


def find_json_file(raw_dir):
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


def _read_sampling_rate(raw_dir):
    """尝试从 raw 目录下的 Readme.json 读取采样率；失败时回退默认值。"""
    for name in ('Readme.json', 'README.json', 'readme.json'):
        readme_path = os.path.join(raw_dir, name)
        if not os.path.isfile(readme_path):
            continue
        try:
            with open(readme_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            sr = data.get('RecordInformation', {}).get('SamplingRate')
            if sr is not None:
                return float(sr)
        except Exception as e:
            print(f'  [WARN] 采样率读取失败({name}): {e}')
    print(f'  [WARN] 未找到采样率信息，使用默认值: {SAMPLE_RATE} Hz')
    return float(SAMPLE_RATE)


def apply_stim_artifact_removal(raw_dir, sync_channel, time_pre_us, time_lag_us,
                                backup_dat=None, sync_path=None):
    """对原始数据应用刺激伪迹去除（单dat文件格式）。

    combined_*.dat 里**没有**同步通道（BGI 只有 256 个神经通道，第 0 列 =
    channel01_01 神经电极），同步信号取自原始记录的 Raw/sync* 目录。
    sync_path 可省略：省略时按 BOC_SYNC_PATH → <raw>/bgi_source.json → raw 本身
    的顺序自动查找；仍找不到就跳过置零（不修改数据）。

    安全顺序：读 sync → 构建区间 → 熔断检查 → 备份 → 置零；任何一步失败都在
    写盘之前中止。backup_dat=None 时按 artifact_backup_enabled() 决定（默认备份）。
    """
    # 查找dat文件
    dat_path = find_dat_file(raw_dir)
    print(f'  数据文件: {dat_path}')

    do_backup = artifact_backup_enabled() if backup_dat is None else bool(backup_dat)
    backup = None
    try:
        # 推断数据类型与采样率
        dat_dtype = _infer_dat_dtype(dat_path)
        fs = _read_sampling_rate(raw_dir)
        print(f'  数据类型: {dat_dtype.name}, 采样率: {fs:g} Hz')

        # 查找JSON配置获取通道数
        json_path = find_json_file(raw_dir)
        n_chan = 256  # 默认值

        if json_path:
            print(f'  配置文件: {json_path}')
            try:
                cfg = load_json_config(json_path)
                n_chan = int(cfg.get('n_chan', 256))
            except Exception as e:
                print(f'  [WARN] JSON配置读取失败，使用默认值: {e}')
        else:
            print(f'  [WARN] 未找到JSON配置文件，使用默认通道数: {n_chan}')

        print(f'  通道数: {n_chan}')

        # 获取文件大小并计算数据维度
        file_size = os.path.getsize(dat_path)
        total_samples = file_size // dat_dtype.itemsize

        if total_samples % n_chan != 0:
            raise ValueError(
                f'数据文件大小不匹配: 文件大小={file_size}, 通道数={n_chan}, '
                f'每通道采样数不是整数'
            )

        n_samples = total_samples // n_chan
        print(f'  数据维度: {n_chan} 通道 x {n_samples} 采样点 ({n_samples / fs:.2f}秒)')

        # ── 同步信号：来自原始记录的 sync* 目录（可自动查找）──
        if not sync_path:
            sync_path = auto_find_sync_path(raw_dir)
        if not sync_path:
            print('  未找到同步信号来源（未配置 SYNC_PATH，且本工程没有 '
                  'bgi_source.json）→ 跳过置零，数据保持原样')
            return {
                'channels': n_chan,
                'events': 0,
                'masked_points': 0,
                'total_points': int(n_samples * n_chan),
            }
        sync_dir = resolve_sync_path(sync_path)
        sync_signal, _ = read_sync_uint32(sync_dir)
        print(f'  同步源: {sync_dir}（{classify_sync(sync_signal)}，'
              f'{sync_signal.size / fs:.1f}s）')
        if sync_signal.size != n_samples:
            print(f'  [WARN] 同步长度 {sync_signal.size} ≠ 数据长度 {n_samples} 采样点，'
                  f'区间将按较小者截断')

        # 构建伪迹区间 + 熔断（都在写盘之前）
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
                'total_points': int(sync_signal.size),
            }

        total_masked, frac = check_interval_safety(intervals, n_samples, fs)
        print(f'  待置零 {len(intervals)} 段 / {total_masked} 点（{frac:.2%}）')

        if do_backup:
            backup = _backup_dat(dat_path)
        else:
            print('  [WARN] 已关闭备份（BOC_ARTIFACT_NO_BACKUP）：置零不可逆')

        # 内存映射文件
        arr = np.memmap(dat_path, dtype=dat_dtype, mode='r+', shape=(n_samples, n_chan))

        # 应用伪迹去除：对所有通道在伪迹区间内置零
        progress_len = 0
        total_masked_all = 0
        for s, e in intervals:
            if _is_stop_requested():
                del arr
                raise InterruptedError("任务被取消")
            e2 = min(int(e), n_samples)
            if e2 <= s:
                continue
            for ch in range(n_chan):
                arr[s:e2, ch] = 0.0
            total_masked_all += (e2 - s) * n_chan

            progress_text = (
                f'[伪迹去除] 区间 {len(intervals)} 个 '
                f'({(e2 / n_samples * 100):5.1f}%)'
            )
            progress_len = refresh_status_line(progress_text, progress_len)

        arr.flush()
        del arr

        if progress_len > 0:
            sys.stdout.write('\n')
            sys.stdout.flush()

        # 备份保留（不删除），保证事后可回滚
        return {
            'channels': n_chan,
            'events': len(intervals),
            'masked_points': int(total_masked_all),
            'total_points': int(n_samples * n_chan),
            'backup': backup,
        }
    except InterruptedError:
        if backup and os.path.exists(backup):
            _restore_dat(dat_path, backup)
        raise
    except Exception:
        # 写盘前失败（区间/熔断/备份阶段）不会改动数据，无需求恢复
        if backup and os.path.exists(backup) and _is_dat_modified(dat_path, backup):
            _restore_dat(dat_path, backup)
        raise


def _is_dat_modified(dat_path, backup):
    """粗略判断 dat 是否已被写动过（大小相同则无法判断，视为已改动）。"""
    try:
        return os.path.getmtime(dat_path) > os.path.getmtime(backup)
    except OSError:
        return True


def process(config_path: str | None = None, unit_index: int | None = None):
    """主处理函数"""
    import time

    all_start_ts = time.monotonic()

    if config_path is None:
        config_path = ORDER_TXT
    print(f'读取任务文件: {config_path}')

    try:
        cfg = read_order(config_path)
    except Exception as e:
        print(f'读取配置失败: {e}')
        return

    stim_artifact_enable = bool(cfg['stim_artifact_enable'])
    sync_channel = cfg['sync_channel']
    time_pre_us = float(cfg['time_pre_us'])
    time_lag_us = float(cfg['time_lag_us'])
    data_paths = cfg['data_paths']

    # 检查是否需要走 Slurm 自调度（仅在未指定 unit_index 时）
    scheduler = (cfg.get('scheduler') or 'LOCAL').upper()
    if scheduler == 'SLURM' and unit_index is None:
        if not data_paths:
            print('没有待处理的数据路径，退出。')
            return
        job_name = cfg.get('slurm_job_name') or 'artifact_batch'
        # slurm 资源指令从 cfg 的原始键读取；read_order 已把它们存为 lowercase
        directives = {
            k.upper(): str(v)
            for k, v in cfg.items()
            if k not in {'stim_artifact_enable', 'sync_channel', 'sync_path',
                         'time_pre_us', 'time_lag_us', 'data_paths', 'scheduler'}
        }
        directives['SCHEDULER'] = 'SLURM'
        if job_name:
            directives['SLURM_JOB_NAME'] = job_name
        slurm_result = slurm_scheduler.maybe_run_slurm(
            order_path=Path(config_path).resolve(),
            directives=directives,
            n_tasks=len(data_paths),
            job_name=job_name,
            unit_command_factory=lambda task_idx: [
                sys.executable,
                str(Path(__file__).resolve()),
                '--config', str(config_path),
                '--unit-index', task_idx,
            ],
        )
        if slurm_result is not None:
            success, message = slurm_result
            if success:
                print(f"[STATUS] {message}", flush=True)
                print('[PROGRESS] 100%', flush=True)
            else:
                print(f"[ERROR] {message}", flush=True)
                sys.exit(1)
            return

    # 若指定 unit_index，只处理对应路径
    if unit_index is not None:
        if not (1 <= unit_index <= len(data_paths)):
            raise IndexError(f"--unit-index {unit_index} 超出范围 [1, {len(data_paths)}]")
        data_paths = [data_paths[unit_index - 1]]

    print(f'伪迹去除: {int(stim_artifact_enable)}')
    print(f'同步源: {cfg.get("sync_path") or "(未配置 sync_path)"}')
    print(f'时间参数: PRE_US={time_pre_us}, LAG_US={time_lag_us}')
    print(f'待处理路径数: {len(data_paths)}')
    print('[STATUS] 正在初始化伪迹去除', flush=True)
    print('[PROGRESS] 0%', flush=True)

    if not stim_artifact_enable:
        print('伪迹去除未启用，退出。')
        return

    if not data_paths:
        print('没有待处理的数据路径，退出。')
        return

    # 层面2：多个数据路径间并行（仅 BGI 单dat格式启用）
    MAX_WORKERS = slurm_scheduler.get_io_worker_count()

    def _process_single_path(data_path):
        if _is_stop_requested():
            return {"status": "cancelled", "path": data_path}

        raw_dir = os.path.join(data_path, 'raw')
        if not os.path.isdir(raw_dir):
            print(f'跳过（非raw目录）: {data_path}')
            return {"status": "skipped", "path": data_path}

        print(f'\n[STATUS] 正在处理：{data_path}', flush=True)
        print(f'Raw目录: {raw_dir}')

        try:
            ar = apply_stim_artifact_removal(
                raw_dir=raw_dir,
                sync_channel=sync_channel,
                time_pre_us=time_pre_us,
                time_lag_us=time_lag_us,
                sync_path=cfg.get('sync_path'),
            )
            ratio = 100.0 * ar['masked_points'] / ar['total_points'] if ar['total_points'] > 0 else 0.0
            print(
                f"  [伪迹去除] 已执行: 通道={ar['channels']}, "
                f"事件段={ar['events']}, "
                f"置零点数={ar['masked_points']} ({ratio:.3f}%)"
            )
            return {"status": "ok", "path": data_path}
        except InterruptedError:
            print(f'  [STATUS] 伪迹去除已取消: {data_path}')
            return {"status": "cancelled", "path": data_path}
        except Exception as e:
            print(f'  [WARN] 伪迹去除失败: {e}')
            return {"status": "fail", "path": data_path, "error": str(e)}

    if len(data_paths) > 1:
        print(f'[INFO] 启用多数据并行，workers={MAX_WORKERS}', flush=True)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(_process_single_path, dp): dp for dp in data_paths}
            results = []
            cancelled = False
            for idx, future in enumerate(as_completed(futures), start=1):
                if _is_stop_requested():
                    cancelled = True
                    for f in futures:
                        f.cancel()
                    break
                results.append(future.result())
                dp = futures[future]
                overall_pct = int(100 * idx / len(data_paths))
                print(f"[STATUS] 已完成：{dp} ({idx}/{len(data_paths)})", flush=True)
                print(f'[PROGRESS] {overall_pct}%', flush=True)
    else:
        results = [_process_single_path(dp) for dp in data_paths]
        print('[STATUS] 伪迹去除完成', flush=True)
        print('[PROGRESS] 100%', flush=True)

    if any(r.get("status") == "cancelled" for r in results):
        print('[STATUS] 任务已取消', flush=True)
        sys.exit(1)

    ok_count = sum(1 for r in results if r["status"] == "ok")

    total_elapsed = time.monotonic() - all_start_ts
    print(
        f'\n全部处理完成。处理项目数: {ok_count}/{len(data_paths)} | 总耗时: {format_seconds(total_elapsed)}'
    )


if __name__ == '__main__':
    import argparse
    _install_sigterm_handler()
    parser = argparse.ArgumentParser(description='批量伪迹去除（单dat文件格式）')
    parser.add_argument('--config', type=str, default=None,
                        help='artifact_removal.txt 配置文件路径')
    parser.add_argument('--unit-index', type=int, default=None,
                        help='Slurm array task 索引：只处理第 N 个路径（1-based）')
    parser.add_argument('--stop-flag-file', type=str, default=None,
                        help='停止标志文件路径；当该文件存在时任务协作退出')
    args = parser.parse_args()

    if args.stop_flag_file:
        os.environ["BOC_STOP_FLAG_FILE"] = args.stop_flag_file

    try:
        process(config_path=args.config, unit_index=args.unit_index)
    except Exception as e:
        print(f'[FATAL] 程序异常退出：{e}')
        import traceback
        traceback.print_exc()
        sys.exit(1)
