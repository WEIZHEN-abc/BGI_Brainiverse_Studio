import os
import re
import shutil
import sys
import json
import datetime
import time
import dataclasses
from pathlib import Path
from multiprocessing import Pool, cpu_count


def _is_stop_requested() -> bool:
    """检查是否设置了停止标志文件。"""
    path = os.environ.get("BOC_STOP_FLAG_FILE")
    if not path:
        return False
    return Path(path).exists()


def _install_sigterm_handler() -> None:
    """注册 SIGTERM/SIGINT 处理器，把"收到终止信号"转换为"协作式停止"。

    Slurm 的 scancel 会向作业发送 SIGTERM；默认行为是立即终止进程，导致
    multiprocessing.Pool 的 worker 子进程残留。这里在收到信号时只做最轻量
    操作——触碰停止标志文件并打印日志；真正的退出由主循环的
    _is_stop_requested() 检查点接管（主循环随后会 pool.terminate() 回收 worker）。
    由于同一作业的父子进程共享同一个 BOC_STOP_FLAG_FILE（经 sbatch 环境继承），
    触碰该文件即可让整个作业协作退出。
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


def _cleanup_on_stop(path: str) -> None:
    """取消时清理切片半成品：只删除逐通道子目录，保留目录内已有文件。

    说明：切片输出目录为 <label>/Raw，里面是逐通道子目录 channelXX_YY。
    若整目录 rmtree，Windows 上 Raw 与 raw 不区分大小写，会连带删除
    "数据整合"产出的 raw/combined_float32.dat。因此这里只删子目录、
    保留顶层文件，避免误删合并数据。
    """
    if not path or not os.path.isdir(path):
        return
    try:
        for entry in os.listdir(path):
            full = os.path.join(path, entry)
            if os.path.isdir(full):
                shutil.rmtree(full)
        print(f"[INFO] 取消后已清理切片通道目录：{path}", flush=True)
    except Exception as e:
        print(f"[WARN] 清理失败 {path}: {e}", flush=True)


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
DTYPE_NAME = 'float32'
IO_CHUNK_BYTES = 16 * 1024 * 1024
# ============================

DTYPE_ITEMSIZE = 4  # float32
TIME_FMT = '%Y-%m-%d %H:%M:%S'
CHANNEL_PATTERN = re.compile(r'^channel\d{2}_\d{2}$')


def get_num_workers():
    """根据当前运行环境决定切片进程数。"""
    return slurm_scheduler.get_io_worker_count()


NUM_WORKERS = get_num_workers()


def get_runtime_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


ORDER_TXT = os.path.join(get_runtime_dir(), 'clip_order.txt')


def _get_config_path():
    """从命令行参数获取配置文件路径，优先使用 --config"""
    import argparse
    parser = argparse.ArgumentParser(description='数据切片')
    parser.add_argument('--config', default=None, help='clip_order.txt 路径')
    args, _ = parser.parse_known_args()
    if args.config:
        return args.config
    return ORDER_TXT


def parse_time(t_str):
    """将'245s'或'245.5s'转换为秒(float)。"""
    text = str(t_str).strip().lower()
    if text.endswith('s'):
        text = text[:-1].strip()
    if not text:
        raise ValueError('时间为空')
    return float(text)


def parse_nonneg_float(v, key):
    try:
        x = float(str(v).strip())
    except Exception as e:
        raise ValueError(f'{key} 不是合法数字: {v}') from e
    if x < 0:
        raise ValueError(f'{key} 不能为负数: {v}')
    return x


def natural_key(text):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', text)]


def read_order(path):
    """读取clip_order.txt，支持多个制表符分隔，并跳过空行/注释行。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f'未找到任务文件: {path}')

    cfg = {
        'output_dir': None,
        'scheduler': 'LOCAL',
        'slurm_job_name': None,
    }
    records = []

    def apply_global_kv(key_raw, value_raw, line_no):
        key = str(key_raw).strip().lower()
        value = str(value_raw).strip()

        if key in {'输出目录', 'output_dir'}:
            cfg['output_dir'] = value
            return True
        if key == 'scheduler':
            cfg['scheduler'] = value.upper()
            return True
        if key.startswith('slurm_') or key in {'conda_env', 'conda_base'}:
            cfg[key] = value
            return True
        return False

    with open(path, 'r', encoding='utf-8') as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue

            # 全局参数（仅需配置一次），支持 KEY=VALUE
            # 先去掉行尾注释，避免 # 后面的内容被当作值
            kv_line = line.split('#', 1)[0].rstrip() if '#' in line else line
            match = re.match(r'^\s*([A-Za-z_][A-Za-z0-9_]*|输出目录)\s*=\s*(.+)\s*$', kv_line, re.IGNORECASE)
            if match:
                if apply_global_kv(match.group(1), match.group(2), line_no):
                    continue

            parts = [p.strip() for p in re.split(r'\t+', line) if p.strip()]
            if len(parts) >= 2 and apply_global_kv(parts[0], parts[1], line_no):
                continue

            if len(parts) < 5:
                print(f'[WARN] 第{line_no}行列数不足(至少5列：路径/开始/结束/label/工程名)，已跳过。')
                continue

            # 跳过表头（不限制必须在第一行）
            is_header = (
                ('路径' in parts[0] or parts[0].lower() in {'path', 'src_dir', 'source'})
                and ('开始' in parts[1] or 'start' in parts[1].lower())
            )
            if is_header:
                continue

            src_dir, start_str, end_str, label, project_name = parts[:5]
            try:
                start_s = parse_time(start_str)
                end_s = parse_time(end_str)
            except ValueError as e:
                print(f'[WARN] 第{line_no}行时间格式错误，已跳过: {e}')
                continue
            records.append((src_dir, start_s, end_s, label, project_name))

    if not cfg['output_dir']:
        raise ValueError(
            "clip_order.txt 缺少全局输出目录，请添加一行："
            "输出目录<TAB>/your/output/path 或 OUTPUT_DIR=/your/output/path"
        )

    return cfg, records


def list_dat_segments(channel_dir):
    """返回[(path, sample_count), ...]，按自然顺序排列。"""
    dat_files = [f for f in os.listdir(channel_dir) if f.lower().endswith('.dat')]
    dat_files.sort(key=natural_key)

    segments = []
    for dat_file in dat_files:
        dat_path = os.path.join(channel_dir, dat_file)
        file_size = os.path.getsize(dat_path)
        if file_size % DTYPE_ITEMSIZE != 0:
            raise ValueError(f'文件字节数不是{DTYPE_NAME}整数倍: {dat_path}')
        sample_count = file_size // DTYPE_ITEMSIZE
        segments.append((dat_path, sample_count))
    return segments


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


def find_channel_output_dat(channel_dir):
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


def clip_channel(args):
    """单通道切片：按需读取分段dat，不做全量合并。"""
    if _is_stop_requested():
        return {'ok': False, 'channel': '', 'error': 'cancelled'}

    src_ch_dir, dst_ch_dir, start_sample, end_sample = args
    try:
        os.makedirs(dst_ch_dir, exist_ok=True)
        datname = os.path.basename(dst_ch_dir)
        output_file = os.path.join(dst_ch_dir, f'{datname}_0.dat')

        segments = list_dat_segments(src_ch_dir)
        if not segments:
            open(output_file, 'wb').close()
            return {'ok': True, 'channel': src_ch_dir, 'written': 0, 'reason': 'no_dat_files'}

        total_samples = sum(seg_samples for _, seg_samples in segments)
        clip_start = min(max(0, start_sample), total_samples)
        clip_end = min(max(0, end_sample), total_samples)

        if clip_end <= clip_start:
            open(output_file, 'wb').close()
            return {'ok': True, 'channel': src_ch_dir, 'written': 0, 'reason': 'empty_range'}

        global_offset = 0
        written = 0
        with open(output_file, 'wb') as out_f:
            for seg_path, seg_samples in segments:
                seg_start = global_offset
                seg_end = global_offset + seg_samples

                if seg_end <= clip_start:
                    global_offset = seg_end
                    continue
                if seg_start >= clip_end:
                    break

                overlap_start = max(clip_start, seg_start)
                overlap_end = min(clip_end, seg_end)
                local_start = overlap_start - seg_start
                local_count = overlap_end - overlap_start

                if local_count > 0:
                    with open(seg_path, 'rb') as in_f:
                        in_f.seek(local_start * DTYPE_ITEMSIZE, os.SEEK_SET)
                        remaining_bytes = local_count * DTYPE_ITEMSIZE
                        while remaining_bytes > 0:
                            to_read = min(remaining_bytes, IO_CHUNK_BYTES)
                            data = in_f.read(to_read)
                            if len(data) != to_read:
                                raise IOError(f'读取不足: {seg_path}')
                            out_f.write(data)
                            written += len(data) // DTYPE_ITEMSIZE
                            remaining_bytes -= len(data)

                global_offset = seg_end

        return {'ok': True, 'channel': src_ch_dir, 'written': written, 'reason': 'ok'}
    except Exception as e:
        return {'ok': False, 'channel': src_ch_dir, 'error': str(e)}


def update_readme_time(readme_src, readme_dst, start_s, end_s):
    """复制并更新Readme.json中的StartTime/EndTime。"""
    with open(readme_src, 'r', encoding='utf-8') as f:
        data = json.load(f)

    info = data.get('RecordInformation')
    if not isinstance(info, dict):
        raise ValueError(f'Readme.json 缺少 RecordInformation: {readme_src}')

    start_raw = info.get('StartTime')
    end_raw = info.get('EndTime')
    if not start_raw or not end_raw:
        raise ValueError(f'Readme.json 缺少 StartTime/EndTime: {readme_src}')

    src_start = datetime.datetime.strptime(start_raw, TIME_FMT)
    src_end = datetime.datetime.strptime(end_raw, TIME_FMT)

    new_start = src_start + datetime.timedelta(seconds=float(start_s))
    new_end = src_start + datetime.timedelta(seconds=float(end_s))

    if new_end > src_end:
        new_end = src_end
    if new_start > new_end:
        new_start = new_end

    info['StartTime'] = new_start.strftime(TIME_FMT)
    info['EndTime'] = new_end.strftime(TIME_FMT)

    with open(readme_dst, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def process(config_path: str | None = None, unit_index: int | None = None):
    all_start_ts = time.monotonic()
    if config_path is None:
        config_path = _get_config_path()
    print(f'读取任务文件: {config_path}')
    cfg, records = read_order(config_path)
    output_dir = cfg['output_dir']

    # 检查是否需要走 Slurm 自调度（仅在未指定 unit_index 时）
    scheduler = (cfg.get('scheduler') or 'LOCAL').upper()
    if scheduler == 'SLURM' and unit_index is None:
        if not records:
            print('没有可执行任务。')
            return
        job_name = cfg.get('slurm_job_name') or 'clip_batch'
        directives = {
            k.upper(): str(v)
            for k, v in cfg.items()
            if k not in {'output_dir', 'scheduler'}
        }
        directives['SCHEDULER'] = 'SLURM'
        if job_name:
            directives['SLURM_JOB_NAME'] = job_name
        slurm_result = slurm_scheduler.maybe_run_slurm(
            order_path=Path(config_path).resolve(),
            directives=directives,
            n_tasks=len(records),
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

    # 若指定 unit_index，只处理对应记录
    if unit_index is not None:
        if not (1 <= unit_index <= len(records)):
            raise IndexError(f"--unit-index {unit_index} 超出范围 [1, {len(records)}]")
        records = [records[unit_index - 1]]

    print(f'全局输出目录: {output_dir}')
    if not records:
        print('没有可执行任务。')
        return

    print('[STATUS] 正在初始化数据切片', flush=True)
    print('[PROGRESS] 0%', flush=True)

    output_dir = str(output_dir).strip()
    os.makedirs(output_dir, exist_ok=True)
    total_records = len(records)
    ok_records = 0
    failed_channels_total = 0

    # 重新根据当前环境计算 workers（Slurm 下可能变化）
    num_workers = get_num_workers()

    with Pool(processes=num_workers) as pool:
        cancelled = False
        for rec_idx, (src_dir, start_s, end_s, label, project_name) in enumerate(records, start=1):
            if _is_stop_requested():
                cancelled = True
                break

            record_start_ts = time.monotonic()
            src_dir = str(src_dir).strip()
            label = str(label).strip()
            project_name = str(project_name).strip()

            if not project_name:
                print(f'[WARN] [{rec_idx}/{total_records}] 工程名为空，已跳过: {src_dir}')
                continue

            if end_s <= start_s:
                print(f'[WARN] [{rec_idx}/{total_records}] 时间区间无效，已跳过: {src_dir} ({start_s}s -> {end_s}s)')
                continue

            start_sample = int(start_s * SAMPLE_RATE)
            end_sample = int(end_s * SAMPLE_RATE)

            src_raw_dir = os.path.join(src_dir, 'Raw')
            if not os.path.isdir(src_raw_dir):
                print(f'[WARN] [{rec_idx}/{total_records}] Raw目录不存在: {src_raw_dir}')
                continue

            dst_root = os.path.join(output_dir, project_name, label)
            dst_raw_dir = os.path.join(dst_root, 'Raw')
            os.makedirs(dst_raw_dir, exist_ok=True)

            # Windows 文件系统不区分大小写，Raw(切片/逐通道) 与 raw(整合/合并)
            # 会落到同一物理目录，覆盖/混淆"数据整合"产出的 combined_float32.dat。
            if os.path.isdir(os.path.join(dst_root, 'raw')):
                print(
                    f'[WARN] {dst_root} 下已存在 raw 目录（数据整合产物）。'
                    'Windows 下 Raw 与 raw 不区分大小写，二者会互相覆盖；'
                    '建议切片与整合使用不同的工程名或输出目录。',
                    flush=True,
                )

            readme_src = os.path.join(src_dir, 'Readme.json')
            readme_dst = os.path.join(dst_root, 'Readme.json')

            channels = [
                ch for ch in sorted(os.listdir(src_raw_dir), key=natural_key)
                if os.path.isdir(os.path.join(src_raw_dir, ch))
            ]
            print(f'[STATUS] 正在切片：{project_name}/{label} ({rec_idx}/{total_records})', flush=True)
            print(
                f'[{rec_idx}/{total_records}]: {src_dir}  [{start_s}s ~ {end_s}s]  '
                f'-> {dst_root}  ({len(channels)} 通道, {num_workers} 进程)'
            )

            tasks = []
            for ch in channels:
                src_ch = os.path.join(src_raw_dir, ch)
                dst_ch = os.path.join(dst_raw_dir, ch)
                tasks.append((src_ch, dst_ch, start_sample, end_sample))

            results = []
            record_cancelled = False
            if tasks:
                progress_len = 0
                chunksize = max(1, len(tasks) // max(1, num_workers * 4))
                for done, result in enumerate(pool.imap_unordered(clip_channel, tasks, chunksize=chunksize), start=1):
                    results.append(result)
                    if _is_stop_requested():
                        record_cancelled = True
                        break
                    progress_text = (
                        f'[{rec_idx}/{total_records}] 通道进度 {done}/{len(tasks)} '
                        f'({done * 100.0 / len(tasks):5.1f}%)'
                    )
                    progress_len = refresh_status_line(progress_text, progress_len)
                if progress_len > 0:
                    sys.stdout.write('\n')
                    sys.stdout.flush()

                if record_cancelled:
                    # 只清理切片自身的逐通道输出目录，不删除整个 label 目录，
                    # 避免误删同目录下"数据整合"产出的 raw/combined_float32.dat。
                    _cleanup_on_stop(dst_raw_dir)
                    cancelled = True
                    break
            else:
                print(f'  [WARN] 未发现任何通道目录: {src_raw_dir}')

            failed = [r for r in results if not r['ok']]
            succeeded = [r for r in results if r['ok']]
            failed_channels_total += len(failed)

            if os.path.isfile(readme_src) and succeeded:
                try:
                    shutil.copy2(readme_src, readme_dst)
                    update_readme_time(readme_src, readme_dst, start_s, end_s)
                except Exception as e:
                    print(f'  [WARN] Readme.json 时间更新失败: {e}')
            elif not os.path.isfile(readme_src):
                print(f'  [WARN] 未找到 Readme.json: {readme_src}')

            record_elapsed = time.monotonic() - record_start_ts
            written_samples = sum(int(r.get('written', 0)) for r in succeeded)
            written_mb = (written_samples * DTYPE_ITEMSIZE) / (1024 ** 2)
            speed_mb_s = written_mb / record_elapsed if record_elapsed > 0 else 0.0

            if failed:
                print(f'  [WARN] {len(failed)} 个通道失败:')
                for item in failed[:5]:
                    print(f"    - {item['channel']}: {item['error']}")
                if len(failed) > 5:
                    print(f'    ... 其余 {len(failed) - 5} 个错误已省略')
            else:
                ok_records += 1
                print(f'  [OK] 完成 -> {dst_raw_dir}')

            print(
                f'  统计: 成功通道 {len(succeeded)}/{len(tasks)} | '
                f'写入 {written_mb:.1f} MB | 平均速度 {speed_mb_s:.1f} MB/s'
            )
            print()

            overall_pct = int(100 * rec_idx / total_records)
            print(f'[STATUS] 已完成切片：{project_name}/{label} ({rec_idx}/{total_records})', flush=True)
            print(f'[PROGRESS] {overall_pct}%', flush=True)

        if cancelled:
            # 取消时立即终止并回收 multiprocessing worker，避免子进程残留导致计算节点无法释放
            pool.terminate()
            pool.join()

    if cancelled:
        print('[STATUS] 任务已取消', flush=True)
        sys.exit(1)

    total_elapsed = time.monotonic() - all_start_ts
    print(
        f'全部处理完成。任务数: {total_records} | 全成功任务: {ok_records} | '
        f'失败通道总数: {failed_channels_total} | 总耗时: {format_seconds(total_elapsed)}'
    )


if __name__ == '__main__':
    import argparse
    _install_sigterm_handler()
    parser = argparse.ArgumentParser(description='批量数据切片')
    parser.add_argument('--config', type=str, default=None,
                        help='clip_order.txt 配置文件路径')
    parser.add_argument('--unit-index', type=int, default=None,
                        help='Slurm array task 索引：只处理第 N 条记录（1-based）')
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
