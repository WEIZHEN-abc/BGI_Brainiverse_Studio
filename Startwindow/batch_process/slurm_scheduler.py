"""
slurm_scheduler.py

为 batch_process 订单脚本提供 Slurm job-array 自调度能力。
设计原则：
- 不依赖 PyQt，纯 subprocess + 文件操作。
- 被订单脚本导入并在检测到 @SCHEDULER=SLURM 时调用。
- 通过 stdout 的 [STATUS]/[PROGRESS] 与 UI 保持兼容。
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


@dataclasses.dataclass
class SlurmResources:
    """从 .txt 指令或环境变量中解析出的 Slurm 资源请求。"""

    partition: Optional[str] = None
    account: Optional[str] = None
    qos: Optional[str] = None
    nodes: str = "1"
    ntasks: str = "1"
    cpus_per_task: str = "1"
    mem: Optional[str] = None
    time: str = "01:00:00"
    gpus: Optional[str] = None
    gpu_type: Optional[str] = None
    tmp: Optional[str] = None
    log_dir: Optional[str] = None
    job_name: str = "boc_job"
    dependency: Optional[str] = None
    conda_env: Optional[str] = None
    conda_base: Optional[str] = None
    array_limit: Optional[str] = None
    labels_per_gpu: Optional[str] = "1"
    gpu_pool: Optional[str] = None
    gpu_fallback_rounds: Optional[str] = "1"


# ---------------------------------------------------------------------------
# 解析 txt 中的 @SLURM_* 指令
# ---------------------------------------------------------------------------

_SLURM_KEY_MAP = {
    "SLURM_PARTITION": "partition",
    "SLURM_ACCOUNT": "account",
    "SLURM_QOS": "qos",
    "SLURM_NODES": "nodes",
    "SLURM_NTASKS": "ntasks",
    "SLURM_CPUS_PER_TASK": "cpus_per_task",
    "SLURM_MEM": "mem",
    "SLURM_TIME": "time",
    "SLURM_GPUS": "gpus",
    "SLURM_GPU_TYPE": "gpu_type",
    "SLURM_TMP": "tmp",
    "SLURM_LOG_DIR": "log_dir",
    "SLURM_JOB_NAME": "job_name",
    "SLURM_DEPENDENCY": "dependency",
    "SLURM_ARRAY_LIMIT": "array_limit",
    "SLURM_LABELS_PER_GPU": "labels_per_gpu",
    "SLURM_GPU_POOL": "gpu_pool",
    "SLURM_GPU_FALLBACK_ROUNDS": "gpu_fallback_rounds",
    "CONDA_ENV": "conda_env",
    "CONDA_BASE": "conda_base",
}


def parse_slurm_resources(directives: Dict[str, str]) -> SlurmResources:
    """从指令字典（key 已 upper）中解析 SlurmResources。

    只传递非空值，保留 dataclass 默认值（如 nodes='1'）。
    """
    kwargs: Dict[str, Optional[str]] = {}
    for directive_key, attr_name in _SLURM_KEY_MAP.items():
        value = directives.get(directive_key)
        if value is not None and value != "":
            kwargs[attr_name] = value
    return SlurmResources(**kwargs)  # type: ignore[arg-type]


def merge_slurm_resources(base: SlurmResources, override: SlurmResources) -> SlurmResources:
    """用 override 中非 None 字段覆盖 base。"""
    result = dataclasses.replace(base)
    for field in dataclasses.fields(SlurmResources):
        ov = getattr(override, field.name)
        if ov is not None and ov != "":
            setattr(result, field.name, ov)
    return result


def parse_gpu_pool(value: Optional[str]) -> List[Tuple[str, int]]:
    """解析 '@SLURM_GPU_POOL=gpu_type:cpus_per_task,...' 为 [(gpu_type, cpus), ...]。

    每项必须包含冒号分隔的 GPU 型号和 CPU 数；不含冒号或解析失败的项会被跳过。
    """
    result: List[Tuple[str, int]] = []
    if not value:
        return result
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            print(f"[WARN] GPU 池条目 '{item}' 缺少 ':cpus_per_task'，已跳过", flush=True)
            continue
        gpu_type, cpus_str = item.rsplit(":", 1)
        gpu_type = gpu_type.strip()
        cpus_str = cpus_str.strip()
        if not gpu_type:
            print(f"[WARN] GPU 池条目 GPU 型号为空，已跳过", flush=True)
            continue
        try:
            cpus = int(cpus_str)
        except ValueError:
            print(f"[WARN] GPU 池条目 '{item}' 的 CPU 数非法，已跳过", flush=True)
            continue
        result.append((gpu_type, max(1, cpus)))
    return result


def get_gpu_fallback_rounds(resources: SlurmResources) -> int:
    """解析 @SLURM_GPU_FALLBACK_ROUNDS，默认 1。"""
    raw = (resources.gpu_fallback_rounds or "1").strip()
    if not raw:
        return 1
    try:
        return max(1, int(raw))
    except ValueError:
        print(f"[WARN] @SLURM_GPU_FALLBACK_ROUNDS 值 '{raw}' 无效，已回退为 1", flush=True)
        return 1


# ---------------------------------------------------------------------------
# CPU / GPU 环境感知
# ---------------------------------------------------------------------------

def get_slurm_cpus() -> int:
    """返回当前 Slurm 任务分配的 CPU 数；非 Slurm 环境返回 os.cpu_count()。"""
    env = os.environ.get("SLURM_CPUS_PER_TASK")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return os.cpu_count() or 1


def get_io_worker_count() -> int:
    """返回 IO 密集型任务（切片/转换/伪迹去除）建议的并行 worker 数。

    - GUI / 普通本地运行：max(1, os.cpu_count() // 4)
    - Slurm 环境：worker 数直接等于 SLURM_CPUS_PER_TASK，充分利用分配的核心。
    """
    env = os.environ.get("SLURM_CPUS_PER_TASK")
    if env:
        try:
            cpus = max(1, int(env))
        except ValueError:
            cpus = os.cpu_count() or 1
        return max(1, cpus)
    return max(1, (os.cpu_count() or 1) // 4)


def get_kilosort_cpu_threads(labels_per_gpu: int = 1) -> int:
    """返回 Kilosort 单个 label 建议的 CPU 线程数。

    - GUI / 普通本地运行：总预算 max(1, os.cpu_count() // 4)，再按并行 label 数平分。
    - Slurm 环境：总预算 SLURM_CPUS_PER_TASK，再按并行 label 数平分。
    """
    env = os.environ.get("SLURM_CPUS_PER_TASK")
    if env:
        try:
            cpus = max(1, int(env))
        except ValueError:
            cpus = os.cpu_count() or 1
        return max(1, cpus // max(1, labels_per_gpu))
    total = max(1, (os.cpu_count() or 1) // 4)
    return max(1, total // max(1, labels_per_gpu))


def get_slurm_gpus() -> int:
    """返回当前 Slurm 任务分配的 GPU 数；未分配返回 0。"""
    # CUDA_VISIBLE_DEVICES 可能是空字符串（表示没有 GPU）
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda is not None:
        if cuda.strip() == "":
            return 0
        return len([x for x in cuda.split(",") if x.strip() != ""])
    slurm_gpus = os.environ.get("SLURM_GPUS_ON_NODE")
    if slurm_gpus:
        try:
            return max(0, int(slurm_gpus))
        except ValueError:
            pass
    return 0


# ---------------------------------------------------------------------------
# sbatch 脚本生成
# ---------------------------------------------------------------------------

def _safe_job_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_") or "boc_job"


def _format_gpu_request(resources: SlurmResources) -> Optional[str]:
    """根据 gpu_type/gpus 生成 --gres=gpu:... 行。"""
    gpus = (resources.gpus or "").strip()
    if not gpus:
        return None
    gpu_type = (resources.gpu_type or "").strip()
    if gpu_type:
        return f"--gres=gpu:{gpu_type}:{gpus}"
    return f"--gres=gpu:{gpus}"


def build_sbatch_script(
    log_dir: Path,
    job_name: str,
    resources: SlurmResources,
    command: List[str],
    n_tasks: int,
    working_dir: Path,
    project_root: Path,
    extra_env: Optional[Dict[str, str]] = None,
) -> Path:
    """生成 sbatch 脚本并返回路径。"""
    log_dir = Path(log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    script_path = log_dir / "sbatch.sh"

    safe_name = _safe_job_name(job_name)
    lines: List[str] = [
        "#!/bin/bash",
        f"#SBATCH --job-name={safe_name}",
    ]

    # 统一使用 job array，即使只有一个 task，保持日志路径一致
    array_limit = (resources.array_limit or "").strip()
    if array_limit:
        lines.append(f"#SBATCH --array=1-{n_tasks}%{array_limit}")
    else:
        lines.append(f"#SBATCH --array=1-{n_tasks}")
    lines.append(f"#SBATCH --output={log_dir}/job_%A_%a.out")
    lines.append(f"#SBATCH --error={log_dir}/job_%A_%a.err")

    lines.extend([
        f"#SBATCH --nodes={resources.nodes}",
        f"#SBATCH --ntasks={resources.ntasks}",
        f"#SBATCH --cpus-per-task={resources.cpus_per_task}",
        f"#SBATCH --time={resources.time}",
    ])

    if resources.partition:
        lines.append(f"#SBATCH --partition={resources.partition}")
    if resources.account:
        lines.append(f"#SBATCH --account={resources.account}")
    if resources.qos:
        lines.append(f"#SBATCH --qos={resources.qos}")
    if resources.mem:
        lines.append(f"#SBATCH --mem={resources.mem}")
    if resources.tmp:
        lines.append(f"#SBATCH --tmp={resources.tmp}")
    if resources.dependency:
        lines.append(f"#SBATCH --dependency={resources.dependency}")

    gpu_req = _format_gpu_request(resources)
    if gpu_req:
        lines.append(f"#SBATCH {gpu_req}")

    lines.append("")
    lines.append(f'export PYTHONPATH="{project_root.resolve()}"${{PYTHONPATH:+:"$PYTHONPATH"}}')
    lines.append('export BOC_TMPFS_ROOT="${SLURM_TMPDIR:-/dev/shm}"')
    if extra_env:
        for k, v in extra_env.items():
            lines.append(f'export {k}={shlex.quote(str(v))}')
    lines.append(f'cd "{working_dir.resolve()}"')

    if resources.conda_env:
        if resources.conda_base:
            lines.append(f'export CONDA_EXE="{Path(resources.conda_base).resolve()}"')
            lines.append(f'eval "$($CONDA_EXE shell.bash hook)"')
        else:
            lines.append('eval "$(conda shell.bash hook)"')
        lines.append(f'conda activate {resources.conda_env}')

    lines.append("")
    # 命令行中的 $SLURM_ARRAY_TASK_ID 需要保持未引用以允许展开
    def _quote_cmd_part(x):
        if x == "$SLURM_ARRAY_TASK_ID":
            return x
        return shlex.quote(str(x))
    lines.append(" ".join(_quote_cmd_part(x) for x in command))

    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return script_path


# ---------------------------------------------------------------------------
# 提交与查询
# ---------------------------------------------------------------------------

def submit_sbatch(script_path: Path) -> str:
    """提交 sbatch 脚本，返回 job_id（对于 array 为 array job id）。"""
    result = subprocess.run(
        ["sbatch", str(script_path.resolve())],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"sbatch 提交失败：{result.stderr.strip()}")
    # sbatch 输出形如：Submitted batch job 12345
    m = re.search(r"Submitted batch job (\d+)", result.stdout)
    if not m:
        raise RuntimeError(f"无法解析 sbatch 输出：{result.stdout.strip()}")
    return m.group(1)


def poll_sacct(job_id: str) -> Dict[str, Tuple[str, str]]:
    """查询 job_id（支持 array job id）下所有 task 的状态。

    返回：{task_job_id: (state, exitcode)}
    """
    result = subprocess.run(
        [
            "sacct",
            "-j",
            job_id,
            "--format=JobID,State,ExitCode",
            "--noheader",
            "--parsable2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    states: Dict[str, Tuple[str, str]] = {}
    if result.returncode != 0:
        return states
    for line in result.stdout.strip().splitlines():
        parts = line.split("|")
        if len(parts) < 3:
            continue
        jid, state, exitcode = parts[0], parts[1].strip(), parts[2].strip()
        states[jid] = (state, exitcode)
    return states


def is_terminal_state(state: str) -> bool:
    return state in {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "PREEMPTED",
        "OUT_OF_MEMORY",
        "NODE_FAIL",
    }


def _query_pending_reason(job_id: str) -> Optional[str]:
    """查询 job_id 的 PENDING reason；非 pending 或查询失败返回 None。"""
    result = subprocess.run(
        ["squeue", "-j", job_id, "-h", "-o", "%R"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    lines = [line.strip() for line in result.stdout.strip().splitlines() if line.strip()]
    if not lines:
        return None
    return lines[0]


def _is_gpu_resource_reason(reason: Optional[str]) -> bool:
    """判断 squeue Reason 是否指示 GPU/节点资源不足。"""
    if not reason:
        return True  # 无法获取 reason 时保守处理，允许 fallback
    r = reason.lower()
    gpu_keywords = [
        "resources",
        "reqnodenotavail",
        "gres",
        "gpu",
        "nodes required",
    ]
    return any(kw in r for kw in gpu_keywords)


def _stop_requested() -> bool:
    """上层（GUI）是否已设置停止标志文件。

    GUI 的 worker 在 stop() 时会 touch BOC_STOP_FLAG_FILE（经子进程环境变量继承），
    监控循环在每轮轮询开头检查它，以便及时 scancel 已提交的作业并退出，
    而不是等作业自然结束或依赖 SIGKILL 兜底。
    """
    path = os.environ.get("BOC_STOP_FLAG_FILE")
    if not path:
        return False
    return Path(path).exists()


def _cancel_slurm_job(job_id: str, timeout: float = 30.0) -> None:
    """调用 scancel 取消 Slurm job/array。

    timeout：scancel 子进程的最长等待时间，避免 slurmctld 无响应时永久阻塞。
    """
    try:
        result = subprocess.run(
            ["scancel", job_id],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"scancel {job_id} 超时（>{timeout}s），slurmctld 可能无响应")
    if result.returncode != 0:
        raise RuntimeError(f"scancel {job_id} 失败：{result.stderr.strip()}")


def _job_in_queue(job_id: str) -> bool:
    """返回 job_id 是否仍出现在 squeue 队列中（即尚未完全结束/清理）。"""
    try:
        result = subprocess.run(
            ["squeue", "-j", str(job_id), "-h", "-o", "%i"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except Exception:
        return False
    if result.returncode != 0:
        return False
    return bool(result.stdout.strip())


def cancel_slurm_job_and_wait(job_id: str, timeout: float = 60.0, poll_interval: float = 2.0) -> bool:
    """同步取消 Slurm 作业并等待其进入 terminal 状态。

    步骤：
    1. 调用 scancel 取消作业（作业已结束/不存在不视为错误，继续用状态确认）。
    2. 轮询 poll_sacct()，直到所有 array task 进入 terminal 状态，
       或作业已从 squeue 队列中消失，或超时。
    3. 返回 True 表示作业已确认结束；False 表示超时仍未确认。

    注意：该函数会阻塞调用线程，请在后台线程中调用以免冻结 GUI。
    """
    if not job_id:
        return True

    # 1. 发起 scancel；作业本就不存在/已结束时 scancel 会报错，这里不直接判失败
    try:
        _cancel_slurm_job(job_id)
    except Exception as e:
        print(f"[WARN] {e}", flush=True)

    # 2. 轮询直到所有 task 进入 terminal 状态，或作业离开队列
    deadline = time.time() + max(0.0, timeout)
    while True:
        states = poll_sacct(job_id)
        task_states = [
            st for jid, (st, _) in states.items()
            if re.fullmatch(r"\d+_\d+", jid)
        ]
        # 所有 array task 进入 terminal 状态 → 取消成功
        if task_states and all(is_terminal_state(st) for st in task_states):
            return True
        # 作业已不在队列中（彻底结束/清理）→ 也视为成功
        if not _job_in_queue(job_id):
            return True
        if time.time() >= deadline:
            break
        time.sleep(poll_interval)

    # 3. 超时，最后再确认一次队列中是否还有该作业
    return not _job_in_queue(job_id)


def all_tasks_done(states: Dict[str, Tuple[str, str]], n_tasks: int) -> bool:
    """判断 array job 的所有 task 是否都已结束。"""
    # sacct 对 array job 会返回主 job_id、每个 task（12345_1..12345_N）以及 .batch 等
    task_states = [
        (jid, st)
        for jid, (st, _) in states.items()
        if re.fullmatch(rf"\d+_\d+", jid)
    ]
    if len(task_states) < n_tasks:
        return False
    return all(is_terminal_state(st) for _, st in task_states)


# ---------------------------------------------------------------------------
# 日志 tail / 进度解析
# ---------------------------------------------------------------------------

_PROGRESS_RE = re.compile(r"\[PROGRESS\]\s*(\d+)%", re.IGNORECASE)
_STATUS_RE = re.compile(r"\[STATUS\]\s*(.+)", re.IGNORECASE)


def parse_progress(line: str) -> int:
    m = _PROGRESS_RE.search(line)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    return -1


def parse_status(line: str) -> Optional[str]:
    m = _STATUS_RE.search(line)
    if m:
        return m.group(1).strip()
    return None


def tail_log(path: Path, last_pos: int) -> Tuple[List[str], int]:
    """Tail 文件新增内容，返回 (lines, new_pos)。"""
    path = Path(path)
    if not path.exists():
        return [], last_pos
    size = path.stat().st_size
    if size <= last_pos:
        return [], last_pos
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(last_pos)
        lines = f.readlines()
        new_pos = f.tell()
    return lines, new_pos


def _tail_all_logs(log_dir: Path, job_id: str, n_tasks: int, positions: Dict[str, int]) -> Tuple[List[str], Dict[str, int]]:
    """Tail 所有 array task 的日志，返回合并后的新行并更新 positions。"""
    new_lines: List[str] = []
    for idx in range(1, n_tasks + 1):
        log_path = log_dir / f"job_{job_id}_{idx}.out"
        lines, new_pos = tail_log(log_path, positions.get(str(log_path), 0))
        if lines:
            positions[str(log_path)] = new_pos
            new_lines.extend(lines)
    return new_lines, positions


# ---------------------------------------------------------------------------
# 主控：提交并监控 job array
# ---------------------------------------------------------------------------

def run_slurm_array(
    log_dir: Path,
    job_name: str,
    n_tasks: int,
    resources: SlurmResources,
    command: List[str],
    working_dir: Path,
    project_root: Path,
) -> Tuple[bool, str]:
    """生成 sbatch、提交 job array、监控直到完成。

    过程中持续向 stdout 打印 [STATUS] / [PROGRESS]。
    返回 (success, message)。
    """
    script_path = build_sbatch_script(
        log_dir=log_dir,
        job_name=job_name,
        resources=resources,
        command=command,
        n_tasks=n_tasks,
        working_dir=working_dir,
        project_root=project_root,
    )
    print(f"[INFO] Slurm sbatch 脚本已生成：{script_path}", flush=True)

    job_id = submit_sbatch(script_path)
    print(f"[INFO] Slurm job array 已提交：{job_id}（共 {n_tasks} 个 task）", flush=True)
    print(f"[SLURM] job_id={job_id} n_tasks={n_tasks} log_dir={log_dir}", flush=True)
    print(f"[STATUS] 等待 Slurm 任务启动：{job_id}", flush=True)
    print(f"[PROGRESS] 0%", flush=True)

    positions: Dict[str, int] = {}
    completed_tasks: set = set()
    failed_tasks: List[Tuple[int, str]] = []

    # 如果日志还没生成，最多等待 300 秒
    log_wait_deadline = time.time() + 300
    logs_seen = False

    while True:
        if _stop_requested():
            print(f"[STATUS] 检测到停止请求，取消 Slurm 作业 {job_id} ...", flush=True)
            try:
                _cancel_slurm_job(job_id)
            except RuntimeError as e:
                print(f"[WARN] {e}", flush=True)
            return False, f"Slurm job {job_id} 已取消（停止请求）"

        states = poll_sacct(job_id)
        task_states = {
            int(m.group(1)): (st, ec)
            for jid, (st, ec) in states.items()
            if (m := re.fullmatch(r"\d+_(\d+)", jid))
        }

        # 检查失败/超时任务
        for task_idx, (state, exitcode) in task_states.items():
            if is_terminal_state(state) and task_idx not in completed_tasks:
                completed_tasks.add(task_idx)
                if state != "COMPLETED" or exitcode != "0:0":
                    failed_tasks.append((task_idx, state))

        # tail 日志并解析进度
        new_lines, positions = _tail_all_logs(log_dir, job_id, n_tasks, positions)
        if new_lines:
            logs_seen = True

        # 按已完成 task 数计算总进度（一个 task 完成即贡献 100/N）
        overall_pct = int(100 * len(completed_tasks) / n_tasks)
        running = sum(1 for st, _ in task_states.values() if not is_terminal_state(st))
        print(
            f"[STATUS] Slurm {job_id}: 完成 {len(completed_tasks)}/{n_tasks}, 运行中 {running}",
            flush=True,
        )
        print(f"[PROGRESS] {overall_pct}%", flush=True)

        if all_tasks_done(states, n_tasks):
            break

        # 日志一直未出现则继续等待，但避免无限等
        if not logs_seen and time.time() > log_wait_deadline:
            # 继续轮询，只是不再单独报错
            pass

        time.sleep(2)

    # 最终汇总
    if failed_tasks:
        err_summary = "; ".join(f"task {idx}: {state}" for idx, state in failed_tasks)
        message = (
            f"Slurm job {job_id} 部分 task 失败（{err_summary}）。"
            f"日志目录：{log_dir}"
        )
        return False, message

    message = f"Slurm job {job_id} 全部完成。日志目录：{log_dir}"
    return True, message


# ---------------------------------------------------------------------------
# 多资源组 job array 支持（例如不同 block 使用不同 GPU 型号）
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class SlurmUnit:
    """一个 Slurm array task 单元。"""
    index: int
    name: str
    resources: SlurmResources  # 该 unit 特有的资源覆盖


def _resources_signature(resources: SlurmResources) -> str:
    """用于把 unit 按资源请求分组的签名。"""
    return (
        f"{resources.partition or ''}|"
        f"{resources.gpus or ''}|"
        f"{resources.gpu_type or ''}|"
        f"{resources.mem or ''}|"
        f"{resources.tmp or ''}|"
        f"{resources.time or ''}|"
        f"{resources.nodes or ''}|"
        f"{resources.ntasks or ''}|"
        f"{resources.cpus_per_task or ''}|"
        f"{resources.labels_per_gpu or ''}"
    )


@dataclasses.dataclass
class _ActiveJob:
    """fallback 轮询过程中跟踪一个 array job 的状态。"""
    job_id: str
    group_name: str
    group_counter: int
    log_dir: Path
    n_tasks: int
    index_map: Dict[int, int]
    positions: Dict[str, int]
    completed: set
    units: List[SlurmUnit]
    gpu_type_index: int
    round: int
    pending_since: float
    has_started: bool


def _submit_unit_group(
    group_units: List[SlurmUnit],
    group_counter: int,
    job_name: str,
    base_resources: SlurmResources,
    command_factory: Callable[[str], List[str]],
    working_dir: Path,
    project_root: Path,
    log_dir: Path,
    gpu_pool: Optional[List[Tuple[str, int]]] = None,
) -> _ActiveJob:
    """提交一个资源组，返回 _ActiveJob。"""
    group_resources = merge_slurm_resources(base_resources, group_units[0].resources)

    # 方案 B：若提供了 GPU 池且当前资源未指定型号，初始提交使用池里第一个型号
    if gpu_pool and not (group_resources.gpu_type or "").strip():
        first_gpu, first_cpus = gpu_pool[0]
        group_resources = dataclasses.replace(
            group_resources,
            gpu_type=first_gpu,
            cpus_per_task=str(first_cpus),
        )

    # 计算当前 gpu_type 在池中的索引，用于 fallback 时正确跳到下一个型号
    initial_gpu_type_index = -1
    if gpu_pool:
        current_gpu = (group_resources.gpu_type or "").strip()
        for idx, (pool_gpu, _) in enumerate(gpu_pool):
            if pool_gpu == current_gpu:
                initial_gpu_type_index = idx
                break

    group_name = f"{job_name}_g{group_counter}"
    group_log_dir = log_dir / _safe_job_name(group_name)
    group_log_dir.mkdir(parents=True, exist_ok=True)

    index_map = {new_idx: unit.index for new_idx, unit in enumerate(group_units, start=1)}
    index_map_path = group_log_dir / "unit_index_map.json"
    index_map_path.write_text(
        json.dumps({str(k): v for k, v in index_map.items()}),
        encoding="utf-8",
    )

    script_path = build_sbatch_script(
        log_dir=group_log_dir,
        job_name=group_name,
        resources=group_resources,
        command=command_factory("$SLURM_ARRAY_TASK_ID"),
        n_tasks=len(group_units),
        working_dir=working_dir,
        project_root=project_root,
        extra_env={"BOC_UNIT_INDEX_MAP": str(index_map_path.resolve())},
    )
    print(f"[INFO] 资源组 {group_counter} sbatch 脚本已生成：{script_path}", flush=True)

    job_id = submit_sbatch(script_path)
    sig = _resources_signature(group_resources)
    print(
        f"[INFO] 资源组 {group_counter} job array 已提交：{job_id}"
        f"（{len(group_units)} 个 task，资源：{sig}）",
        flush=True,
    )
    print(
        f"[SLURM] job_id={job_id} n_tasks={len(group_units)} log_dir={group_log_dir}",
        flush=True,
    )
    return _ActiveJob(
        job_id=job_id,
        group_name=group_name,
        group_counter=group_counter,
        log_dir=group_log_dir,
        n_tasks=len(group_units),
        index_map=index_map,
        positions={},
        completed=set(),
        units=group_units,
        gpu_type_index=initial_gpu_type_index,
        round=0,
        pending_since=time.time(),
        has_started=False,
    )


def _clone_units_with_gpu(
    units: List[SlurmUnit],
    gpu_type: str,
    cpus_per_task: int,
) -> List[SlurmUnit]:
    """复制 units 并替换 gpu_type 与 cpus_per_task。"""
    new_units: List[SlurmUnit] = []
    for unit in units:
        new_res = dataclasses.replace(
            unit.resources,
            gpu_type=gpu_type,
            cpus_per_task=str(cpus_per_task),
        )
        new_units.append(dataclasses.replace(unit, resources=new_res))
    return new_units


def run_slurm_arrays(
    log_dir: Path,
    job_name: str,
    units: List[SlurmUnit],
    base_resources: SlurmResources,
    command_factory: Callable[[str], List[str]],
    working_dir: Path,
    project_root: Path,
    gpu_pool: Optional[List[Tuple[str, int]]] = None,
    gpu_fallback_rounds: int = 1,
    pending_timeout: float = 5.0,
) -> Tuple[bool, str]:
    """按资源请求把 units 分组，每组提交一个 job array，并发监控直到全部完成。

    若提供 gpu_pool，当某组任务因 GPU 资源不足持续 PENDING 时，会自动取消并换到
    池中的下一个 GPU 型号，最多轮询 gpu_fallback_rounds 轮。

    返回 (success, message)。
    """
    if not units:
        return False, "没有可提交的 unit"

    # 按资源签名分组，组内保持 unit 的原始 index 顺序
    groups: Dict[str, List[SlurmUnit]] = {}
    for unit in units:
        sig = _resources_signature(merge_slurm_resources(base_resources, unit.resources))
        groups.setdefault(sig, []).append(unit)

    group_counter = 0
    active_jobs: List[_ActiveJob] = []
    for group_units in groups.values():
        group_counter += 1
        active_jobs.append(
            _submit_unit_group(
                group_units=group_units,
                group_counter=group_counter,
                job_name=job_name,
                base_resources=base_resources,
                command_factory=command_factory,
                working_dir=working_dir,
                project_root=project_root,
                log_dir=log_dir,
                gpu_pool=gpu_pool,
            )
        )

    print(f"[STATUS] 等待 {len(active_jobs)} 个 Slurm job array 启动", flush=True)
    print("[PROGRESS] 0%", flush=True)

    total_units = len(units)
    completed_units: set = set()
    failed_units: List[Tuple[int, str]] = []
    log_wait_deadline = time.time() + 300
    logs_seen = False

    while active_jobs:
        if _stop_requested():
            print("[STATUS] 检测到停止请求，取消所有 Slurm 作业 ...", flush=True)
            for active in list(active_jobs):
                try:
                    _cancel_slurm_job(active.job_id)
                except RuntimeError as e:
                    print(f"[WARN] {e}", flush=True)
            return False, "已取消（停止请求）"

        for active in list(active_jobs):
            states = poll_sacct(active.job_id)
            task_states = {
                int(m.group(1)): (st, ec)
                for jid, (st, ec) in states.items()
                if (m := re.fullmatch(r"\d+_(\d+)", jid))
            }

            for group_idx, (state, exitcode) in task_states.items():
                unit_index = active.index_map[group_idx]
                if is_terminal_state(state) and unit_index not in completed_units:
                    completed_units.add(unit_index)
                    active.completed.add(group_idx)
                    if state != "COMPLETED" or exitcode != "0:0":
                        failed_units.append((unit_index, state))

            # tail 日志
            new_lines, active.positions = _tail_all_logs(
                active.log_dir, active.job_id, active.n_tasks, active.positions
            )
            if new_lines:
                logs_seen = True

            # 判断是否有任务已启动/完成
            has_started_now = any(
                state in {"RUNNING", "COMPLETED"}
                for state, _ in task_states.values()
            )
            if has_started_now:
                active.has_started = True
                active.pending_since = time.time()

            # fallback 逻辑：仅当所有任务仍在 PENDING 且超过阈值时触发
            if gpu_pool and not active.has_started and task_states:
                all_pending = all(state == "PENDING" for state, _ in task_states.values())
                if all_pending and (time.time() - active.pending_since > pending_timeout):
                    reason = _query_pending_reason(active.job_id)
                    if _is_gpu_resource_reason(reason):
                        next_gpu_idx = active.gpu_type_index + 1
                        next_round = active.round
                        if next_gpu_idx >= len(gpu_pool):
                            next_gpu_idx = 0
                            next_round = active.round + 1

                        if next_round >= gpu_fallback_rounds:
                            return (
                                False,
                                "[ERROR] GPU 资源不足，当前集群 GPU 资源紧张，请稍后重试。",
                            )

                        next_gpu_type, next_cpus = gpu_pool[next_gpu_idx]
                        print(
                            f"[INFO] job {active.job_id} 因 GPU 资源不足 pending，"
                            f"fallback 到 {next_gpu_type}（round={next_round}）",
                            flush=True,
                        )
                        try:
                            _cancel_slurm_job(active.job_id)
                        except RuntimeError as e:
                            print(f"[WARN] {e}", flush=True)

                        group_counter += 1
                        new_units = _clone_units_with_gpu(
                            active.units, next_gpu_type, next_cpus
                        )
                        new_active = _submit_unit_group(
                            group_units=new_units,
                            group_counter=group_counter,
                            job_name=job_name,
                            base_resources=base_resources,
                            command_factory=command_factory,
                            working_dir=working_dir,
                            project_root=project_root,
                            log_dir=log_dir,
                            gpu_pool=gpu_pool,
                        )
                        new_active.gpu_type_index = next_gpu_idx
                        new_active.round = next_round
                        active_jobs.append(new_active)
                    else:
                        # 非 GPU 资源原因，刷新等待时间，避免无意义重试
                        active.pending_since = time.time()

            # 该 job 全部结束则移除
            if len(active.completed) >= active.n_tasks:
                active_jobs.remove(active)

        # 按已完成 unit 数计算总进度
        overall_pct = int(100 * len(completed_units) / total_units) if total_units else 0
        running = sum(job.n_tasks - len(job.completed) for job in active_jobs)
        print(
            f"[STATUS] Slurm: 完成 {len(completed_units)}/{total_units}, 运行中 {running}",
            flush=True,
        )
        print(f"[PROGRESS] {overall_pct}%", flush=True)

        if not active_jobs:
            break

        if not logs_seen and time.time() > log_wait_deadline:
            pass

        time.sleep(2)

    if failed_units:
        err_summary = "; ".join(f"unit {idx}: {state}" for idx, state in failed_units)
        message = (
            f"Slurm 部分 task 失败（{err_summary}）。"
            f"日志根目录：{log_dir}"
        )
        return False, message

    message = f"Slurm 全部完成。日志根目录：{log_dir}"
    return True, message


# ---------------------------------------------------------------------------
# 通用入口：订单脚本检测 SCHEDULER 后调用
# ---------------------------------------------------------------------------

def maybe_run_slurm(
    order_path: Path,
    directives: Dict[str, str],
    n_tasks: int,
    job_name: str,
    unit_command_factory: Callable[[str], List[str]],
) -> Optional[Tuple[bool, str]]:
    """若 directives 中 @SCHEDULER=SLURM，则提交 job array 并监控。

    unit_command_factory(task_index_str) 返回每个 array task 要执行的命令列表。
    若未启用 Slurm，返回 None。
    """
    scheduler = directives.get("SCHEDULER", "LOCAL").upper()
    if scheduler != "SLURM":
        return None

    resources = parse_slurm_resources(directives)
    working_dir = Path(__file__).resolve().parent
    project_root = working_dir.parent.parent

    log_dir_setting = resources.log_dir
    if log_dir_setting:
        log_dir = Path(log_dir_setting).expanduser().resolve()
    else:
        log_dir = (order_path.parent / ".logs" / _safe_job_name(job_name)).resolve()

    # 单任务也用 array 1-1，保持统一
    command = unit_command_factory("$SLURM_ARRAY_TASK_ID")
    return run_slurm_array(
        log_dir=log_dir,
        job_name=job_name,
        n_tasks=n_tasks,
        resources=resources,
        command=command,
        working_dir=working_dir,
        project_root=project_root,
    )


def maybe_run_slurm_units(
    order_path: Path,
    directives: Dict[str, str],
    units: List[SlurmUnit],
    job_name: str,
    unit_command_factory: Callable[[str], List[str]],
) -> Optional[Tuple[bool, str]]:
    """带 per-unit 资源覆盖的 Slurm 入口。

    适用于不同 unit 需要不同 GPU 型号等场景。
    units 中每个 unit 的 resources 会覆盖 directives 中的全局资源。
    若未启用 Slurm，返回 None。
    """
    scheduler = directives.get("SCHEDULER", "LOCAL").upper()
    if scheduler != "SLURM":
        return None

    base_resources = parse_slurm_resources(directives)
    working_dir = Path(__file__).resolve().parent
    project_root = working_dir.parent.parent

    log_dir_setting = base_resources.log_dir
    if log_dir_setting:
        log_dir = Path(log_dir_setting).expanduser().resolve()
    else:
        log_dir = (order_path.parent / ".logs" / _safe_job_name(job_name)).resolve()

    gpu_pool = parse_gpu_pool(base_resources.gpu_pool)
    gpu_fallback_rounds = get_gpu_fallback_rounds(base_resources)

    return run_slurm_arrays(
        log_dir=log_dir,
        job_name=job_name,
        units=units,
        base_resources=base_resources,
        command_factory=unit_command_factory,
        working_dir=working_dir,
        project_root=project_root,
        gpu_pool=gpu_pool if gpu_pool else None,
        gpu_fallback_rounds=gpu_fallback_rounds,
    )
