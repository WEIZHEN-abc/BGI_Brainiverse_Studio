"""子进程环境变量清洗工具。

PyInstaller 冻结（打包）环境下，主进程的环境有两处会污染外部 Python
子进程（如 `conda run -n kilosort python ...`）：

1. bootloader 会把应用目录（_internal、_internal\\PySide6 等）前置到 PATH；
2. 旧代码曾把项目根目录注入 PYTHONPATH——冻结后指向 _internal。

_internal 中的扩展模块（_ctypes.pyd、_socket.pyd 等）是按打包时的
Python 版本编译且不带 ABI 标签的，外部 Python（版本不同）一旦通过
sys.path / DLL 搜索命中它们，加载时就会找错 python3xx.dll，直接报：
    ImportError: Module use of python310.dll conflicts with this version of Python.

所有拉起外部 Python / conda 子进程的代码统一使用 build_child_env()
构建环境变量。
"""

from __future__ import annotations

import os
import shutil
import sys


def _conda_root_candidates() -> list[str]:
    """按优先级返回候选的 conda 根目录。

    打包后的程序（尤其经桌面/图形界面双击启动）PATH 中往往不含 conda，
    不能依赖 ``conda`` 命令。这里从环境变量、PATH 与常见安装路径中收集
    候选根目录，供 resolve_conda_exe / resolve_conda_env_python 使用。
    """
    candidates: list[str] = []
    for _var in ("CONDA_HOME", "_CONDA_ROOT"):
        _v = os.environ.get(_var)
        if _v:
            candidates.append(_v)
    for _var in ("CONDA_EXE", "_CONDA_EXE"):
        _v = os.environ.get(_var)
        if _v:
            # <root>/bin/conda 或 <root>/Scripts/conda.exe -> <root>
            candidates.append(os.path.dirname(os.path.dirname(_v)))
    try:
        _w = shutil.which("conda")
    except Exception:
        _w = None
    if _w:
        candidates.append(os.path.dirname(os.path.dirname(_w)))
    candidates += [
        "/tool/miniconda3",
        "/nfs/tool/miniconda3",
        os.path.expanduser("~/miniconda3"),
        os.path.expanduser("~/anaconda3"),
        "/opt/miniconda3",
        "/opt/anaconda3",
        "/usr/local/miniconda3",
    ]
    return candidates


def resolve_conda_exe() -> str | None:
    """定位 conda 可执行文件（conda / conda.exe），找不到返回 None。"""
    exe = "conda.exe" if os.name == "nt" else "conda"
    seen: set[str] = set()
    for root in _conda_root_candidates():
        root = os.path.abspath(root)
        if not root or root in seen:
            continue
        seen.add(root)
        for sub in ("bin", "Scripts"):
            p = os.path.join(root, sub, exe)
            if os.path.isfile(p):
                return p
    return None


def resolve_conda_env_python(env_name: str) -> str | None:
    """定位 conda 环境 env_name 的 Python 解释器，找不到返回 None。

    Linux/macOS 为 ``<root>/envs/<env>/bin/python``，Windows 为
    ``<root>/envs/<env>/python.exe``。
    """
    py = "python.exe" if os.name == "nt" else "python"
    seen: set[str] = set()
    for root in _conda_root_candidates():
        root = os.path.abspath(root)
        if not root or root in seen:
            continue
        seen.add(root)
        for rel in (
            os.path.join("envs", env_name, "bin", py),
            os.path.join("envs", env_name, py),
        ):
            p = os.path.join(root, rel)
            if os.path.isfile(p):
                return p
    return None


def strip_app_dirs_from_path(path_value: str) -> str:
    """从 PATH 中剔除应用目录（exe 所在目录及其所有子目录）。"""
    try:
        app_dir = os.path.normcase(os.path.abspath(os.path.dirname(sys.executable)))
    except Exception:
        return path_value
    prefix = app_dir + os.sep

    kept: list[str] = []
    for part in path_value.split(os.pathsep):
        if not part:
            continue
        try:
            norm = os.path.normcase(os.path.abspath(part))
        except Exception:
            kept.append(part)
            continue
        if norm != app_dir and not norm.startswith(prefix):
            kept.append(part)
    return os.pathsep.join(kept)


def build_child_env(base: dict | None = None) -> dict:
    """构建传给外部子进程的环境变量。

    - 冻结环境：清除 PYTHONHOME / PYTHONPATH，并把应用目录从 PATH 剥离，
      防止外部 Python 加载到打包目录里的错误版本 DLL / 扩展模块。
    - 开发环境：注入项目根目录到 PYTHONPATH（批处理脚本需要 import util 等），
      保持原有行为。
    """
    env = dict(os.environ if base is None else base)
    env["PYTHONUNBUFFERED"] = "1"

    if getattr(sys, "frozen", False):
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        if env.get("PATH"):
            env["PATH"] = strip_app_dirs_from_path(env["PATH"])
        # PyInstaller bootloader 会把应用目录（_internal）前置到 LD_LIBRARY_PATH，
        # 以便冻结程序自身加载捆绑的动态库；但该值会泄漏给外部 conda 子进程
        # （kilosort/phy/neuroconv），导致它们优先加载打包目录里错误版本的
        # libstdc++/libgomp/libopenblas 等，与目标环境冲突。bootloader 会把原始值
        # 保存在 LD_LIBRARY_PATH_ORIG，这里优先恢复；缺失时退回按目录剥离。
        if env.get("LD_LIBRARY_PATH_ORIG"):
            env["LD_LIBRARY_PATH"] = env.pop("LD_LIBRARY_PATH_ORIG")
        elif env.get("LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = strip_app_dirs_from_path(env["LD_LIBRARY_PATH"])
    else:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        existing = env.get("PYTHONPATH", "")
        if project_root not in existing.split(os.pathsep):
            env["PYTHONPATH"] = project_root + (os.pathsep + existing if existing else "")

    return env
