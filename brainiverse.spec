# -*- mode: python ; coding: utf-8 -*-
r"""Brainiverse 离线软件 PyInstaller 打包配置。

入口：项目根目录 __init__.py
环境：conda brainiverse（Python 3.10，PySide6 GUI，已移除 PyQt6）
输出：dist\windows\brainiverse\（onedir，无控制台窗口）

构建命令（在项目根目录执行）：
    C:\path\to\conda\envs\brainiverse\python.exe -m PyInstaller ^
        --noconfirm --clean ^
        --distpath "dist\windows" ^
        --workpath "build" brainiverse.spec
"""

import os

from PyInstaller.utils.hooks import collect_data_files

ROOT = os.path.abspath(SPECPATH)

datas = []

# 第三方包数据文件（probe 定义、命名空间 schema 等）
# pynwb/hdmf：NWB 命名空间 YAML schema（缺失会导致 tab5 后处理界面
# "Unable to load a TypeMap - no namespace file found"）
for _mod in ("spikeinterface", "probeinterface", "neo", "quantities", "elephant",
             "pynwb", "hdmf"):
    datas += collect_data_files(_mod)

hiddenimports = [
    # data_conversion_all.py 通过 importlib.import_module 动态导入
    "spikeinterface.core",
    "spikeinterface.extractors",
    "spikeinterface.preprocessing",
    "spikeinterface.widgets",
    # 批处理脚本以源码数据文件打包（不经模块分析），其导入需显式收集：
    # data_clip_order.py 用 multiprocessing.Pool（Windows spawn + 冻结 exe
    # 需要 freeze_support，入口 __init__.py 已处理）
    "multiprocessing",
]

a = Analysis(
    [os.path.join(ROOT, "__init__.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Qt Virtual Keyboard 为 GPLv3/商业双许可（非 LGPL），
        # 桌面软件用不到屏幕虚拟键盘，排除以避免 GPL 传染风险
        "PySide6.QtVirtualKeyboard",
        # kilosort/phy 等在外部 conda 环境中运行，不进入主程序打包
        "torch",
        "neuroconv",
        "phy",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "tkinter",
        "IPython",
        "jupyter",
        "notebook",
        "sphinx",
        "pytest",
        "_pytest",
    ],
    noarchive=False,
)

# 图片资源：代码中通过 project_root/picture 或 ./picture 相对引用
a.datas += Tree(os.path.join(ROOT, "picture"), prefix="picture", excludes=["__pycache__"])

# 项目源码：多处功能通过 __file__ 定位 .py 文件并交给外部 conda 环境
# （kilosort/phy2/neuroconv）的 python 子进程执行，或以 sys.executable
# 方式拉起批处理脚本，因此把源码按原目录结构作为数据文件一并打包。
for _pkg in ("Startwindow", "workline", "util", "help_information"):
    a.datas += Tree(
        os.path.join(ROOT, _pkg),
        prefix=_pkg,
        excludes=["__pycache__", "*.pyc", "*.pyo"],
    )

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="brainiverse",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=os.path.join(ROOT, "picture", "新图标.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="brainiverse",
)