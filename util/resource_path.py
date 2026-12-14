"""打包兼容的资源路径工具。

PyInstaller 冻结后，模块 ``__file__`` 指向 ``sys._MEIPASS`` 内的临时解压
路径，但 datas 收集的资源文件按目标结构放在应用目录（onedir 模式即
``<exe_dir>/_internal``）。直接基于 ``__file__`` 拼 ``../picture/...`` 在
冻结后会失效。本模块提供统一的资源定位函数，开发与冻结两种模式都正确。
"""
import os
import sys


def resource_root() -> str:
    """返回资源文件所在根目录（即包含 picture/ 的那一层）。

    - 冻结（PyInstaller）：datas 收集到 ``sys._MEIPASS``（onedir 模式下
      就是 ``<exe_dir>/_internal``，spec 中 datas 目标为 ``picture``，
      故资源位于 ``sys._MEIPASS/picture``）。
    - 开发：项目根目录（本文件 util/ 的上一级）。
    """
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pic_path(filename: str) -> str:
    """返回 picture 目录下某图片的绝对路径。

    若请求的是 256px 优化版但文件不存在，自动回退到原图
    （``新图标_256.png`` → ``新图标.png``），保证打包/开发都健壮。
    """
    path = os.path.join(resource_root(), "picture", filename)
    if not os.path.isfile(path) and filename == "新图标_256.png":
        fallback = os.path.join(resource_root(), "picture", "新图标.png")
        if os.path.isfile(fallback):
            return fallback
    return path
