"""协作式停止标志。

长任务子进程通过检查一个约定的文件是否存在来决定是否提前退出。
相比直接 kill，这种方式能让子进程在退出前关闭文件、清理资源。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


class StopFlag:
    """文件级别的停止标志。"""

    def __init__(self, path: Optional[str | os.PathLike] = None):
        self.path = Path(path) if path else None

    def set(self) -> None:
        """设置停止标志。"""
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("1", encoding="utf-8")

    def is_set(self) -> bool:
        """检查是否已设置停止标志。"""
        if not self.path:
            return False
        return self.path.exists()

    def clear(self) -> None:
        """清除停止标志。"""
        if self.path and self.path.exists():
            try:
                self.path.unlink()
            except OSError:
                pass

    def __bool__(self) -> bool:
        return self.is_set()


def get_env_stop_flag() -> StopFlag:
    """从环境变量 BOC_STOP_FLAG_FILE 创建 StopFlag（供多进程 worker 使用）。"""
    path = os.environ.get("BOC_STOP_FLAG_FILE")
    return StopFlag(path)
