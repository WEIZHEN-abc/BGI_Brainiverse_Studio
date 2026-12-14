import os
import sys
from pathlib import Path

# PyInstaller 无控制台（--windowed / --noconsole）打包后，sys.stdout / sys.stderr
# 为 None，代码中的 sys.stdout.write() / flush() 会抛出
# AttributeError: 'NoneType' object has no attribute 'write'
# 此处将其重定向到 devnull，保证所有打印/进度输出语句在任何运行方式下都安全。
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="ignore")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="ignore")

# 确保项目根目录在 sys.path 中，支持从任意位置启动
_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def _run_batch_worker():
    """PyInstaller 打包后的批处理 worker 模式。

    背景：打包后 sys.executable 指向 brainiverse.exe 自身，不能再像开发环境
    那样用 `python script.py ...` 拉起批处理脚本（PyInstaller bootloader 会
    忽略 argv 中的脚本路径，直接再启动一个 GUI 实例）。

    约定用法：
        brainiverse.exe --batch-worker <script.py> [--config ... 其他参数]

    入口在启动 Qt GUI 之前，用当前进程（自带全部打包依赖）直接执行脚本，
    子进程退出码原样透传给调用方（batch_worker.py）。
    返回 None 表示不是 worker 模式，正常走 GUI 启动流程。
    """
    argv = sys.argv[1:]
    if not argv or argv[0] != "--batch-worker":
        return None

    if len(argv) < 2:
        print("[ERROR] --batch-worker 需要指定批处理脚本路径", file=sys.stderr, flush=True)
        return 2

    script_path = Path(argv[1]).resolve()
    if not script_path.exists():
        print(f"[ERROR] 找不到批处理脚本：{script_path}", file=sys.stderr, flush=True)
        return 2

    # 让目标脚本看到预期的 argv：[script, --config, ...]
    sys.argv = [str(script_path)] + argv[2:]

    # 在"真正的 __main__ 模块"命名空间中执行脚本，而不是 runpy.run_path：
    #
    # 1. multiprocessing.Pool（Windows spawn）按引用 pickle 脚本里的顶层函数，
    #    函数必须真实存在于 sys.modules['__main__'] 中；runpy.run_path 的
    #    临时命名空间在执行后即被丢弃，Pool 会报
    #    "Can't pickle ... attribute lookup failed"。
    # 2. spawn 的子进程会用 sys.modules['__main__'].__file__ 重新执行脚本
    #    （run_name='__mp_main__'），因此这里同步更新 __file__ 指向脚本本身。
    #
    # 注意：本函数的 __globals__ 就是 __main__.__dict__，清空前必须把后续
    # 要用的名字（sys / builtins）保存为局部引用，否则清空后自身会 NameError。
    import builtins as _builtins

    _sys = sys
    main_mod = _sys.modules["__main__"]
    main_mod.__dict__.clear()
    main_mod.__dict__["__name__"] = "__main__"
    main_mod.__dict__["__file__"] = str(script_path)
    main_mod.__dict__["__builtins__"] = _builtins
    main_mod.__dict__["__package__"] = None
    main_mod.__dict__["__spec__"] = None
    main_mod.__dict__["__doc__"] = None
    main_mod.__dict__["__loader__"] = None
    main_mod.__dict__["__cached__"] = None

    # 冻结 exe 下强制向 multiprocessing 子进程传递批处理脚本路径。
    #
    # CPython 的 spawn.get_preparation_data 在 WINEXE（sys.frozen）分支下
    # 不会生成 init_main_from_path（它假定冻结程序的主模块无法从文件重跑），
    # 导致子进程的 __main__ 中没有批处理脚本的顶层函数——Pool 按
    # __main__.func 反序列化任务时 AttributeError，worker 崩溃并被无限
    # 重拉，父进程卡死在 pool.imap_unordered。这里打补丁强制带上脚本
    # 路径；子进程 prepare() 会经 _fixup_main_from_path 以 __mp_main__
    # 名义重跑脚本，从而让顶层函数可被 pickle 正确找到。
    import multiprocessing.spawn as _mp_spawn

    _orig_get_preparation_data = _mp_spawn.get_preparation_data

    def _patched_get_preparation_data(name):
        data = _orig_get_preparation_data(name)
        data.pop("init_main_from_name", None)
        data["init_main_from_path"] = str(script_path)
        return data

    _mp_spawn.get_preparation_data = _patched_get_preparation_data

    try:
        with open(script_path, "rb") as f:
            source = f.read()
        compiled = compile(source, str(script_path), "exec")
        exec(compiled, main_mod.__dict__)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)
    except BaseException:
        import traceback

        traceback.print_exc()
        return 1
    finally:
        try:
            _sys.stdout.flush()
            _sys.stderr.flush()
        except Exception:
            pass
    return 0


def exception_hook(exc_type, exc_value, exc_traceback):
    """全局异常捕获，显示现代化错误弹窗而不是直接退出"""
    if issubclass(exc_type, KeyboardInterrupt):
        # 键盘中断直接退出
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    import traceback

    error_msg = ''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    print(f"程序发生未捕获的异常:\n{error_msg}", file=sys.stderr)

    # 使用现代化错误对话框显示异常
    from workline.tab3_data_kilosort.run_sorting_cli import show_error

    show_error(
        parent=None,
        title="程序错误",
        message="程序遇到错误，已停止运行：",
        detail=error_msg,
        button_text="确定"
    )

    # 可选：退出程序
    # sys.exit(1)


if __name__ == "__main__":
    # multiprocessing 冻结支持：必须是最先执行的动作。
    # Windows 下 multiprocessing（spawn）的子进程会重新启动本 exe，
    # 子进程 argv 带 --multiprocessing-fork；freeze_support() 检测到后
    # 直接运行 spawn_main 并退出，避免每个 Pool worker 误入 GUI 启动流程
    # （表现为批量切片卡死在第一个任务、并不断弹出主窗口）。
    import multiprocessing

    multiprocessing.freeze_support()

    # 批处理 worker 模式：在导入任何 Qt/GUI 模块之前拦截，
    # 保持 worker 子进程轻量、无窗口。
    # 注意：worker 模式执行脚本时会重写 __main__ 命名空间（详见
    # _run_batch_worker），此处后续代码不能依赖模块级全局名，
    # 因此 sys.exit 用局部导入。
    _worker_rc = _run_batch_worker()
    if _worker_rc is not None:
        import sys as _sys

        _sys.exit(_worker_rc)

    from PySide6 import QtWidgets
    from Startwindow.UI_StartWindow import Ui_MainWindow

    # 安装全局异常捕获
    sys.excepthook = exception_hook

    app = QtWidgets.QApplication(sys.argv)
    from util.i18n import install as install_i18n
    install_i18n(app)
    ui = Ui_MainWindow()
    ui.show()
    sys.exit(app.exec())
