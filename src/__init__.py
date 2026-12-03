"""所有缓存/数据一律留在项目目录内，不写 C:\\Users。

必须在 import transformers / huggingface_hub 之前执行，
因为这些库在 import 时就读取环境变量确定缓存路径 —— 所以放在包的 __init__ 里。
"""
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_CACHE = _ROOT / ".cache"

for _var, _sub in (
    ("HF_HOME", "huggingface"),
    ("HF_HUB_CACHE", "huggingface/hub"),
    ("TORCH_HOME", "torch"),
    ("XDG_CACHE_HOME", ""),
):
    os.environ.setdefault(_var, str(_CACHE / _sub if _sub else _CACHE))

(_CACHE).mkdir(parents=True, exist_ok=True)

# BLAS 的线程数只在库加载时读环境变量一次，同样要赶在 import numpy / torch 之前
from . import config as _config  # noqa: E402  config 只依赖 os、pathlib

_config.limit_cpu_threads()


def setup_logging(name: str | None = None) -> None:
    """pythonw.exe 没有控制台，sys.stdout/stderr 是 None —— 此时把输出接到文件。

    **必须在 import torch / transformers 之前执行**：这些库会调用
    `sys.stderr.isatty()` 之类，对 None 直接抛异常，进程秒退且不留任何日志。
    所以在包 __init__ 里自动执行，而不是等到 __main__ 块。

    这样计划任务可以直接执行 pythonw，不必用 `cmd /c ... >> log 2>&1` 转一手
    （cmd 对多对引号的处理规则会把带空格路径的命令拆坏）。
    """
    import sys

    if sys.stderr is not None or getattr(sys, "_bge_logging_ready", False):
        return
    if name is None:
        name = "mcp" if any("mcp" in a for a in sys.argv) else "rest"
    log_dir = _ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    f = open(log_dir / f"{name}.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = f
    sys._bge_logging_ready = True  # type: ignore[attr-defined]


setup_logging()  # 无控制台就地接管；有控制台则什么都不做
