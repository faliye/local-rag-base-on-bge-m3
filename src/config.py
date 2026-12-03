"""全局配置。可用环境变量覆盖。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_ID = os.getenv("BGE_MODEL_ID", "BAAI/bge-m3")
# 模型下载到项目内，避免占用 C 盘
MODEL_DIR = Path(os.getenv("BGE_MODEL_DIR", ROOT / "models" / "bge-m3"))

# cuda / cpu / auto
DEVICE = os.getenv("BGE_DEVICE", "auto")
# fp16 / fp32 —— 2GB 显存下 GPU 必须 fp16（fp32 权重 2.3GB 放不下）
DTYPE = os.getenv("BGE_DTYPE", "fp16")

MAX_LENGTH = int(os.getenv("BGE_MAX_LENGTH", "512"))
BATCH_SIZE = int(os.getenv("BGE_BATCH_SIZE", "8"))

# 实测：2GB 卡不会硬 OOM，而是溢出到系统内存后吞吐塌 5~10 倍。
# 峰值显存随 batch*max_length 走。单模型时 16384 对应峰值 1.45GB 是安全的，
# 但 reranker 常驻后基线涨到 1.70GB，只剩 100MB 余量，必须把预算减半。
TOKEN_BUDGET = int(os.getenv("BGE_TOKEN_BUDGET", "8192"))

# CPU 线程数上限：BLAS（numpy 的 OpenBLAS、torch 的 MKL/OpenMP）与 torch 的 intra-op 线程。
# BLAS 按线程各留一块整提交的缓冲，8 线程时推约 0.5GB 提交（内存排查）；
# 检索的 13459×1024 点积在服务主机上 1/2/8 线程分别 3.4/2.8/2.8ms（量的），2 线程就够。
# 0 表示不限。单个库自己的环境变量（OMP_NUM_THREADS 等）已设的，以它为准。
CPU_THREADS = int(os.getenv("BGE_CPU_THREADS", "2"))
CPU_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def limit_cpu_threads() -> None:
    """把 CPU_THREADS 写进 BLAS 认的环境变量。要在 import numpy / torch 之前调才生效，
    所以由包的 __init__ 调。"""
    if CPU_THREADS > 0:
        for var in CPU_THREAD_ENV_VARS:
            os.environ.setdefault(var, str(CPU_THREADS))

# 向量库：所有项目的数据都存在本项目 data/ 下，不写别处
DATA_DIR = Path(os.getenv("BGE_DATA_DIR", ROOT / "data"))
DIM = 1024  # bge-m3 dense 维度，固定

# 请求上限。uvicorn 默认不限 body 大小，不设的话一个大 JSON 就能打爆内存
MAX_BODY_MB = int(os.getenv("BGE_MAX_BODY_MB", "32"))
MAX_TEXTS_PER_REQUEST = int(os.getenv("BGE_MAX_TEXTS", "512"))
MAX_CHARS_PER_TEXT = int(os.getenv("BGE_MAX_CHARS", "100000"))

# rerank：交叉编码器精排。模型另有 2.2GB，且与 bge-m3 共存会挤爆 2GB 显存，
# 所以默认走 CPU、默认关闭，按需在 search 时开
# 用 base（278M）而不是 v2-m3（568M）：2GB 显存里 bge-m3 已占 1.09GB，
# v2-m3 fp16 再要 1.1GB 必然溢出；base fp16 约 0.55GB，理论上塞得下。
RERANK_MODEL_ID = os.getenv("BGE_RERANK_MODEL_ID", "BAAI/bge-reranker-base")
RERANK_MODEL_DIR = Path(
    os.getenv("BGE_RERANK_MODEL_DIR", ROOT / "models" / "bge-reranker-base")
)
# 实测 2GB 显存下 cuda 能装下 base 版本（1640MB 总占用）
# 保留 cuda 默认值以获得更好性能，用户可通过环境变量覆盖
RERANK_DEVICE = os.getenv("BGE_RERANK_DEVICE", "cuda")
RERANK_MAX_LENGTH = int(os.getenv("BGE_RERANK_MAX_LENGTH", "512"))
# 精排候选数：向量先召回这么多条再精排。CPU 上每条都要过一次交叉编码器，
# 延迟基本随此值线性增长，所以是"精度 vs 延迟"的直接旋钮。
RERANK_TOP_N = int(os.getenv("BGE_RERANK_TOP_N", "30"))

# 轻量重排（零模型）：查询词命中符号名 / 路径的加分权重。
# 2GB 显存放不下交叉编码器（bge-reranker-base fp16 就要 0.55GB，正好踩溢出线），
# 所以用结构信号代替。这两个值靠 tests/run_eval.py --sweep-rerank 扫出来。
HEAD_WEIGHT = float(os.getenv("BGE_HEAD_WEIGHT", "0.0"))
PATH_WEIGHT = float(os.getenv("BGE_PATH_WEIGHT", "0.0"))

# 竞态窗口延迟注入（仅测试用，默认 0 = 完全不生效）。
# 写入路径里"写完块"到"清尾块"之间的窗口只有几毫秒，另一个写入方要恰好
# 在这几毫秒内跑完整个编码（几秒）才会撞上，自然概率极低 ——
# 实测 4 写入方 × 10 轮 × 211 秒的随机并发一次都没撞到。
# 这是并发 bug 的典型特征：不是"并发就坏"，而是"跑几百次坏一次"。
# 主动往窗口里注入延迟，把罕见交错变成必然交错，压测才能真正验证锁有没有用。
RACE_DELAY_MS = int(os.getenv("BGE_RACE_DELAY_MS", "0"))

# 默认只监听本机。要给局域网用，显式设 BGE_HOST=0.0.0.0 并同时设 BGE_API_KEY
HOST = os.getenv("BGE_HOST", "127.0.0.1")
PORT = int(os.getenv("BGE_PORT", "11555"))
# 局域网鉴权：设了就要求所有 HTTP 入口带请求头 X-API-Key。
# 先取环境变量 BGE_API_KEY；没设就读仓根的私有文件 .api-key（.gitignore 里，不进仓）。
# 计划任务直接起 pythonw、不经 start_server.ps1，读文件比依赖用户级环境变量确定。
API_KEY_FILE = Path(os.getenv("BGE_API_KEY_FILE", ROOT / ".api-key"))


def _read_api_key() -> str:
    env = os.getenv("BGE_API_KEY", "")
    if env:
        return env
    try:
        return API_KEY_FILE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


API_KEY = _read_api_key()
# 确实要在可信网络里不带鉴权对外监听时，设为 1
ALLOW_NO_AUTH = os.getenv("BGE_ALLOW_NO_AUTH", "") == "1"


def is_loopback(host: str) -> bool:
    return host in ("localhost", "::1") or host.startswith("127.")
