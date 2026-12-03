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
# 局域网简易鉴权：设了就要求请求头 X-API-Key（REST 与 /mcp 都校验）
API_KEY = os.getenv("BGE_API_KEY", "")
# 确实要在可信网络里不带鉴权对外监听时，设为 1
ALLOW_NO_AUTH = os.getenv("BGE_ALLOW_NO_AUTH", "") == "1"


def is_loopback(host: str) -> bool:
    return host in ("localhost", "::1") or host.startswith("127.")
