"""BGE-M3 推理封装：dense 向量 + 可选 sparse(lexical) 权重。

只依赖 transformers，不装 FlagEmbedding（它会拖进一堆重依赖）。
dense 取 CLS 归一化，sparse 取 relu(Linear(hidden)) 后按 token id 取 max，
两者与官方 FlagEmbedding 实现等价。
"""
from __future__ import annotations

import threading
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterable, Iterator, Sequence

import torch
from transformers import AutoModel, AutoTokenizer

from . import config


class QueryFirstLock:
    """串行化前向的锁，检索优先。

    写入方每编完一个 batch 就放锁，紧接着又要锁；普通 threading.Lock 不保证
    先来先得，放锁的线程常常立刻又抢回去，检索可能连续几轮都拿不到锁。
    这里的规则：有检索在等时，写入方不再拿锁，等检索拿过之后再排；
    所以一次检索最多等写入方手里那一个 batch。
    检索一直不断时写入方会一直让路，这是有意的：检索要快，写入晚一点不要紧。
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._held = False
        self._queries_waiting = 0

    @contextmanager
    def hold(self, query: bool) -> Iterator[None]:
        with self._cond:
            if query:
                self._queries_waiting += 1
                try:
                    while self._held:
                        self._cond.wait()
                finally:
                    self._queries_waiting -= 1
            else:
                while self._held or self._queries_waiting:
                    self._cond.wait()
            self._held = True
        try:
            yield
        finally:
            with self._cond:
                self._held = False
                self._cond.notify_all()


# 进程里所有模型前向共用的一把锁：bge-m3 的编码与 reranker 的精排都拿它
FORWARD_LOCK = QueryFirstLock()


def load_on_device(from_pretrained, path: str, device: str, dtype: torch.dtype):
    """模型直接建在目标设备上，CPU 侧不留整份权重。

    原来是先在 CPU 上按 dtype 建好整份模型、再 `.to(device)`：bge-m3 fp16 约 1.1GB
    的 CPU 副本在搬上卡之后没退给系统（内存排查推的）。没装 accelerate，
    `low_cpu_mem_usage`、`device_map` 用不了；在 `torch.device` 上下文里建模型是等价写法：
    参数直接分配在卡上，checkpoint 按 mmap 读进来逐个拷过去。
    """
    with torch.device(device):
        model = from_pretrained(path, torch_dtype=dtype)
    return model.to(device).eval()


def limit_torch_threads() -> None:
    """torch 的 CPU 线程数照 config.CPU_THREADS 限；0 表示不限（照库自己的缺省）。"""
    if config.CPU_THREADS > 0:
        torch.set_num_threads(config.CPU_THREADS)


def resolve_device(name: str = "auto") -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


class BGEM3Embedder:
    def __init__(
        self,
        model_path: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        max_length: int | None = None,
    ) -> None:
        self.model_path = str(model_path or config.MODEL_DIR)
        self.device = resolve_device(device or config.DEVICE)
        dtype = (dtype or config.DTYPE).lower()
        # CPU 上 fp16 是软件模拟，反而更慢 —— 强制回 fp32
        if self.device == "cpu" and dtype == "fp16":
            dtype = "fp32"
        self.torch_dtype = torch.float16 if dtype == "fp16" else torch.float32
        self.max_length = max_length or config.MAX_LENGTH
        # 2GB 显存禁不起并发，串行化前向；检索优先，见 QueryFirstLock。
        # reranker 用同一把（FORWARD_LOCK），两个模型的前向也不并发
        self._lock = FORWARD_LOCK
        limit_torch_threads()

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = load_on_device(
            AutoModel.from_pretrained, self.model_path, self.device, self.torch_dtype
        )

        self.sparse_linear = self._load_sparse_linear()
        # 这些 token 不进 sparse 权重
        self._skip_ids = {
            i
            for i in (
                self.tokenizer.cls_token_id,
                self.tokenizer.eos_token_id,
                self.tokenizer.pad_token_id,
                self.tokenizer.unk_token_id,
                self.tokenizer.sep_token_id,
            )
            if i is not None
        }

    def _load_sparse_linear(self) -> torch.nn.Linear | None:
        path = config.MODEL_DIR / "sparse_linear.pt"
        if not path.exists():
            return None
        hidden = self.model.config.hidden_size
        layer = torch.nn.Linear(hidden, 1)
        layer.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return layer.to(self.device, dtype=self.torch_dtype).eval()

    @property
    def dim(self) -> int:
        return self.model.config.hidden_size

    def count_tokens(self, text: str, query: bool = False) -> int:
        """数 token 必须走同一把锁。

        HuggingFace 的快速分词器是 Rust 对象，多线程同时使用会抛
        `RuntimeError: Already borrowed` —— 两台机器并发索引时必现。
        数 token 只在写入路径上用，缺省按写入方排队。
        """
        with self._lock.hold(query=query):
            return len(self.tokenizer(text, add_special_tokens=True)["input_ids"])

    @torch.inference_mode()
    def encode(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
        return_dense: bool = True,
        return_sparse: bool = False,
        max_length: int | None = None,
        query: bool = False,
    ) -> dict:
        """query=True 表示检索的查询编码：拿锁时排在写入方前面。"""
        batch_size = batch_size or config.BATCH_SIZE
        max_length = max_length or self.max_length
        if self.device == "cuda":
            # 长文本 + 大 batch 会把显存挤到系统内存，吞吐塌 5~10 倍，这里主动降档
            batch_size = max(1, min(batch_size, config.TOKEN_BUDGET // max_length))
        dense_out: list[list[float]] = []
        sparse_out: list[dict[str, float]] = []

        # 先整批分词（截断、不补齐），按 token 数排序后再分 batch：一个 batch 补齐到其中
        # 最长的那条，长短混排会让短文本陪着补一大截 pad。按字符数排序不够：中日英混排时
        # 字符数与 token 数差得远（kb 上量过，见调度记录）。分词仍只做这一遍，
        # 每个 batch 用 tokenizer.pad 补齐。结果按原次序还回去。
        # 只有一个 batch 时（检索的查询都是）不用排序，照旧在前向那一次拿锁里分词：
        # 分开拿两次锁的话，两次之间写入方能插进一个 batch，查询就要多等一个 batch。
        single = len(texts) <= batch_size
        input_ids: list[list[int]] = []
        if not single:
            for part in _batched(list(texts), _TOKENIZE_CHUNK):
                with self._lock.hold(query=query):
                    input_ids.extend(
                        self.tokenizer(list(part), truncation=True, max_length=max_length)[
                            "input_ids"
                        ]
                    )
        order = (
            list(range(len(texts)))
            if single
            else sorted(range(len(texts)), key=lambda i: len(input_ids[i]))
        )

        # 锁只锁**单个 batch**，不锁整个循环。
        # 锁整个循环的话，一次 1143 块的索引请求会独占 4.5 分钟，
        # 这期间所有检索请求全部在锁上干等直至超时（实测 >120s）——
        # 降到 batch 粒度、再加上检索优先（QueryFirstLock），
        # 检索最多等当前这一个 batch 就能插进来。
        # 显存峰值不变：前向仍然是严格串行的。
        for batch in _batched(order, batch_size):
            with self._lock.hold(query=query):
                if single:
                    enc = self.tokenizer(
                        list(texts),
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    )
                else:
                    enc = self.tokenizer.pad(
                        {"input_ids": [input_ids[i] for i in batch]},
                        padding=True,
                        return_tensors="pt",
                    )
                enc = enc.to(self.device)
                hidden = self.model(**enc).last_hidden_state

                if return_dense:
                    vec = torch.nn.functional.normalize(hidden[:, 0], dim=-1)
                    dense_out.extend(vec.float().cpu().tolist())

                if return_sparse and self.sparse_linear is not None:
                    weights = torch.relu(self.sparse_linear(hidden)).squeeze(-1)
                    weights = weights * enc["attention_mask"]
                    sparse_out.extend(
                        self._to_lexical(ids, w)
                        for ids, w in zip(
                            enc["input_ids"].cpu().tolist(), weights.float().cpu().tolist()
                        )
                    )

                if self.device == "cuda":
                    del enc, hidden
                    torch.cuda.empty_cache()

        result: dict = {}
        if return_dense:
            result["dense"] = _unsort(dense_out, order)
        if return_sparse:
            result["sparse"] = _unsort(sparse_out, order) if sparse_out else sparse_out
        return result

    def _to_lexical(self, ids: list[int], weights: list[float]) -> dict[str, float]:
        out: dict[str, float] = defaultdict(float)
        for tid, w in zip(ids, weights):
            if tid in self._skip_ids or w <= 0:
                continue
            key = str(tid)
            if w > out[key]:
                out[key] = w
        return dict(out)


# 排序前分词时每次拿锁分几条：一次分完整个请求（上千块）会让检索多等一截
_TOKENIZE_CHUNK = 64


def _unsort(sorted_out: list, order: list[int]) -> list:
    """sorted_out[k] 是原第 order[k] 条的结果；还原成原次序。"""
    out: list = [None] * len(order)
    for k, i in enumerate(order):
        out[i] = sorted_out[k]
    return out


def _batched(items: Sequence[str], n: int) -> Iterable[Sequence[str]]:
    for i in range(0, len(items), n):
        yield items[i : i + n]


_INSTANCE: BGEM3Embedder | None = None
_INIT_LOCK = threading.Lock()


def get_embedder() -> BGEM3Embedder:
    """进程内单例，服务启动后常驻显存。"""
    global _INSTANCE
    if _INSTANCE is None:
        with _INIT_LOCK:
            if _INSTANCE is None:
                _INSTANCE = BGEM3Embedder()
    return _INSTANCE
