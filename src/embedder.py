"""BGE-M3 推理封装：dense 向量 + 可选 sparse(lexical) 权重。

只依赖 transformers，不装 FlagEmbedding（它会拖进一堆重依赖）。
dense 取 CLS 归一化，sparse 取 relu(Linear(hidden)) 后按 token id 取 max，
两者与官方 FlagEmbedding 实现等价。
"""
from __future__ import annotations

import threading
from collections import defaultdict
from typing import Iterable, Sequence

import torch
from transformers import AutoModel, AutoTokenizer

from . import config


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
        self._lock = threading.Lock()  # 2GB 显存禁不起并发，串行化前向

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModel.from_pretrained(
            self.model_path, torch_dtype=self.torch_dtype
        ).to(self.device).eval()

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

    def count_tokens(self, text: str) -> int:
        """数 token 必须走同一把锁。

        HuggingFace 的快速分词器是 Rust 对象，多线程同时使用会抛
        `RuntimeError: Already borrowed` —— 两台机器并发索引时必现。
        """
        with self._lock:
            return len(self.tokenizer(text, add_special_tokens=True)["input_ids"])

    @torch.inference_mode()
    def encode(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
        return_dense: bool = True,
        return_sparse: bool = False,
        max_length: int | None = None,
    ) -> dict:
        batch_size = batch_size or config.BATCH_SIZE
        max_length = max_length or self.max_length
        if self.device == "cuda":
            # 长文本 + 大 batch 会把显存挤到系统内存，吞吐塌 5~10 倍，这里主动降档
            batch_size = max(1, min(batch_size, config.TOKEN_BUDGET // max_length))
        dense_out: list[list[float]] = []
        sparse_out: list[dict[str, float]] = []

        # 锁只锁**单个 batch**，不锁整个循环。
        # 锁整个循环的话，一次 1143 块的索引请求会独占 4.5 分钟，
        # 这期间所有检索请求全部在锁上干等直至超时（实测 >120s）——
        # 降到 batch 粒度后，检索只需等当前这一个 batch（几十毫秒）就能插进来。
        # 显存峰值不变：前向仍然是严格串行的。
        for chunk in _batched(texts, batch_size):
            with self._lock:
                enc = self.tokenizer(
                    list(chunk),
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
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
            result["dense"] = dense_out
        if return_sparse:
            result["sparse"] = sparse_out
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
