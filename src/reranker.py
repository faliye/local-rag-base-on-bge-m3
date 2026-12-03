"""交叉编码器精排（search 时 rerank=True 才用）。

用法：search(..., rerank=True)。先用向量召回 rerank_top_n 条，再精排取 top_k。
向量检索管"召回全不全"，rerank 管"排序准不准"，两者互补。

第一次用到时加载，之后常驻（不按空闲释放）。设备缺省 cuda（config.RERANK_DEVICE）：
bge-reranker-base fp16 约 0.55GB，与 bge-m3 同卡实测共占 1640MB。两个模型同时前向
会把 2GB 卡挤到溢出，所以精排与 bge-m3 的编码共用 embedder.FORWARD_LOCK，
按检索的身份（query=True）拿锁：写入方的编码让路，检索之间照先后。
"""
from __future__ import annotations

import threading
from typing import Sequence

import torch

from . import config
from .embedder import FORWARD_LOCK, limit_torch_threads, load_on_device


class Reranker:
    def __init__(self) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not config.RERANK_MODEL_DIR.exists():
            raise FileNotFoundError(
                f"rerank 模型未下载：{config.RERANK_MODEL_DIR}\n"
                f"执行  python scripts\\download_model.py --reranker  （约 2.2GB）"
            )
        self.device = config.RERANK_DEVICE
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        limit_torch_threads()
        self.tokenizer = AutoTokenizer.from_pretrained(str(config.RERANK_MODEL_DIR))
        self.model = load_on_device(
            AutoModelForSequenceClassification.from_pretrained,
            str(config.RERANK_MODEL_DIR),
            self.device,
            self.dtype,
        )
        self._lock = FORWARD_LOCK

    @torch.inference_mode()
    def score(self, query: str, docs: Sequence[str], batch_size: int = 4) -> list[float]:
        """一次精排整段拿一次锁：中途放锁的话，写入方会在每两个 batch 之间插进一个 batch。"""
        out: list[float] = []
        with self._lock.hold(query=True):
            for i in range(0, len(docs), batch_size):
                batch = [(query, d) for d in docs[i : i + batch_size]]
                enc = self.tokenizer(
                    [q for q, _ in batch],
                    [d for _, d in batch],
                    padding=True,
                    truncation=True,
                    max_length=config.RERANK_MAX_LENGTH,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits.view(-1).float()
                out.extend(logits.cpu().tolist())
        return out


_INSTANCE: Reranker | None = None
_LOCK = threading.Lock()


def get_reranker() -> Reranker:
    global _INSTANCE
    if _INSTANCE is None:
        with _LOCK:
            if _INSTANCE is None:
                _INSTANCE = Reranker()
    return _INSTANCE


def is_available() -> bool:
    return config.RERANK_MODEL_DIR.exists()
