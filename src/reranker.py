"""交叉编码器精排（可选）。

为什么默认关闭、默认跑 CPU：
    bge-reranker-v2-m3 与 bge-m3 同为 XLM-R large，fp16 各约 1.1GB。
    2GB 显存塞两个必然溢出到系统内存，反而整体变慢。
    所以默认 device=cpu，只在真正调用时才加载（懒加载，不占启动时间）。

用法：search(..., rerank=True)。先用向量召回 rerank_top_n 条，再精排取 top_k。
向量检索管"召回全不全"，rerank 管"排序准不准"，两者互补。
"""
from __future__ import annotations

import threading
from typing import Sequence

import torch

from . import config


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
        self.tokenizer = AutoTokenizer.from_pretrained(str(config.RERANK_MODEL_DIR))
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                str(config.RERANK_MODEL_DIR), torch_dtype=self.dtype
            )
            .to(self.device)
            .eval()
        )
        self._lock = threading.Lock()

    @torch.inference_mode()
    def score(self, query: str, docs: Sequence[str], batch_size: int = 4) -> list[float]:
        out: list[float] = []
        with self._lock:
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
