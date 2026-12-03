"""服务层测试共用的桩：不加载模型、不碰 GPU、不碰真实数据目录。

只给 test_api_key / test_mcp_tools_off_loop / test_delete_requires_explicit_scope /
test_where_keys 用；不以 test_ 开头，pytest 不收它。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import indexer, mcp_server, server  # noqa: E402
from src.store import VectorStore  # noqa: E402


class StubEmbedder:
    """按文本哈希给确定性向量；记下被调了几次 encode。"""

    device = "cpu"
    torch_dtype = torch.float32
    max_length = 512
    sparse_linear = None
    dim = 1024

    def __init__(self) -> None:
        self.encode_calls = 0

    def count_tokens(self, text: str, query: bool = False) -> int:
        return max(1, len(text) // 4)

    def encode(self, texts, return_dense=True, return_sparse=False, **kwargs):
        self.encode_calls += 1
        out = {}
        if return_dense:
            vecs = []
            for t in texts:
                rng = np.random.RandomState(abs(hash(t)) % (2**31))
                v = rng.randn(1024).astype(np.float32)
                vecs.append((v / np.linalg.norm(v)).tolist())
            out["dense"] = vecs
        if return_sparse:
            out["sparse"] = [{"1": 1.0} for _ in texts]
        return out


def install_stubs(monkeypatch, tmp_path, api_key: str = "") -> tuple[VectorStore, StubEmbedder]:
    """把 server / mcp_server / indexer 取 store 与 embedder 的入口换成桩。"""
    store = VectorStore(data_dir=tmp_path)
    emb = StubEmbedder()
    for module in (server, mcp_server, indexer):
        monkeypatch.setattr(module, "get_store", lambda: store)
        monkeypatch.setattr(module, "get_embedder", lambda: emb)
    monkeypatch.setattr(server, "rerank_available", lambda: False)
    monkeypatch.setattr(mcp_server, "rerank_available", lambda: False)
    # /health 在有卡时会去问 CUDA；测试进程不碰卡
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(server.config, "API_KEY", api_key)
    return store, emb


def seed(store: VectorStore, collection: str, docs: dict[str, dict]) -> None:
    """docs: {doc_id: metadata}；每篇一块，正文短到不切分。"""
    indexer.upsert(
        collection,
        [{"doc_id": d, "text": f"text of {d}", "metadata": m} for d, m in docs.items()],
        chunk=False,
    )


def live_doc_ids(store: VectorStore, collection: str) -> list[str]:
    return sorted(store.doc_ids(collection))
