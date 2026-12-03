"""业务层：把 embedder 和 store 粘起来。MCP 与 REST 共用这一层，逻辑只写一遍。"""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Sequence

import numpy as np

from . import config
from .chunking import Chunk, chunk_file, file_summary
from .embedder import get_embedder
from .store import get_store


_DOC_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_DOC_LOCKS_GUARD = threading.Lock()


@contextmanager
def _lock_docs(collection: str, doc_ids: Sequence[str]):
    """按文档加锁，保证 plan → 编码 → upsert → delete_tail 这一串对单个文档是原子的。

    编码耗时几十秒，必须留在 store 的大锁外面，于是这一串本身不是原子的。
    两个写入方同时处理同一个文件时会出现这种交错：
        B 写完 0~1 块 → A 覆盖 0~1 并补上 2~9 块 → B 的 delete_tail(2) 把 2~9 砍掉
    最终得到"内容按 A、块数按 B"的残缺文档，尾部内容永久丢失且不报任何错。
    实际触发场景就是同一个仓库开着多个会话，各自触发同步。

    按 doc_id 排序获取，避免两个批次交叉持锁死锁。
    不同文件之间不互相阻塞，并发度不受影响。
    """
    keys = sorted({(collection, d) for d in doc_ids})
    with _DOC_LOCKS_GUARD:
        locks = [_DOC_LOCKS.setdefault(k, threading.Lock()) for k in keys]
    acquired: list[threading.Lock] = []
    try:
        for lk in locks:
            lk.acquire()
            acquired.append(lk)
        yield
    finally:
        for lk in reversed(acquired):
            lk.release()


def upsert(
    collection: str,
    documents: Sequence[dict],
    chunk: bool = True,
    with_sparse: bool = True,
) -> dict:
    """documents: [{doc_id, text, metadata?}]

    doc_id 相同即覆盖（先删旧块再写），所以同一份资料反复入库不会重复。
    content_hash 未变的块直接跳过，不重新编码。
    """
    store = get_store()
    t0 = time.perf_counter()

    items: list[dict] = []
    for doc in documents:
        if chunk:
            pieces = chunk_file(doc["text"], doc["doc_id"])
        else:
            n = len(doc["text"].splitlines())
            pieces = [Chunk(doc["text"], 1, max(1, n))]
        # 文件级上下文：路径 + 头部注释。让每一块都知道自己属于哪个文件、这文件干什么，
        # 中文注释因此对全文件的块都可见（跨语言查询的锚点）。
        summary = file_summary(doc["text"], doc["doc_id"]) if chunk else ""
        context = " | ".join(x for x in (doc["doc_id"], summary) if x)
        for i, piece in enumerate(pieces):
            items.append(
                {
                    "doc_id": doc["doc_id"],
                    "chunk_index": i,
                    "text": piece.text,  # 存原文，返回给 agent 的是这个
                    # 编码时才拼上下文：路径 + 文件说明 + 标题路径
                    "embed_text": "\n".join(
                        x for x in (context, piece.heading, piece.text) if x
                    ),
                    "heading": piece.heading,
                    "line_start": piece.line_start,
                    "line_end": piece.line_end,
                    # summary 存进 metadata：rerank 时要用它重建上下文，
                    # 否则交叉编码器读到的是纯英文代码，中文查询无从匹配
                    "metadata": {**(doc.get("metadata") or {}), "summary": summary}
                    if summary
                    else (doc.get("metadata") or {}),
                }
            )

    if not items:
        return {"upserted": 0, "skipped": 0, "chunks": 0, "elapsed_ms": 0.0}

    with _lock_docs(collection, [d["doc_id"] for d in documents]):
        items = fit_to_token_limit(items)
        # 必须在 token 切分**之后**重算：切分会让块数变多，用切分前的计数做尾块清理
        # 会把刚写进去的新块又删掉（实测丢了 205 块）
        piece_counts = defaultdict(int)
        for it in items:
            piece_counts[it["doc_id"]] += 1

        todo, skipped = store.plan_upsert(collection, items)
        if todo:
            emb = get_embedder()
            out = emb.encode(
                [t.get("embed_text") or t["text"] for t in todo],
                return_dense=True,
                return_sparse=with_sparse,
            )
            store.upsert(
                collection,
                todo,
                np.array(out["dense"], dtype=np.float16),
                out.get("sparse"),
            )
        # 竞态窗口延迟注入：默认 0，只有压测时才打开（见 config.RACE_DELAY_MS）
        if config.RACE_DELAY_MS:
            time.sleep(config.RACE_DELAY_MS / 1000)
        # 写完再清尾块：这样 content_hash 未变的块仍能命中跳过
        removed = sum(
            store.delete_tail(collection, doc_id, n)
            for doc_id, n in piece_counts.items()
        )
    return {
        "collection": collection,
        "documents": len(documents),
        "chunks": len(items),
        "upserted": len(todo),
        "skipped": len(skipped),
        "stale_removed": removed,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def fit_to_token_limit(items: list[dict]) -> list[dict]:
    """按 token 数二次切分，保证没有块被静默截断。

    切块是按**字符**做的，但模型的上限是 **token**。中文和代码里 800 字符
    常常超过 512 token，加上文件级上下文前缀更容易超 —— 实测 2.5% 的块被截断，
    尾部内容等于从未入库、永远搜不到。字符数怎么调都是猜，只有真去数 token 才靠谱。
    """
    emb = get_embedder()
    limit = emb.max_length
    n_tokens = emb.count_tokens  # 走锁，避免与并发的 encode 抢同一个 Rust 分词器

    out: list[dict] = []
    for it in items:
        embed_text = it.get("embed_text") or it["text"]
        if n_tokens(embed_text) <= limit:
            out.append(it)
            continue

        # 前缀（路径 + 文件说明 + 符号名）是每块都要带的，先扣掉它的开销
        prefix = embed_text[: len(embed_text) - len(it["text"])]
        budget = max(64, limit - n_tokens(prefix) - 8)  # 8 留给特殊 token
        for piece, lo, hi in _split_text_by_tokens(
            it["text"], n_tokens, budget, it["line_start"]
        ):
            out.append(
                {
                    **it,
                    "text": piece,
                    "embed_text": prefix + piece,
                    "line_start": lo,
                    "line_end": min(hi, it["line_end"]),
                }
            )
    # chunk_index 必须连续，否则尾块清理（delete_tail）会误删
    by_doc: dict[str, int] = {}
    for it in out:
        i = by_doc.get(it["doc_id"], 0)
        it["chunk_index"] = i
        by_doc[it["doc_id"]] = i + 1
    return out


def _split_text_by_tokens(
    text: str, n_tokens, budget: int, first_line: int
) -> list[tuple[str, int, int]]:
    """在行边界处切，返回 (文本, 起始行, 结束行)，行号**精确**不做估算。

    只有"单行本身就超预算"时才在行内切，此时各片段共享同一行号 ——
    那是行级坐标的固有精度，不是估算误差。
    """
    lines = text.splitlines() or [text]
    out: list[tuple[str, int, int]] = []
    buf: list[str] = []
    buf_start = first_line  # 当前缓冲区第一行的绝对行号

    for offset, line in enumerate(lines):
        lineno = first_line + offset
        if buf and n_tokens("\n".join(buf + [line])) > budget:
            out.append(("\n".join(buf), buf_start, lineno - 1))
            buf, buf_start = [], lineno
        buf.append(line)
        # 单行超预算：按字符对半切，所有片段行号都是这一行
        while len(buf) == 1 and n_tokens(buf[0]) > budget:
            half = max(1, len(buf[0]) // 2)
            out.append((buf[0][:half], lineno, lineno))
            buf = [buf[0][half:]]
            buf_start = lineno

    if buf and "\n".join(buf).strip():
        out.append(("\n".join(buf), buf_start, first_line + len(lines) - 1))
    return out or [(text, first_line, first_line + len(lines) - 1)]


def search(
    collection: str,
    query: str,
    top_k: int = 10,
    doc_id_prefix: str | None = None,
    where: dict[str, Any] | None = None,
    hybrid: bool = True,
    sparse_weight: float = 0.3,
    rerank: bool = False,
    rerank_top_n: int | None = None,
    head_weight: float | None = None,
    path_weight: float | None = None,
    verbose: bool = False,
) -> dict:
    rerank_top_n = rerank_top_n or config.RERANK_TOP_N
    head_weight = config.HEAD_WEIGHT if head_weight is None else head_weight
    path_weight = config.PATH_WEIGHT if path_weight is None else path_weight
    t0 = time.perf_counter()
    emb = get_embedder()
    out = emb.encode([query], return_dense=True, return_sparse=hybrid)
    # 开 rerank 时先多召回一些，再交给交叉编码器精排
    recall_k = max(top_k, rerank_top_n) if rerank else top_k
    hits = get_store().search(
        collection,
        np.array(out["dense"][0], dtype=np.float32),
        top_k=recall_k,
        doc_id_prefix=doc_id_prefix,
        where=where,
        query_sparse=out["sparse"][0] if hybrid and out.get("sparse") else None,
        sparse_weight=sparse_weight,
        query_text=query,
        head_weight=head_weight,
        path_weight=path_weight,
        verbose=verbose,
    )
    reranked = False
    if rerank and hits:
        from .reranker import get_reranker

        # 喂给 reranker 的必须是**带上下文的文本**，跟索引时编码的口径一致。
        # 只喂裸代码的话，中文查询对英文实现类完全无从下手（实测 rerank 因此失效）。
        # summary 已从每个块的 metadata 里摘掉（去重放顶层），这里必须自己取回来。
        # 忘了取的话 rerank 读到的就是纯英文代码，中文查询彻底失去锚点 ——
        # 而且**不会报错**，只是排序悄悄变差。
        docs = [
            "\n".join(
                x
                for x in (
                    " | ".join(
                        y
                        for y in (h["doc_id"], _summary_of(collection, h["doc_id"]))
                        if y
                    ),
                    h.get("heading"),
                    h["text"],
                )
                if x
            )
            for h in hits
        ]
        scores = get_reranker().score(query, docs)
        for h, s in zip(hits, scores):
            # rerank_score 与 score 逐字节相同，retrieval_score 只在调参时有用，
            # 两者默认都不返回（各占约 0.9%）
            if verbose:
                h["rerank_score"] = round(float(s), 4)
                h["retrieval_score"] = h["score"]
            h["score"] = round(float(s), 4)
        hits.sort(key=lambda h: h["score"], reverse=True)
        hits = hits[:top_k]
        reranked = True

    # 文件级摘要按 doc_id 去重后放顶层：十条命中常有三四条来自同一文件，
    # 逐块带一份完全相同的摘要，实测占响应体积 16.6%。
    summaries = {
        d: s for d, s in ((h["doc_id"], _summary_of(collection, h["doc_id"])) for h in hits) if s
    }
    return {
        "query": query,
        "collection": collection,
        "hits": hits,
        # doc_id -> 文件级摘要。hits 里不再逐块重复，需要时按 doc_id 查这里
        "summaries": summaries,
        "reranked": reranked,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


_SUMMARY_CACHE: dict[tuple[str, str], str] = {}


def _summary_of(collection: str, doc_id: str) -> str:
    """取文件级摘要。store 已把它从每个块里摘掉，这里按文件读一次。"""
    key = (collection, doc_id)
    if key in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[key]
    row = get_store().db.execute(
        "SELECT metadata FROM chunks WHERE collection=? AND doc_id=? AND deleted=0 LIMIT 1",
        (collection, doc_id),
    ).fetchone()
    import json as _json

    s = (_json.loads(row["metadata"]) if row else {}).get("summary", "") or ""
    # 摘要随文件内容变，缓存无上限会占内存也会变旧；只留最近一批
    if len(_SUMMARY_CACHE) > 2000:
        _SUMMARY_CACHE.clear()
    _SUMMARY_CACHE[key] = s
    return s
