"""检索响应体积与字段约定。

起因：实测响应里 27.7% 是纯损耗 —— `metadata.summary` 按块重复占 16.6%
（十条命中常有三四条来自同一文件，同一份 Javadoc 摘要原样重复三四遍），
分项分数 dense/sparse/head/path/retrieval 再占 5.2%，
`rerank_score` 与 `score` 逐字节相同又占 0.8%。

精简的同时有个必须守住的隐患：summary 从块里摘掉后，**rerank 仍然要用它**
重建上下文，否则交叉编码器读到的是纯英文代码，中文查询彻底失去锚点 ——
而且不报错，只是排序悄悄变差。这类"静默降级"必须由测试盯着。

这一份要连真服务、真模型与示例 collection（bge-m3-demo），
缺省跳过，不探活也不发请求；显式设 BGE_LIVE_TESTS=1 才跑，
连哪台由 BGE_LIVE_URL 定（缺省本机 11555），key 照服务端同样的来路取。
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LIVE = os.getenv("BGE_LIVE_TESTS") == "1"
SERVICE = os.getenv("BGE_LIVE_URL", "http://127.0.0.1:11555")
# 用本仓库自身当语料：
#   python scripts/index_project.py --url http://127.0.0.1:11555 \
#       --collection bge-m3-demo --root . --ext .py
COLL = "bge-m3-demo"

pytestmark = pytest.mark.skipif(
    not LIVE,
    reason="要连正在跑的服务与真实 collection，缺省不跑；设 BGE_LIVE_TESTS=1 才跑",
)


def search(**kw) -> dict:
    from src import config

    body = {"collection": COLL, "top_k": 10, **kw}
    req = urllib.request.Request(
        SERVICE + "/search", data=json.dumps(body).encode(), method="POST"
    )
    req.add_header("Content-Type", "application/json")
    if config.API_KEY:
        req.add_header("X-API-Key", config.API_KEY)
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


LEAN_OUT = {
    "dense_score", "sparse_score", "head_score", "path_score",
    "retrieval_score", "rerank_score",
}
MUST_HAVE = {
    "uid", "doc_id", "location", "heading", "line_start", "line_end",
    "chunk_index", "score", "text", "metadata", "updated_at",
}


def test_default_response_drops_diagnostic_fields():
    d = search(query="写入队列为什么单线程执行", rerank=True)
    assert d["hits"], "没有命中，测不了"
    for h in d["hits"]:
        leaked = LEAN_OUT & set(h)
        assert not leaked, f"默认响应里仍有诊断字段：{sorted(leaked)}"


def test_default_response_keeps_everything_needed_to_act():
    """精简不能把 agent 干活要用的字段也砍掉。"""
    d = search(query="VectorStore prune since_rev", rerank=True)
    for h in d["hits"]:
        missing = MUST_HAVE - set(h)
        assert not missing, f"缺少必要字段：{sorted(missing)}"


def test_summary_is_not_repeated_per_chunk():
    d = search(query="写入队列为什么单线程执行", rerank=True)
    for h in d["hits"]:
        assert "summary" not in (h.get("metadata") or {}), (
            "metadata 里仍逐块带着 summary，去重没生效"
        )


def test_summary_still_available_deduplicated_at_top_level():
    """去重不等于丢掉 —— 顶层要能按 doc_id 取到。"""
    d = search(query="写入队列为什么单线程执行", rerank=True)
    assert "summaries" in d, "响应里没有顶层 summaries"
    docs = {h["doc_id"] for h in d["hits"]}
    assert set(d["summaries"]) <= docs, "summaries 里出现了不在命中里的文件"
    # 至少有一个文件是有摘要的，否则这个测试是空跑的
    assert d["summaries"], "一个摘要都没有，无法确认去重后信息没丢"


def test_verbose_restores_diagnostics():
    d = search(query="VectorStore prune since_rev", rerank=True, verbose=True)
    h = d["hits"][0]
    for k in ("dense_score", "retrieval_score", "rerank_score"):
        assert k in h, f"verbose=true 时缺少 {k}"
    assert h["rerank_score"] == h["score"], "rerank_score 应与 score 一致"


def test_rerank_still_sees_the_file_summary():
    """summary 从块里摘掉后，rerank 必须仍能拿到它。

    拿不到的话中文查询会失去锚点，排序悄悄变差且不报错。
    用中文提问 + 只有中文摘要能解释的目标来验证：
    若 rerank 读不到摘要，正确文件不会排在前面。
    """
    d = search(query="写入为什么要排进单线程队列", rerank=True, top_k=5)
    hit_docs = [h["doc_id"] for h in d["hits"]]
    assert any("writequeue" in x for x in hit_docs), (
        f"中文提问没能命中 writequeue，rerank 可能已读不到文件摘要：{hit_docs[:3]}"
    )
    assert d["hits"][0]["score"] > 0, "首条 rerank 分数为负，排序明显异常"


def test_response_is_actually_smaller():
    """省下来的体积要能量出来，不能只是"看着精简了"。"""
    q = "写入队列为什么单线程执行"
    lean = len(json.dumps(search(query=q, rerank=True), ensure_ascii=False).encode())
    full = len(
        json.dumps(search(query=q, rerank=True, verbose=True), ensure_ascii=False).encode()
    )
    assert lean < full, f"精简版({lean}) 并不比完整版({full}) 小"
    saved = 1 - lean / full
    assert saved > 0.03, f"只省了 {saved:.1%}，与预期不符（诊断字段约占 5%）"
