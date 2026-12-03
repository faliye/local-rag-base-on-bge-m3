"""where / doc_id_prefix 过滤改在内存视图上做之后，结果与改前的 SQL 逐条相同。

改前的口径就是下面 _old_candidates 里那条 SQL（原 candidate_ids 原样）：前缀走
`LIKE ? ESCAPE '\\'`（ASCII 字母不分大小写），where 走 `json_extract(metadata, ?) = ?` / `IN`。
不加载模型：直接往 VectorStore 里写定好的向量。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.store import VectorStore, check_where_keys, like_prefix  # noqa: E402

COLL = "proj"

DOCS: dict[str, dict] = {
    "src/a.py": {"lang": "ja", "top": "docs", "n": 1, "f": 1.0, "b": True, "o": {"x": 1}, "s": "1"},
    "src/A_b.py": {"lang": "en", "top": "docs", "n": 2, "b": False, "nul": None},
    "SRC/c.py": {"lang": "zh", "top": "src", "n": 1.0, "s": 1},
    "src/my_mod.py": {"lang": "JA", "top": "src", "arr": [1, 2]},
    "src/myXmod.py": {"lang": "ja", "top": "src", "n": 3},
    "docs/100%.md": {"lang": "en", "top": "docs"},
    "docs/100x.md": {"lang": "en", "top": "docs", "b": 1},
    "docs/x\\y.md": {"lang": "ja"},
    "Ünï/ü.py": {"lang": "de", "top": "src"},
    "ünï/x.py": {"lang": "de"},
    "app/[lang]/tools/t.ts": {"lang": "en", "top": "app", "n": 1},
    "plain.md": {},
}

WHERES: list[dict[str, Any] | None] = [
    None,
    {},
    {"lang": "ja"},
    {"lang": "JA"},
    {"lang": ["ja", "en"]},
    {"lang": []},
    {"lang": None},
    {"lang": [None, "zh"]},
    {"n": 1},
    {"n": 1.0},
    {"n": True},
    {"n": [1, 3]},
    {"f": 1},
    {"b": True},
    {"b": False},
    {"b": 0},
    {"s": "1"},
    {"s": 1},
    {"o": '{"x":1}'},
    {"arr": "[1,2]"},
    {"nul": None},
    {"missing": "x"},
    {"top": "docs", "lang": "en"},
    {"top": ["src", "app"], "n": 1},
]

PREFIXES: list[str | None] = [
    None,
    "",
    "src/",
    "SRC/",
    "src/my_",
    "docs/100%",
    "docs/x\\",
    "ünï/",
    "Ünï/",
    "app/[lang]/",
    "nomatch/",
]


def _vec(seed: int) -> np.ndarray:
    v = np.random.RandomState(seed).randn(1024).astype(np.float32)
    return v / np.linalg.norm(v)


def _old_candidates(store: VectorStore, collection: str, prefix, where) -> set[int] | None:
    """改前 candidate_ids 的 SQL，原样。"""
    if not prefix and not where:
        return None
    check_where_keys(where)
    sql = "SELECT rowid_ FROM chunks WHERE collection=? AND deleted=0"
    params: list[Any] = [collection]
    if prefix:
        sql += " AND doc_id LIKE ? ESCAPE '\\'"
        params.append(like_prefix(prefix))
    if where:
        for k, want in where.items():
            if isinstance(want, list):
                ph = ",".join("?" * len(want))
                sql += f" AND json_extract(metadata, ?) IN ({ph})"
                params.append(f"$.{k}")
                params.extend(want)
            else:
                sql += " AND json_extract(metadata, ?) = ?"
                params.append(f"$.{k}")
                params.append(want)
    return {r["rowid_"] for r in store.db.execute(sql, params)}


@pytest.fixture()
def store(tmp_path):
    s = VectorStore(data_dir=tmp_path)
    items, vecs = [], []
    seed = 0
    for doc_id, meta in DOCS.items():
        for ci in range(3):
            items.append({"doc_id": doc_id, "chunk_index": ci, "text": f"{doc_id} #{ci}",
                          "metadata": meta})
            vecs.append(_vec(seed))
            seed += 1
    s.upsert(COLL, items, np.stack(vecs))
    # 另一个 collection 的同名文档不该混进来
    s.upsert("other", [{"doc_id": "src/a.py", "text": "x", "metadata": {"lang": "ja"}}],
             np.stack([_vec(999)]))
    # 已删的行不该出现
    s.delete(COLL, doc_ids=["src/myXmod.py"])
    s.delete_tail(COLL, "docs/100x.md", 1)
    return s


def _cases():
    for prefix in PREFIXES:
        for where in WHERES:
            if prefix or where:
                yield prefix, where


def test_filter_matches_old_sql(store):
    mismatches = []
    n = 0
    for prefix, where in _cases():
        n += 1
        got = store.candidate_ids(COLL, doc_id_prefix=prefix, where=where)
        want = _old_candidates(store, COLL, prefix, where)
        if got != want:
            mismatches.append((prefix, where, sorted(got or []), sorted(want or [])))
    assert n == len(PREFIXES) * len(WHERES) - 4  # 前缀、where 都空的 4 种不算过滤
    assert not mismatches, mismatches[:5]


def test_filter_matches_old_sql_after_writes(store):
    """写入、删除之后（视图是增量改的）过滤结果照样与 SQL 相同。"""
    store.candidate_ids(COLL, where={"lang": "ja", "top": "src", "n": 1})  # 先把列建起来
    store.upsert(COLL, [{"doc_id": "src/new.py", "text": "n", "metadata": {"lang": "ja", "n": 1}},
                        {"doc_id": "src/a.py", "chunk_index": 1, "text": "changed",
                         "metadata": {"lang": "en", "top": "src"}}],
                 np.stack([_vec(500), _vec(501)]))
    store.delete(COLL, doc_id_prefix="docs/")
    store.upsert(COLL, [{"doc_id": "src/myXmod.py", "chunk_index": 0, "text": "back",
                         "metadata": {"lang": "zh", "top": "src"}}], np.stack([_vec(502)]))
    store.update_coords([{"uid": f"{COLL}::SRC/c.py#0", "metadata": {"lang": "ja", "n": 1},
                          "line_start": 3, "line_end": 4}])
    mismatches = [
        (p, w) for p, w in _cases()
        if store.candidate_ids(COLL, doc_id_prefix=p, where=w) != _old_candidates(store, COLL, p, w)
    ]
    assert not mismatches, mismatches[:5]


@pytest.mark.parametrize(
    "prefix,where",
    [("src/", None), (None, {"lang": ["ja", "en"]}), ("src/", {"top": "src"}),
     ("SRC/", {"lang": "zh"}), ("docs/100%", {"lang": "en"})],
)
def test_search_hits_match_old_filter(store, prefix, where):
    """带过滤的检索 = 不带过滤的全排序里，留下改前 SQL 放行的那些，取前 top_k。"""
    q = _vec(12345) + _vec(3) * 0.5
    everything = store.search(COLL, q.copy(), top_k=1000)
    allowed = _old_candidates(store, COLL, prefix, where)
    uid_rowid = {r["uid"]: r["rowid_"] for r in store.db.execute("SELECT uid, rowid_ FROM chunks")}
    want = [h for h in everything if uid_rowid[h["uid"]] in allowed][:5]
    got = store.search(COLL, q.copy(), top_k=5, doc_id_prefix=prefix, where=where)
    assert [h["uid"] for h in got] == [h["uid"] for h in want]
    assert all(abs(a["score"] - b["score"]) <= 1e-4 for a, b in zip(got, want))


def test_filtered_search_runs_no_filter_sql(store):
    """过滤不再查库：预热之后，带 where 与前缀的检索只剩取最终候选正文那一条 SQL。"""
    q = _vec(777)
    where = {"lang": ["ja", "en"], "top": "docs"}
    store.search(COLL, q.copy(), top_k=3, doc_id_prefix="src/", where=where)  # 预热：建视图与列
    seen: list[str] = []
    store.db.set_trace_callback(seen.append)
    try:
        hits = store.search(COLL, q.copy(), top_k=3, doc_id_prefix="src/", where=where)
    finally:
        store.db.set_trace_callback(None)
    assert hits
    assert len(seen) == 1 and "rowid_ IN" in seen[0], seen
