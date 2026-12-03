"""写入、删除之后，内存里的活行视图（fp16 矩阵、rowid、doc_id、where 列）与
/collections 统计都是就地改的，且与从库里重建的结果逐位相同。

不加载模型：直接往 VectorStore 里写定好的向量。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.store import VectorStore  # noqa: E402

KEYS = ("lang", "top")


def _vec(seed: int) -> np.ndarray:
    v = np.random.RandomState(seed).randn(1024).astype(np.float32)
    return v / np.linalg.norm(v)


def _items(doc_id: str, n: int, meta: dict, tag: str = "") -> list[dict]:
    return [{"doc_id": doc_id, "chunk_index": i, "text": f"{doc_id}#{i}{tag}", "metadata": meta}
            for i in range(n)]


def _old_collections(store: VectorStore) -> list[dict]:
    """改前 collections() 的 SQL，原样。"""
    rows = store.db.execute(
        """SELECT collection,
                  COUNT(*) FILTER (WHERE deleted=0)              AS chunks,
                  COUNT(DISTINCT CASE WHEN deleted=0 THEN doc_id END) AS docs,
                  MAX(updated_at)                                AS updated_at
           FROM chunks GROUP BY collection ORDER BY collection"""
    ).fetchall()
    return [dict(r) for r in rows]


class _Seed:
    n = 1000

    def __call__(self, k: int) -> np.ndarray:
        self.n += 1
        return np.stack([_vec(self.n * 10 + i) for i in range(k)])


def _upsert(store, seed, coll, items):
    store.upsert(coll, items, seed(len(items)))


def _operations(store: VectorStore, seed: _Seed):
    """一串会改到视图与统计的写，每一步之后调用方核对一次。"""
    yield "新增文档", lambda: _upsert(store, seed, "A", _items("src/new.py", 3, {"lang": "ja"}))
    yield "覆盖已有块（向量与元数据都换）", lambda: _upsert(
        store, seed, "A", _items("src/a.py", 2, {"lang": "en", "top": "x"}, tag="v2"))
    yield "按名单删", lambda: store.delete("A", doc_ids=["src/b.py"])
    yield "删过的文档写回（沿用旧 rowid，插回中间）", lambda: _upsert(
        store, seed, "A", _items("src/b.py", 4, {"lang": "zh", "top": "src"}, tag="v3"))
    yield "清尾块", lambda: store.delete_tail("A", "src/b.py", 2)
    yield "prune", lambda: store.prune("A", ["src/a.py", "src/new.py", "src/b.py"],
                                       suffixes=[".py"])
    yield "按前缀删", lambda: store.delete("A", doc_id_prefix="docs/")
    yield "只改坐标与元数据", lambda: store.update_coords(
        [{"uid": "A::src/a.py#0", "metadata": {"lang": "de"}, "line_start": 5, "line_end": 9}])
    yield "删整个 collection", lambda: store.delete("B", delete_all=True)
    yield "删空之后再写", lambda: _upsert(store, seed, "B", _items("b2.md", 2, {"top": "docs"}))
    yield "一批里同一个块写两次", lambda: _upsert(
        store, seed, "A", _items("src/new.py", 1, {"lang": "ja"}, "x")
        + _items("src/new.py", 1, {"lang": "fr"}, "y"))
    yield "新 collection", lambda: _upsert(store, seed, "C", _items("c.md", 1, {}))


@pytest.fixture()
def warm(tmp_path, monkeypatch):
    store = VectorStore(data_dir=tmp_path)
    seed = _Seed()
    _upsert(store, seed, "A", _items("src/a.py", 3, {"lang": "ja", "top": "src"})
            + _items("src/b.py", 2, {"lang": "en", "top": "src"})
            + _items("src/gone.py", 2, {"lang": "en"})
            + _items("docs/x.md", 2, {"lang": "ja", "top": "docs"}))
    _upsert(store, seed, "B", _items("b.md", 3, {"top": "docs"}))
    # 预热：建视图、建 where 列、建统计
    for coll in ("A", "B"):
        store.search(coll, _vec(1), top_k=3, where={"lang": "ja", "top": "src"})
    store.collections()
    loads = {"view": 0, "stats": 0}
    real_view, real_stats = store._load_view, store._load_stats

    def counted_view(c):
        loads["view"] += 1
        return real_view(c)

    def counted_stats():
        loads["stats"] += 1
        return real_stats()

    monkeypatch.setattr(store, "_load_view", counted_view)
    monkeypatch.setattr(store, "_load_stats", counted_stats)
    return store, seed, loads


def _assert_view_equals_rebuilt(store: VectorStore, coll: str) -> None:
    view = store._views.get(coll)
    assert view is not None, f"{coll} 的视图被整份丢掉了（没走增量）"
    fresh = VectorStore._load_view(store, coll)
    assert view.mat.dtype == np.float16
    assert np.array_equal(view.rowids, fresh.rowids)
    assert view.mat.shape == fresh.mat.shape
    assert view.mat.tobytes() == fresh.mat.tobytes(), "矩阵与从库重建的不是逐位相同"
    assert view.doc_ids == fresh.doc_ids
    for key in KEYS:
        rebuilt = [
            r["v"]
            for r in store.db.execute(
                "SELECT json_extract(metadata, ?) AS v FROM chunks "
                "WHERE collection=? AND deleted=0 ORDER BY rowid_",
                (f"$.{key}", coll),
            )
        ]
        if key in view.columns:
            assert view.columns[key] == rebuilt, key


def test_view_updated_in_place_and_equals_rebuild(warm):
    store, seed, loads = warm
    for name, op in _operations(store, seed):
        op()
        for coll in ("A", "B"):
            try:
                _assert_view_equals_rebuilt(store, coll)
            except AssertionError as e:
                raise AssertionError(f"「{name}」之后 {coll}：{e}") from e
    assert loads["view"] == 0, f"写入之后从库整份重建了 {loads['view']} 次视图"


def test_search_after_writes_equals_fresh_store(warm, tmp_path):
    """增量改过的视图检索出的结果，与重开一个库（从库里建视图）检索的逐条相同。"""
    store, seed, _ = warm
    for _, op in _operations(store, seed):
        op()
    fresh = VectorStore(data_dir=tmp_path)
    for coll in ("A", "B", "C"):
        for where in (None, {"lang": "ja"}, {"top": ["src", "docs"]}):
            q = _vec(42)
            got = store.search(coll, q.copy(), top_k=10, where=where)
            want = fresh.search(coll, q.copy(), top_k=10, where=where)
            assert got == want, (coll, where)


def test_stats_updated_in_place_and_equal_recount(warm):
    store, seed, loads = warm
    for name, op in _operations(store, seed):
        op()
        assert store.collections() == _old_collections(store), f"「{name}」之后统计与重算不同"
        st = store.stats()
        assert st["total_chunks"] == sum(c["chunks"] for c in _old_collections(store))
    assert loads["stats"] == 0, f"写入之后全表重算了 {loads['stats']} 次统计"


def test_failed_write_drops_cache_instead_of_drifting(warm):
    """写到一半抛错：视图与统计整份丢掉，下一次照库里的样子重建，不留半新半旧。"""
    store, seed, loads = warm
    bad = _items("src/new.py", 1, {"lang": "ja"}) + [{"doc_id": "src/x.py", "text": "x"}]
    bad[1]["uid"] = "A::src/new.py#0"  # 与第一条同 uid、不同 doc_id 走冲突更新，不报错
    bad.append({"doc_id": "src/a.py", "chunk_index": 0, "uid": "A::other", "text": "dup"})
    with pytest.raises(Exception):
        store.upsert("A", bad, seed(len(bad)))  # 第三条撞 UNIQUE(collection, doc_id, chunk_index)
    assert store._views == {} and store._stats is None
    store.collections()
    store.search("A", _vec(1), top_k=3, where={"lang": "ja"})
    assert store.collections() == _old_collections(store)
    _assert_view_equals_rebuilt(store, "A")
