"""compact 在任何一步之间断掉，重开库之后向量与行照样对得上（审计 B14 第二条）。

「断掉」用一个 BaseException 模拟：compact 只接 Exception，进程死掉时什么收尾都不会跑；
之后关掉连接（没提交的事务随之回滚），在同一个数据目录上重开库。
不加载模型：直接往 VectorStore 里写定好的向量。
"""
from __future__ import annotations

import pathlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import store as store_module  # noqa: E402
from src.store import VectorStore  # noqa: E402


class _Crash(BaseException):
    """模拟进程在这一刻死掉。"""


def _vec(seed: int) -> np.ndarray:
    v = np.random.RandomState(seed).randn(1024).astype(np.float32)
    return v / np.linalg.norm(v)


def _seed(tmp_path) -> tuple[VectorStore, dict[str, bytes]]:
    store = VectorStore(data_dir=tmp_path)
    for c, coll in enumerate(("A", "B")):
        items = [{"doc_id": f"d{d}.py", "chunk_index": i, "text": f"{coll} d{d} #{i}"}
                 for d in range(6) for i in range(3)]
        store.upsert(coll, items, np.stack([_vec(c * 1000 + k) for k in range(len(items))]))
    # 删掉一批，让 compact 真会把 rowid 往前挪
    store.delete("A", doc_ids=["d1.py", "d3.py"])
    store.delete_tail("B", "d0.py", 1)
    store.search("A", _vec(1), top_k=3)  # 视图建起来，compact 之后得作废
    expected = {}
    for r in store.db.execute("SELECT uid, rowid_ FROM chunks WHERE deleted=0"):
        expected[r["uid"]] = store._read_vectors([r["rowid_"]])[0].tobytes()
    return store, expected


def _assert_consistent(tmp_path, expected: dict[str, bytes]) -> None:
    store = VectorStore(data_dir=tmp_path)
    try:
        rows = store.db.execute("SELECT uid, rowid_ FROM chunks WHERE deleted=0").fetchall()
        assert {r["uid"] for r in rows} == set(expected)
        wrong = [r["uid"] for r in rows
                 if store._read_vectors([r["rowid_"]])[0].tobytes() != expected[r["uid"]]]
        assert not wrong, f"{len(wrong)}/{len(rows)} 行的向量与行对不上，例如 {wrong[:3]}"
        leftovers = sorted(p.name for p in tmp_path.iterdir()
                           if p.name.startswith("vectors.") and p.name != "vectors.f16")
        assert leftovers == [], f"compact 的中间文件没收拾：{leftovers}"
        # 检索拿某一块自己的向量去查，第一条必须是它自己
        uid = sorted(expected)[len(expected) // 2]
        coll = uid.split("::")[0]
        q = np.frombuffer(expected[uid], dtype=np.float16).astype(np.float32)
        assert store.search(coll, q, top_k=1)[0]["uid"] == uid
        # 收拾完还能接着 compact
        store.compact()
        rows = store.db.execute("SELECT uid, rowid_ FROM chunks").fetchall()
        assert sorted(r["rowid_"] for r in rows) == list(range(len(expected)))
        assert all(store._read_vectors([r["rowid_"]])[0].tobytes() == expected[r["uid"]]
                   for r in rows)
    finally:
        store.db.close()


class _DbProxy:
    """把 compact 里提交「删墓碑、重排 rowid」那一次的 commit 换成崩溃。"""

    def __init__(self, db, after: bool) -> None:
        self._db, self._after, self._armed = db, after, False

    def execute(self, sql, *args):
        if "DELETE FROM chunks WHERE deleted=1" in sql:
            self._armed = True
        return self._db.execute(sql, *args)

    def commit(self):
        if self._armed:
            if self._after:
                self._db.commit()
            raise _Crash("commit")
        return self._db.commit()

    def __getattr__(self, name):
        return getattr(self._db, name)


@pytest.mark.parametrize("point", ["replace-before", "replace-after",
                                   "commit-before", "commit-after"])
def test_crash_around_file_swap_and_commit(tmp_path, monkeypatch, point):
    """换向量文件与提交库这两步的前后各断一次（改前改后的 compact 都有这两步）。"""
    store, expected = _seed(tmp_path)
    real_db = store.db
    if point.startswith("replace"):
        real_replace = pathlib.Path.replace

        def crashing_replace(self, target):
            if Path(target) == store.vec_path:
                if point == "replace-after":
                    real_replace(self, target)
                raise _Crash(point)
            return real_replace(self, target)

        monkeypatch.setattr(pathlib.Path, "replace", crashing_replace)
    else:
        store.db = _DbProxy(real_db, after=point == "commit-after")
    with pytest.raises(_Crash):
        store.compact()
    monkeypatch.undo()
    real_db.close()
    _assert_consistent(tmp_path, expected)


@pytest.mark.parametrize("step", ["tmp-written", "marker-written", "replaced", "committed"])
def test_crash_after_each_compact_step(tmp_path, monkeypatch, step):
    store, expected = _seed(tmp_path)

    def crash_at(name):
        if name == step:
            raise _Crash(name)

    monkeypatch.setattr(store_module, "_compact_step", crash_at, raising=False)
    with pytest.raises(_Crash):
        store.compact()
    monkeypatch.undo()
    store.db.close()
    _assert_consistent(tmp_path, expected)


@pytest.mark.parametrize("which", ["tmp", "marker"])
def test_crash_while_writing_tmp_or_marker(tmp_path, which):
    """临时文件或标记只写了一半（文件在、内容不全）。"""
    store, expected = _seed(tmp_path)
    store.db.close()
    tmp = tmp_path / "vectors.compact"
    tmp.write_bytes(b"\x01" * 1000)
    if which == "marker":
        (tmp_path / "vectors.compact-pending").write_bytes(b'{"token": "ab')
    _assert_consistent(tmp_path, expected)


@pytest.mark.parametrize("step", ["tmp-written", "marker-written", "replaced"])
def test_error_inside_compact_leaves_store_usable(tmp_path, monkeypatch, step):
    """进程没死、只是某一步抛了普通异常：compact 自己收拾好，同一个实例接着用。"""
    store, expected = _seed(tmp_path)

    def fail_at(name):
        if name == step:
            raise OSError(f"磁盘出错（模拟）：{name}")

    monkeypatch.setattr(store_module, "_compact_step", fail_at)
    with pytest.raises(OSError):
        store.compact()
    monkeypatch.undo()
    rows = store.db.execute("SELECT uid, rowid_ FROM chunks WHERE deleted=0").fetchall()
    assert all(store._read_vectors([r["rowid_"]])[0].tobytes() == expected[r["uid"]]
               for r in rows)
    uid = sorted(expected)[0]
    q = np.frombuffer(expected[uid], dtype=np.float16).astype(np.float32)
    assert store.search(uid.split("::")[0], q, top_k=1)[0]["uid"] == uid
    store.db.close()
    _assert_consistent(tmp_path, expected)
