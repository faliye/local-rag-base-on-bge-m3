"""向量库：SQLite 存元数据 + 定长二进制文件存 fp16 向量。

ID 体系（决定检索能不能精准）
---------------------------
    uid = "{collection}::{doc_id}#{chunk_index}"

- collection  项目名。各项目数据互不干扰，检索永远限定在一个 collection 内。
- doc_id      项目内稳定唯一标识。强烈建议用**相对路径**或**业务主键**，
              不要用自增数字 —— 稳定的 doc_id 才能实现"重跑时覆盖而非重复插入"。
- chunk_index 长文切块后的序号，从 0 开始。
- content_hash 文本的 sha256。重跑时 hash 未变则跳过，不重新编码（省 GPU）。
- metadata    任意 JSON，检索时可按字段等值过滤（lang / path / tag / mtime …）。

三种过滤能力可叠加，这是"查询更精准"的核心：
    1) collection    —— 锁定项目
    2) doc_id_prefix —— 锁定目录/模块，如 "src/utils/"
    3) metadata 等值 —— 锁定语言、类型、版本等

向量存储用定长 row：rowid * DIM * 2 字节即偏移，删除只打墓碑，compact() 才真正回收。

内存里按 collection 缓存一份「活行视图」：fp16 向量矩阵、rowid、doc_id 与按需建的
元数据列（where 用到哪个键建哪个）。检索的打分与过滤都在这份视图上做，不查 SQLite；
写入、删除在提交之后就地改视图，不整份失效。/collections、/stats 的统计同样常驻、随写入增量改。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch

from . import config

_log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    rowid_        INTEGER PRIMARY KEY AUTOINCREMENT,
    uid           TEXT NOT NULL UNIQUE,
    collection    TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    chunk_index   INTEGER NOT NULL,
    text          TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    metadata      TEXT NOT NULL DEFAULT '{}',
    sparse        TEXT,
    heading       TEXT NOT NULL DEFAULT '',
    line_start    INTEGER NOT NULL DEFAULT 0,
    line_end      INTEGER NOT NULL DEFAULT 0,
    updated_at    TEXT NOT NULL,
    deleted       INTEGER NOT NULL DEFAULT 0,
    UNIQUE(collection, doc_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_col        ON chunks(collection, deleted);
CREATE INDEX IF NOT EXISTS idx_col_doc    ON chunks(collection, doc_id);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
"""

ROW_BYTES = config.DIM * 2  # fp16


def make_uid(collection: str, doc_id: str, chunk_index: int) -> str:
    return f"{collection}::{doc_id}#{chunk_index}"


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


class InvalidRequest(ValueError):
    """调用方给的参数不合规；REST 回 400，MCP 回工具错误。"""


# where 的键只许这一种形状：键要拼成 JSON 路径 '$.<键>'，
# 带引号、括号、点、注释符的键一律拒，不进 SQL。
_WHERE_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def check_where_keys(where: dict[str, Any] | None) -> None:
    for k in where or {}:
        if not isinstance(k, str) or not _WHERE_KEY.fullmatch(k):
            raise InvalidRequest(
                f"where 的键 {k!r} 不合规：只许字母、数字、下划线，且不以数字开头"
            )


def like_prefix(prefix: str) -> str:
    """前缀转成 `LIKE ? ESCAPE '\\'` 的模式：前缀里的 `%`、`_` 与 `\\` 本身都按字面匹配。

    不转义的话前缀 `src/my_` 会连 `src/myXmod.py` 一起命中，删除时多删。
    """
    esc = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return esc + "%"


def _now() -> str:
    """毫秒精度。秒精度不够用：prune 的并发保护要比较"文档更新时刻"和
    "调用方扫描起始时刻"，同一秒内跑完的同步两者相等，会被误判成
    "扫描开始后才写入的新文件"而跳过删除 —— 删掉的文件永远清不出索引。
    ISO8601 定长格式，混合精度下字符串比较仍然正确（'+' < '.'，
    所以秒精度的旧行会正确地排在同一秒的毫秒精度之前）。"""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


_ASCII_UPPER_TO_LOWER = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"
)


def _fold_ascii(s: str) -> str:
    """SQLite 的 LIKE 只对 ASCII 字母不分大小写；前缀过滤照同一口径比。"""
    return s.translate(_ASCII_UPPER_TO_LOWER)


_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


def _bound_where_value(want: Any) -> Any:
    """where 的值照 sqlite3 绑定参数的口径换成 SQL 值；None 表示永不相等（SQL 的 NULL）。

    布尔绑成 0/1，整数、浮点、字符串原样；对象、数组与超出 64 位的整数 SQLite 绑不上，拒。
    """
    if want is None:
        return None
    if isinstance(want, bool):
        return int(want)
    if isinstance(want, int):
        if not _INT64_MIN <= want <= _INT64_MAX:
            raise InvalidRequest(f"where 的值 {want!r} 超出 64 位整数")
        return want
    if isinstance(want, (float, str)):
        return want
    raise InvalidRequest(
        f"where 的值 {want!r} 不是字符串、数字、布尔或 null，没法做等值比较"
    )


# 打分时每次把这么多行 fp16 转成 fp32 再乘：fp16 矩阵乘不走 BLAS（服务主机上 torch 的
# fp16 mv 13459 行要 233ms），整份转 fp32 又要多占矩阵两倍的内存。
# 4096 行 × 1024 维 × 4 字节 = 16 MiB。转换用 torch：numpy 的 astype 在服务主机上
# 13459 行要 48ms，torch 5.6ms，两者结果逐位相同（都是服务主机上量的）。
_SCORE_ROWS = 4096

# 每个 collection 最多常驻这么多个 where 键的列；键是调用方随手给的，不设上限会一直攒
_MAX_WHERE_COLUMNS = 16


def _dense_scores(mat: np.ndarray, q: np.ndarray) -> np.ndarray:
    out = np.empty(mat.shape[0], dtype=np.float32)
    for lo in range(0, mat.shape[0], _SCORE_ROWS):
        part = torch.from_numpy(np.ascontiguousarray(mat[lo : lo + _SCORE_ROWS]))
        out[lo : lo + _SCORE_ROWS] = part.float().numpy() @ q
    return out


class _CollectionView:
    """一个 collection 的活行，按 rowid 升序（与 `ORDER BY rowid_` 同序）。

    mat 是 fp16 向量（与向量文件里的字节相同）；columns 是 where 用到过的键，
    每行存 `json_extract(metadata, '$.<键>')` 的值。
    """

    __slots__ = ("mat", "rowids", "doc_ids", "columns")

    def __init__(self, mat: np.ndarray, rowids: np.ndarray, doc_ids: list[str]) -> None:
        self.mat = mat
        self.rowids = rowids
        self.doc_ids = doc_ids
        self.columns: dict[str, list[Any]] = {}

    def keep(self, mask: np.ndarray) -> None:
        self.mat = self.mat[mask]
        self.rowids = self.rowids[mask]
        self.doc_ids = [d for d, k in zip(self.doc_ids, mask) if k]
        for key, col in self.columns.items():
            self.columns[key] = [v for v, k in zip(col, mask) if k]


@dataclass
class _CollectionStats:
    """/collections 一行要的数：活块数、每个文档的活块数、全部行（含已删）里最新的 updated_at。"""

    chunks: int
    doc_chunks: dict[str, int]
    updated_at: str | None


@dataclass
class _WrittenRow:
    rowid: int
    collection: str
    doc_id: str
    metadata: str
    vector: np.ndarray  # fp16，与写进向量文件的相同
    was_live: bool
    updated_at: str


def _write_durable(path: Path, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _compact_step(name: str) -> None:
    """compact 每走完一步调一次；测试换成在指定步骤抛异常，模拟进程在那一刻崩掉。"""


class VectorStore:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.dir = Path(data_dir or config.DATA_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "index.sqlite3"
        self.vec_path = self.dir / "vectors.f16"
        self.compact_tmp_path = self.vec_path.with_suffix(".compact")
        self.compact_marker_path = self.dir / "vectors.compact-pending"
        self._lock = threading.RLock()
        self._views: dict[str, _CollectionView] = {}
        self._stats: dict[str, _CollectionStats] | None = None
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        # WAL：读者不再被写者阻塞，且看到的是自己事务开始时刻的一致快照。
        # 抽检脚本是**另一个进程**在读同一个库、服务同时在写，
        # 默认的 delete 模式下这种读随时可能撞上 database is locked。
        # WAL 下 synchronous=NORMAL 是安全的（崩溃最多丢最后几个事务，
        # 索引丢了重跑同步就能补回来，不值得为它付每次 fsync 的代价）。
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=15000")
        self.db.executescript(_SCHEMA)
        self._migrate()
        self.db.commit()
        self.vec_path.touch(exist_ok=True)
        self._recover_compact()

    def _migrate(self) -> None:
        """给已存在的库补新列（sqlite 没有 ADD COLUMN IF NOT EXISTS）。"""
        have = {r["name"] for r in self.db.execute("PRAGMA table_info(chunks)")}
        for col, ddl in (
            ("heading", "TEXT NOT NULL DEFAULT ''"),
            ("line_start", "INTEGER NOT NULL DEFAULT 0"),
            ("line_end", "INTEGER NOT NULL DEFAULT 0"),
            # 单调修订号：每次写入 +1，用来替代时间戳做并发保护。
            # 老库补列时默认 0，等价于"在任何令牌之前写入"，行为安全。
            ("rev", "INTEGER NOT NULL DEFAULT 0"),
            # 整个文件（连同切块口径）的哈希：同一文档的活行都相同时，同步直接整份跳过，
            # 不切块、不数 token。老库补列时为空串，与任何哈希都不等，第一次同步照常切块。
            ("file_hash", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col not in have:
                self.db.execute(f"ALTER TABLE chunks ADD COLUMN {col} {ddl}")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_rev ON chunks(rev)")

    def current_rev(self) -> int:
        """当前修订号。客户端扫描前取一次，收尾 prune 时送回。

        为什么不用时间戳：时间戳的正确性依赖时钟单调递增，而这个前提是错的 ——
        NTP 校正会让墙上时钟**往回跳**，跳完之后写入的文档会拿到更早的 updated_at，
        于是"这条是令牌之后写的"这个判断失效，别的会话的新文件被误删。
        修订号只由本进程的写入次数决定，与任何时钟无关，天然单调。
        （同 etcd/Kubernetes 的 resourceVersion 思路。）
        """
        with self._lock:
            row = self.db.execute("SELECT v FROM meta WHERE k='rev'").fetchone()
            return int(row["v"]) if row else 0

    def _bump_rev(self) -> int:
        """取下一个修订号。必须在持锁状态下调用。"""
        row = self.db.execute("SELECT v FROM meta WHERE k='rev'").fetchone()
        nxt = (int(row["v"]) if row else 0) + 1
        self.db.execute(
            "INSERT INTO meta(k,v) VALUES('rev',?) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            (str(nxt),),
        )
        return nxt

    # ---------- 向量文件 ----------

    def _write_vector(self, row: int, vec: np.ndarray) -> None:
        assert vec.shape == (config.DIM,)
        with open(self.vec_path, "r+b") as f:
            size = self.vec_path.stat().st_size
            need = (row + 1) * ROW_BYTES
            if size < need - ROW_BYTES:  # 中间有空洞（rowid 跳号），补零
                f.seek(size)
                f.write(b"\0" * (need - ROW_BYTES - size))
            f.seek(row * ROW_BYTES)
            f.write(vec.astype(np.float16).tobytes())

    # ---------- 活行视图（检索用的内存缓存） ----------

    def _view(self, collection: str) -> _CollectionView:
        """取 collection 的活行视图，没有就从库里建。必须在持锁状态下调用。

        fp16 常驻（与向量文件同样的字节），1 万块约 20 MB；打分时分段转 fp32。
        """
        view = self._views.get(collection)
        if view is None:
            view = self._load_view(collection)
            self._views[collection] = view
        return view

    def _load_view(self, collection: str) -> _CollectionView:
        rows = self.db.execute(
            "SELECT rowid_, doc_id FROM chunks WHERE collection=? AND deleted=0 ORDER BY rowid_",
            (collection,),
        ).fetchall()
        rowids = np.fromiter((r["rowid_"] for r in rows), dtype=np.int64, count=len(rows))
        return _CollectionView(self._read_vectors(rowids), rowids, [r["doc_id"] for r in rows])

    def _column(self, collection: str, view: _CollectionView, key: str) -> list[Any]:
        """where 键的整列值；第一次用到这个键时从库里取一次，之后随写入就地改。"""
        col = view.columns.get(key)
        if col is not None:
            return col
        rows = self.db.execute(
            "SELECT rowid_, json_extract(metadata, ?) AS v FROM chunks "
            "WHERE collection=? AND deleted=0 ORDER BY rowid_",
            (f"$.{key}", collection),
        ).fetchall()
        if len(rows) != len(view.rowids) or any(
            r["rowid_"] != int(x) for r, x in zip(rows, view.rowids)
        ):
            raise RuntimeError(
                f"活行视图与库不同步（collection {collection!r}）—— 索引状态已不可信，请重启服务"
            )
        col = [r["v"] for r in rows]
        if len(view.columns) >= _MAX_WHERE_COLUMNS:
            view.columns.pop(next(iter(view.columns)))  # 丢最早建的那一列
        view.columns[key] = col
        return col

    def _json_value(self, metadata: str, key: str) -> Any:
        """与建列时同一个 json_extract，保证增量改的值与从库重建的逐位相同。"""
        return self.db.execute("SELECT json_extract(?, ?)", (metadata, f"$.{key}")).fetchone()[0]

    def _filter_mask(
        self,
        collection: str,
        view: _CollectionView,
        doc_id_prefix: str | None,
        where: dict[str, Any] | None,
    ) -> np.ndarray | None:
        """通过过滤的行（按视图次序）。None 表示无过滤条件。

        口径与原来的 SQL 相同：前缀是 `doc_id LIKE '<前缀>%'`（ASCII 字母不分大小写），
        where 是 `json_extract(metadata, '$.<键>') = ?`、列表是 IN；NULL 与任何值都不等。
        """
        if not doc_id_prefix and not where:
            return None
        check_where_keys(where)
        n = len(view.rowids)
        mask = np.ones(n, dtype=bool)
        if doc_id_prefix:
            folded = _fold_ascii(doc_id_prefix)
            hit = {d for d in set(view.doc_ids) if _fold_ascii(d).startswith(folded)}
            mask &= np.fromiter((d in hit for d in view.doc_ids), dtype=bool, count=n)
        for key, want in (where or {}).items():
            wants = want if isinstance(want, list) else [want]
            accepted = {v for v in map(_bound_where_value, wants) if v is not None}
            col = self._column(collection, view, key)
            mask &= np.fromiter(
                (v is not None and v in accepted for v in col), dtype=bool, count=n
            )
        return mask

    def _apply_written(self, written: Sequence[_WrittenRow]) -> None:
        """upsert 提交之后把写的行就地改进视图与统计。"""
        by_collection: dict[str, dict[int, _WrittenRow]] = {}
        for w in written:
            by_collection.setdefault(w.collection, {})[w.rowid] = w  # 同一行写两次，后写的算
        for collection, latest in by_collection.items():
            if self._stats is not None:
                st = self._stats.setdefault(collection, _CollectionStats(0, {}, None))
                for w in written:
                    if w.collection != collection:
                        continue
                    if not w.was_live:
                        st.chunks += 1
                        st.doc_chunks[w.doc_id] = st.doc_chunks.get(w.doc_id, 0) + 1
                    if st.updated_at is None or w.updated_at > st.updated_at:
                        st.updated_at = w.updated_at
            view = self._views.get(collection)
            if view is None:
                continue
            rowids = np.fromiter(sorted(latest), dtype=np.int64, count=len(latest))
            pos = np.searchsorted(view.rowids, rowids)
            present = np.zeros(len(rowids), dtype=bool)
            inside = pos < len(view.rowids)
            present[inside] = view.rowids[pos[inside]] == rowids[inside]
            for r, p in zip(rowids[present], pos[present]):
                w = latest[int(r)]
                view.mat[p] = w.vector
                view.doc_ids[p] = w.doc_id
                for key, col in view.columns.items():
                    col[p] = self._json_value(w.metadata, key)
            added = [latest[int(r)] for r in rowids[~present]]
            if not added:
                continue
            add_rowids = np.fromiter((w.rowid for w in added), dtype=np.int64, count=len(added))
            mat = np.concatenate([view.mat, np.stack([w.vector for w in added])])
            all_rowids = np.concatenate([view.rowids, add_rowids])
            doc_ids = view.doc_ids + [w.doc_id for w in added]
            columns = {
                key: col + [self._json_value(w.metadata, key) for w in added]
                for key, col in view.columns.items()
            }
            if len(view.rowids) and add_rowids[0] < view.rowids[-1]:
                # 删过又写回的行沿用旧 rowid，要插回中间
                order = np.argsort(all_rowids, kind="stable")
                mat, all_rowids = mat[order], all_rowids[order]
                doc_ids = [doc_ids[i] for i in order]
                columns = {key: [col[i] for i in order] for key, col in columns.items()}
            view.mat, view.rowids, view.doc_ids, view.columns = mat, all_rowids, doc_ids, columns

    def _apply_removed(self, collection: str, removed: Sequence[sqlite3.Row]) -> None:
        """刚由活变删的行（rowid_、doc_id）从视图与统计里剔掉。"""
        if not removed:
            return
        if self._stats is not None and collection in self._stats:
            st = self._stats[collection]
            for r in removed:
                st.chunks -= 1
                left = st.doc_chunks[r["doc_id"]] - 1
                if left:
                    st.doc_chunks[r["doc_id"]] = left
                else:
                    del st.doc_chunks[r["doc_id"]]
        view = self._views.get(collection)
        if view is not None:
            gone = np.fromiter((r["rowid_"] for r in removed), dtype=np.int64, count=len(removed))
            view.keep(~np.isin(view.rowids, gone))

    def _apply_metadata(self, changed: Sequence[sqlite3.Row]) -> None:
        """只改了 metadata 的活行（rowid_、collection、metadata）：改视图里已建的列。"""
        for r in changed:
            view = self._views.get(r["collection"])
            if view is None or not view.columns:
                continue
            p = int(np.searchsorted(view.rowids, r["rowid_"]))
            if p >= len(view.rowids) or view.rowids[p] != r["rowid_"]:
                raise RuntimeError("活行视图与库不同步 —— 索引状态已不可信，请重启服务")
            for key, col in view.columns.items():
                col[p] = self._json_value(r["metadata"], key)

    def _invalidate(self, collection: str | None = None) -> None:
        """丢掉视图与统计，下一次用到时从库里重建。增量改出错时的退路，也给 compact 用。"""
        if collection is None:
            self._views.clear()
            self._stats = None
        else:
            self._views.pop(collection, None)
            self._stats = None

    @contextmanager
    def _writing(self) -> Iterator[None]:
        """写路径：持锁；中途抛错时丢掉视图与统计。

        抛错时库里可能已有没提交的行（同一个连接看得见），增量改无从下手；
        丢掉之后下一次用到时照库里的样子重建。
        """
        with self._lock:
            try:
                yield
            except BaseException:
                self._invalidate()
                raise

    def _refresh_after(self, apply) -> None:
        """提交之后增量改视图与统计；改的过程中出错就整份丢掉，下一次从库里重建。

        库已经提交了，写入本身算成功，这里不往外抛。
        """
        try:
            apply()
        except Exception:
            _log.exception("增量更新活行视图出错，已丢掉视图与统计，下一次从库里重建")
            self._invalidate()

    def _read_vectors(self, rows: Sequence[int]) -> np.ndarray:
        if len(rows) == 0:
            return np.zeros((0, config.DIM), dtype=np.float16)
        mm = np.memmap(self.vec_path, dtype=np.float16, mode="r")
        n = mm.shape[0] // config.DIM
        mm = mm[: n * config.DIM].reshape(n, config.DIM)
        idx = np.asarray(rows, dtype=np.int64)
        valid = idx < n
        out = np.zeros((len(rows), config.DIM), dtype=np.float16)
        out[valid] = mm[idx[valid]]
        return out

    # ---------- 写入 ----------

    def plan_upsert(
        self, collection: str, items: Sequence[dict]
    ) -> tuple[list[dict], list[dict]]:
        """按 content_hash 分流：(需要重新编码的, 内容没变可跳过的)。

        跳过的只是编码：块的行号、heading、metadata 不在哈希里，
        调用方要拿跳过的这批调 update_coords 把它们写回库。
        """
        todo, skipped = [], []
        with self._lock:
            for it in items:
                uid = make_uid(collection, it["doc_id"], it.get("chunk_index", 0))
                # 对"实际被编码的文本"取哈希：文件级注释改了也要重新编码
                h = content_hash(it.get("embed_text") or it["text"])
                row = self.db.execute(
                    "SELECT content_hash, deleted FROM chunks WHERE uid=?", (uid,)
                ).fetchone()
                if row and row["content_hash"] == h and not row["deleted"]:
                    skipped.append({**it, "uid": uid})
                else:
                    todo.append({**it, "uid": uid, "content_hash": h})
        return todo, skipped

    def update_coords(self, items: Sequence[dict]) -> int:
        """正文没变（不重编码）的块：把行号、heading、metadata 照新值写回，不碰向量。

        在文件前面插几行，后面各块正文不变、行号整体后移；只判哈希的话
        库里的坐标停在旧值，检索给的 location 指错行。只写与库里不同的行，
        返回写了几行。向量与 rowid 不变；视图里只改 where 用到过的元数据列。
        """
        changed: list[sqlite3.Row] = []
        with self._writing():
            for it in items:
                heading = it.get("heading", "")
                lo, hi = it.get("line_start", 0), it.get("line_end", 0)
                meta = json.dumps(it.get("metadata") or {}, ensure_ascii=False)
                changed += self.db.execute(
                    """UPDATE chunks SET heading=?, line_start=?, line_end=?, metadata=?
                       WHERE uid=? AND deleted=0
                         AND (heading IS NOT ? OR line_start IS NOT ?
                              OR line_end IS NOT ? OR metadata IS NOT ?)
                       RETURNING rowid_, collection, metadata""",
                    (heading, lo, hi, meta, it["uid"], heading, lo, hi, meta),
                ).fetchall()
            self.db.commit()
            self._refresh_after(lambda: self._apply_metadata(changed))
        return len(changed)

    # ---------- 整文件哈希 ----------

    def unchanged_docs(self, collection: str, file_hashes: dict[str, str]) -> dict[str, int]:
        """file_hashes: {doc_id: 这一次的整文件哈希}。

        返回其中可以整份跳过的 {doc_id: 活块数}：该文档至少有一块活行，
        且所有活行记的 file_hash 都等于这一次的哈希。
        """
        out: dict[str, int] = {}
        with self._lock:
            for doc_id, fh in file_hashes.items():
                r = self.db.execute(
                    """SELECT COUNT(*) AS n, MIN(file_hash) AS lo, MAX(file_hash) AS hi
                       FROM chunks WHERE collection=? AND doc_id=? AND deleted=0""",
                    (collection, doc_id),
                ).fetchone()
                if r["n"] and fh and r["lo"] == fh and r["hi"] == fh:
                    out[doc_id] = r["n"]
        return out

    def clear_file_hash(self, collection: str, doc_ids: Sequence[str]) -> None:
        """要重新处理的文档先清掉整文件哈希。

        处理到一半崩了（只写进一部分新块），库里不会留下一份
        「哈希对得上、内容半新半旧」的文档；下一次同步照常重切。
        """
        with self._lock:
            self.db.executemany(
                "UPDATE chunks SET file_hash='' WHERE collection=? AND doc_id=?",
                [(collection, d) for d in doc_ids],
            )
            self.db.commit()

    def set_file_hash(self, collection: str, file_hashes: dict[str, str]) -> None:
        """文档整份处理完（写块、改坐标、清尾块都做完）之后记下整文件哈希。"""
        with self._lock:
            self.db.executemany(
                "UPDATE chunks SET file_hash=? WHERE collection=? AND doc_id=? AND deleted=0",
                [(fh, collection, d) for d, fh in file_hashes.items()],
            )
            self.db.commit()

    def upsert(
        self,
        collection: str,
        items: Sequence[dict],
        vectors: np.ndarray,
        sparse: Sequence[dict] | None = None,
    ) -> list[str]:
        """items 与 vectors 一一对应。已存在的 uid 覆盖，不产生重复。"""
        assert len(items) == len(vectors)
        uids = []
        written: list[_WrittenRow] = []
        with self._writing():
            # 整批共用一个修订号：一次 upsert 是一个逻辑事件
            rev = self._bump_rev()
            cur = self.db.cursor()
            for i, it in enumerate(items):
                uid = it.get("uid") or make_uid(
                    collection, it["doc_id"], it.get("chunk_index", 0)
                )
                before = self.db.execute(
                    "SELECT deleted FROM chunks WHERE uid=?", (uid,)
                ).fetchone()
                meta = json.dumps(it.get("metadata") or {}, ensure_ascii=False)
                now = _now()
                cur.execute(
                    """INSERT INTO chunks
                       (uid, collection, doc_id, chunk_index, text, content_hash,
                        metadata, sparse, heading, line_start, line_end,
                        updated_at, rev, deleted)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,0)
                       ON CONFLICT(uid) DO UPDATE SET
                        text=excluded.text, content_hash=excluded.content_hash,
                        metadata=excluded.metadata, sparse=excluded.sparse,
                        heading=excluded.heading, line_start=excluded.line_start,
                        line_end=excluded.line_end,
                        updated_at=excluded.updated_at, rev=excluded.rev,
                        deleted=0""",
                    (
                        uid,
                        collection,
                        it["doc_id"],
                        it.get("chunk_index", 0),
                        it["text"],
                        it.get("content_hash")
                        or content_hash(it.get("embed_text") or it["text"]),
                        meta,
                        json.dumps(sparse[i], ensure_ascii=False) if sparse else None,
                        it.get("heading", ""),
                        it.get("line_start", 0),
                        it.get("line_end", 0),
                        now,
                        rev,
                    ),
                )
                # 冲突时 collection、doc_id 不改，视图照库里实际的那一行记
                row = self.db.execute(
                    "SELECT rowid_, collection, doc_id FROM chunks WHERE uid=?", (uid,)
                ).fetchone()
                vec = np.asarray(vectors[i]).astype(np.float16)
                self._write_vector(row["rowid_"], vec)
                written.append(
                    _WrittenRow(
                        rowid=row["rowid_"],
                        collection=row["collection"],
                        doc_id=row["doc_id"],
                        metadata=meta,
                        vector=vec,
                        was_live=before is not None and not before["deleted"],
                        updated_at=now,
                    )
                )
                uids.append(uid)
            self.db.commit()
            self._refresh_after(lambda: self._apply_written(written))
        return uids

    def prune(
        self,
        collection: str,
        keep_doc_ids: Sequence[str],
        suffixes: Sequence[str] | None = None,
        updated_before: str | None = None,
        since_rev: int | None = None,
    ) -> dict:
        """删掉 keep 之外的文档 —— 对应"文件在仓库里被删掉了"。

        没有这一步，增量同步只能处理新增和修改，删掉的文件会永远留在索引里，
        检索出来的坐标指向不存在的文件。

        suffixes 限定作用范围：本次只索引了 .java/.ts，就不该动同一个 collection 里
        的 .md 文档。传空表示整个 collection 都在范围内。

        并发保护（二选一，优先 since_rev）：keep 名单是扫描那一刻的仓库快照，
        而扫描到收尾之间可能有好几分钟。同一个项目开着多个会话时，
        别的会话在这期间新建并索引的文件不在我的名单里，收尾时就会被我当成
        "已删除"清掉 —— 静默丢一整个文件的索引。
        扫描开始之后才写入的文档，对本次同步而言不可能是旧文件，跳过即可。

        - since_rev（推荐）：调用方扫描前从 current_rev() 取的修订号。
          只由写入次数决定，与任何机器的时钟无关。
        - updated_before（兼容老客户端）：时刻字符串。依赖时钟单调，
          NTP 往回跳时会失效，不要在新代码里用。

        keep 为空一律拒绝：空名单会把范围内的文档全部判成过期，
        与「清空」无从区分。真要删整份，走 delete(delete_all=True)。
        """
        if not keep_doc_ids:
            raise InvalidRequest(
                "prune 的 doc_ids 为空，会把范围内的文档全部删掉，已拒绝；"
                "要删整个 collection，请显式调用 DELETE /collections/{collection}?all=true"
                "（MCP 用 delete_documents(collection, all=true)）"
            )
        keep = set(keep_doc_ids)
        with self._writing():
            rows = self.db.execute(
                "SELECT doc_id, MAX(updated_at) AS last, MAX(rev) AS max_rev "
                "FROM chunks WHERE collection=? AND deleted=0 GROUP BY doc_id",
                (collection,),
            ).fetchall()

            def protected(r) -> bool:
                if since_rev is not None:
                    return (r["max_rev"] or 0) > since_rev
                # ISO8601 UTC 定长格式，字符串比较即时间比较
                return bool(updated_before) and (r["last"] or "") >= updated_before

            stale = [
                r["doc_id"]
                for r in rows
                if r["doc_id"] not in keep
                and (not suffixes or r["doc_id"].lower().endswith(tuple(suffixes)))
                and not protected(r)
            ]
            removed: list[sqlite3.Row] = []
            for doc_id in stale:
                removed += self.db.execute(
                    "UPDATE chunks SET deleted=1 WHERE collection=? AND doc_id=? AND deleted=0 "
                    "RETURNING rowid_, doc_id",
                    (collection, doc_id),
                ).fetchall()
            self.db.commit()
            self._refresh_after(lambda: self._apply_removed(collection, removed))
        return {"pruned_docs": len(stale), "pruned_chunks": len(removed), "stale": stale[:20]}

    def delete_tail(self, collection: str, doc_id: str, from_index: int) -> int:
        """重新切块后块数变少时，清掉该 doc 残留的尾部旧块（否则会留孤儿）。"""
        with self._writing():
            removed = self.db.execute(
                """UPDATE chunks SET deleted=1
                   WHERE collection=? AND doc_id=? AND chunk_index>=? AND deleted=0
                   RETURNING rowid_, doc_id""",
                (collection, doc_id, from_index),
            ).fetchall()
            self.db.commit()
            self._refresh_after(lambda: self._apply_removed(collection, removed))
            return len(removed)

    def delete(
        self,
        collection: str,
        doc_ids: Sequence[str] | None = None,
        doc_id_prefix: str | None = None,
        delete_all: bool = False,
    ) -> int:
        """按名单或前缀删；删整个 collection 只认显式的 delete_all=True。

        名单与前缀都空（含空列表、空串）时拒绝，不再当成「全删」。
        """
        if delete_all and (doc_ids or doc_id_prefix):
            raise InvalidRequest("all=true 不能与 doc_ids 或 doc_id_prefix 同给")
        if not delete_all and not doc_ids and not doc_id_prefix:
            raise InvalidRequest(
                "没给 doc_ids 也没给 doc_id_prefix，已拒绝；"
                "要删整个 collection，请显式传 all=true"
            )
        if delete_all:
            cond, params = "collection=?", (collection,)
        elif doc_ids:
            q = ",".join("?" * len(doc_ids))
            cond, params = f"collection=? AND doc_id IN ({q})", (collection, *doc_ids)
        else:
            cond = "collection=? AND doc_id LIKE ? ESCAPE '\\'"
            params = (collection, like_prefix(doc_id_prefix))
        with self._writing():
            # 返回的块数照旧把已删过的行也算上；视图与统计只剔这一次由活变删的
            removed = self.db.execute(
                f"SELECT rowid_, doc_id FROM chunks WHERE {cond} AND deleted=0", params
            ).fetchall()
            cur = self.db.execute(f"UPDATE chunks SET deleted=1 WHERE {cond}", params)
            self.db.commit()
            self._refresh_after(lambda: self._apply_removed(collection, removed))
            return cur.rowcount

    # ---------- 检索 ----------

    def candidate_ids(
        self,
        collection: str,
        doc_id_prefix: str | None = None,
        where: dict[str, Any] | None = None,
    ) -> set[int] | None:
        """只取通过过滤的 rowid。返回 None 表示"无过滤条件、全collection都算候选"。

        过滤在内存里的活行视图上做（见 _filter_mask），不查 SQLite：
        原来每次检索跑一遍 json_extract 全表扫，要 53～87ms，而点积只要 2.4ms。
        """
        with self._lock:
            view = self._view(collection)
            mask = self._filter_mask(collection, view, doc_id_prefix, where)
            if mask is None:
                return None
            return {int(r) for r in view.rowids[mask]}

    def search(
        self,
        collection: str,
        query_vec: np.ndarray,
        top_k: int = 10,
        doc_id_prefix: str | None = None,
        where: dict[str, Any] | None = None,
        query_sparse: dict[str, float] | None = None,
        sparse_weight: float = 0.3,
        query_text: str = "",
        head_weight: float = 0.0,
        path_weight: float = 0.0,
        verbose: bool = False,
    ) -> list[dict]:
        # 整个读路径必须在同一把锁里跑完。
        # 之前只锁到取完 rowid 就放开，然后拿这批 rowid 去 _rows_by_id 取正文 ——
        # 这中间 compact() 会把所有 rowid 重排成 0..n-1 并整体换掉向量文件，
        # 于是取回来的是**完全不同的块**：正文、坐标、分数全错，且分数看着毫无异常。
        # 锁内只有几毫秒的 numpy 运算（9000×1024 点积约 2ms），代价可以忽略。
        with self._lock:
            return self._search_locked(
                collection, query_vec, top_k, doc_id_prefix, where,
                query_sparse, sparse_weight, query_text, head_weight, path_weight,
                verbose,
            )

    def _search_locked(
        self,
        collection: str,
        query_vec: np.ndarray,
        top_k: int,
        doc_id_prefix: str | None,
        where: dict[str, Any] | None,
        query_sparse: dict[str, float] | None,
        sparse_weight: float,
        query_text: str,
        head_weight: float,
        path_weight: float,
        verbose: bool = False,
    ) -> list[dict]:
        view = self._view(collection)
        mask = self._filter_mask(collection, view, doc_id_prefix, where)
        if view.mat.shape[0] == 0 or (mask is not None and not mask.any()):
            return []

        q = np.asarray(query_vec, dtype=np.float32)
        q /= np.linalg.norm(q) or 1.0

        # 只给通过过滤的行打分
        if mask is None:
            idx = np.arange(len(view.rowids))
            dense_filtered = _dense_scores(view.mat, q)
        else:
            idx = np.flatnonzero(mask)
            dense_filtered = _dense_scores(view.mat[idx], q)

        # 混合检索只对稠密召回的短名单做稀疏重排 —— 全量拉 sparse JSON 太贵
        shortlist = np.argsort(-dense_filtered)[: max(top_k * 10, 100)]
        sel = idx[shortlist]
        rows = self._rows_by_id([int(view.rowids[i]) for i in sel])
        dense_sel = dense_filtered[shortlist]

        scores = dense_sel
        sparse_scores = None
        if query_sparse:
            sparse_scores = np.array(
                [_sparse_dot(query_sparse, r["sparse"]) for r in rows], dtype=np.float32
            )
            if sparse_scores.max() > 0:  # 归一化后再融合，量纲不同不能直接相加
                sparse_scores = sparse_scores / sparse_scores.max()
            scores = dense_sel * (1 - sparse_weight) + sparse_scores * sparse_weight

        # 轻量重排：符号名/路径命中查询词。0 权重时完全不生效，便于 A/B。
        head_scores = path_scores = None
        if query_text and (head_weight or path_weight):
            sig = [lexical_signals(query_text, r["heading"], r["doc_id"]) for r in rows]
            head_scores = np.array([s[0] for s in sig], dtype=np.float32)
            path_scores = np.array([s[1] for s in sig], dtype=np.float32)
            scores = scores + head_scores * head_weight + path_scores * path_weight

        top = np.argsort(-scores)[:top_k]
        out = []
        for i in top:
            r = rows[int(i)]
            meta = json.loads(r["metadata"])
            # summary 是**文件级**的，同一文件的每个块都带一份完全相同的内容。
            # 实测它占响应体积 16.6% —— 十条命中里常有三四条来自同一文件，
            # 那份 Javadoc 摘要就原样重复三四遍。改由调用方在顶层按 doc_id 取一次。
            meta.pop("summary", None)
            hit = {
                "uid": r["uid"],
                "doc_id": r["doc_id"],
                # 坐标：agent 拿这个直接去读原文，跨主机也只传坐标不传内容
                "location": f"{r['doc_id']}:{r['line_start']}-{r['line_end']}"
                if r["line_end"]
                else r["doc_id"],
                "heading": r["heading"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
                "chunk_index": r["chunk_index"],
                "score": round(float(scores[i]), 4),
                "text": r["text"],
                "metadata": meta,
                "updated_at": r["updated_at"],
            }
            if verbose:
                # 分项分数只在调参/排障时有用，日常检索里是纯损耗（约 5%）。
                # 需要时传 verbose=true 拿回来。
                hit["dense_score"] = round(float(dense_sel[i]), 4)
                hit["sparse_score"] = (
                    round(float(sparse_scores[i]), 4)
                    if sparse_scores is not None
                    else None
                )
                hit["head_score"] = (
                    round(float(head_scores[i]), 3) if head_scores is not None else None
                )
                hit["path_score"] = (
                    round(float(path_scores[i]), 3) if path_scores is not None else None
                )
            out.append(hit)
        return out

    # ---------- 查询/维护 ----------

    def _rows_by_id(self, ids: Sequence[int]) -> list[sqlite3.Row]:
        """只给最终候选取完整行（含 text / sparse），保持传入顺序。"""
        if not ids:
            return []
        ph = ",".join("?" * len(ids))
        rows = {
            r["rowid_"]: r
            for r in self.db.execute(f"SELECT * FROM chunks WHERE rowid_ IN ({ph})", list(ids))
        }
        missing = [i for i in ids if i not in rows]
        if missing:
            # 原来这里是"查不到就跳过"，结果打分数组和行数组长度对不上：
            # 有时崩，有时长度碰巧一致就悄悄算出错的分数。
            # rowid 查不到只可能是缓存与库不同步（比如 compact 重排过），
            # 这种情况必须炸出来，绝不能返回一份看着正常的错结果。
            raise RuntimeError(
                f"向量缓存与库不同步：{len(missing)} 个 rowid 查不到行"
                f"（{missing[:5]}）—— 索引状态已不可信，请重启服务或重建缓存"
            )
        return [rows[i] for i in ids]

    def get(self, collection: str, doc_id: str) -> list[dict]:
        rows = self.db.execute(
            """SELECT * FROM chunks WHERE collection=? AND doc_id=? AND deleted=0
               ORDER BY chunk_index""",
            (collection, doc_id),
        ).fetchall()
        return [
            {
                "uid": r["uid"],
                "doc_id": r["doc_id"],
                "chunk_index": r["chunk_index"],
                "heading": r["heading"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
                "text": r["text"],
                "metadata": json.loads(r["metadata"]),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def doc_ids(self, collection: str) -> list[str]:
        rows = self.db.execute(
            "SELECT DISTINCT doc_id FROM chunks WHERE collection=? AND deleted=0 ORDER BY doc_id",
            (collection,),
        ).fetchall()
        return [r["doc_id"] for r in rows]

    def _load_stats(self) -> dict[str, _CollectionStats]:
        """从库里算一遍各 collection 的统计（全表扫，生产上约 280ms）；之后随写入增量改。"""
        out: dict[str, _CollectionStats] = {}
        for r in self.db.execute(
            "SELECT collection, MAX(updated_at) AS u FROM chunks GROUP BY collection"
        ):
            out[r["collection"]] = _CollectionStats(0, {}, r["u"])
        for r in self.db.execute(
            "SELECT collection, doc_id, COUNT(*) AS n FROM chunks "
            "WHERE deleted=0 GROUP BY collection, doc_id"
        ):
            st = out[r["collection"]]
            st.doc_chunks[r["doc_id"]] = r["n"]
            st.chunks += r["n"]
        return out

    def collections(self) -> list[dict]:
        """每个 collection 一行：活块数、活文档数、全部行（含已删）里最新的 updated_at。

        只有已删行的 collection 照旧列出（块数 0）。按名字排序，与 SQLite 的 BINARY 比较同序。
        """
        with self._lock:
            if self._stats is None:
                self._stats = self._load_stats()
            return [
                {
                    "collection": name,
                    "chunks": st.chunks,
                    "docs": len(st.doc_chunks),
                    "updated_at": st.updated_at,
                }
                for name, st in sorted(self._stats.items())
            ]

    def stats(self) -> dict:
        cols = self.collections()
        return {
            "data_dir": str(self.dir),
            "db_mb": round(self.db_path.stat().st_size / 1024**2, 2),
            "vectors_mb": round(self.vec_path.stat().st_size / 1024**2, 2),
            "collections": cols,
            "total_chunks": sum(c["chunks"] for c in cols),
        }

    def compact(self) -> dict:
        """真正回收被删除行占用的向量空间（重建向量文件 + 重排 rowid）。

        次序：① 新向量文件写进临时文件并落盘 → ② 写「换文件进行中」标记（带本趟的令牌
        与活行数）→ ③ 临时文件原子替换向量文件 → ④ 一个事务里删墓碑、把活行 rowid 照原次序
        重排成 0..n-1、记下令牌，提交 → ⑤ 删标记。重排规则只由提交前的库决定，所以任何一步
        之后崩溃，重开库时 _recover_compact 都能判出走到了哪一步：③ 之前的丢掉临时文件，
        ③ 之后、④ 没提交的照同一规则把库这一半补做完。
        """
        with self._lock:
            self.db.commit()  # 别把连接上没提交的写混进这一趟
            rows = self.db.execute(
                "SELECT rowid_ FROM chunks WHERE deleted=0 ORDER BY rowid_"
            ).fetchall()
            vecs = self._read_vectors([r["rowid_"] for r in rows])
            token = uuid.uuid4().hex
            try:
                _write_durable(self.compact_tmp_path, vecs.astype(np.float16).tobytes())
                _compact_step("tmp-written")
                _write_durable(
                    self.compact_marker_path,
                    json.dumps({"token": token, "rows": len(rows)}).encode("utf-8"),
                )
                _compact_step("marker-written")
                self.compact_tmp_path.replace(self.vec_path)
                _compact_step("replaced")
                self._compact_db(token, len(rows))
                _compact_step("committed")
                self.compact_marker_path.unlink()
            except Exception:
                # 进程还活着：退回提交前的库，再照重开库的办法收拾
                self.db.rollback()
                self._recover_compact()
                raise
            finally:
                self._invalidate()  # rowid 全变了（或这一趟没走完），视图与统计都作废
            self.db.execute("VACUUM")
            return {"kept": len(rows), "vectors_mb": round(len(rows) * ROW_BYTES / 1024**2, 2)}

    def _compact_db(self, token: str, expect_rows: int) -> None:
        """compact 库这一半：删墓碑，活行 rowid 照原次序重排成 0..n-1，记令牌，一个事务提交。

        只看库此刻的样子；compact 本身与崩溃后的补做都走这里，得到同一份重排。
        """
        rows = self.db.execute(
            "SELECT uid FROM chunks WHERE deleted=0 ORDER BY rowid_"
        ).fetchall()
        if len(rows) != expect_rows:
            raise RuntimeError(
                f"compact：库里活行 {len(rows)} 行，与向量文件的 {expect_rows} 行对不上"
                " —— 索引状态已不可信，先备份 data 目录再排查"
            )
        # 这一次提交要落盘之后才删标记：WAL 的 synchronous=NORMAL 断电会丢最后几个事务
        self.db.execute("PRAGMA synchronous=FULL")
        try:
            self.db.execute("DELETE FROM chunks WHERE deleted=1")
            # 升序挪：第 k 行的旧 rowid 不小于 k，挪到 k 不会撞上还没挪的行
            for new_row, r in enumerate(rows):
                self.db.execute(
                    "UPDATE chunks SET rowid_=? WHERE uid=?", (new_row, r["uid"])
                )
            self.db.execute(
                "INSERT INTO meta(k,v) VALUES('compact_token',?) "
                "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                (token,),
            )
            self.db.commit()
        except BaseException:
            if self.db.in_transaction:
                self.db.rollback()  # 事务里改不了 synchronous；没提交的这一半本来也作废
            raise
        finally:
            self.db.execute("PRAGMA synchronous=NORMAL")

    def _recover_compact(self) -> None:
        """收拾上一趟没走完的 compact，让向量文件与库对齐。开库时与 compact 出错时调。"""
        tmp_exists = self.compact_tmp_path.exists()
        if not self.compact_marker_path.exists():
            # ② 之前断的：向量文件与库都没动，临时文件（可能只写了一半）丢掉
            if tmp_exists:
                self.compact_tmp_path.unlink()
            return
        try:
            marker = json.loads(self.compact_marker_path.read_bytes().decode("utf-8"))
            token, rows = marker["token"], int(marker["rows"])
        except (ValueError, KeyError, TypeError):
            # 标记没写完就断了：那时还没换文件
            if not tmp_exists:
                raise RuntimeError(
                    "compact 标记损坏且临时向量文件不在 —— 无从判断向量文件是新是旧，"
                    "先备份 data 目录再排查"
                ) from None
            self.compact_tmp_path.unlink()
            self.compact_marker_path.unlink()
            return
        row = self.db.execute("SELECT v FROM meta WHERE k='compact_token'").fetchone()
        if row is not None and row["v"] == token:
            pass  # ④ 已提交，只差删标记
        elif tmp_exists:
            self.compact_tmp_path.unlink()  # ③ 之前断的：旧文件、旧库
        else:
            # ③ 之后、④ 提交之前断的：文件已是新排法，库照同一规则补做
            size = self.vec_path.stat().st_size
            if size != rows * ROW_BYTES:
                raise RuntimeError(
                    f"compact 收尾：向量文件 {size} 字节，应为 {rows} 行 × {ROW_BYTES} 字节"
                    " —— 先备份 data 目录再排查"
                )
            self._compact_db(token, rows)
        self.compact_marker_path.unlink()
        self._invalidate()


def _match(meta: dict, where: dict) -> bool:
    """metadata 等值过滤；值为 list 时表示 IN。"""
    for k, want in where.items():
        got = meta.get(k)
        if isinstance(want, list):
            if got not in want:
                return False
        elif got != want:
            return False
    return True


_ASCII_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")
_CJK_RUN = re.compile(r"[一-鿿぀-ヿ]{2,}")


def query_terms(query: str) -> set[str]:
    """提取查询词。

    中日文没有空格，整段连写会被当成一个词、永远匹配不上，所以切成二元组。
    英文标识符按词提取（`user auth` → user, auth，能命中 UserAuthFilter）。
    """
    terms = {w.lower() for w in _ASCII_WORD.findall(query)}
    for run in _CJK_RUN.findall(query):
        terms.update(run[i : i + 2] for i in range(len(run) - 1))
    return terms


def lexical_signals(query: str, heading: str, doc_id: str) -> tuple[float, float]:
    """零模型的重排信号：查询词命中**符号名**和**路径**的比例。

    向量检索只看整块文本的语义，会忽略"这块的符号名就叫这个"这种强证据。
    实测的失败模式是实体类抢走"怎么实现"类问题的第一位 —— 而真正的实现
    往往符号名或路径里就带着查询词（OrderStatusMachine / listByPage）。

    这两个信号免费、即时、不需要重新索引，所以能秒级调参。
    """
    terms = query_terms(query)
    if not terms:
        return 0.0, 0.0
    h = heading.lower()
    p = doc_id.lower()
    # 驼峰拆开，让 "OrderStatusMachine" 能被 "status" 命中
    h_flat = re.sub(r"(?<!^)(?=[A-Z])", " ", heading).lower() + " " + h
    p_flat = re.sub(r"(?<!^)(?=[A-Z])", " ", doc_id).lower() + " " + p
    head_hit = sum(1 for t in terms if t in h_flat) / len(terms)
    path_hit = sum(1 for t in terms if t in p_flat) / len(terms)
    return head_hit, path_hit


def _sparse_dot(q: dict[str, float], stored: str | None) -> float:
    if not stored:
        return 0.0
    d = json.loads(stored)
    return sum(w * d.get(t, 0.0) for t, w in q.items())


_STORE: VectorStore | None = None
_STORE_LOCK = threading.Lock()


def get_store() -> VectorStore:
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = VectorStore()
    return _STORE
