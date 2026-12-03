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
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import config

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


def _now() -> str:
    """毫秒精度。秒精度不够用：prune 的并发保护要比较"文档更新时刻"和
    "调用方扫描起始时刻"，同一秒内跑完的同步两者相等，会被误判成
    "扫描开始后才写入的新文件"而跳过删除 —— 删掉的文件永远清不出索引。
    ISO8601 定长格式，混合精度下字符串比较仍然正确（'+' < '.'，
    所以秒精度的旧行会正确地排在同一秒的毫秒精度之前）。"""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class VectorStore:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.dir = Path(data_dir or config.DATA_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "index.sqlite3"
        self.vec_path = self.dir / "vectors.f16"
        self._lock = threading.RLock()
        self._matrix_cache: dict[str, tuple[np.ndarray, list[int]]] = {}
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

    def _collection_matrix(self, collection: str) -> tuple[np.ndarray, list[int]]:
        """按 collection 缓存 (向量矩阵, rowid 列表)，避免每次检索重读 memmap。

        写入/删除时通过 _invalidate 失效。fp32 常驻，1 万块约 50MB。
        """
        cached = self._matrix_cache.get(collection)
        if cached is not None:
            return cached
        rows = [
            r["rowid_"]
            for r in self.db.execute(
                "SELECT rowid_ FROM chunks WHERE collection=? AND deleted=0 ORDER BY rowid_",
                (collection,),
            )
        ]
        mat = self._read_vectors(rows).astype(np.float32)
        self._matrix_cache[collection] = (mat, rows)
        return mat, rows

    def _invalidate(self, collection: str | None = None) -> None:
        if collection is None:
            self._matrix_cache.clear()
        else:
            self._matrix_cache.pop(collection, None)

    def _read_vectors(self, rows: Sequence[int]) -> np.ndarray:
        if not rows:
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
        """按 content_hash 分流：(需要重新编码的, 内容没变可跳过的)。"""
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
        with self._lock:
            # 整批共用一个修订号：一次 upsert 是一个逻辑事件
            rev = self._bump_rev()
            cur = self.db.cursor()
            for i, it in enumerate(items):
                uid = it.get("uid") or make_uid(
                    collection, it["doc_id"], it.get("chunk_index", 0)
                )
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
                        json.dumps(it.get("metadata") or {}, ensure_ascii=False),
                        json.dumps(sparse[i], ensure_ascii=False) if sparse else None,
                        it.get("heading", ""),
                        it.get("line_start", 0),
                        it.get("line_end", 0),
                        _now(),
                        rev,
                    ),
                )
                row = self.db.execute(
                    "SELECT rowid_ FROM chunks WHERE uid=?", (uid,)
                ).fetchone()["rowid_"]
                self._write_vector(row, np.asarray(vectors[i]))
                uids.append(uid)
            self.db.commit()
            self._invalidate(collection)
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
        """
        keep = set(keep_doc_ids)
        with self._lock:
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
            removed = 0
            for doc_id in stale:
                cur = self.db.execute(
                    "UPDATE chunks SET deleted=1 WHERE collection=? AND doc_id=? AND deleted=0",
                    (collection, doc_id),
                )
                removed += cur.rowcount
            self.db.commit()
            if removed:
                self._invalidate(collection)
        return {"pruned_docs": len(stale), "pruned_chunks": removed, "stale": stale[:20]}

    def delete_tail(self, collection: str, doc_id: str, from_index: int) -> int:
        """重新切块后块数变少时，清掉该 doc 残留的尾部旧块（否则会留孤儿）。"""
        with self._lock:
            cur = self.db.execute(
                """UPDATE chunks SET deleted=1
                   WHERE collection=? AND doc_id=? AND chunk_index>=? AND deleted=0""",
                (collection, doc_id, from_index),
            )
            self.db.commit()
            if cur.rowcount:
                self._invalidate(collection)
            return cur.rowcount

    def delete(
        self,
        collection: str,
        doc_ids: Sequence[str] | None = None,
        doc_id_prefix: str | None = None,
    ) -> int:
        with self._lock:
            if doc_ids:
                q = ",".join("?" * len(doc_ids))
                cur = self.db.execute(
                    f"UPDATE chunks SET deleted=1 WHERE collection=? AND doc_id IN ({q})",
                    (collection, *doc_ids),
                )
            elif doc_id_prefix is not None:
                cur = self.db.execute(
                    "UPDATE chunks SET deleted=1 WHERE collection=? AND doc_id LIKE ?",
                    (collection, doc_id_prefix + "%"),
                )
            else:
                cur = self.db.execute(
                    "UPDATE chunks SET deleted=1 WHERE collection=?", (collection,)
                )
            self.db.commit()
            self._invalidate(collection)
            return cur.rowcount

    # ---------- 检索 ----------

    def candidate_ids(
        self,
        collection: str,
        doc_id_prefix: str | None = None,
        where: dict[str, Any] | None = None,
    ) -> set[int] | None:
        """只取通过过滤的 rowid。返回 None 表示"无过滤条件、全collection都算候选"。

        打分阶段绝不碰 text —— 之前 SELECT * 把 5.5MB 正文全捞出来，
        占了单次检索 194ms 里的 129ms，而真正的点积只要 2.2ms。
        """
        if not doc_id_prefix and not where:
            return None
        sql = "SELECT rowid_ FROM chunks WHERE collection=? AND deleted=0"
        params: list[Any] = [collection]
        if doc_id_prefix:
            sql += " AND doc_id LIKE ?"
            params.append(doc_id_prefix + "%")
        if where:
            # 等值过滤交给 SQLite 的 json_extract，别拉回 Python 再 json.loads
            for k, want in where.items():
                if isinstance(want, list):
                    ph = ",".join("?" * len(want))
                    sql += f" AND json_extract(metadata, '$.{k}') IN ({ph})"
                    params.extend(want)
                else:
                    sql += f" AND json_extract(metadata, '$.{k}') = ?"
                    params.append(want)
        return {r["rowid_"] for r in self.db.execute(sql, params)}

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
        mat, row_ids = self._collection_matrix(collection)
        allowed = self.candidate_ids(collection, doc_id_prefix, where)
        if mat.shape[0] == 0 or (allowed is not None and not allowed):
            return []

        q = np.asarray(query_vec, dtype=np.float32)
        q /= np.linalg.norm(q) or 1.0
        dense_all = mat @ q

        if allowed is None:
            idx = np.arange(len(row_ids))
        else:
            idx = np.fromiter(
                (i for i, rid in enumerate(row_ids) if rid in allowed), dtype=np.int64
            )
            if idx.size == 0:
                return []
        dense_filtered = dense_all[idx]

        # 混合检索只对稠密召回的短名单做稀疏重排 —— 全量拉 sparse JSON 太贵
        shortlist = np.argsort(-dense_filtered)[: max(top_k * 10, 100)]
        sel = idx[shortlist]
        rows = self._rows_by_id([row_ids[int(i)] for i in sel])
        dense_sel = dense_all[sel]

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

    def collections(self) -> list[dict]:
        rows = self.db.execute(
            """SELECT collection,
                      COUNT(*) FILTER (WHERE deleted=0)              AS chunks,
                      COUNT(DISTINCT CASE WHEN deleted=0 THEN doc_id END) AS docs,
                      MAX(updated_at)                                AS updated_at
               FROM chunks GROUP BY collection ORDER BY collection"""
        ).fetchall()
        return [dict(r) for r in rows]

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
        """真正回收被删除行占用的向量空间（重建向量文件 + 重排 rowid）。"""
        with self._lock:
            rows = self.db.execute(
                "SELECT rowid_, uid FROM chunks WHERE deleted=0 ORDER BY rowid_"
            ).fetchall()
            vecs = self._read_vectors([r["rowid_"] for r in rows])
            tmp = self.vec_path.with_suffix(".compact")
            tmp.write_bytes(vecs.astype(np.float16).tobytes())
            self.db.execute("DELETE FROM chunks WHERE deleted=1")
            # rowid 重排成 0..n-1，与新文件对齐
            for new_row, r in enumerate(rows):
                self.db.execute(
                    "UPDATE chunks SET rowid_=? WHERE uid=?", (new_row, r["uid"])
                )
            self.db.commit()
            self.db.execute("VACUUM")
            tmp.replace(self.vec_path)
            self._invalidate()  # rowid 全变了，所有缓存作废
            return {"kept": len(rows), "vectors_mb": round(len(rows) * ROW_BYTES / 1024**2, 2)}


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
