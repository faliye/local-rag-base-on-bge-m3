"""并发写同一个文档的竞态测试。

不碰 GPU、不碰真实数据目录：假 embedder + 临时 store，所以能确定性地
把线程交错卡在想要的位置上，而不是靠 sleep 撞运气。

要证的事：两个写入方同时处理同一个文件时，索引最终状态必须等于
其中某一方的完整版本，绝不能是"块数按 A、内容按 B"的混合体 ——
那种状态下文档尾部内容会永久丢失且不报错。
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import indexer  # noqa: E402
from src.store import VectorStore  # noqa: E402


class FakeEmbedder:
    """确定性假向量：按文本哈希生成，不同文本必得不同向量。"""

    max_length = 512

    def __init__(self) -> None:
        self.before_encode: threading.Event | None = None
        self.gate: threading.Event | None = None
        self.gated_thread: str | None = None

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def encode(self, texts, return_dense=True, return_sparse=False, **kw):
        # 指定线程走到这里就停住，交给另一个线程跑完，制造真实的交错
        if self.gated_thread and threading.current_thread().name == self.gated_thread:
            if self.before_encode:
                self.before_encode.set()
            if self.gate:
                self.gate.wait(timeout=30)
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


@pytest.fixture()
def env(tmp_path, monkeypatch):
    store = VectorStore(data_dir=tmp_path)
    emb = FakeEmbedder()
    monkeypatch.setattr(indexer, "get_store", lambda: store)
    monkeypatch.setattr(indexer, "get_embedder", lambda: emb)
    # chunking 里也可能取 embedder，一并换掉
    monkeypatch.setattr("src.embedder.get_embedder", lambda: emb, raising=False)
    return store, emb


def _iso_now() -> str:
    # 毫秒精度：和 store._now() 保持一致，否则测不出亚秒级的先后顺序
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def make_doc(n_lines: int, marker: str) -> str:
    """造一个能切出多块的 python 文件。"""
    parts = []
    for i in range(n_lines):
        parts.append(
            f"def func_{marker}_{i}(a, b):\n"
            f"    # {marker} 版本的第 {i} 个函数，内容要够长才能切成独立的块\n"
            + "".join(f"    x{j} = a * {j} + b  # {marker} 填充\n" for j in range(12))
            + f"    return x0 + x11  # {marker}\n"
        )
    return "\n\n".join(parts)


def chunks_of(store: VectorStore, coll: str, doc_id: str) -> list[str]:
    rows = store.db.execute(
        "SELECT chunk_index, text FROM chunks "
        "WHERE collection=? AND doc_id=? AND deleted=0 ORDER BY chunk_index",
        (coll, doc_id),
    ).fetchall()
    return [r["text"] for r in rows]


def test_concurrent_upsert_same_doc_keeps_one_complete_version(env):
    """让短版写入方的 delete_tail 落在长版写入方的 upsert **之后**。

    这是唯一真正会烂的交错顺序：
      B(短) 写完 0~1 块 → A(长) 覆盖 0~1 并补上 2~9 块 → B 的 delete_tail(2) 把 2~9 砍掉
    结果是"内容按长版、块数按短版"的残缺文档，尾部内容永久丢失且不报错。
    """
    store, emb = env
    coll, doc = "_race", "app/mod.py"
    short_text = make_doc(2, "SHORT")
    long_text = make_doc(9, "LONG")

    b_at_delete = threading.Event()  # B 已写完、正要清尾块
    b_may_delete = threading.Event()  # 放 B 去清尾块
    real_delete_tail = store.delete_tail

    def gated_delete_tail(collection, doc_id, from_index):
        if threading.current_thread().name == "writer-B":
            b_at_delete.set()
            b_may_delete.wait(timeout=30)
        return real_delete_tail(collection, doc_id, from_index)

    store.delete_tail = gated_delete_tail
    # A 停在编码前，等 B 走到"写完但还没清尾块"的位置
    emb.gated_thread = "writer-A"
    emb.before_encode = threading.Event()
    emb.gate = threading.Event()

    def write(name: str, text: str) -> None:
        indexer.upsert(
            coll, [{"doc_id": doc, "text": text}], chunk=True, with_sparse=False
        )

    a = threading.Thread(target=write, args=("A", long_text), name="writer-A")
    a.start()
    assert emb.before_encode.wait(timeout=30), "A 没能停在编码前"

    b = threading.Thread(target=write, args=("B", short_text), name="writer-B")
    b.start()
    # 修复后 B 会被文档锁挡在 A 后面，根本走不到这里 —— 所以只等不断言。
    # 断言"必须走到危险位置"会把正确的实现判为失败（修复就是要消灭这个交错）。
    b_at_delete.wait(timeout=5)

    emb.gate.set()  # 放 A 跑完整个写入
    a.join(timeout=60)
    assert not a.is_alive(), "A 卡住了"

    b_may_delete.set()
    b.join(timeout=60)
    assert not b.is_alive(), "B 卡住了"

    got = chunks_of(store, coll, doc)
    joined = "\n".join(got)
    n_short = len(indexer.chunk_file(short_text, doc))
    n_long = len(indexer.chunk_file(long_text, doc))

    # 混版判定：块里同时出现两个版本的标记，或者块数与内容版本对不上
    has_short = "SHORT" in joined
    has_long = "LONG" in joined
    assert not (has_short and has_long), (
        f"索引里混进了两个版本：{len(got)} 块，同时含 SHORT 和 LONG"
    )
    if has_long:
        assert len(got) == n_long, (
            f"内容是 LONG 版但只剩 {len(got)} 块（应有 {n_long} 块）—— "
            f"尾部内容被并发的 delete_tail 删掉了，且不会有任何报错"
        )
    else:
        assert len(got) == n_short, f"内容是 SHORT 版但有 {len(got)} 块（应有 {n_short} 块）"


def test_prune_does_not_delete_files_indexed_by_another_session(env):
    """会话 A 扫描 → 会话 B 新建并索引一个文件 → 会话 A 收尾 prune。

    A 的保留名单是扫描那一刻的快照，B 的新文件不在里面。
    没有时间线保护的话，A 会把 B 刚索引的文件整个删掉，且不报任何错。
    """
    store, _ = env
    coll = "_race3"

    # A 扫描到的仓库快照：只有 old.py
    indexer.upsert(coll, [{"doc_id": "old.py", "text": make_doc(2, "OLD")}],
                   chunk=True, with_sparse=False)
    a_scan_started = _iso_now()
    a_keep = ["old.py"]

    # A 还在慢慢索引的这几分钟里，B 新建并索引了 new.py
    time.sleep(0.05)  # 毫秒精度：亚秒级的先后顺序也必须能区分
    indexer.upsert(coll, [{"doc_id": "new.py", "text": make_doc(2, "NEW")}],
                   chunk=True, with_sparse=False)

    # A 收尾：按自己的快照 prune
    store.prune(coll, a_keep, suffixes=[".py"], updated_before=a_scan_started)

    assert chunks_of(store, coll, "new.py"), (
        "别的会话刚索引的文件被 prune 删掉了 —— 多会话同步会静默丢整个文件"
    )
    assert chunks_of(store, coll, "old.py"), "自己名单里的文件不该被删"


def test_prune_still_deletes_genuinely_removed_files(env):
    """时间线保护不能把 prune 本身的功能保护没了：真删掉的文件仍要清掉。"""
    store, _ = env
    coll = "_race4"
    indexer.upsert(coll, [{"doc_id": "gone.py", "text": make_doc(2, "GONE")}],
                   chunk=True, with_sparse=False)
    time.sleep(0.05)
    later = _iso_now()
    store.prune(coll, ["kept.py"], suffixes=[".py"], updated_before=later)
    assert not chunks_of(store, coll, "gone.py"), "仓库里已删除的文件没被清掉"


def test_rev_protection_survives_a_backward_clock_jump(env, monkeypatch):
    """服务端时钟往回跳（NTP 校正）时，并发保护仍然必须成立。

    时间戳方案的隐含前提是"时钟单调递增"，而这个前提是错的：NTP 会把墙上时钟往回拨。
    跳回去之后写入的文档会拿到**更早**的 updated_at，于是"这条是令牌之后写的"
    这个判断失效，别的会话刚索引的文件被当成过期文件删掉。

    修订号只由写入次数决定，与时钟无关，所以时钟怎么跳都不影响。
    这里把两种方案放在同一个倒退场景下跑，对比结论。
    """
    import src.store as store_mod

    store, _ = env
    coll = "_rev_clock"

    indexer.upsert(coll, [{"doc_id": "old.py", "text": make_doc(2, "OLD")}],
                   chunk=True, with_sparse=False)
    # 会话 A 扫描前取令牌：两种口径各取一份
    rev_token = store.current_rev()
    ts_token = _iso_now()

    # —— 此刻 NTP 把服务端时钟往回拨了 1 小时 ——
    from datetime import timedelta

    def rewound_now() -> str:
        return (
            datetime.now(timezone.utc) - timedelta(hours=1)
        ).isoformat(timespec="milliseconds")

    monkeypatch.setattr(store_mod, "_now", rewound_now)

    # 会话 B 在 A 还没结束时新建并索引了 new.py（拿到的是倒退后的时刻）
    indexer.upsert(coll, [{"doc_id": "new.py", "text": make_doc(2, "NEW")}],
                   chunk=True, with_sparse=False)

    # 先确认时间戳方案在这个场景下确实会失效 —— 否则这个用例证明不了任何事
    ts_stale = store.prune(coll, ["old.py"], suffixes=[".py"],
                           updated_before=ts_token)["stale"]
    assert "new.py" in ts_stale, (
        "时钟倒退场景没构造成功：时间戳方案本应误判 new.py 为过期文件"
    )

    # 把 B 的文件写回来（上一步已把它标删），再用修订号口径重跑
    indexer.upsert(coll, [{"doc_id": "new.py", "text": make_doc(2, "NEW")}],
                   chunk=True, with_sparse=False)
    store.prune(coll, ["old.py"], suffixes=[".py"], since_rev=rev_token)

    assert chunks_of(store, coll, "new.py"), (
        "时钟往回跳后，修订号保护也失效了 —— 说明保护仍然依赖时钟"
    )
    assert chunks_of(store, coll, "old.py"), "自己名单里的文件不该被删"


SERVICE = "http://127.0.0.1:11555"


def _service_up() -> bool:
    try:
        urllib.request.urlopen(SERVICE + "/health", timeout=3).read()
        return True
    except Exception:
        return False


def _post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        SERVICE + path, data=json.dumps(payload).encode(), method="POST"
    )
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


@pytest.mark.skipif(not _service_up(), reason="服务没起，跳过跨机器令牌测试")
def test_sync_token_protects_regardless_of_client_clock():
    """并发保护必须只依赖服务端时钟，客户端时钟准不准都不影响正确性。

    原来 prune 的保护线取自**客户端**时钟，而被比较的 updated_at 出自**服务端**时钟。
    两台机器实测有 0.6~1s 偏移，方向纯属运气：客户端一旦偏快，
    别的会话在同步期间新建的文件就会被误删（自启动的 Windows 机没有 NTP 保证）。

    修法是令牌由服务端签发。这里走真实 HTTP 验证语义：
    令牌之后写入的文档，即使不在 keep 名单里，也不能被删。
    """
    coll = "_token_test"
    try:
        urllib.request.urlopen(
            urllib.request.Request(f"{SERVICE}/collections/{coll}", method="DELETE"),
            timeout=60,
        )
    except Exception:
        pass

    # 1) 会话 A 扫描前取令牌（服务端签发）
    with urllib.request.urlopen(SERVICE + "/sync/token", timeout=30) as r:
        tok = json.loads(r.read())
    assert tok.get("issued_by") == "server", "令牌必须由服务端签发"
    token = tok["token"]

    # 2) A 还在慢慢索引期间，会话 B 新建并索引了 new.py
    time.sleep(0.05)
    _post("/index", {"collection": coll,
                     "documents": [{"doc_id": "new.py", "text": make_doc(2, "NEW")}]})

    # 3) A 收尾 prune，keep 名单里没有 new.py（A 扫描时它还不存在）
    out = _post("/prune", {"collection": coll, "doc_ids": ["old.py"],
                           "suffixes": [".py"], "updated_before": token})
    assert "clock_warning" not in out, f"服务端签发的令牌不该触发时钟告警：{out}"

    ids = json.loads(
        urllib.request.urlopen(
            f"{SERVICE}/collections/{coll}/doc_ids", timeout=60
        ).read()
    )
    assert "new.py" in ids, (
        "令牌之后写入的文件被 prune 删掉了 —— 并发保护失效"
    )

    # 4) 反向：用"现在"当保护线，new.py 已是过去时，必须能被正常清理
    #    （保护不能强到让 prune 本身失效）
    with urllib.request.urlopen(SERVICE + "/sync/token", timeout=30) as r:
        later = json.loads(r.read())["token"]
    _post("/prune", {"collection": coll, "doc_ids": ["old.py"],
                     "suffixes": [".py"], "updated_before": later})
    ids2 = json.loads(
        urllib.request.urlopen(
            f"{SERVICE}/collections/{coll}/doc_ids", timeout=60
        ).read()
    )
    assert "new.py" not in ids2, "仓库里已不存在的文件没被清掉，prune 失效了"


def test_search_is_not_corrupted_by_concurrent_compact(env):
    """检索取完 rowid 之后、取正文之前，compact 把所有 rowid 重排了。

    修复前：检索拿着失效的 rowid 去取行，取回来的是完全不同的块 ——
    正文、坐标、分数全错，而且分数看着毫无异常，没有任何报错。
    """
    store, emb = env
    coll = "_race5"
    docs = [f"m{i}.py" for i in range(6)]
    for i, d in enumerate(docs):
        indexer.upsert(coll, [{"doc_id": d, "text": make_doc(2, f"V{i}")}],
                       chunk=True, with_sparse=False)
    # 删掉几个文档，让 compact 真的会把 rowid 挪位（否则重排前后编号不变，测不出问题）
    store.delete(coll, doc_id_prefix="m1.py")
    store.delete(coll, doc_id_prefix="m3.py")

    target = store.db.execute(
        "SELECT rowid_, uid, text FROM chunks "
        "WHERE collection=? AND doc_id=? AND deleted=0",
        (coll, "m5.py"),
    ).fetchone()
    # 直接拿这块**存进去的**向量当查询向量，余弦必为 1，正确答案只可能是它自己。
    # 不能用正文重新编码：索引存的是 embed_text（带路径/摘要前缀）的向量，对不上。
    qvec = store._read_vectors([target["rowid_"]])[0].astype(np.float32)

    at_rows = threading.Event()
    may_continue = threading.Event()
    real_rows_by_id = store._rows_by_id

    def gated_rows_by_id(ids):
        if threading.current_thread().name == "searcher":
            at_rows.set()
            may_continue.wait(timeout=15)
        return real_rows_by_id(ids)

    store._rows_by_id = gated_rows_by_id
    result = {}

    def do_search():
        try:
            result["hits"] = store.search(coll, qvec, top_k=3)
        except Exception as e:
            result["error"] = e

    s = threading.Thread(target=do_search, name="searcher")
    s.start()
    assert at_rows.wait(timeout=15), "检索没能停在取正文前"

    c = threading.Thread(target=store.compact, name="compactor")
    c.start()
    c.join(timeout=5)  # 修复后 compact 会被锁挡住，join 超时是预期的

    may_continue.set()
    s.join(timeout=20)
    c.join(timeout=20)
    assert not s.is_alive() and not c.is_alive(), "线程卡死"

    # 前提自检：compact 必须真的跑过并挪动了 rowid，否则这个用例是空跑的，
    # 通过与否毫无意义（第一版就因为这个假通过）。
    new_rowid = store.db.execute(
        "SELECT rowid_ FROM chunks WHERE uid=?", (target["uid"],)
    ).fetchone()
    assert new_rowid is not None and new_rowid["rowid_"] != target["rowid_"], (
        "compact 没有挪动 rowid，这个用例没测到任何东西"
    )

    # 修复后 compact 会被锁挡在检索之后，检索必须正常返回正确结果。
    # 抛异常同样算失败：那说明 compact 仍然插进了检索的读路径中间。
    assert "error" not in result, (
        f"检索被并发的 compact 打断：{type(result['error']).__name__}: {result['error']}"
    )
    hits = result["hits"]
    assert hits, "检索没有结果"
    assert hits[0]["uid"] == target["uid"], (
        f"检索返回了错误的块：期望 {target['uid']}，实得 {hits[0]['uid']} —— "
        f"rowid 被并发的 compact 重排了，取回的是别的块"
    )
    assert hits[0]["text"] == target["text"], "返回的正文与该 uid 不符"


def test_concurrent_upsert_different_docs_do_not_block(env):
    """不同文档并发写不该互相阻塞 —— 修竞态不能把并发度也一起修没了。"""
    store, emb = env
    coll = "_race2"
    emb.gated_thread = "writer-A"
    emb.before_encode = threading.Event()
    emb.gate = threading.Event()

    def write(name: str, doc: str) -> None:
        indexer.upsert(coll, [{"doc_id": doc, "text": make_doc(3, name)}],
                       chunk=True, with_sparse=False)

    a = threading.Thread(target=write, args=("A", "a.py"), name="writer-A")
    a.start()
    assert emb.before_encode.wait(timeout=30)

    # A 卡在编码里，B 写另一个文档必须能独立跑完
    b = threading.Thread(target=write, args=("B", "b.py"), name="writer-B")
    b.start()
    b.join(timeout=30)
    assert not b.is_alive(), "不同文档之间被错误地串行化了"

    emb.gate.set()
    a.join(timeout=30)
    assert len(chunks_of(store, coll, "a.py")) > 0
    assert len(chunks_of(store, coll, "b.py")) > 0
