"""增量同步的三层跳过：整文件没变、块正文没变、块正文变了。

- 块正文没变（只是行号、metadata 变了）：不重编码，但坐标与 metadata 要写回库（B1）。
- 文档变成空白：删光旧块（B9）。
- 整个文件没变：不切块、不数 token，整份跳过；改了的文件才重切。

桩 embedder 与临时 store，不碰模型与真实数据目录。
"""
from __future__ import annotations

import pytest

from service_stubs import install_stubs
from src import indexer
from src.store import VectorStore

COLL = "proj"
MD = "# 标题\n\n引言一段。\n\n## 第一节\n\n第一节正文。\n\n## 第二节\n\n第二节正文。\n"
PY = "import os\n\n\ndef f(a):\n    return a + 1\n\n\ndef g(b):\n    return b * 2\n"
TXT = "第一段。\n\n第二段。\n"


class Calls:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.chunk = 0
        self.tokens = 0
        self.encoded: list[int] = []  # 每次 encode 编了几条


@pytest.fixture()
def env(monkeypatch, tmp_path):
    store, emb = install_stubs(monkeypatch, tmp_path)
    calls = Calls()

    real_chunk = indexer.chunk_file

    def counting_chunk(text, path):
        calls.chunk += 1
        return real_chunk(text, path)

    monkeypatch.setattr(indexer, "chunk_file", counting_chunk)

    real_count = emb.count_tokens

    def counting_tokens(text, query=False):
        calls.tokens += 1
        return real_count(text, query)

    monkeypatch.setattr(emb, "count_tokens", counting_tokens)

    real_encode = emb.encode

    def counting_encode(texts, *a, **kw):
        calls.encoded.append(len(texts))
        return real_encode(texts, *a, **kw)

    monkeypatch.setattr(emb, "encode", counting_encode)
    return store, calls


def rows(store: VectorStore, doc_id: str) -> list[tuple]:
    return [
        (r["chunk_index"], r["line_start"], r["line_end"], r["heading"], r["text"])
        for r in store.get(COLL, doc_id)
    ]


def chunk_coords(text: str, doc_id: str) -> list[tuple]:
    from src.chunking import chunk_file

    return [
        (i, c.line_start, c.line_end, c.heading, c.text)
        for i, c in enumerate(chunk_file(text, doc_id))
    ]


def upsert(*docs, chunk=True):
    return indexer.upsert(
        COLL, [{"doc_id": d, "text": t, **({"metadata": m} if m else {})} for d, t, m in docs],
        chunk=chunk,
    )


# ---------- 1. 块正文没变：不重编码，坐标与 metadata 照新值写回（B1） ----------

def test_inserted_lines_move_coords_without_reencoding(env):
    store, calls = env
    upsert(("a.md", MD, None))
    assert rows(store, "a.md") == chunk_coords(MD, "a.md")

    calls.reset()
    shifted = "\n\n\n" + MD
    out = upsert(("a.md", shifted, None))
    assert calls.encoded == [], f"正文没变的块被重编码了：{calls.encoded}"
    assert calls.chunk == 1, "文件变了却没重切"
    assert out["upserted"] == 0 and out["skipped"] == 3, out
    got, want = rows(store, "a.md"), chunk_coords(shifted, "a.md")
    assert got == want, f"行号没跟着变：库里 {got}，应为 {want}"
    assert [r[1] for r in got] == [r[1] + 3 for r in chunk_coords(MD, "a.md")]


def test_metadata_change_is_written_without_reencoding(env):
    store, calls = env
    upsert(("a.md", MD, {"tag": "old"}))
    calls.reset()
    out = upsert(("a.md", MD, {"tag": "new"}))
    assert calls.encoded == [], "只改 metadata 不该重编码"
    assert out["upserted"] == 0, out
    assert {r["metadata"]["tag"] for r in store.get(COLL, "a.md")} == {"new"}


def test_changed_chunk_is_reencoded_others_are_not(env):
    store, calls = env
    upsert(("a.md", MD, None))
    calls.reset()
    edited = MD.replace("第二节正文。", "第二节正文改过了。")
    out = upsert(("a.md", edited, None))
    assert calls.encoded == [1], f"只该重编码改过的那一块：{calls.encoded}"
    assert out["upserted"] == 1 and out["skipped"] == 2, out
    assert rows(store, "a.md") == chunk_coords(edited, "a.md")


# ---------- 2. 文档变成空白：删光旧块（B9） ----------

@pytest.mark.parametrize("blank", ["", "   \n\n  \n"], ids=["empty", "whitespace"])
@pytest.mark.parametrize("chunk", [True, False], ids=["chunk", "whole"])
def test_blank_document_removes_old_chunks(env, blank, chunk):
    store, _ = env
    upsert(("a.md", MD, None), ("b.md", MD, None), chunk=chunk)
    assert store.get(COLL, "a.md")
    out = upsert(("a.md", blank, None), chunk=chunk)
    assert store.get(COLL, "a.md") == [], "文档变成空白后旧块还在"
    assert out["stale_removed"] >= 1, out
    assert store.get(COLL, "b.md"), "删空白文档波及了别的文档"


def test_blank_and_normal_documents_in_one_batch(env):
    store, _ = env
    upsert(("a.md", MD, None), ("b.md", MD, None))
    upsert(("a.md", "", None), ("b.md", MD + "\n## 第三节\n\n新的。\n", None))
    assert store.get(COLL, "a.md") == []
    assert len(store.get(COLL, "b.md")) == 4


# ---------- 3. 整个文件没变：不切块、不数 token ----------

def test_resubmitted_batch_skips_chunking_and_tokens(env):
    store, calls = env
    docs = [("a.md", MD, None), ("b.py", PY, {"lang": "py"}), ("c.txt", TXT, None)]
    first = upsert(*docs)
    assert calls.chunk == 3 and calls.tokens > 0

    calls.reset()
    second = upsert(*docs)
    assert (calls.chunk, calls.tokens, calls.encoded) == (0, 0, []), (
        f"整批没变还切了块或数了 token：切块 {calls.chunk}，数 token {calls.tokens}"
    )
    assert second["skipped"] == first["chunks"] == second["chunks"], (first, second)
    assert second["upserted"] == 0 and second["unchanged_docs"] == 3, second

    calls.reset()
    changed = [("a.md", MD, None), ("b.py", PY + "\n\ndef h(c):\n    return c\n", {"lang": "py"}),
               ("c.txt", TXT, None)]
    upsert(*changed)
    assert calls.chunk == 1, f"只改了一个文件，却切了 {calls.chunk} 次"


def test_metadata_or_chunk_mode_change_is_not_skipped(env):
    store, calls = env
    upsert(("a.md", MD, {"tag": "x"}))
    calls.reset()
    upsert(("a.md", MD, {"tag": "y"}))
    assert calls.chunk == 1, "metadata 变了却整份跳过"
    calls.reset()
    upsert(("a.md", MD, {"tag": "y"}), chunk=False)
    assert len(store.get(COLL, "a.md")) == 1, "切不切块变了却整份跳过"


def test_deleted_document_is_indexed_again(env):
    store, calls = env
    upsert(("a.md", MD, None))
    store.delete(COLL, doc_ids=["a.md"])
    calls.reset()
    upsert(("a.md", MD, None))
    assert calls.chunk == 1 and calls.encoded == [3], "删过的文档重交时被整份跳过了"
    assert rows(store, "a.md") == chunk_coords(MD, "a.md")


def test_half_written_document_is_not_skipped_next_time(env):
    """改动写到一半出错：下一次交回旧内容时不许被整文件哈希跳过。"""
    store, calls = env
    upsert(("a.md", MD, None))
    edited = MD.replace("第一节正文。", "第一节正文改过了。")

    def boom(*a, **kw):
        raise RuntimeError("清尾块之前出错")

    store.delete_tail = boom  # 改过的块已写进库，清尾块时出错
    try:
        with pytest.raises(RuntimeError):
            upsert(("a.md", edited, None))
    finally:
        del store.delete_tail

    upsert(("a.md", MD, None))
    texts = [r[4] for r in rows(store, "a.md")]
    assert "第一节正文。" in "\n".join(texts) and "改过了" not in "\n".join(texts), (
        f"交回旧内容后库里还是半截新内容：{texts}"
    )


def test_old_database_first_sync_rechunks_without_reencoding(env, monkeypatch, tmp_path):
    """升级前的库没有 file_hash 列：启动时补上，第一次同步重切一遍、不重编码，之后整份跳过。"""
    store, calls = env
    upsert(("a.md", MD, None), ("b.py", PY, None))
    store.db.execute("ALTER TABLE chunks DROP COLUMN file_hash")
    store.db.commit()
    store.db.close()

    reopened = VectorStore(data_dir=tmp_path)  # 启动时补列
    cols = {r["name"] for r in reopened.db.execute("PRAGMA table_info(chunks)")}
    assert "file_hash" in cols
    VectorStore(data_dir=tmp_path).db.close()  # 再起一次不报错（补列幂等）
    monkeypatch.setattr(indexer, "get_store", lambda: reopened)

    calls.reset()
    first = upsert(("a.md", MD, None), ("b.py", PY, None))
    assert calls.chunk == 2 and calls.encoded == [], (calls.chunk, calls.encoded)
    assert first["upserted"] == 0, first

    calls.reset()
    upsert(("a.md", MD, None), ("b.py", PY, None))
    assert calls.chunk == 0 and calls.tokens == 0
