"""真实服务上的并发压测：多个"会话"同时写同一批文件，同时还有人在检索。

单元测试是确定性构造的交错，证明的是"这个特定交错不再发生"。
这里换成随机并发打真实服务，证明的是"整条链路在并发下不产生坏数据"。
两者不能互相替代。

判定标准（任何一条不满足就是坏数据）：
  1. 每个文档的 chunk_index 必须是连续的 0..n-1，不能有洞
  2. 同一个文档的所有块必须来自**同一个版本**，不能混版
  3. 块数必须与该版本内容重新切块的结果一致（少一块就是尾部内容丢了）
  4. 全程不能有请求失败
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from src import config  # noqa: E402
from src.chunking import chunk_file  # noqa: E402

URL = "http://127.0.0.1:11555"
COLL = "_stress_race"


def post(path: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        URL + path, data=json.dumps(payload).encode(), method="POST"
    )
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def make_version(doc: str, version: str, n_funcs: int) -> str:
    """同一个文档的不同版本：块数不同，且每块都带版本标记。"""
    out = []
    for i in range(n_funcs):
        out.append(
            f"def {doc.replace('/', '_').replace('.py', '')}_{version}_{i}(a, b):\n"
            f"    # 版本 {version} 的第 {i} 个函数\n"
            + "".join(f"    x{j} = a * {j} + b  # {version}\n" for j in range(14))
            + f"    return x0  # {version}\n"
        )
    return "\n\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writers", type=int, default=3)
    ap.add_argument("--searchers", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--docs", type=int, default=5)
    args = ap.parse_args()

    docs = [f"pkg/mod{i}.py" for i in range(args.docs)]
    # 版本按块数区分：写入方之间块数差异越大，尾块清理的竞态越容易暴露
    versions = {"A": 2, "B": 7, "C": 4, "D": 9}
    names = list(versions)[: args.writers]

    post("/collections/%s" % COLL, {}) if False else None
    try:
        urllib.request.urlopen(
            urllib.request.Request(f"{URL}/collections/{COLL}", method="DELETE"),
            timeout=60,
        )
    except Exception:
        pass

    errors: list[str] = []
    searches = {"ok": 0, "fail": 0}
    stop = threading.Event()

    def writer(name: str) -> None:
        for r in range(args.rounds):
            payload = [
                {"doc_id": d, "text": make_version(d, name, versions[name])}
                for d in docs
            ]
            try:
                post("/index", {"collection": COLL, "documents": payload})
            except Exception as e:
                errors.append(f"writer {name} 轮次 {r}: {type(e).__name__}: {e}")
            time.sleep(random.uniform(0, 0.2))

    def searcher(i: int) -> None:
        while not stop.is_set():
            try:
                post("/search", {"collection": COLL, "query": "版本 函数 返回",
                                 "top_k": 5}, timeout=300)
                searches["ok"] += 1
            except Exception as e:
                searches["fail"] += 1
                errors.append(f"searcher {i}: {type(e).__name__}: {e}")
            time.sleep(0.05)

    print(f"写入方 {len(names)} 个 × {args.rounds} 轮 × {len(docs)} 个文档，"
          f"检索方 {args.searchers} 个\n")
    t0 = time.perf_counter()
    ss = [threading.Thread(target=searcher, args=(i,), daemon=True)
          for i in range(args.searchers)]
    for t in ss:
        t.start()
    ws = [threading.Thread(target=writer, args=(n,)) for n in names]
    for t in ws:
        t.start()
    for t in ws:
        t.join()
    stop.set()
    for t in ss:
        t.join(timeout=10)
    elapsed = time.perf_counter() - t0
    print(f"并发结束，耗时 {elapsed:.1f}s，"
          f"检索成功 {searches['ok']} 次 / 失败 {searches['fail']} 次\n")

    # ---------- 校验最终状态 ----------
    db = sqlite3.connect(config.DATA_DIR / "index.sqlite3")
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT doc_id, chunk_index, text FROM chunks "
        "WHERE collection=? AND deleted=0 ORDER BY doc_id, chunk_index",
        (COLL,),
    ).fetchall()
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)

    bad = 0
    for doc in docs:
        chunks = by_doc.get(doc, [])
        if not chunks:
            print(f"  ❌ {doc}: 一个块都没有")
            bad += 1
            continue
        idxs = [c["chunk_index"] for c in chunks]
        if idxs != list(range(len(idxs))):
            print(f"  ❌ {doc}: chunk_index 不连续 {idxs}")
            bad += 1
        joined = "\n".join(c["text"] for c in chunks)
        found = {v for v in names if f"# {v}\n" in joined or f"版本 {v} " in joined}
        if len(found) != 1:
            print(f"  ❌ {doc}: 混进了多个版本 {sorted(found)}，共 {len(chunks)} 块")
            bad += 1
            continue
        ver = found.pop()
        want = len(chunk_file(make_version(doc, ver, versions[ver]), doc))
        if len(chunks) != want:
            print(f"  ❌ {doc}: 内容是版本 {ver} 但只有 {len(chunks)} 块（应有 {want} 块）"
                  f"—— 尾部内容被并发写入删掉了")
            bad += 1
        else:
            print(f"  ok  {doc}: 版本 {ver} 完整，{len(chunks)} 块")

    if errors:
        print(f"\n请求错误 {len(errors)} 条，前 5 条：")
        for e in errors[:5]:
            print(f"    {e}")

    ok = not bad and not errors
    print(f"\n{'并发压测通过' if ok else f'发现 {bad} 个坏文档 / {len(errors)} 条错误'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
