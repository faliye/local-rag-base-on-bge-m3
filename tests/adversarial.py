"""对抗检索测试：自造难例，真值由构造保证。

黄金集靠人工标注，样本小、还容易标错（实测标错过，直接导致"rerank 无效"的错误结论）。
这里换个路子：从索引里抽一个块，拿它自己的内容变形出 query，正确答案就是这个块 ——
真值是构造出来的，不可能标错，而且能自动跑几千条。

难度靠变形手段逐级加码，最后一档是"同文件邻块干扰"：邻块内容高度相似，
能不能从一堆近似块里挑出正确那个，才是检索精度的真考验。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from src import config  # noqa: E402

URL = "http://127.0.0.1:11555"
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
# 关键字不算"标识符"，剥离标识符时要留下它们，否则剩不下任何东西
KEYWORDS = {
    "the", "and", "for", "not", "def", "class", "return", "import", "from",
    "function", "const", "let", "var", "public", "private", "static", "void",
    "int", "string", "boolean", "true", "false", "null", "none", "self", "this",
    "if", "else", "while", "try", "catch", "except", "with", "async", "await",
    "export", "default", "new", "type", "interface", "extends", "implements",
}


def load_chunks(collection: str, exts: list[str] | None = None) -> list[dict]:
    db = sqlite3.connect(config.DATA_DIR / "index.sqlite3")
    db.row_factory = sqlite3.Row
    sql = (
        "SELECT uid, doc_id, chunk_index, text, heading FROM chunks "
        "WHERE collection=? AND deleted=0 AND length(text)>=120"
    )
    params: list = [collection]
    if exts:
        # 单独度量某几类文件：新加的类型往往被大盘稀释，混在一起看不出问题
        sql += " AND (" + " OR ".join("doc_id LIKE ?" for _ in exts) + ")"
        params += [f"%{e}" for e in exts]
    rows = db.execute(sql, params).fetchall()
    db.close()
    return [dict(r) for r in rows]


# ---------- 变形手段：每个返回 query 字符串，返回 None 表示这块不适用 ----------


def m_verbatim(text: str, rng: random.Random) -> str | None:
    """原文片段。基线档，命中率不到 100% 说明索引或检索本身坏了。"""
    body = text.strip()
    if len(body) <= 200:
        return body
    start = rng.randrange(0, len(body) - 200)
    return body[start : start + 200]


def m_shuffled_symbols(text: str, rng: random.Random) -> str | None:
    """只留标识符并打乱顺序：考验模型对词序的依赖程度。"""
    syms = [s for s in IDENT.findall(text) if s.lower() not in KEYWORDS]
    uniq = list(dict.fromkeys(syms))
    if len(uniq) < 4:
        return None
    picked = uniq[:12]
    rng.shuffle(picked)
    return " ".join(picked)


def m_no_identifiers(text: str, rng: random.Random) -> str | None:
    """把标识符全换成占位符，只剩语言骨架。

    这是**故意造的极难例**：信息量被抽干，命中率低是正常的。
    它真正要看的是排名分布 —— 如果这种 query 还能稳定命中，
    反倒说明检索是在靠某种伪特征（长度、位置）而不是语义。
    """
    stripped = IDENT.sub(lambda m: m.group() if m.group().lower() in KEYWORDS else "x", text)
    body = " ".join(stripped.split())
    if len(body) < 60:
        return None
    return body[:200]


def m_typos(text: str, rng: random.Random) -> str | None:
    """按 8% 比例随机改字符，模拟拼写错误 / OCR 噪声。"""
    base = m_verbatim(text, rng)
    if not base:
        return None
    chars = list(base)
    for i in range(len(chars)):
        if rng.random() < 0.08 and chars[i].isalnum():
            chars[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
    return "".join(chars)


def m_head_only(text: str, rng: random.Random) -> str | None:
    """只给开头 40 字符：极短 query，模拟用户只记得个开头。"""
    body = " ".join(text.split())
    return body[:40] if len(body) >= 40 else None


MUTATORS = {
    "verbatim": m_verbatim,
    "shuffled_symbols": m_shuffled_symbols,
    "no_identifiers": m_no_identifiers,
    "typos": m_typos,
    "head_only": m_head_only,
}


def run_round(
    name: str,
    chunks: list[dict],
    mutator,
    rng: random.Random,
    n: int,
    rerank: bool,
    collection: str,
    neighbor_only: bool = False,
) -> dict:
    """跑一轮：造 n 条 query，统计命中率和排名。"""
    pool = chunks
    if neighbor_only:
        # 只挑有邻块的：同文件至少 3 块，这样干扰项确实存在
        by_doc = defaultdict(list)
        for c in chunks:
            by_doc[c["doc_id"]].append(c)
        pool = [c for c in chunks if len(by_doc[c["doc_id"]]) >= 3]
        if not pool:
            return {"round": name, "skipped": "没有含 3 块以上的文件"}

    picked = rng.sample(pool, min(n, len(pool)))
    hit1 = hit3 = hit10 = 0
    mrr = 0.0
    misses: list[dict] = []
    used = 0

    for c in picked:
        q = mutator(c["text"], rng)
        if not q or not q.strip():
            continue
        used += 1
        r = requests.post(
            f"{URL}/search",
            json={
                "collection": collection,
                "query": q,
                "top_k": 10,
                "rerank": rerank,
                # 邻块干扰档：把召回限制在同一个文件内，
                # 逼它在一堆高度相似的块里做选择，没有"换个文件蒙对"的退路
                **({"doc_id_prefix": c["doc_id"]} if neighbor_only else {}),
            },
            timeout=120,
        )
        r.raise_for_status()
        hits = r.json()["hits"]
        rank = next(
            (i + 1 for i, h in enumerate(hits) if h["uid"] == c["uid"]), None
        )
        if rank:
            mrr += 1 / rank
            hit1 += rank == 1
            hit3 += rank <= 3
            hit10 += 1
        if not rank or rank > 3:
            misses.append(
                {
                    "uid": c["uid"],
                    "rank": rank,
                    "query": q[:90],
                    "top1": hits[0]["uid"] if hits else None,
                }
            )

    if not used:
        return {"round": name, "skipped": "没有可用样本"}
    return {
        "round": name,
        "rerank": rerank,
        "n": used,
        "hit@1": round(hit1 / used, 3),
        "hit@3": round(hit3 / used, 3),
        "hit@10": round(hit10 / used, 3),
        "mrr": round(mrr / used, 3),
        "misses": misses[:8],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("-n", type=int, default=120, help="每轮样本数")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rerank", action="store_true", help="同时跑开/关 rerank 做对比")
    ap.add_argument("--ext", nargs="+", help="只测这些扩展名的块，如 .sql .yml")
    ap.add_argument("--json-out")
    args = ap.parse_args()

    chunks = load_chunks(args.collection, args.ext)
    print(f"collection={args.collection}  候选块 {len(chunks)}  seed={args.seed}\n")
    if len(chunks) < 20:
        print("块太少，没法测")
        return 1

    rounds = [(k, MUTATORS[k], False) for k in MUTATORS]
    rounds.append(("neighbor_confusion", m_verbatim, True))

    results = []
    modes = [False, True] if args.rerank else [False]
    for label, mut, neighbor in rounds:
        for rr in modes:
            # 每轮固定 seed，保证开/关 rerank 抽到的是同一批样本，可比。
            # 必须用 crc32 而不是内置 hash()：Python 的字符串 hash 每个进程
            # 都加随机盐（PYTHONHASHSEED），用它派生种子的话同一个 --seed
            # 跨进程抽到的是不同样本 —— 换种子的两轮对比里会混进抽样噪声，
            # 分不清哪部分是真实波动（实测两次 seed=1 的 hit@1 差了 6 个点）。
            rng = random.Random(args.seed * 1000 + zlib.crc32(label.encode()) % 997)
            res = run_round(
                label, chunks, mut, rng, args.n, rr, args.collection, neighbor
            )
            results.append(res)
            if "skipped" in res:
                print(f"{label:22} 跳过：{res['skipped']}")
                continue
            tag = "rerank" if rr else "base  "
            print(
                f"{label:22} {tag}  n={res['n']:3}  "
                f"hit@1={res['hit@1']:.3f}  hit@3={res['hit@3']:.3f}  "
                f"hit@10={res['hit@10']:.3f}  mrr={res['mrr']:.3f}"
            )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n明细写入 {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
