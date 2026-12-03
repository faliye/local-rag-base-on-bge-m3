"""向量化质量抽检：verify_index.py 没覆盖的那几项。

verify_index 查的是"向量有没有坏"（模长、零向量、重编码一致性），
这里查的是"向量好不好用"——区分度够不够、sparse 是不是废的、
上下文前缀有没有把同文件的块拉成一坨。

前缀那项是有实据的：对抗测试里 Java 文件的 #0 块（package+import 样板头）
大面积互相混淆，怀疑就是正文信息量太少、前缀占了主导。
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from src import config  # noqa: E402


def embed_text_of(row) -> str:
    meta = json.loads(row["metadata"] or "{}")
    ctx = " | ".join(x for x in (row["doc_id"], meta.get("summary")) if x)
    return "\n".join(x for x in (ctx, row["heading"], row["text"]) if x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("--sample-frac", type=float, default=0.4)
    ap.add_argument("--max-sample", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    db = sqlite3.connect(config.DATA_DIR / "index.sqlite3")
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT rowid_, uid, doc_id, chunk_index, heading, text, metadata, sparse "
        "FROM chunks WHERE collection=? AND deleted=0 ORDER BY rowid_",
        (args.collection,),
    ).fetchall()
    if not rows:
        print(f"collection {args.collection} 是空的")
        return 1

    mm = np.memmap(config.DATA_DIR / "vectors.f16", dtype=np.float16, mode="r")
    total = mm.shape[0] // config.DIM
    mm = mm[: total * config.DIM].reshape(total, config.DIM)
    rows = [r for r in rows if r["rowid_"] < total]

    n = min(args.max_sample, max(1, int(len(rows) * args.sample_frac)))
    sample = random.Random(args.seed).sample(rows, n)
    print(f"collection={args.collection}  总块 {len(rows)}  抽样 {n} "
          f"({n/len(rows):.0%})  seed={args.seed}\n")
    problems = 0

    # ---------- 1. sparse 向量健康度 ----------
    print("[1] sparse 向量（hybrid 检索的 30% 权重靠它）")
    empty = degenerate = 0
    sizes = []
    for r in sample:
        sp = json.loads(r["sparse"]) if r["sparse"] else {}
        sizes.append(len(sp))
        if not sp:
            empty += 1
        elif len(sp) < 3:
            degenerate += 1
    sizes_arr = np.array(sizes)
    print(f"    非零维度 中位 {int(np.median(sizes_arr))}  最小 {sizes_arr.min()}  "
          f"最大 {sizes_arr.max()}")
    if empty:
        print(f"    ❌ {empty} 块 sparse 为空（这些块的词面检索完全失效）")
        problems += 1
    elif degenerate:
        print(f"    ⚠ {degenerate} 块 sparse 少于 3 维")
    else:
        print("    ok  全部非空")

    # ---------- 2. fp16 存储的量化损失 ----------
    print("\n[2] fp16 存储精度")
    mat = mm[[r["rowid_"] for r in sample]].astype(np.float32)
    norms = np.linalg.norm(mat, axis=1)
    # 归一化后存成 fp16 再读回，模长会有微小漂移；超过 1e-3 说明不只是量化误差
    drift = np.abs(norms - 1.0)
    print(f"    模长偏离 1.0：中位 {np.median(drift):.2e}  最大 {drift.max():.2e}")
    if drift.max() > 0.01:
        print("    ❌ 偏离过大，不像单纯的 fp16 量化误差")
        problems += 1
    else:
        print("    ok  在 fp16 量化误差范围内")

    # ---------- 3. 向量塌陷 ----------
    print("\n[3] 向量区分度（不同文本会不会得到几乎相同的向量）")
    unit = mat / np.maximum(norms[:, None], 1e-9)
    m = min(len(sample), 800)  # 全对全是 O(n^2)，取子集足够看分布
    sub_idx = list(range(m))
    sim = unit[sub_idx] @ unit[sub_idx].T
    np.fill_diagonal(sim, -1.0)
    nearest = sim.max(axis=1)
    texts = [" ".join(sample[i]["text"].split()) for i in sub_idx]
    # 向量几乎相同但文本不同 = 真塌陷；文本也相同就只是仓库里有重复代码
    collapse = []
    for i in range(m):
        j = int(sim[i].argmax())
        if nearest[i] > 0.995 and texts[i] != texts[j]:
            collapse.append((sample[sub_idx[i]]["uid"], sample[sub_idx[j]]["uid"], nearest[i]))
    print(f"    最近邻余弦 中位 {np.median(nearest):.4f}  95分位 "
          f"{np.percentile(nearest, 95):.4f}  最大 {nearest.max():.4f}")
    if collapse:
        print(f"    ⚠ {len(collapse)} 对：文本不同但向量余弦 >0.995")
        for a, b, s in collapse[:4]:
            print(f"        {s:.4f}  {a.split('::')[-1][:52]}")
            print(f"                {b.split('::')[-1][:52]}")
    else:
        print("    ok  无塌陷")

    # ---------- 4. 上下文前缀的主导度 ----------
    print("\n[4] 上下文前缀主导度（同文件不同块会不会被前缀拉成一坨）")
    by_doc = defaultdict(list)
    for i, r in enumerate(sample):
        by_doc[r["doc_id"]].append(i)
    intra = []
    for idxs in by_doc.values():
        if len(idxs) < 2:
            continue
        v = unit[idxs]
        s = v @ v.T
        np.fill_diagonal(s, np.nan)
        intra.append(np.nanmean(s))
    # 跨文件基线：随机配对的平均相似度
    rng = random.Random(args.seed)
    pairs = [(rng.randrange(len(sample)), rng.randrange(len(sample))) for _ in range(3000)]
    inter = [
        float(unit[a] @ unit[b])
        for a, b in pairs
        if sample[a]["doc_id"] != sample[b]["doc_id"]
    ]
    if intra and inter:
        mi, me = float(np.mean(intra)), float(np.mean(inter))
        print(f"    同文件块间平均余弦 {mi:.4f}（{len(intra)} 个文件）")
        print(f"    跨文件块间平均余弦 {me:.4f}")
        print(f"    区分度差值 {mi - me:+.4f}")
        # 同文件相似度高是正常的（本来就相关），但高到接近 1 就说明
        # 前缀盖过了正文，块与块之间没法区分了
        if mi > 0.95:
            print("    ❌ 同文件块间过于相似，前缀盖过正文，块级定位会失效")
            problems += 1
        else:
            print("    ok  同文件块之间仍有区分度")

    # ---------- 5. 短正文块：前缀占比 ----------
    print("\n[5] 正文过短的块（前缀相对占比高，最容易被前缀带偏）")
    short = [r for r in sample if len(r["text"].strip()) < 120]
    ratios = []
    for r in short:
        et = embed_text_of(r)
        body = len(r["text"].strip())
        ratios.append(body / max(1, len(et)))
    if short:
        print(f"    {len(short)} 块（占抽样 {len(short)/n:.1%}），"
              f"正文/整体 中位 {np.median(ratios):.2f}")
        if np.median(ratios) < 0.3:
            print("    ⚠ 这些块里前缀占了七成以上，语义主要来自路径而非代码")
    else:
        print("    ok  无过短块")

    print(f"\n{'发现 ' + str(problems) + ' 类问题' if problems else '全部检查通过'}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
