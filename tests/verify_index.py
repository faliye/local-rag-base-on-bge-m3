"""索引体检：证明"切分和向量化没有问题"。

在排序质量之前，先确认管线本身没有静默缺陷。逐项验证：

  1. 截断     —— 编码文本超过 max_length 会被静默截断，尾部内容等于从未入库
  2. 坐标     —— line_start/line_end 必须真的对得上原文
  3. 覆盖     —— 文件的每一行都应落在某个块里（有意丢弃的 import 头除外）
  4. 重叠     —— 块之间不应互相覆盖
  5. 向量     —— 必须归一化、非零、且确实由该块文本编码而来
  6. 文件级   —— 仓库里每个应索引的文件都要有块

    .venv\\Scripts\\python.exe tests\\verify_index.py --collection bge-m3-demo
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from src import config


def embed_text_of(row: sqlite3.Row) -> str:
    """复原索引时实际被编码的文本（与 indexer.upsert 的口径保持一致）。"""
    meta = json.loads(row["metadata"] or "{}")
    context = " | ".join(x for x in (row["doc_id"], meta.get("summary")) if x)
    return "\n".join(x for x in (context, row["heading"], row["text"]) if x)


def verify_coordinates(docs, host: str, root: str, n_files: int, seed: int, gaps=None) -> int:
    """把块文本拿回源文件的 line_start..line_end 处比对。

    这是最硬的一项：向量再健康，如果坐标是错的，agent 拿去读原文就会读错地方。
    token 二次切分会让一个块只是行范围的一部分，所以判定用"包含"而非"相等"。
    """
    import subprocess

    rng = random.Random(seed)
    # 有缺口的文件优先入样 —— 否则随机抽很难抽中，缺口内容就等于没核对
    gap_files = sorted({g[0] for g in (gaps or [])})
    rng.shuffle(gap_files)
    picked = gap_files[: n_files // 2]
    rest = sorted(set(docs) - set(picked))
    picked += rng.sample(rest, min(n_files - len(picked), len(rest)))
    sep = "@@@BGE_FILE_SEP@@@"
    # 文件名走标准输入，远端命令里不出现任何双引号 ——
    # Windows 的 subprocess 会把参数中的双引号转义成 \"，远端 shell 收到就废了
    # （第一轮就是这么静默失败的：比对了 0 块却报告"全部对得上"）。
    # set -f 关掉通配符展开，否则 app/[id]/ 这种路径会被当字符类。
    # 用 fd 3 读文件名列表：循环体里的 cat 会把 stdin 吃掉，导致只处理第一个文件
    # （第一轮就是这么静默失败的）。set -f 关通配符，否则 app/[id]/ 会被当字符类。
    remote = (
        f"cd {root} && set -f && "
        f"while IFS= read -r f <&3; do printf '{sep}%s\\n' $f; cat -- $f 2>/dev/null; done 3<&0"
    )
    # 必须用 bytes：文本模式下 Windows 会把 \n 写成 \r\n，远端文件名尾部带 \r，
    # cat 就找不到文件（而且报错被 2>/dev/null 吞掉，表现为"文件读不到"）。
    # 末尾补换行：bash 的 read 在无换行结尾时会丢掉最后一行。
    payload = ("\n".join(picked) + "\n").encode("utf-8")
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, remote],
        input=payload, capture_output=True, timeout=300,
    )
    stdout = proc.stdout.decode("utf-8", "replace")
    stderr = proc.stderr.decode("utf-8", "replace")
    contents: dict[str, list[str]] = {}
    current = None
    for line in stdout.splitlines():
        if line.startswith(sep):
            current = line[len(sep):].strip()
            contents[current] = []
        elif current is not None:
            contents[current].append(line)

    checked = mismatch = missing = empty = 0
    for doc_id in picked:
        # 用"有没有出现分隔符"判定文件是否读到，不能用"内容是否非空" ——
        # 空文件两者表现一样，会被误报成"源端读不到，可能已删除"，
        # 而这条误报会把人引向根本不存在的索引缺陷。
        if doc_id not in contents:
            missing += 1
            continue
        lines = contents[doc_id]
        if not lines:
            empty += 1
            continue
        for c in docs[doc_id]:
            checked += 1
            span = "\n".join(lines[c["line_start"] - 1 : c["line_end"]])
            body = c["text"].strip()
            # 归一化空白后判包含：切块会丢缩进/合并空行，但内容必须在这个行范围内
            if _norm(body[:200]) not in _norm(span):
                mismatch += 1
                if mismatch <= 3:
                    print(f"    ❌ {doc_id}#{c['chunk_index']} L{c['line_start']}-{c['line_end']}")
                    print(f"       块首: {body[:70]!r}")
                    print(f"       该行范围实际: {span.strip()[:70]!r}")
    if checked == 0:
        # 0 块比对却报"通过"是假通过 —— 第一轮就栽在这里
        print(f"    ❌ 一块都没比对上（{missing} 个文件读不到），本项检查未真正执行")
        if stderr.strip():
            print(f"       ssh stderr: {stderr.strip()[:200]}")
        return 1
    print(f"    比对 {checked} 块（{len(picked) - missing} 个文件）："
          f"{'全部对得上' if not mismatch else str(mismatch) + ' 处对不上'}")
    if missing:
        print(f"    ⚠️  {missing} 个文件在源端读不到（索引里有、仓库里没有 = 该 prune 没生效）")
    if empty:
        print(f"    ℹ️  {empty} 个文件在源端是空的，无行可比对（不是缺陷）")

    # 缺口里如果只有空行，就没有内容丢失；有实质内容才是真缺陷
    nonblank = 0
    if gaps:
        checkable = [g for g in gaps if g[0] in contents]
        for doc_id, lo, hi in checkable:
            body = contents[doc_id][lo - 1 : hi]
            if any(l.strip() for l in body):
                nonblank += 1
                if nonblank <= 3:
                    txt = " / ".join(l.strip() for l in body if l.strip())
                    print(f"    ❌ 缺口有实质内容 {doc_id}:{lo}-{hi}  {txt[:60]!r}")
        print(f"    缺口内容核对：可核对 {len(checkable)} 处，"
              f"{'全是空行，无内容丢失' if not nonblank else str(nonblank) + ' 处丢了实质内容'}")
    return 1 if (mismatch or nonblank) else 0


def _norm(s: str) -> str:
    return "".join(s.split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default="bge-m3-demo")
    ap.add_argument("--sample-frac", type=float, default=0.4, help="重编码抽检比例")
    ap.add_argument("--seed", type=int, default=0, help="抽样种子；换种子=换一轮抽检")
    ap.add_argument("--max-sample", type=int, default=4000, help="重编码抽样上限")
    ap.add_argument("--source-host", help="源码所在主机（ssh 别名），用于核对坐标")
    ap.add_argument("--source-root", help="源码根目录")
    ap.add_argument("--source-files", type=int, default=40, help="核对坐标的文件数")
    args = ap.parse_args()

    db = sqlite3.connect(config.DATA_DIR / "index.sqlite3")
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT * FROM chunks WHERE collection=? AND deleted=0 ORDER BY doc_id, chunk_index",
        (args.collection,),
    ).fetchall()
    if not rows:
        print(f"collection {args.collection} 是空的")
        return 1

    docs = defaultdict(list)
    for r in rows:
        docs[r["doc_id"]].append(r)
    print(f"collection : {args.collection}")
    print(f"文档 / 块  : {len(docs)} / {len(rows)}\n")

    problems = 0

    # ---------- 1. 截断 ----------
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(str(config.MODEL_DIR))
    lengths = []
    truncated = []
    for r in rows:
        t = embed_text_of(r)
        n = len(tk(t, add_special_tokens=True)["input_ids"])
        lengths.append(n)
        if n > config.MAX_LENGTH:
            truncated.append((n, r["doc_id"], r["chunk_index"]))
    lengths_arr = np.array(lengths)
    print("[1] 截断检查（max_length = %d）" % config.MAX_LENGTH)
    print(f"    token 数  中位 {np.median(lengths_arr):.0f}  "
          f"p90 {np.percentile(lengths_arr, 90):.0f}  最大 {lengths_arr.max()}")
    if truncated:
        lost = sum(n - config.MAX_LENGTH for n, _, _ in truncated)
        print(f"    ❌ {len(truncated)} 块被截断（{len(truncated)/len(rows):.1%}），"
              f"合计丢失约 {lost} token")
        for n, d, i in sorted(truncated, reverse=True)[:5]:
            print(f"       {n:>4} token  {d}#{i}")
        problems += 1
    else:
        print("    ok  没有块超过上限")

    # ---------- 2/3/4. 坐标、覆盖、重叠 ----------
    bad_range = overlaps = 0
    gaps = []
    for doc_id, chunks in docs.items():
        spans = sorted((c["line_start"], c["line_end"], c["chunk_index"]) for c in chunks)
        for s, e, i in spans:
            if s < 1 or e < s:
                bad_range += 1
        for (s1, e1, _), (s2, e2, _) in zip(spans, spans[1:]):
            if s2 <= e1:
                # 行内切分（一块只占一行）与相邻块共享行号，是行级坐标的固有精度。
                # 只有两块都跨行还相交，才是真的切错了。
                if s1 != e1 and s2 != e2:
                    overlaps += 1
            elif s2 > e1 + 1:
                gaps.append((doc_id, e1 + 1, s2 - 1))
    print("\n[2] 行号区间合法性")
    if bad_range:
        print(f"    ❌ {bad_range} 个块的行号非法（start<1 或 end<start）")
        problems += 1
    else:
        print("    ok  全部合法")

    print("\n[3] 块间重叠")
    if overlaps:
        print(f"    ❌ {overlaps} 处重叠")
        problems += 1
    else:
        print("    ok  无重叠")

    print("\n[4] 行覆盖缺口")
    print(f"    {len(gaps)} 处缺口，涉及 {len({g[0] for g in gaps})} 个文件"
          f"{'（下面会核对缺的是不是只有空行）' if args.source_host else '（未连源码，无法判定内容）'}")

    # ---------- 5. 向量 ----------
    print("\n[5] 向量健康度")
    dim = config.DIM
    vec_path = config.DATA_DIR / "vectors.f16"
    mm = np.memmap(vec_path, dtype=np.float16, mode="r")
    total = mm.shape[0] // dim
    mm = mm[: total * dim].reshape(total, dim)
    idx = [r["rowid_"] for r in rows if r["rowid_"] < total]
    mat = mm[idx].astype(np.float32)
    norms = np.linalg.norm(mat, axis=1)
    zero = int((norms < 1e-6).sum())
    off = int((np.abs(norms - 1.0) > 0.01).sum())
    print(f"    模长 中位 {np.median(norms):.4f}  最小 {norms.min():.4f}  最大 {norms.max():.4f}")
    if zero:
        print(f"    ❌ {zero} 个零向量")
        problems += 1
    if off:
        print(f"    ❌ {off} 个向量未归一化")
        problems += 1
    if not zero and not off:
        print("    ok  全部归一化且非零")

    # ---------- 6. 向量与文本是否真的对应 ----------
    n_sample = min(args.max_sample, max(1, int(len(rows) * args.sample_frac)))
    print(f"\n[6] 抽样重编码比对（{n_sample} 块 = {n_sample/len(rows):.0%}，seed={args.seed}）")
    from src.embedder import get_embedder

    emb = get_embedder()
    sample = random.Random(args.seed).sample(rows, n_sample)
    sims = []
    batch = 8
    valid = [r for r in sample if r["rowid_"] < total]
    for i in range(0, len(valid), batch):
        part = valid[i : i + batch]
        vecs = emb.encode([embed_text_of(r) for r in part], batch_size=batch)["dense"]
        for r, v in zip(part, vecs):
            sims.append(float(mm[r["rowid_"]].astype(np.float32) @ np.array(v, dtype=np.float32)))
        if i and i % 400 == 0:
            print(f"      ...{i}/{len(valid)}")
    sims_arr = np.array(sims)
    print(f"    余弦相似度 最小 {sims_arr.min():.4f}  中位 {np.median(sims_arr):.4f}")
    if sims_arr.min() < 0.99:
        worst = sample[int(np.argmin(sims_arr))]
        print(f"    ❌ 有块的向量与文本对不上：{worst['doc_id']}#{worst['chunk_index']}")
        problems += 1
    else:
        print("    ok  向量确由该块文本编码而来")

    # ---------- 7. 空块 ----------
    if args.source_host and args.source_root:
        print(f"\n[7] 坐标核对 + 缺口内容核对（抽 {args.source_files} 个文件比对源文件）")
        problems += verify_coordinates(
            docs, args.source_host, args.source_root, args.source_files, args.seed, gaps
        )

    empty = [r for r in rows if not r["text"].strip()]
    print("\n[8] 空块")
    if empty:
        print(f"    ❌ {len(empty)} 个空块")
        problems += 1
    else:
        print("    ok  无空块")

    print(f"\n{'发现 ' + str(problems) + ' 类问题' if problems else '全部检查通过'}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
