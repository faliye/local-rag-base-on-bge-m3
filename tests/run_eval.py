"""检索质量评测：跑金标集，算 hit@1 / hit@3 / MRR。

    python tests/run_eval.py                      # 全部
    python tests/run_eval.py --collection X       # 只跑一个
    python tests/run_eval.py --no-hybrid          # 关掉稀疏融合做对比
    python tests/run_eval.py --json out.json      # 存基线，改切块前后对比

改切块策略、调 sparse_weight、加 rerank —— 任何影响检索的改动，
都应该先跑一遍这个，用分数说话，别凭感觉。
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = Path(__file__).resolve().parent / "eval_cases.json"
TOP_K = 5

# Windows 控制台默认 GBK，输出符号会 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def search(
    url: str,
    collection: str,
    q: str,
    prefix: str | None,
    hybrid: bool,
    sparse_weight: float = 0.3,
    rerank: bool = False,
    head_weight: float | None = None,
    path_weight: float | None = None,
) -> dict:
    body = {
        "collection": collection,
        "query": q,
        "top_k": TOP_K,
        "hybrid": hybrid,
        "sparse_weight": sparse_weight,
        "rerank": rerank,
    }
    if head_weight is not None:
        body["head_weight"] = head_weight
    if path_weight is not None:
        body["path_weight"] = path_weight
    if prefix:
        body["doc_id_prefix"] = prefix
    req = urllib.request.Request(
        f"{url}/search", data=json.dumps(body).encode(), method="POST"
    )
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def rank_of_hit(hits: list[dict], expect: list[str]) -> int | None:
    """第几位命中期望文件（1-based），没命中返回 None。"""
    for i, h in enumerate(hits, 1):
        if any(e.lower() in h["doc_id"].lower() for e in expect):
            return i
    return None


def score_all(
    url: str,
    data: dict,
    collections: list[str],
    hybrid: bool,
    sw: float,
    hw: float | None = None,
    pw: float | None = None,
) -> dict:
    """跑一遍全部用例，返回汇总指标。"""
    hit1 = hit3 = 0
    mrr = 0.0
    n = 0
    per_col = {}
    for col in collections:
        c_hit1 = c_hit3 = 0
        c_mrr = 0.0
        for case in data[col]:
            r = search(
                url, col, case["q"], case.get("prefix"), hybrid, sw,
                head_weight=hw, path_weight=pw,
            )
            rank = rank_of_hit(r["hits"], case["expect"])
            c_hit1 += rank == 1
            c_hit3 += bool(rank and rank <= 3)
            c_mrr += 1 / rank if rank else 0
        k = len(data[col])
        per_col[col] = {"hit@1": c_hit1 / k, "hit@3": c_hit3 / k, "mrr": c_mrr / k}
        hit1 += c_hit1
        hit3 += c_hit3
        mrr += c_mrr
        n += k
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "mrr": mrr / n, "per_col": per_col}


def sweep(args) -> int:
    """扫描稀疏权重。纯查询时参数，秒级出结果，不用重新索引。"""
    data = json.loads(CASES.read_text(encoding="utf-8"))
    collections = (
        [args.collection] if args.collection else [k for k in data if not k.startswith("_")]
    )
    weights = [float(x) for x in args.sweep.split(",")]

    print(f"{'sparse_weight':>14} {'hit@1':>8} {'hit@3':>8} {'MRR':>8}   首个集合 hit@1")
    print("-" * 60)
    best = None
    for w in weights:
        hybrid = w > 0
        s = score_all(args.url, data, collections, hybrid, w)
        src = s["per_col"][collections[0]]["hit@1"]
        tag = " (纯稠密)" if w == 0 else ""
        print(
            f"{w:>14.2f} {s['hit@1']:>8.1%} {s['hit@3']:>8.1%} {s['mrr']:>8.3f}   {src:>6.1%}{tag}"
        )
        if best is None or s["mrr"] > best[1]["mrr"]:
            best = (w, s)
    print(f"\n最佳: sparse_weight={best[0]}  MRR {best[1]['mrr']:.3f}")
    return 0


def sweep_rerank(args) -> int:
    """扫描轻量重排的两个权重。零模型、不需要重新索引，所以能网格搜。"""
    data = json.loads(CASES.read_text(encoding="utf-8"))
    collections = (
        [args.collection] if args.collection else [k for k in data if not k.startswith("_")]
    )
    grid_h = [0.0, 0.05, 0.10, 0.15, 0.25]
    grid_p = [0.0, 0.05, 0.10, 0.20]

    print(f"稀疏权重固定 {args.sparse_weight}；单元格 = 首个集合 hit@1 / 总 MRR\n")
    print("        " + "".join(f"path={p:<10.2f}" for p in grid_p))
    best = None
    for h in grid_h:
        row = f"head={h:<4.2f}"
        for p in grid_p:
            s = score_all(args.url, data, collections, True, args.sparse_weight, h, p)
            src = s["per_col"][collections[0]]["hit@1"]
            row += f"  {src:>5.0%}/{s['mrr']:.3f}"
            if best is None or s["mrr"] > best[2]["mrr"]:
                best = (h, p, s)
        print(row)

    h, p, s = best
    print(f"\n最佳: head_weight={h} path_weight={p}")
    print(f"  首个集合 hit@1 {s['per_col'][collections[0]]['hit@1']:.1%}"
          f"  总 hit@1 {s['hit@1']:.1%}  总 MRR {s['mrr']:.3f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11555")
    ap.add_argument("--collection", help="只评测指定 collection")
    ap.add_argument("--no-hybrid", action="store_true", help="关闭稀疏融合")
    ap.add_argument("--json", help="把结果写到文件，用于前后对比")
    ap.add_argument("--quiet", action="store_true", help="只打汇总")
    ap.add_argument("--sparse-weight", type=float, default=0.3)
    ap.add_argument("--rerank", action="store_true", help="开启交叉编码器精排")
    ap.add_argument("--head-weight", type=float, default=None)
    ap.add_argument("--path-weight", type=float, default=None)
    ap.add_argument(
        "--sweep-rerank", action="store_true", help="网格搜轻量重排的两个权重"
    )
    ap.add_argument(
        "--sweep",
        help="扫描稀疏权重，如 0,0.15,0.3,0.5 —— 查询时参数，不需要重新索引",
    )
    args = ap.parse_args()

    if args.sweep:
        return sweep(args)
    if args.sweep_rerank:
        return sweep_rerank(args)

    data = json.loads(CASES.read_text(encoding="utf-8"))
    collections = (
        [args.collection] if args.collection else [k for k in data if not k.startswith("_")]
    )

    report: dict = {"hybrid": not args.no_hybrid, "collections": {}}
    total_hit1 = total_hit3 = total_mrr = total_n = 0

    for col in collections:
        cases = data[col]
        hit1 = hit3 = 0
        mrr = 0.0
        rows = []
        for c in cases:
            try:
                r = search(
                    args.url, col, c["q"], c.get("prefix"),
                    not args.no_hybrid, args.sparse_weight, args.rerank,
                    args.head_weight, args.path_weight,
                )
            except Exception as e:  # noqa: BLE001
                print(f"  请求失败 {c['q']}: {e}")
                rows.append({"q": c["q"], "rank": None, "error": str(e)})
                continue
            rank = rank_of_hit(r["hits"], c["expect"])
            if rank == 1:
                hit1 += 1
            if rank and rank <= 3:
                hit3 += 1
            if rank:
                mrr += 1 / rank
            rows.append(
                {
                    "q": c["q"],
                    "rank": rank,
                    "top1": r["hits"][0]["doc_id"] if r["hits"] else None,
                    "score": r["hits"][0]["score"] if r["hits"] else None,
                }
            )
            if not args.quiet:
                mark = "✅" if rank == 1 else ("○" if rank and rank <= 3 else "❌")
                pos = f"#{rank}" if rank else "未命中"
                top = r["hits"][0]["location"] if r["hits"] else "-"
                print(f"  {mark} {pos:<6} {c['q']:<28} → {top}")

        n = len(cases)
        report["collections"][col] = {
            "n": n,
            "hit@1": round(hit1 / n, 3),
            "hit@3": round(hit3 / n, 3),
            "mrr": round(mrr / n, 3),
            "cases": rows,
        }
        print(
            f"\n{col}: hit@1 {hit1}/{n} ({hit1/n:.0%})  "
            f"hit@3 {hit3}/{n} ({hit3/n:.0%})  MRR {mrr/n:.3f}\n"
        )
        total_hit1 += hit1
        total_hit3 += hit3
        total_mrr += mrr
        total_n += n

    if total_n:
        print(
            f"总计: hit@1 {total_hit1}/{total_n} ({total_hit1/total_n:.0%})  "
            f"hit@3 {total_hit3}/{total_n} ({total_hit3/total_n:.0%})  "
            f"MRR {total_mrr/total_n:.3f}"
        )
        report["overall"] = {
            "n": total_n,
            "hit@1": round(total_hit1 / total_n, 3),
            "hit@3": round(total_hit3 / total_n, 3),
            "mrr": round(total_mrr / total_n, 3),
        }

    if args.json:
        Path(args.json).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
