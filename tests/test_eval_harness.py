"""评测器自检 —— 评测工具本身出错，比没有评测更危险。

首版金标集的期望值过宽（一个类名前缀能匹配十几个文件，命中一个 DTO 也算对），
分数因此虚高，还可能扭曲不同配置之间的排序。这个文件用来防止同类错误复发。

    python tests/test_eval_harness.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace") if hasattr(
    sys.stdout, "reconfigure"
) else None

from run_eval import rank_of_hit

CASES = Path(__file__).resolve().parent / "eval_cases.json"


def check(cond: bool, msg: str) -> bool:
    print(f"  {'ok  ' if cond else 'FAIL'}  {msg}")
    return cond


def hits(*doc_ids: str) -> list[dict]:
    return [{"doc_id": d} for d in doc_ids]


def main() -> int:
    passed = failed = 0

    def rec(ok: bool) -> None:
        nonlocal passed, failed
        passed += ok
        failed += not ok

    print("\n[排名计算]")
    rec(check(rank_of_hit(hits("a/Foo.java", "b/Bar.java"), ["Foo"]) == 1, "第一位命中返回 1"))
    rec(check(rank_of_hit(hits("a/Foo.java", "b/Bar.java"), ["Bar"]) == 2, "第二位命中返回 2"))
    rec(check(rank_of_hit(hits("a/Foo.java"), ["Baz"]) is None, "没命中返回 None"))
    rec(check(rank_of_hit([], ["Foo"]) is None, "空结果返回 None"))
    rec(
        check(
            rank_of_hit(hits("a/FOO.java"), ["foo"]) == 1,
            "大小写不敏感（doc_id 与期望值大小写可以不同）",
        )
    )
    rec(
        check(
            rank_of_hit(hits("x/Bar.java", "y/Foo.java"), ["Nope", "Foo"]) == 2,
            "多个期望值取任一命中",
        )
    )

    print("\n[金标集健全性]")
    data = json.loads(CASES.read_text(encoding="utf-8"))
    cols = [k for k in data if not k.startswith("_")]
    rec(check(bool(cols), "至少有一个 collection"))

    seen_q: set[str] = set()
    ok_shape = ok_unique = ok_specific = True
    for col in cols:
        for c in data[col]:
            if not c.get("q") or not c.get("expect"):
                ok_shape = False
            if c["q"] in seen_q:
                ok_unique = False
            seen_q.add(c["q"])
            # 期望值太短会匹配到一大片文件，制造假阳性
            for e in c["expect"]:
                if len(e) < 5:
                    ok_specific = False
                    print(f"      期望值过短: {e!r}  ({c['q']})")
    rec(check(ok_shape, "每条用例都有 q 和 expect"))
    rec(check(ok_unique, "没有重复的查询"))
    rec(check(ok_specific, "期望值足够具体（>=5 字符，避免匹配一大片文件）"))

    print(f"\n{passed}/{passed + failed} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
