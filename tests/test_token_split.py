"""token 二次切分的行号必须**精确**，不能是估算。

坐标是这套系统的核心承诺：agent 拿 `文件:行号` 去读原文。行号错了，
向量再健康也没用 —— 它会读到别的地方去。

    python tests/test_token_split.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.indexer import _split_text_by_tokens


def fake_tokens(s: str) -> int:
    """每 4 个字符算 1 token，够用来验证切分逻辑，不必加载真模型。"""
    return max(1, len(s) // 4)


def check(cond: bool, msg: str) -> bool:
    print(f"  {'ok  ' if cond else 'FAIL'}  {msg}")
    return cond


def main() -> int:
    passed = failed = 0

    def rec(ok: bool) -> None:
        nonlocal passed, failed
        passed += ok
        failed += not ok

    print("\n[行号精确性]")
    lines = [f"line {i:02d} " + "x" * 30 for i in range(20)]
    text = "\n".join(lines)
    pieces = _split_text_by_tokens(text, fake_tokens, budget=30, first_line=100)

    rec(check(len(pieces) > 1, f"超预算文本被切成 {len(pieces)} 段"))
    rec(check(pieces[0][1] == 100, "第一段起始行 = 传入的 first_line"))
    rec(check(pieces[-1][2] == 119, "最后一段结束行 = first_line + 行数 - 1"))

    # 逐段回原文核对：段内容必须真的出现在它声称的行范围里
    all_match = True
    for body, lo, hi in pieces:
        span = "\n".join(lines[lo - 100 : hi - 100 + 1])
        if body.replace("\n", "") not in span.replace("\n", ""):
            all_match = False
            print(f"      对不上: L{lo}-{hi}  {body[:40]!r}")
    rec(check(all_match, "每段内容都能在其声称的行范围内找到"))

    # 相邻段不能有缝也不能重叠
    contiguous = all(b[1] == a[2] + 1 for a, b in zip(pieces, pieces[1:]))
    rec(check(contiguous, "相邻段行号首尾相接，无缝隙无重叠"))

    print("\n[预算约束]")
    over = [p for p, _, _ in pieces if fake_tokens(p) > 30]
    rec(check(not over, f"所有段都在预算内（超限 {len(over)} 段）"))

    print("\n[单行超长]")
    one_line = "y" * 500
    pieces2 = _split_text_by_tokens(one_line, fake_tokens, budget=30, first_line=7)
    rec(check(len(pieces2) > 1, f"超长单行被切成 {len(pieces2)} 段"))
    rec(
        check(
            all(lo == hi == 7 for _, lo, hi in pieces2),
            "行内切分的各段行号都等于该行（行级坐标的固有精度，非估算）",
        )
    )
    rec(check("".join(p for p, _, _ in pieces2) == one_line, "行内切分不丢字符"))

    print("\n[边界情况]")
    rec(check(len(_split_text_by_tokens("short", fake_tokens, 100, 1)) == 1, "短文本不切"))
    rec(check(_split_text_by_tokens("", fake_tokens, 100, 5)[0][1] == 5, "空文本不崩"))

    print(f"\n{passed}/{passed + failed} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
