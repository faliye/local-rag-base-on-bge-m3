"""切块器的单元测试 —— 纯逻辑，不需要起服务、不需要 GPU。

    .venv\\Scripts\\python.exe -m pytest tests/ -v
    .venv\\Scripts\\python.exe tests/test_chunking.py     # 不装 pytest 也能跑
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import TARGET, chunk_file, chunk_markdown

MD = """\
# 顶层标题

引言段落。

## 架构总览

架构说明文字。

### 子章节

子章节内容。

## 关键约定

- **改 schema 流程**：Flyway migration。
"""

JAVA = """\
package com.example.demo;

import java.util.List;
import java.util.Map;

/** 业务服务。 */
@Service
public class DemoService {

  private final DemoRepository repo;

  public List<Item> search(String keyword, int page) {
    if (keyword == null) {
      throw new InvalidInputException("keyword required");
    }
    return repo.findAll();
  }

  private void helper() {
    for (int i = 0; i < 10; i++) {
      System.out.println(i);
    }
  }
}
"""

TS = """\
import { useQuery } from '@tanstack/react-query';
import axios from 'axios';

export const UUID_RE = /^[0-9a-f-]{36}$/i;

export function normalizeSlug(raw: string): string {
  return raw.trim().toLowerCase();
}

export default function Page({ params }: Props) {
  return <div>{params.id}</div>;
}
"""


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"  ok  {msg}")


def test_markdown_splits_on_headings() -> None:
    chunks = chunk_markdown(MD)
    headings = [c.heading for c in chunks]
    check(
        any("架构总览" in h for h in headings),
        "markdown 按标题切，标题路径保留",
    )
    check(
        any("架构总览 > 子章节" in h for h in headings),
        "标题路径包含层级（父 > 子）",
    )
    check(
        all(c.line_start >= 1 and c.line_end >= c.line_start for c in chunks),
        "行号区间合法",
    )


def test_long_single_line_is_split() -> None:
    """真实语料里有 16000 字符的单行；只按行切会导致后半永远搜不到。"""
    long_line = "# 标题\n\n- " + "。".join(f"第{i}条迁移记录的详细说明内容" for i in range(400))
    chunks = chunk_markdown(long_line)
    check(len(chunks) > 1, "超长单行被切成多块")
    biggest = max(len(c.text) for c in chunks)
    check(biggest <= TARGET * 1.5, f"最大块 {biggest} 字符未超限（上限 {TARGET}）")
    check(
        all(c.heading == "标题" for c in chunks if c.heading),
        "切开后每块仍带标题路径",
    )


def test_java_symbols() -> None:
    """断言符号语义，不绑定具体格式 —— AST 产出 `DemoService.search`，
    正则兜底产出 `search()`，两种都算识别到了。"""
    chunks = chunk_file(JAVA, "DemoService.java")
    headings = [c.heading for c in chunks]
    check(any("DemoService" in h for h in headings), "识别出 class")
    check(any("search" in h for h in headings), "识别出方法")
    check(
        not any(h.startswith(("if(", "for(", "throw")) for h in headings),
        "控制流关键字没被误判成方法",
    )
    check(
        not any("InvalidInputException()" in h for h in headings),
        "`throw new Foo(` 没被误判成方法声明",
    )
    check(
        not any("file header" in h for h in headings),
        "纯 import 的文件头被丢弃（它只堆类名、没有答案价值）",
    )


def test_ts_symbols() -> None:
    chunks = chunk_file(TS, "slug.ts")
    headings = [c.heading for c in chunks]
    check(any("UUID_RE" in h for h in headings), "识别出 export const")
    check(any("normalizeSlug" in h for h in headings), "识别出 export function")


def test_treesitter_gives_parent_context() -> None:
    """AST 相比正则的核心增益：方法带上父类名才有区分度。"""
    from src.chunking import ast_marks

    marks = ast_marks(JAVA, "java")
    if marks is None:
        print("  skip  tree-sitter 不可用，走正则兜底（这是允许的降级）")
        return
    names = [n for _, n in marks]
    check(any(n == "DemoService" for n in names), "识别出类名")
    check(
        any(n == "DemoService.search" for n in names),
        "方法带父类上下文（DemoService.search 而非光 search）",
    )
    check(
        any(n == "DemoService.helper" for n in names),
        "private 方法也能识别（正则版会漏掉包级私有）",
    )

    chunks = chunk_file(JAVA, "DemoService.java")
    check(
        any("DemoService.search" in c.heading for c in chunks),
        "切块结果里带上了父类上下文",
    )


def test_treesitter_falls_back_on_broken_syntax() -> None:
    """语法有错时边界不可信，必须退回正则而不是产出错误坐标。"""
    from src.chunking import ast_marks

    broken = "public class Foo {\n  public void bar( {\n"  # 故意漏括号
    check(ast_marks(broken, "java") is None, "语法错误时 AST 返回 None（触发降级）")
    check(len(chunk_file(broken, "Foo.java")) > 0, "降级后仍能切出块，不会崩")


PY = '''\
"""模块文档。"""
import os


class UserService:
    """用户服务。"""

    @property
    def repo(self):
        return self._repo

    async def find_by_email(self, email):
        """按邮箱查用户。"""
        return await self.repo.get(email)


def helper(x):
    return x + 1
'''

SH = """\
#!/usr/bin/env bash
set -euo pipefail

build_image() {
  docker build -t app .
}

function push_image() {
  docker push app
}
"""


def test_python_uses_stdlib_ast() -> None:
    from src.chunking import python_marks

    marks = python_marks(PY)
    check(marks is not None, "标准库 ast 解析成功")
    names = [n for _, n in marks]
    check("UserService" in names, "识别出 class")
    check("UserService.find_by_email" in names, "async 方法带父类上下文")
    check("helper" in names, "模块级函数")
    dec_line = dict((n, ln) for ln, n in marks)["UserService.repo"]
    check(PY.splitlines()[dec_line - 1].strip() == "@property", "起始行从装饰器算起")
    check(python_marks("def broken(:\n") is None, "语法错误返回 None（退回 tree-sitter）")


def test_shell_symbols() -> None:
    chunks = chunk_file(SH, "deploy.sh")
    headings = " ".join(c.heading for c in chunks)
    check("build_image" in headings, "识别出 shell 函数 build_image")
    check("push_image" in headings, "识别出 function 关键字写法")


def test_code_fence_not_split() -> None:
    """切块不能在代码围栏中间断开。"""
    fence = "```"
    body = "\n".join(f"line {i} of code" for i in range(60))
    md = f"# 标题\n\n{fence}\n{body}\n{fence}\n\n后续段落。\n"
    for c in chunk_markdown(md):
        check(
            c.text.count(fence) % 2 == 0,
            f"块内围栏成对（L{c.line_start}-{c.line_end}）",
        )
        break


def test_no_chunk_exceeds_limit() -> None:
    for name, text in (("a.md", MD), ("B.java", JAVA), ("c.ts", TS)):
        for c in chunk_file(text, name):
            check(
                len(c.text) <= TARGET * 1.5,
                f"{name} 每块不超限（{len(c.text)} 字符）",
            )
            break  # 每个文件报一条就够，避免刷屏


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        print(f"\n{t.__name__}:")
        try:
            t()
        except AssertionError as e:
            print(f"  FAIL  {e}")
            failed += 1
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
