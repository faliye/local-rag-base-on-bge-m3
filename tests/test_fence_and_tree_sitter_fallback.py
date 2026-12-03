"""`~~~` 围栏里的 `#` 注释不是标题（B11）；tree-sitter 加载失败打一行日志再退回正则（B12）。

    .venv\\Scripts\\python.exe -m pytest tests/test_fence_and_tree_sitter_fallback.py -v
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import chunking
from src.chunking import chunk_file, chunk_markdown

TILDE_FENCE_MD = """\
# 安装

先看要求。

~~~bash
# 先装依赖
pip install -r requirements.txt
~~~

## 启动

```
~~~ 反引号围栏里的波浪线不关围栏
# 也不是标题
```

最后一段。
"""


def test_tilde_fence_comment_is_not_a_heading() -> None:
    headings = [c.heading for c in chunk_markdown(TILDE_FENCE_MD)]
    assert headings == ["安装", "安装 > 启动"], headings


JAVA = """\
package com.example;

/** 服务说明。 */
public class Demo {
    public int value() {
        return 1;
    }
}
"""


def test_tree_sitter_load_failure_is_logged_and_falls_back(monkeypatch, caplog) -> None:
    # 让 `import tree_sitter_java` 失败：缺包时就是这个样子
    monkeypatch.setitem(sys.modules, "tree_sitter_java", None)
    monkeypatch.setattr(chunking, "_TS_CACHE", {})
    with caplog.at_level(logging.WARNING, logger="src.chunking"):
        chunks = chunk_file(JAVA, "src/Demo.java")
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
    assert ".java" in warnings[0].getMessage()
    assert any("Demo" in c.heading for c in chunks)


def test_rust_load_failure_is_logged_and_uses_rust_regex(monkeypatch, caplog) -> None:
    monkeypatch.setitem(sys.modules, "tree_sitter_rust", None)
    monkeypatch.setattr(chunking, "_TS_CACHE", {})
    text = "/// 加一\npub fn add_one(x: u32) -> u32 {\n    x + 1\n}\n"
    with caplog.at_level(logging.WARNING, logger="src.chunking"):
        chunks = chunk_file(text, "src/lib.rs")
    assert any(".rs" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert [c.heading for c in chunks] == ["add_one"]
    assert chunks[0].line_start == 1
