"""文件级摘要：Rust 的文档注释形态、要跳过的序言行，与 B4 的三种让摘要变空的写法。

    .venv\\Scripts\\python.exe -m pytest tests/test_file_summary_forms.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import file_summary

CASES = {
    "inner_line_doc": ("lib.rs", "//! 校验和：CRC-32C\n//! 两条路\n\nuse std::fmt;\n", "校验和：CRC-32C 两条路"),
    "outer_line_doc": ("lib.rs", "/// 一个分配器\npub struct Allocator;\n", "一个分配器"),
    "inner_block_doc": ("lib.rs", "/*! 块式的模块说明 */\n\nfn main() {}\n", "块式的模块说明"),
    "outer_block_doc": ("lib.rs", "/** 块式的条目说明 */\npub fn f() {}\n", "块式的条目说明"),
    "shebang_and_inner_attribute": (
        "main.rs",
        "#!/usr/bin/env run-cargo-script\n#![allow(dead_code)]\n//! 启动入口\nfn main() {}\n",
        "启动入口",
    ),
    "outer_attribute_before_doc": ("lib.rs", "#[cfg(test)]\n//! 测试用的说明\nmod tests {}\n", "测试用的说明"),
    "multi_line_inner_attribute": (
        "lib.rs",
        "#![allow(\n    dead_code,\n    unused_imports,\n)]\n//! 多行属性之后的说明\n",
        "多行属性之后的说明",
    ),
    "mod_declarations": ("lib.rs", "mod alpha;\nmod beta;\n//! 模块声明之后的说明\n", "模块声明之后的说明"),
    "pub_mod_declarations": ("lib.rs", "pub mod alpha;\npub(crate) mod beta;\n//! 公开模块之后的说明\n", "公开模块之后的说明"),
    "extern_crate": ("lib.rs", "extern crate alloc;\n//! extern crate 之后的说明\n", "extern crate 之后的说明"),
    "use_lines": ("lib.rs", "use std::fmt;\nuse crate::{\n    a,\n    b,\n};\n//! use 之后的说明\n", "use 之后的说明"),
    "pub_use_lines": ("lib.rs", "pub use self::x::*;\npub use self::y::Z;\n//! 再导出之后的说明\n", "再导出之后的说明"),
    "use_client_directive": (
        "LoginForm.tsx",
        '"use client";\n\n// 用户登录表单组件\nexport function LoginForm() {}\n',
        "用户登录表单组件",
    ),
    "byte_order_mark": ("Login.tsx", "\ufeff// 用户登录表单组件\nexport function LoginForm() {}\n", "用户登录表单组件"),
    "imports_over_sixty_lines": (
        "Big.java",
        "package a.b;\n\n"
        + "".join(f"import a.b.C{i};\n" for i in range(80))
        + "\n/** 大量导入之后的类说明 */\npublic class Big {}\n",
        "大量导入之后的类说明",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_file_summary_form(case: str) -> None:
    path, text, expected = CASES[case]
    assert file_summary(text, path) == expected


def test_summary_still_stops_at_code() -> None:
    assert file_summary("fn main() {}\n//! 不是文件头的说明\n", "main.rs") == ""
    assert file_summary("//! 头\nfn main() {}\n//! 尾\n", "main.rs") == "头"
