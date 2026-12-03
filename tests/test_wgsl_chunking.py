"""WGSL 按 `fn`、`struct` 切，标题是名字。

    .venv\\Scripts\\python.exe -m pytest tests/test_wgsl_chunking.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import chunking
from src.chunking import chunk_file

WGSL = """\
// 逐块校验和的着色器

struct Params {
    block_count: u32,
    block_bytes: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> blocks: array<u32>;
@group(0) @binding(2) var<storage, read_write> sums: array<u32>;

/// 一个块的和，按 u32 逐个加
fn block_sum(index: u32) -> u32 {
    var total: u32 = 0u;
    let words = params.block_bytes / 4u;
    for (var i: u32 = 0u; i < words; i = i + 1u) {
        total = total + blocks[index * words + i];
    }
    return total;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.block_count) {
        return;
    }
    sums[id.x] = block_sum(id.x);
}
"""


def _heading_of(names: list[str]) -> str:
    heading = ""
    for name in names:
        heading = chunking._join_headings(heading, name)
    return heading


def test_wgsl_splits_on_fn_and_struct_with_names() -> None:
    lines = WGSL.split("\n")[:-1]
    assert chunking.wgsl_marks(WGSL) == [
        (lines.index("struct Params {") + 1, "Params"),
        (lines.index("fn block_sum(index: u32) -> u32 {") + 1, "block_sum"),
        (lines.index("fn main(@builtin(global_invocation_id) id: vec3<u32>) {") + 1, "main"),
    ]
    # 块起点往上吃进 `///` 注释与 `@` 属性
    starts = [(chunking._climb_decorations(lines, ln), nm) for ln, nm in chunking.wgsl_marks(WGSL)]
    assert starts == [
        (lines.index("struct Params {") + 1, "Params"),
        (lines.index("/// 一个块的和，按 u32 逐个加") + 1, "block_sum"),
        (lines.index("@compute @workgroup_size(64)") + 1, "main"),
    ]
    # 放大成 20 份，块要切开又要合并：每块正文是原文那几行，标题是起点所在条目加块里各条目的名字
    text = WGSL * 20
    all_lines = text.split("\n")[:-1]
    marks = sorted((chunking._climb_decorations(all_lines, ln), nm) for ln, nm in chunking.wgsl_marks(text))
    chunks = chunk_file(text, "shaders/block_sum.wgsl")
    assert len(chunks) > 1
    for c in chunks:
        assert c.text == "\n".join(all_lines[c.line_start - 1 : c.line_end])
        owner = [nm for ln, nm in marks if ln <= c.line_start]
        inside = [nm for ln, nm in marks if c.line_start < ln <= c.line_end]
        assert c.heading == _heading_of([owner[-1] if owner else "(file header)"] + inside)
