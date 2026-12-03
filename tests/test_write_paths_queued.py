"""架构测试：所有写入口必须走写入队列，一个都不能漏。

人工审计这次抓到了两个漏网的（MCP 的 index / delete 直接调了底层，
绕过队列 —— 而 某个项目 配了 .mcp.json，agent 走 MCP 写、
脚本走 REST 写，两条路会同时改同一个 collection）。

漏一个入口就等于给写竞态留了后门，而且**不会有任何报错**：
功能照常，只是偶尔丢数据。所以靠人工审计不够，得让测试自动看着。
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 这些调用会改状态，必须包在 get_write_queue().submit(...) 里
MUTATORS = {
    ("indexer", "upsert"),
    ("get_store", "upsert"),
    ("get_store", "prune"),
    ("get_store", "delete"),
    ("get_store", "delete_tail"),
    ("get_store", "compact"),
    # 只在 indexer.upsert 里调（upsert 本身已在名单里）
    ("get_store", "update_coords"),
    ("get_store", "clear_file_hash"),
    ("get_store", "set_file_hash"),
}
# 对外入口文件：agent 和客户端能直接触达的两层
ENTRY_FILES = ["src/server.py", "src/mcp_server.py"]


def _call_name(node: ast.Call) -> tuple[str, str] | None:
    """把 `indexer.upsert(...)` / `get_store().delete(...)` 规约成 (对象, 方法)。"""
    fn = node.func
    if not isinstance(fn, ast.Attribute):
        return None
    val = fn.value
    if isinstance(val, ast.Name):  # indexer.upsert(...)
        return (val.id, fn.attr)
    if isinstance(val, ast.Call) and isinstance(val.func, ast.Name):  # get_store().delete(...)
        return (val.func.id, fn.attr)
    return None


def _submit_call_ranges(tree: ast.AST) -> list[tuple[int, int]]:
    """所有 get_write_queue().submit(...) 覆盖的行区间。"""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name and name[1] == "submit" and name[0] == "get_write_queue":
            out.append((node.lineno, getattr(node, "end_lineno", node.lineno)))
    return out


@pytest.mark.parametrize("rel", ENTRY_FILES)
def test_every_mutating_call_is_queued(rel: str) -> None:
    path = ROOT / rel
    tree = ast.parse(path.read_text(encoding="utf-8"))
    submits = _submit_call_ranges(tree)

    leaks = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name not in MUTATORS:
            continue
        inside = any(lo <= node.lineno <= hi for lo, hi in submits)
        if not inside:
            leaks.append(f"{rel}:{node.lineno} {name[0]}.{name[1]}()")

    assert not leaks, (
        "以下写调用绕过了写入队列，会与并发的索引任务交错执行：\n  "
        + "\n  ".join(leaks)
        + "\n包进 get_write_queue().submit(lambda: ...) 即可。"
    )


def test_search_is_not_queued() -> None:
    """读**不能**进队列：否则检索会堵在几分钟的索引任务后面。

    这条和上面那条是一对 —— 只加不减地往队列里塞东西同样是错的。
    """
    tree = ast.parse((ROOT / "src/server.py").read_text(encoding="utf-8"))
    submits = _submit_call_ranges(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _call_name(node) == ("indexer", "search"):
            assert not any(lo <= node.lineno <= hi for lo, hi in submits), (
                f"src/server.py:{node.lineno} 把检索也放进了写入队列，"
                f"检索会堵在索引任务后面"
            )


def test_mutator_list_matches_reality() -> None:
    """MUTATORS 列表不能过期：store 里新增的写方法必须补进来。

    否则这个测试会安静地漏掉新入口 —— 比没有测试更危险，因为它看着是绿的。
    """
    tree = ast.parse((ROOT / "src/store.py").read_text(encoding="utf-8"))
    store_cls = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "VectorStore"
    )
    # 方法体里出现 INSERT/UPDATE/DELETE 或写向量文件的，就算写方法
    writers = set()
    for fn in store_cls.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if fn.name.startswith("_"):
            continue
        src = ast.get_source_segment((ROOT / "src/store.py").read_text(encoding="utf-8"), fn) or ""
        upper = src.upper()
        if any(k in upper for k in ("INSERT ", "UPDATE ", "DELETE FROM", "_WRITE_VECTOR")):
            writers.add(fn.name)

    covered = {m for _, m in MUTATORS}
    missing = writers - covered
    assert not missing, (
        f"store 里这些写方法没进 MUTATORS 名单，架构测试会漏掉它们：{sorted(missing)}"
    )
