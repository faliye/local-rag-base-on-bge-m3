"""结构感知切块。

定长硬切会把结构文档切碎：一块可能从半句话开始，丢掉"这段属于哪个主题"的信息，
检索命中的是碎片而不是"哪个文件的哪一节"。所以按内容的天然边界切：

    markdown  -> 按标题层级切，每块带完整标题路径（"# 架构总览 > ## 缓存约定"）
    java/ts   -> 按顶层符号切，每块带符号名（"class UserService"）
    其他      -> 按空行段落切，尽量不断句

每块都带 line_start / line_end，检索结果因此能给出**坐标**（file:line）而不只是文本，
agent 拿坐标去读原文即可，跨主机也只传坐标不传内容。
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

_LOG = logging.getLogger(__name__)

# 一块的目标字符数。CJK 下 800 字符约 500~700 token，贴近 max_length=512
TARGET = 800
# 小于这个的块并入相邻块，避免一堆没信息量的碎片
MIN_CHARS = 80

MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
# 围栏用 ``` 或 ~~~ 开，只由同一种字符、不短于开头的那一行关上（CommonMark）
CODE_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def _lines(text: str) -> list[str]:
    """按 `\\n` 切行，与编辑器、ast、tree-sitter 的行号同一口径。

    `str.splitlines()` 还会在 `\\x0c`、`\\u2028` 这些字符处断行，行号就和编辑器错开。
    末尾的 `\\n` 不另算一行；CRLF 行尾的 `\\r` 去掉。
    """
    lines = text.split("\n")
    if lines and lines[-1] == "" and len(lines) > 1:
        lines.pop()
    elif lines == [""]:
        return []
    return [l[:-1] if l.endswith("\r") else l for l in lines]


class _FenceTracker:
    """逐行喂进来，答这一行之后是不是在代码围栏里。"""

    def __init__(self) -> None:
        self.marker = ""

    def feed(self, line: str) -> bool:
        m = CODE_FENCE.match(line)
        if m:
            run = m.group(1)
            if not self.marker:
                self.marker = run
            elif run[0] == self.marker[0] and len(run) >= len(self.marker) and not line[m.end():].strip():
                self.marker = ""
        return bool(self.marker)

    @property
    def inside(self) -> bool:
        return bool(self.marker)

# 顶层符号：Java 类型/方法、TS/TSX 导出与声明
JAVA_SYMBOL = re.compile(
    r"^\s*(?:@\w+[^\n]*\s*)*(?:public|private|protected|static|final|abstract|\s)*"
    r"(class|interface|enum|record)\s+(\w+)"
)
# 必须以访问修饰符开头，否则 `throw new Foo(` / `return bar(` 都会被误判成方法声明。
# 代价是包级私有方法漏检（会并入上一块），比误切成百上千块划算。
JAVA_METHOD = re.compile(
    r"^\s{2,}(?:@\w+[^\n]*\s*)*(?:public|private|protected)\s+"
    r"(?:static\s+|final\s+|synchronized\s+|abstract\s+|native\s+|default\s+)*"
    r"[\w<>\[\],.?]+(?:\s*<[^>]*>)?\s+(\w+)\s*\("
)
# 控制流关键字长得像方法调用，必须排除，否则每个 if/for 都会被切成一块
KEYWORDS = {
    "if", "for", "while", "switch", "catch", "return", "new", "else", "do",
    "try", "finally", "synchronized", "assert", "throw", "super", "this",
}

TS_SYMBOL = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?"
    r"(?:(async\s+)?function|const|let|var|class|interface|type|enum)\s+(\w+)"
)
PY_SYMBOL = re.compile(r"^(?:\s*)(?:(async\s+)?def|class)\s+(\w+)")
SH_SYMBOL = re.compile(r"^\s*(?:(function)\s+)?(\w+)\s*\(\s*\)\s*\{")


@dataclass
class Chunk:
    text: str
    line_start: int  # 1-based，闭区间
    line_end: int
    heading: str = ""  # markdown 标题路径 / 代码符号名
    extra: dict = field(default_factory=dict)


# Rust 的 `//!`、`/*!` 与 `///`、`/**` 都是文档注释，正文不带 `!`
_DOC_LINE = re.compile(r"^\s*(?:/\*+!?|\*+/?|//+!?|#+|\"\"\"|''')\s?")
# 摘要不收、也不让摘要到此为止的序言行：属性、shebang、模块声明与导入、JS 的指令串
_SUMMARY_PREAMBLE = re.compile(
    r"^(?:#!|#\[|@|package\s|import\s|from\s|(?:pub(?:\s*\([^)]*\))?\s+)?(?:use|mod)\s|extern\s+crate\s"
    r"|['\"]use [\w ]+['\"];?$)"
)
# 带花括号的 `mod x {` 是代码，不是模块声明
_INLINE_MODULE = re.compile(r"^(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+\w+\s*\{")
# 摘要最多看这么多行；导入再多也走得过去，碰到代码就停
_SUMMARY_SCAN_LINES = 2000


def _bracket_balance(s: str) -> int:
    return sum(s.count(c) for c in "([{") - sum(s.count(c) for c in ")]}")


def file_summary(text: str, path: str, limit: int = 220) -> str:
    """抽取文件级说明：头部的 javadoc / docstring / 注释块。

    为什么重要：很多代码库的类注释是中文（"用途: 配置热加载…"），
    而查询也是中文。但注释只在恰好落进某个块时才被编码，文件里其他块
    对它完全不可见 —— 中文查询于是匹配不上英文命名的实现类。
    把它作为上下文带进每一块，跨语言的锚点就有了。
    """
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext in ("md", "markdown", "mdx"):
        return ""  # markdown 有标题路径，不需要

    lines, out = _lines(text.lstrip("\ufeff"))[:_SUMMARY_SCAN_LINES], []
    # 跨行的序言（`use a::{`、`from x import (`、`#![allow(`）还没关上的括号数
    open_brackets = 0
    for line in lines:
        s = line.strip()
        if open_brackets > 0:
            open_brackets += _bracket_balance(s)
            continue
        if not s:
            if out:
                break  # 注释块结束
            continue
        if _SUMMARY_PREAMBLE.match(s) and not _INLINE_MODULE.match(s):
            open_brackets = max(0, _bracket_balance(s))
            continue
        if _DOC_LINE.match(s):
            body = _DOC_LINE.sub("", s).strip().rstrip("\"'*/ ")
            if body:
                out.append(body)
            continue
        if out:
            break  # 碰到代码，注释块到此为止
        break  # 文件一上来就是代码，没有文件级说明
    joined = " ".join(out)
    return joined[:limit]


def chunk_file(text: str, path: str) -> list[Chunk]:
    """按扩展名选择切块策略。代码优先走 tree-sitter，拿不到语法树就退回正则。"""
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext in ("md", "markdown", "mdx"):
        return chunk_markdown(text)  # markdown 靠标题就够了，用不上语法树

    if ext in AST_EXTS:
        marks = ast_marks(text, ext)
        if marks is not None:
            # Rust 的起点已在语法树上吃进了文档注释与属性，不再按行往上爬
            return _chunk_by_marks(text, marks, climb=ext != "rs", keep_header=ext == "rs")

    # 语法树不可用时的兜底
    if ext == "rs":
        return chunk_rust_regex(text)
    if ext == "wgsl":
        return chunk_wgsl(text)
    if ext in ("java", "kt"):
        return chunk_code(text, JAVA_SYMBOL, JAVA_METHOD)
    if ext in ("ts", "tsx", "js", "jsx", "mts", "cts", "mjs", "cjs"):
        return chunk_code(text, TS_SYMBOL, None)
    if ext in ("py", "pyi"):
        return chunk_code(text, PY_SYMBOL, None)
    if ext in ("sh", "bash", "zsh"):
        return chunk_code(text, SH_SYMBOL, None)
    # 配置与 SQL：没有 AST，但都有明确的结构边界，按结构切远好过按字符切
    if ext == "sql":
        return chunk_sql(text)
    if ext in ("yml", "yaml"):
        return chunk_yaml(text)
    if ext == "properties":
        return chunk_properties(text)
    return chunk_plain(text)


# ---------- markdown ----------

def chunk_markdown(text: str) -> list[Chunk]:
    lines = _lines(text)
    sections: list[tuple[list[str], int, str]] = []  # (行, 起始行号, 标题路径)
    stack: list[str] = []  # 各级标题，index = level-1
    cur: list[str] = []
    cur_start = 1
    cur_heading = ""
    fence = _FenceTracker()

    def flush() -> None:
        if any(l.strip() for l in cur):
            sections.append((list(cur), cur_start, cur_heading))

    for i, line in enumerate(lines, 1):
        in_fence = fence.feed(line)
        m = None if in_fence else MD_HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            del stack[level - 1 :]
            while len(stack) < level - 1:
                stack.append("")
            stack.append(title)
            cur_heading = " > ".join(h for h in stack if h)
            cur = [line]
            cur_start = i
        else:
            cur.append(line)
    flush()

    out: list[Chunk] = []
    for body, start, heading in sections:
        out.extend(_split_oversized(body, start, heading))
    return _merge_tiny(out)


# ---------- tree-sitter（首选） ----------

# 语法树给的是精确边界，正则给的是猜测。正则已经踩过两次坑：
# `if (...)` 被当成方法、`throw new Foo(` 被当成方法声明。
# 更重要的是 AST 能拿到**父类上下文** —— `UserService.search` 比孤零零的
# `search()` 有区分度得多（一个仓库里常有很多个 search）。
_TS_CACHE: dict[str, Any] = {}

# 项目里实际用到的六类文件：java / python / javascript(含 ts,tsx) / shell / bash / md
# md 走标题切块，其余五类走语法树，各自有正则兜底。
AST_EXTS = {"java", "ts", "tsx", "js", "jsx", "mts", "cts", "mjs", "cjs",
            "py", "pyi", "sh", "bash", "rs"}

# 会被切成独立块的节点类型（含 python 的 def/class 和 shell 的函数）
_DECL_NODES = {
    "class_declaration", "interface_declaration", "enum_declaration",
    "record_declaration", "method_declaration", "constructor_declaration",
    "function_declaration", "type_alias_declaration", "lexical_declaration",
    "abstract_class_declaration", "method_definition", "function_signature",
    "function_definition", "class_definition", "decorated_definition",
}
# 这些自身不成块，但要下钻找里面的声明
_CONTAINER_NODES = {"class_body", "interface_body", "enum_body", "declaration_list",
                    "export_statement", "program", "statement_block", "block"}
_NAMED_PARENTS = {"class_declaration", "interface_declaration", "enum_declaration",
                  "record_declaration", "abstract_class_declaration", "class_definition"}


def _load_language(ext: str):
    """按需加载语法。任何一步失败都返回 None，调用方退回正则。"""
    if ext in _TS_CACHE:
        return _TS_CACHE[ext]
    lang = None
    try:
        from tree_sitter import Language

        if ext == "java":
            import tree_sitter_java

            lang = Language(tree_sitter_java.language())
        elif ext in ("ts", "mts", "cts"):
            import tree_sitter_typescript

            lang = Language(tree_sitter_typescript.language_typescript())
        elif ext in ("tsx", "js", "jsx", "mjs", "cjs"):
            # .mjs/.cjs 就是 JS，只是模块格式不同 —— 漏掉它们会退回正则路径，
            # 同一份代码 .js 切 1 块、.mjs 切 3 块，碎片化后检索质量明显更差。
            import tree_sitter_typescript

            lang = Language(tree_sitter_typescript.language_tsx())
        elif ext in ("py", "pyi"):
            import tree_sitter_python

            lang = Language(tree_sitter_python.language())
        elif ext in ("sh", "bash", "zsh"):
            import tree_sitter_bash

            lang = Language(tree_sitter_bash.language())
        elif ext == "rs":
            import tree_sitter_rust

            lang = Language(tree_sitter_rust.language())
    except Exception as exc:  # noqa: BLE001 —— 缺包/版本不匹配都退回正则，不该让索引挂掉
        _LOG.warning("tree-sitter 语法 .%s 加载失败，这类文件退回正则切块：%r", ext, exc)
        lang = None
    _TS_CACHE[ext] = lang
    return lang


def python_marks(text: str) -> list[tuple[int, str]] | None:
    """Python 用标准库 ast —— 比 tree-sitter 更合适：零依赖、精确，
    还能直接拿到 docstring（tree-sitter 得自己去找 string 节点）。

    语法错误时返回 None，退回 tree-sitter（它对残缺代码更宽容）。
    """
    import ast as _ast

    try:
        tree = _ast.parse(text)
    except SyntaxError:
        return None

    marks: list[tuple[int, str]] = []

    def walk(node, parent: str | None) -> None:
        for ch in _ast.iter_child_nodes(node):
            if isinstance(ch, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                full = f"{parent}.{ch.name}" if parent else ch.name
                # 装饰器在 lineno 之前，要从最靠上的装饰器算起
                start = min([ch.lineno] + [d.lineno for d in ch.decorator_list])
                marks.append((start, full))
                walk(ch, full if isinstance(ch, _ast.ClassDef) else parent)

    walk(tree, None)
    return sorted(set(marks)) or None


def ast_marks(text: str, ext: str) -> list[tuple[int, str]] | None:
    """用语法树提取 (起始行, 符号名)。拿不到语法树或解析出错返回 None。"""
    if ext in ("py", "pyi"):
        marks = python_marks(text)
        if marks is not None:
            return marks
    lang = _load_language(ext)
    if lang is None:
        return None
    try:
        from tree_sitter import Parser

        src = text.encode("utf-8")
        tree = Parser(lang).parse(src)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("tree-sitter 解析 .%s 出错，这一份退回正则切块：%r", ext, exc)
        return None
    if ext == "rs":
        # Rust 的错误节点多在宏的记号树里（verus! 这类），条目边界照样可信；
        # 条目那一层出了错才退回正则
        return rust_marks(tree, src)
    if tree.root_node.has_error:
        return None  # 语法有错时边界不可信，退回正则

    marks: list[tuple[int, str]] = []

    def name_of(node) -> str:
        if node.type == "decorated_definition":  # python 装饰器包着真正的定义
            for ch in node.named_children:
                if ch.type in ("function_definition", "class_definition"):
                    node = ch
                    break
        n = node.child_by_field_name("name")
        if n is None:  # const/let 声明的名字在 declarator 里
            for ch in node.named_children:
                if ch.type == "variable_declarator":
                    n = ch.child_by_field_name("name")
                    break
        return src[n.start_byte : n.end_byte].decode("utf-8", "replace") if n else "?"

    def walk(node, parent: str | None) -> None:
        for ch in node.children:
            if ch.type in _DECL_NODES:
                nm = name_of(ch)
                full = f"{parent}.{nm}" if parent else nm
                marks.append((ch.start_point[0] + 1, full))
                walk(ch, full if ch.type in _NAMED_PARENTS else parent)
            elif ch.type in _CONTAINER_NODES or ch.child_count:
                walk(ch, parent)

    walk(tree.root_node, None)
    return sorted(set(marks)) or None


def _chunk_by_marks(
    text: str, marks: list[tuple[int, str]], climb: bool = True, keep_header: bool = False
) -> list[Chunk]:
    """按符号起始行切片；文件头若是纯 import 就丢掉（keep_header 时只要不全是空行就留）。"""
    lines = _lines(text)
    if climb:
        marks = [(_climb_decorations(lines, ln), nm) for ln, nm in marks]
    marks = sorted(set(marks))

    blocks: list[Chunk] = []
    if marks[0][0] > 1:
        head = lines[: marks[0][0] - 1]
        if any(l.strip() for l in head) and (keep_header or not _is_import_block(head)):
            blocks.extend(_split_oversized(head, 1, "(file header)"))

    for i, (start, name) in enumerate(marks):
        end = marks[i + 1][0] - 1 if i + 1 < len(marks) else len(lines)
        if end < start:
            continue
        blocks.extend(_split_oversized(lines[start - 1 : end], start, name))
    return _merge_tiny(_pack_to_target(blocks))


def _pack_to_target(chunks: list[Chunk]) -> list[Chunk]:
    """把连续的小符号合并到接近 TARGET —— 边界用 AST，大小用目标值。

    "每个符号切一刀"看着优雅，实测却把 hit@1 从 67% 打到 47%：
    一个 5 行的 getter 单独成块，上下文不足、区分度极低，还把块数推高 20%，
    正确文件被同类碎片挤到第 2、3 位。合并后每块信息量回到合理水平。
    """
    out: list[Chunk] = []
    for c in chunks:
        if out and len(out[-1].text) + len(c.text) + 1 <= TARGET:
            prev = out[-1]
            prev.text += _joint(prev, c) + c.text
            prev.line_end = c.line_end
            prev.heading = _join_headings(prev.heading, c.heading)
            continue
        out.append(c)
    return out


def _join_headings(a: str, b: str) -> str:
    """合并后的标题：同类归并到父级，否则并列，超长截断。"""
    if a == b or not b:
        return a
    if not a:
        return b
    if "::" in a or "::" in b:
        return _join_rust_headings(a, b)
    # 重复的名字白占额度：SQL 迁移里同一张表会被连续 UPDATE 好几次，
    # Java 里重载方法同名，都会把后面的符号名挤出 90 字符上限。
    if b in [p.strip() for p in a.split(",")]:
        return a
    pa, pb = a.rsplit(".", 1)[0], b.rsplit(".", 1)[0]
    if pa == pb and "." in a:  # 同一个类的多个成员 → 用类名 + 成员列表
        leaves = a.split(" ")[0].rsplit(".", 1)[-1], b.rsplit(".", 1)[-1]
        merged = f"{pa}.{{{', '.join(leaves)}}}"
    else:
        merged = f"{a}, {b}"
    return merged if len(merged) <= 90 else merged[:87] + "..."


def _split_top_level(s: str) -> list[str]:
    """按花括号外的 `, ` 拆开合并后的标题。"""
    parts, depth, cur = [], 0, ""
    i = 0
    while i < len(s):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        if depth == 0 and s.startswith(", ", i):
            parts.append(cur)
            cur, i = "", i + 2
            continue
        cur += c
        i += 1
    parts.append(cur)
    return parts


def _join_rust_headings(a: str, b: str) -> str:
    """Rust 的合并标题：同一个父级（类型、模块、trait）的成员写成 `父::{甲, 乙}`。"""
    if a.endswith("..."):
        return a
    groups = _split_top_level(a)
    if b in groups:
        return a
    parent_b, leaf_b = b.rsplit("::", 1) if "::" in b else (b, "")
    last = groups[-1]
    m = re.fullmatch(r"(.+)::\{(.*)\}", last)
    if m:
        parent, leaves = m.group(1), m.group(2).split(", ")
    elif "::" in last:
        parent, leaf = last.rsplit("::", 1)
        leaves = [leaf]
    else:
        parent, leaves = last, []
    if parent == parent_b and leaf_b:
        if leaf_b not in leaves:
            leaves.append(leaf_b)
        groups[-1] = f"{parent}::{{{', '.join(leaves)}}}"
        merged = ", ".join(groups)
    elif parent == b:
        return a
    else:
        merged = f"{a}, {b}"
    return merged if len(merged) <= 90 else merged[:87] + "..."


# ---------- Rust ----------

# 成块的条目；impl、trait、mod 的 declaration_list 往下走，各成员另成块
_RUST_ITEM_NODES = {
    "function_item", "function_signature_item", "impl_item", "struct_item", "enum_item",
    "union_item", "trait_item", "mod_item", "macro_definition", "const_item",
    "static_item", "type_item", "macro_invocation",
}
_RUST_CONTAINER_ITEMS = {"impl_item", "trait_item", "mod_item"}
_RUST_DECORATION_NODES = {"attribute_item", "line_comment", "block_comment"}


class _RustItemLayerError(Exception):
    """条目那一层出现了错误节点：边界不可信。"""


def _rust_type_name(src: bytes, node) -> str:
    if node is None:
        return "?"
    while node.type in ("generic_type", "reference_type") and node.child_by_field_name("type") is not None:
        node = node.child_by_field_name("type")
    if node.type == "scoped_type_identifier" and node.child_by_field_name("name") is not None:
        node = node.child_by_field_name("name")  # `fmt::Formatter` 取 `Formatter`：`::` 只留给父级
    return " ".join(src[node.start_byte : node.end_byte].decode("utf-8", "replace").split())


def _last_row(node) -> int:
    row, column = node.end_point
    return row - 1 if column == 0 and row > node.start_point[0] else row


def rust_marks(tree, src: bytes) -> list[tuple[int, str]] | None:
    """Rust 语法树上的 (起始行, 符号名)。

    方法写成 `<类型>::<方法>`（`impl <trait> for <类型>` 同样取类型），模块里的条目带模块路径；
    起始行往上吃进紧挨着的 `#[…]` 属性与注释（`//!`、`/*!` 是外层的说明，不吃）。
    条目那一层有错误节点时返回 None，调用方退回正则。
    """
    lines = _lines(src.decode("utf-8", "replace"))
    marks: list[tuple[int, str]] = []

    def text_of(node) -> str:
        return src[node.start_byte : node.end_byte].decode("utf-8", "replace")

    def name_of(node) -> str:
        if node.type == "impl_item":
            return _rust_type_name(src, node.child_by_field_name("type"))
        if node.type == "macro_invocation":
            macro = node.child_by_field_name("macro")
            return f"{text_of(macro).rsplit('::', 1)[-1] if macro is not None else '?'}!"
        name = node.child_by_field_name("name")
        text = text_of(name) if name is not None else "?"
        return f"{text}!" if node.type == "macro_definition" else text

    def start_row(node) -> int:
        row = node.start_point[0]
        before = node.prev_sibling
        while before is not None and before.type in _RUST_DECORATION_NODES:
            if _last_row(before) < row - 1:
                break  # 中间隔着空行
            if before.type != "attribute_item" and text_of(before).startswith(("//!", "/*!")):
                break
            earlier = before.prev_sibling
            if earlier is not None and _last_row(earlier) >= before.start_point[0]:
                break  # 上一条目行尾的注释
            row = before.start_point[0]
            before = earlier
        return row

    def walk(container, prefix: str) -> None:
        for child in container.named_children:
            if child.type == "ERROR":
                raise _RustItemLayerError(child.start_point)
            if child.type not in _RUST_ITEM_NODES:
                continue
            name = name_of(child)
            full = f"{prefix}::{name}" if prefix else name
            marks.append((start_row(child) + 1, full))
            if child.type in _RUST_CONTAINER_ITEMS:
                body = child.child_by_field_name("body")
                if body is not None:
                    walk(body, full)
            elif child.type == "macro_invocation":
                # 宏体（verus! { … } 这类）不在语法树里，按行用正则认里面的条目
                first, last = child.start_point[0], _last_row(child)
                if last - first >= 2:
                    marks.extend(_rust_regex_marks(lines[first + 1 : last], first + 2, prefix))

    try:
        walk(tree.root_node, "")
    except _RustItemLayerError as exc:
        _LOG.info("Rust 语法树在条目那一层有错误节点 %s，退回正则切块", exc)
        return None
    return sorted(set(marks)) or None


_RUST_ITEM_LINE = re.compile(
    r"^[ \t]*(?:pub(?:\s*\([^)]*\))?\s+)?"
    r"(?:(?:default|const|async|unsafe|extern(?:\s+\"[^\"]*\")?|spec|proof|exec|open|closed|broadcast)\s+)*"
    r"(?:(?P<kind>fn|struct|enum|union|trait|mod|type|const|static)\s+(?:mut\s+)?(?P<name>r#\w+|\w+)"
    r"|(?P<impl>impl)\b(?P<impl_rest>.*)"
    r"|macro_rules!\s*(?P<macro>\w+))"
)
# 往上吃进的行：属性与注释，`//!`、`/*!` 除外
_RUST_DECORATION_LINE = re.compile(r"^\s*(?://(?!!)|/\*(?!!)|\*|#\[)")


def _indent_width(line: str) -> int:
    width = 0
    for c in line:
        if c == " ":
            width += 1
        elif c == "\t":
            width += 4
        else:
            break
    return width


def _strip_leading_generics(s: str) -> str:
    s = s.lstrip()
    if not s.startswith("<"):
        return s
    depth = 0
    for i, c in enumerate(s):
        depth += (c == "<") - (c == ">")
        if depth == 0:
            return s[i + 1 :]
    return ""


def _rust_impl_type(header: str) -> str:
    rest = _strip_leading_generics(header)
    rest = re.split(r"\bwhere\b|\{", rest, 1)[0]
    if re.search(r"\sfor\s", rest):
        rest = re.split(r"\sfor\s", rest)[-1]
    rest = rest.strip()
    if rest[:1] in ("[", "("):  # 切片、数组、元组类型：取到配对的括号为止
        depth = 0
        for i, c in enumerate(rest):
            depth += (c in "[(") - (c in "])")
            if depth == 0:
                return " ".join(rest[: i + 1].split())
        return "?"
    m = re.match(r"(&\s*(?:'\w+\s+)?(?:mut\s+)?)?([\w:]+)", rest)
    return m.group(2).rsplit("::", 1)[-1] if m else "?"


def _rust_regex_marks(lines: list[str], first_line: int, prefix: str = "") -> list[tuple[int, str]]:
    """拿不到语法树时按行认 Rust 条目，起始行已吃进属性与注释。

    靠缩进认成员：容器（impl、trait、mod）里比它深一层的条目带容器名，函数体里更深的不认。
    """
    marks: list[tuple[int, str]] = []
    stack: list[tuple[int, str]] = []  # (缩进, 容器名)
    base = None
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith(("//", "/*", "*")):
            continue
        indent = _indent_width(line)
        if base is None:
            base = indent
        while stack and (
            indent < stack[-1][0]
            or (indent == stack[-1][0] and not s.startswith(("{", "where", "for ", "+", ">", ")")))
        ):
            stack.pop()
        m = _RUST_ITEM_LINE.match(line)
        if not m:
            continue
        if stack:
            if indent > stack[-1][0] + 4:
                continue
        elif indent > base:
            continue
        if m.group("impl"):
            header = " ".join(l.strip() for l in lines[i : i + 6])
            name = _rust_impl_type(header[header.index("impl") + 4 :])
            kind = "impl"
        elif m.group("macro"):
            name, kind = f"{m.group('macro')}!", "macro"
        else:
            name, kind = m.group("name"), m.group("kind")
        path = [prefix] if prefix else []
        full = "::".join(path + [n for _, n in stack] + [name])
        start = i
        while start > 0 and _RUST_DECORATION_LINE.match(lines[start - 1]):
            start -= 1
        marks.append((first_line + start, full))
        if kind in ("impl", "trait", "mod") and not s.endswith(";"):
            stack.append((indent, name))
    return marks


def chunk_rust_regex(text: str) -> list[Chunk]:
    """Rust 拿不到语法树时的兜底：正则认条目，再照语法树那一路按符号切。"""
    marks = _rust_regex_marks(_lines(text), 1)
    if not marks:
        return chunk_plain(text)
    return _chunk_by_marks(text, marks, climb=False, keep_header=True)


# ---------- WGSL ----------

WGSL_SYMBOL = re.compile(r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*(fn|struct)\s+(\w+)")


def wgsl_marks(text: str) -> list[tuple[int, str]]:
    """WGSL 的 (`fn` 或 `struct` 所在行, 名字)。"""
    return [(i, m.group(2)) for i, line in enumerate(_lines(text), 1) if (m := WGSL_SYMBOL.match(line))]


def chunk_wgsl(text: str) -> list[Chunk]:
    """WGSL 按 `fn`、`struct` 切，标题是名字；上方的 `@` 属性与注释跟着走。"""
    marks = wgsl_marks(text)
    if not marks:
        return chunk_plain(text)
    return _chunk_by_marks(text, marks)


# ---------- 正则（兜底） ----------

def chunk_code(text: str, top_re: re.Pattern, member_re: re.Pattern | None) -> list[Chunk]:
    lines = _lines(text)
    marks: list[tuple[int, str]] = []  # (行号, 符号名)
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith(("//", "*", "/*")):
            continue
        m = top_re.match(line)
        if m and m.group(2) not in KEYWORDS:
            marks.append((i, f"{m.group(1) or ''} {m.group(2)}".strip()))
            continue
        if member_re:
            m2 = member_re.match(line)
            if m2 and m2.group(1) not in KEYWORDS:
                marks.append((i, f"{m2.group(1)}()"))

    if not marks:
        return chunk_plain(text)

    # 紧贴符号上方的注解 / javadoc / 装饰器要跟着符号走：
    # javadoc 是这个方法最有价值的上下文，留在文件头等于浪费掉。
    marks = [(_climb_decorations(lines, ln), name) for ln, name in marks]
    marks.sort()

    # 文件头（package / import / 注释）：纯 import 块要丢掉。
    # 它堆满类名，很容易匹配"提到某概念"的查询挤进前排，但本身不含任何答案。
    blocks: list[Chunk] = []
    if marks[0][0] > 1:
        head = lines[: marks[0][0] - 1]
        if any(l.strip() for l in head) and not _is_import_block(head):
            blocks.extend(_split_oversized(head, 1, "(file header)"))

    for idx, (start, name) in enumerate(marks):
        end = marks[idx + 1][0] - 1 if idx + 1 < len(marks) else len(lines)
        body = lines[start - 1 : end]
        blocks.extend(_split_oversized(body, start, name))
    return _merge_tiny(blocks)


_DECORATION = re.compile(r"^\s*(@\w|//|/\*|\*|#\[)")


def _climb_decorations(lines: list[str], line_no: int) -> int:
    """从符号所在行往上走，把紧贴的注解 / javadoc / 装饰器纳进来，返回新的起始行号。"""
    i = line_no - 1  # 0-based 指向符号行
    while i > 0 and _DECORATION.match(lines[i - 1]):
        i -= 1
    return i + 1


_IMPORT_LINE = re.compile(r"^\s*(import|from|package|using|require|#include)\b|^\s*['\"]use \w+['\"]")


def _is_import_block(lines: list[str]) -> bool:
    """判断文件头是不是纯 import/package —— 有实质注释（文档说明）的要留。"""
    meaningful = [l for l in lines if l.strip() and not l.strip().startswith(("//", "*", "/*", "*/"))]
    if not meaningful:
        return True  # 只有注释符号没内容
    imports = sum(1 for l in meaningful if _IMPORT_LINE.match(l))
    return imports / len(meaningful) >= 0.8


# ---------- SQL ----------

# 语句开头的关键字：用来给块起名，也用来判断"这是一条新语句"
_SQL_STMT = re.compile(
    r"^\s*(CREATE(?:\s+OR\s+REPLACE)?\s+(?:TABLE|INDEX|UNIQUE\s+INDEX|VIEW|FUNCTION|"
    r"TRIGGER|TYPE|SEQUENCE|EXTENSION)|ALTER\s+TABLE|DROP\s+(?:TABLE|INDEX|VIEW)|"
    r"INSERT\s+INTO|UPDATE|DELETE\s+FROM|COMMENT\s+ON|GRANT|WITH|SELECT)\b"
    r"(?:\s+(?:IF\s+(?:NOT\s+)?EXISTS\s+)?([\w.\"`]+))?",
    re.IGNORECASE,
)


def chunk_sql(text: str) -> list[Chunk]:
    """按语句边界切，**注释跟随它下面那条语句**。

    迁移脚本的价值一半在注释里（为什么加这列、幂等性怎么保证），
    但注释写在语句上方。若按分号机械切，注释会被划给上一条语句，
    检索命中某条 ALTER 时读到的是上一条的说明 —— 比没有更糟。
    """
    lines = _lines(text)
    if not lines:
        return []

    stmts: list[tuple[int, int]] = []  # (起始行索引, 结束行索引)，含前导注释
    start = 0
    depth = 0  # 括号深度：分号在括号里不算语句结束（函数体、CHECK 约束）
    in_dollar = False  # $$ ... $$ 包裹的函数体
    for i, line in enumerate(lines):
        if line.count("$$") % 2:
            in_dollar = not in_dollar
        if in_dollar:
            continue
        code = re.sub(r"--.*$", "", line)
        depth += code.count("(") - code.count(")")
        if ";" in code and depth <= 0:
            stmts.append((start, i))
            start, depth = i + 1, 0
    if start < len(lines):
        stmts.append((start, len(lines) - 1))

    out: list[Chunk] = []
    for lo, hi in stmts:
        body = "\n".join(lines[lo : hi + 1])
        if not body.strip():
            continue
        # 标题取该块里第一条真正的语句，而不是第一行（第一行多半是注释）。
        # WITH/SELECT 开头的块优先往后找带表名的 DML —— 迁移脚本大量用 CTE，
        # 标成 "WITH RECURSIVE" 等于没标，标成 "UPDATE books" 才有检索价值。
        head = ""
        for ln in lines[lo : hi + 1]:
            m = _SQL_STMT.match(ln)
            if not m:
                continue
            kw = " ".join(m.group(1).split()).upper()
            cand = f"{kw} {m.group(2)}" if m.group(2) else kw
            if not head:
                head = cand
            if kw not in ("WITH", "SELECT"):
                head = cand
                break
        out.append(Chunk(body, lo + 1, hi + 1, head))

    out = _pack_to_target(out)
    return _merge_tiny(_split_oversized_chunks(out))


# ---------- YAML / properties ----------

_YAML_KEY = re.compile(r"^(\s*)([\w.\-]+)\s*:(?:\s|$)")


def chunk_yaml(text: str) -> list[Chunk]:
    """按顶层键切，标题是键路径（`spring.jpa.hibernate`）。

    配置文件的检索价值在"某个键在哪、设成了什么"，键路径就是天然的标题 ——
    和 markdown 的标题路径同一个思路。纯按字符切会把一个配置段拦腰截断，
    命中的块看不出自己属于哪个配置项。
    """
    lines = _lines(text)
    if not lines:
        return []

    # 只在缩进为 0 的键处切段：再细就碎了，靠 _pack_to_target 反而要合回去
    starts = [i for i, ln in enumerate(lines) if _YAML_KEY.match(ln) and not ln[:1].isspace()]
    if not starts:
        return chunk_plain(text)
    if starts[0] > 0:
        starts.insert(0, 0)  # 文件头的注释/文档分隔符自成一块

    out: list[Chunk] = []
    for idx, lo in enumerate(starts):
        hi = (starts[idx + 1] - 1) if idx + 1 < len(starts) else len(lines) - 1
        body = "\n".join(lines[lo : hi + 1])
        if not body.strip():
            continue
        m = _YAML_KEY.match(lines[lo])
        out.append(Chunk(body, lo + 1, hi + 1, m.group(2) if m else ""))

    out = _pack_to_target(out)
    return _merge_tiny(_split_oversized_chunks(out))


def chunk_properties(text: str) -> list[Chunk]:
    """按键前缀分组（`spring.datasource.*` 一块），标题取公共前缀。"""
    lines = _lines(text)
    if not lines:
        return []

    def prefix(ln: str) -> str:
        if not ln.strip() or ln.lstrip().startswith(("#", "!")):
            return ""
        key = re.split(r"[=:]", ln, 1)[0].strip()
        parts = key.split(".")
        return ".".join(parts[:2]) if len(parts) > 1 else key

    out: list[Chunk] = []
    lo, cur = 0, None
    for i, ln in enumerate(lines):
        p = prefix(ln)
        if p and cur is not None and p != cur:
            out.append(Chunk("\n".join(lines[lo:i]), lo + 1, i, cur))
            lo = i
        if p:
            cur = p
    out.append(Chunk("\n".join(lines[lo:]), lo + 1, len(lines), cur or ""))
    out = [c for c in out if c.text.strip()]
    out = _pack_to_target(out)
    return _merge_tiny(_split_oversized_chunks(out))


# ---------- 纯文本 ----------

def chunk_plain(text: str) -> list[Chunk]:
    return _merge_tiny(_split_oversized(_lines(text), 1, ""))


def _split_oversized_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """对超过 TARGET 的块再按行切开，保留标题和行号。"""
    out: list[Chunk] = []
    for c in chunks:
        if len(c.text) <= TARGET * 2:
            out.append(c)
            continue
        out.extend(_split_oversized(_lines(c.text), c.line_start, c.heading))
    return out


# ---------- 公共 ----------

# 超长单行的断点，按优先级：句末 > 分句 > 列表箭头 > 顿号
_BREAKS = (
    "。", "！", "？", "」", "』", "…", ". ", "；", ";", "：", "\t", " → ", "→", "）", ")", "、", "，", ", ",
)


def _is_extending(c: str) -> bool:
    """这个字符要粘在前一个字符上（组合字符、异体字选择符、连接符、键帽、肤色、标签字符、谚文中后声）。"""
    o = ord(c)
    return (
        unicodedata.category(c) in ("Mn", "Me", "Mc")
        or 0xFE00 <= o <= 0xFE0F
        or o in (0x200C, 0x200D, 0x20E3)
        or 0x1F3FB <= o <= 0x1F3FF
        or 0xE0020 <= o <= 0xE007F
        or 0xE0100 <= o <= 0xE01EF
        or 0x1160 <= o <= 0x11FF
        or 0xD7B0 <= o <= 0xD7FF
    )


def _is_regional_indicator(c: str) -> bool:
    return 0x1F1E6 <= ord(c) <= 0x1F1FF


def _is_grapheme_boundary(s: str, i: int) -> bool:
    """`s[:i]` 与 `s[i:]` 之间能不能切：不切开字素、代理对与 `\\r\\n`。"""
    if i <= 0 or i >= len(s):
        return True
    before, after = s[i - 1], s[i]
    if before == "\r" and after == "\n":
        return False
    if "\ud800" <= before <= "\udbff" and "\udc00" <= after <= "\udfff":
        return False
    if _is_extending(after) or before == "\u200d":
        return False
    if _is_regional_indicator(before) and _is_regional_indicator(after):
        run = 0
        j = i - 1
        while j >= 0 and _is_regional_indicator(s[j]):
            run += 1
            j -= 1
        return run % 2 == 0  # 国旗是两个区域指示符一对
    return True


def _grapheme_cut(s: str, cut: int) -> int:
    """把切点退到最近的字素边界；退到头还不行就往后找。"""
    i = cut
    while i > 0 and not _is_grapheme_boundary(s, i):
        i -= 1
    if i > 0:
        return i
    i = cut
    while i < len(s) and not _is_grapheme_boundary(s, i):
        i += 1
    return i


def hard_cut(s: str, limit: int) -> int:
    """找不到断点时的切点：先退到 `limit // 3` 之后最近的标点或空白之后，再退到字素边界。"""
    for i in range(limit, limit // 3, -1):
        c = s[i - 1]
        if c.isspace() or unicodedata.category(c).startswith("P"):
            return _grapheme_cut(s, i)
    return _grapheme_cut(s, limit)


def _break_line(line: str, limit: int) -> list[str]:
    """把超过 limit 的单行按句读切开，各段直接拼回去等于原行。

    文档里可能出现上万字符的单行（比如几十条记录写在一个列表项里）。
    只按行切的话这种行会整块超限，而 BGE 在 512 token 处截断 —— 后面的内容
    等于从未入库、永远搜不到。所以必须在行内找断点。
    """
    if len(line) <= limit:
        return [line]
    out: list[str] = []
    rest = line
    while len(rest) > limit:
        window = rest[:limit]
        cut = -1
        for sep in _BREAKS:
            pos = window.rfind(sep)
            if pos > limit // 3:  # 断点太靠前就换下一个分隔符，避免切出碎片
                cut = _grapheme_cut(rest, pos + len(sep))
                break
        if cut <= 0:
            cut = hard_cut(rest, limit)
        out.append(rest[:cut])
        rest = rest[cut:]
    if rest:
        out.append(rest)
    return out


def _joint(previous: Chunk, c: Chunk) -> str:
    """把 c 接到上一块后面用的分隔：接着同一原行的段直接相接，中间隔着的空行照数补回。"""
    if c.extra.get("continues_line"):
        return ""
    return "\n" * max(1, c.line_start - previous.line_end)


def _split_oversized(lines: list[str], start_line: int, heading: str) -> list[Chunk]:
    """一节太长就再切，优先在空行处断开，绝不切在句子中间。"""
    # 先把超长单行拆开，否则下面按行累积时它会整块超限
    if any(len(l) > TARGET for l in lines):
        expanded: list[str] = []
        line_map: list[int] = []  # 每个片段对应的原始行号偏移
        for offset, l in enumerate(lines):
            for piece in _break_line(l, TARGET):
                expanded.append(piece)
                line_map.append(offset)
        return _accumulate(expanded, line_map, start_line, heading)

    joined = "\n".join(lines)
    if len(joined) <= TARGET:
        return (
            [Chunk(joined, start_line, start_line + len(lines) - 1, heading)]
            if joined.strip()
            else []
        )

    out: list[Chunk] = []
    buf: list[str] = []
    buf_start = start_line
    size = 0
    fence = _FenceTracker()
    for offset, line in enumerate(lines):
        lineno = start_line + offset
        in_fence = fence.feed(line)
        # 不在代码围栏中间断开：切开的半截代码块既难读也影响匹配
        if size + len(line) > TARGET and buf and not in_fence:
            out.append(Chunk("\n".join(buf), buf_start, lineno - 1, heading))
            buf, size, buf_start = [], 0, lineno
        buf.append(line)
        size += len(line) + 1
    if any(l.strip() for l in buf):
        out.append(Chunk("\n".join(buf), buf_start, start_line + len(lines) - 1, heading))
    return out


def _accumulate(pieces: list[str], line_map: list[int], start_line: int, heading: str) -> list[Chunk]:
    """按目标大小累积片段成块。

    同一原行切出的段照原文直接相接，跨行才接 `\\n`；块的行号取首段与末段所在的原行，
    块末尾的空行不算进这一块。
    """
    out: list[Chunk] = []
    buf: list[int] = []  # 这一块里的片段下标
    size = 0
    previous_last_line = -1  # 上一块末段所在的原行（相对偏移）

    def emit() -> None:
        nonlocal previous_last_line
        kept = list(buf)
        while kept and not pieces[kept[-1]].strip():
            kept.pop()
        if not kept:
            return
        text = pieces[kept[0]]
        for before, after in zip(kept, kept[1:]):
            text += ("" if line_map[after] == line_map[before] else "\n") + pieces[after]
        chunk = Chunk(text, start_line + line_map[kept[0]], start_line + line_map[kept[-1]], heading)
        if line_map[kept[0]] == previous_last_line:
            chunk.extra["continues_line"] = True
        previous_last_line = line_map[kept[-1]]
        out.append(chunk)

    for i, piece in enumerate(pieces):
        if size + len(piece) > TARGET and buf:
            emit()
            buf, size = [], 0
        buf.append(i)
        size += len(piece) + 1
    emit()
    return out


def _merge_tiny(chunks: list[Chunk]) -> list[Chunk]:
    """把过短的碎片并进上一块，但**只在同一标题/符号内**合并。

    跨标题合并会把后一节的标题吞掉 —— 结构化文档里短章节很多，
    合并后检索命中的块会挂着错误的标题路径，坐标也跟着偏。
    """
    out: list[Chunk] = []
    for c in chunks:
        if (
            out
            and len(c.text.strip()) < MIN_CHARS
            and out[-1].heading == c.heading  # 同一节内才合并
            and len(out[-1].text) + len(c.text) <= TARGET * 1.5
        ):
            prev = out[-1]
            prev.text += _joint(prev, c) + c.text
            prev.line_end = c.line_end
            continue
        out.append(c)
    return [c for c in out if c.text.strip()]
