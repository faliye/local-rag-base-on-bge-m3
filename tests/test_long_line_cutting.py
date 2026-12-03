"""超长行硬切不切开字素；切出的段在块里照原文相接；行号全程按 `\\n` 数。

    .venv\\Scripts\\python.exe -m pytest tests/test_long_line_cutting.py -v
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import TARGET, _break_line, _grapheme_cut, chunk_file
from src.indexer import _split_text_by_tokens

# 段首不许出现的字符：组合字符、异体字选择符、连接符、键帽
_JOINERS = {"\u200d", "\u20e3"} | {chr(c) for c in range(0xFE00, 0xFE10)}


def _starts_badly(piece: str) -> bool:
    c = piece[0]
    return c in _JOINERS or unicodedata.category(c) in ("Mn", "Me", "Mc")


# 每个样本的簇放在默认硬切点 TARGET 的两侧，硬切会落进簇里
CLUSTERS = {
    "warning_sign_with_variation_selector": "\u26a0\ufe0f",
    "kana_with_combining_voiced_mark": "か\u3099",
    "family_joined_by_zero_width_joiners": "\U0001f468\u200d\U0001f469\u200d\U0001f467",
    "keycap_digit_with_variation_selector": "1\ufe0f\u20e3",
}


def _lines_around_cut(cluster: str, cut: int, total: int) -> list[str]:
    """长 total 的行，簇里每两个字符之间都轮一次正好落在下标 cut 上。"""
    lines = []
    for k in range(1, len(cluster)):
        head = "x" * (cut - k)
        lines.append(head + cluster + "y" * (total - len(head) - len(cluster)))
    return lines


@pytest.mark.parametrize("case", sorted(CLUSTERS))
def test_break_line_keeps_clusters_whole(case: str) -> None:
    cluster = CLUSTERS[case]
    for line in _lines_around_cut(cluster, TARGET, TARGET + 300):
        pieces = _break_line(line, TARGET)
        assert len(pieces) > 1
        assert "".join(pieces) == line
        for piece in pieces[1:]:
            assert not _starts_badly(piece), (case, [hex(ord(ch)) for ch in piece[:3]])
        for piece in pieces[:-1]:
            assert not piece.endswith("\u200d")
        assert any(cluster in piece for piece in pieces), case


@pytest.mark.parametrize("case", sorted(CLUSTERS))
def test_token_split_keeps_clusters_whole(case: str) -> None:
    cluster = CLUSTERS[case]
    budget = 100
    # 每个字符算 1 个 token；行长 2*budget，对半切的下标正好是 budget
    for line in _lines_around_cut(cluster, budget, 2 * budget):
        pieces = _split_text_by_tokens(line, len, budget, first_line=7)
        assert "".join(p for p, _, _ in pieces) == line
        assert all(lo == hi == 7 for _, lo, hi in pieces)
        for piece, _, _ in pieces[1:]:
            assert not _starts_badly(piece), (case, [hex(ord(ch)) for ch in piece[:3]])
        assert any(cluster in p for p, _, _ in pieces), case


def test_cut_point_does_not_split_crlf_or_surrogate_pair() -> None:
    assert _grapheme_cut("ab\r\ncd", 3) == 2
    assert _grapheme_cut("a" + chr(0xD83D) + chr(0xDE00) + "b", 2) == 1  # 代理对
    assert _grapheme_cut("\U0001f1ef\U0001f1f5\U0001f1fa\U0001f1f8", 3) == 2  # 两面国旗之间才能切


def test_japanese_quote_marks_are_break_points() -> None:
    sentence = "彼は「これでいい」と言った』"
    line = ("あ" * 40 + sentence) * 40
    pieces = _break_line(line, TARGET)
    assert "".join(pieces) == line
    assert all(p.endswith(("」", "』")) for p in pieces[:-1])


def _check_chunks_against_source(text: str, path: str) -> list:
    """每块正文是原文的子串，起止行与原文按 `\\n` 数的行号一致。"""
    source_lines = text.split("\n")
    chunks = chunk_file(text, path)
    assert chunks
    for c in chunks:
        assert c.text in text, (c.line_start, c.line_end, c.text[:30])
        span = "\n".join(source_lines[c.line_start - 1 : c.line_end])
        assert c.text in span, (c.line_start, c.line_end, c.text[:30])
        assert c.text.count("\n") == c.line_end - c.line_start, (c.line_start, c.line_end)
    return chunks


def test_form_feed_does_not_shift_line_numbers() -> None:
    body = "\n".join(f"第 {i} 行的正文，写长一点让它要切成好几块。" * 3 for i in range(60))
    text = "开头\x0c仍是第一行\n" + body + "\n\x0c\n" + body + "\n"
    for path in ("notes.txt", "notes.md"):
        chunks = _check_chunks_against_source(text, path)
        assert chunks[-1].line_end == text.count("\n")


def test_python_form_feed_marks_line_up() -> None:
    funcs = "\n\n".join(f"def f{i}():\n    # {'说明' * 30}\n    return {i}\n\x0c" for i in range(30))
    text = '"""模块说明"""\n\n' + funcs + "\n"
    chunks = _check_chunks_against_source(text, "mod.py")
    for c in chunks:
        if c.heading.startswith("f"):
            assert text.split("\n")[c.line_start - 1].startswith("def "), (c.line_start, c.heading)


def test_line_separator_does_not_shift_line_numbers() -> None:
    para = "这一段里有行分隔符 但对编辑器来说还是同一行，" * 8
    text = "# 标题\n\n" + "\n\n".join(f"{i}. {para}" for i in range(40)) + "\n"
    for path in ("notes.md", "notes.txt"):
        _check_chunks_against_source(text, path)


def test_twenty_thousand_character_chinese_line() -> None:
    long_line = "".join(f"第{i}条记录的说明，" for i in range(2200))[:20000]
    no_punctuation = "\u6c49" * 20000
    for line in (long_line, no_punctuation):
        # 长行后面跟空行再接下一节：块末尾的空行不算进块
        text = "# 标题\n\n前一行\n" + line + "\n\n## 下一节\n\n后一行\n"
        chunks = _check_chunks_against_source(text, "big.md")
        long_chunks = [c for c in chunks if c.line_start <= 4 <= c.line_end]
        assert len(long_chunks) > 1
        # 同一原行切出的块都止于第 4 行
        assert all(c.line_end == 4 for c in long_chunks), [(c.line_start, c.line_end) for c in long_chunks]
        # 各块里属于第 4 行的那一段，按次序直接拼起来就是原行
        parts = [c.text.split("\n")[4 - c.line_start] for c in long_chunks]
        assert "".join(parts) == line


def test_short_tail_of_long_line_rejoins_on_the_same_line() -> None:
    """一行 870 字切成 800 与 70，下一行是空行再接标题：短尾并回去时照原文相接，行号不跑到空行上。"""
    long_line = "代" * 799 + "。" + "尾" * 70
    text = "## 一节\n\n前面一段。\n" + long_line + "\n\n### 下一节\n\n正文。\n"
    chunks = _check_chunks_against_source(text, "notes.md")
    holders = [c for c in chunks if "尾" in c.text]
    assert len(holders) == 1
    assert holders[0].text == long_line
    assert (holders[0].line_start, holders[0].line_end) == (4, 4)
