"""encode 先按长度排序再分 batch，结果按输入次序还回去。

假分词器与假模型：每条文本带一个编号，模型把编号写进 CLS 向量与 sparse 权重，
从输出反推编号就知道结果有没有对回原来那一条。不加载真模型。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedder import BGEM3Embedder, QueryFirstLock  # noqa: E402


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    """文本 → [编号] * 字符数（token 数 = 字符数）；pad 时补 0 到本批最长。"""

    def __init__(self, ids: dict[str, int]) -> None:
        self.ids = ids
        self.batches: list[list[int]] = []  # 每批里各条的真实长度
        self.pad_tokens = 0

    def __call__(self, texts, truncation, max_length):
        return {"input_ids": [[self.ids[t]] * min(len(t), max_length) for t in texts]}

    def pad(self, features, padding, return_tensors):
        rows = features["input_ids"]
        lens = [len(r) for r in rows]
        width = max(lens)
        self.batches.append(lens)
        self.pad_tokens += sum(width - n for n in lens)
        ids = [r + [0] * (width - len(r)) for r in rows]
        mask = [[1] * n + [0] * (width - n) for n in lens]
        return FakeBatch(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))


class FakeOutput:
    def __init__(self, hidden) -> None:
        self.last_hidden_state = hidden


class FakeModel:
    """hidden[b, l] = [编号, 1, 0, ...]：归一化后 v[0]/v[1] 就是编号。"""

    def __call__(self, input_ids, attention_mask):
        b, n = input_ids.shape
        hidden = torch.zeros(b, n, 4)
        hidden[:, :, 0] = input_ids[:, :1].float()
        hidden[:, :, 1] = 1.0
        return FakeOutput(hidden)


def make_embedder(ids: dict[str, int]) -> BGEM3Embedder:
    emb = object.__new__(BGEM3Embedder)
    emb.device = "cpu"
    emb.max_length = 512
    emb._lock = QueryFirstLock()
    emb.tokenizer = FakeTokenizer(ids)
    emb.model = FakeModel()
    emb.sparse_linear = lambda h: h[..., :1]  # sparse 权重 = 编号
    emb._skip_ids = {0}
    return emb


LENGTHS = [50, 3, 200, 17, 3, 90, 1, 120, 64, 8, 33]


def texts_and_ids():
    texts = [f"{i:02d}" + "x" * n for i, n in enumerate(LENGTHS)]
    return texts, {t: i + 1 for i, t in enumerate(texts)}


def test_results_come_back_in_input_order():
    texts, ids = texts_and_ids()
    emb = make_embedder(ids)
    out = emb.encode(texts, batch_size=3, return_dense=True, return_sparse=True)
    got_dense = [round(v[0] / v[1]) for v in out["dense"]]
    got_sparse = [int(next(iter(s))) for s in out["sparse"]]
    want = [ids[t] for t in texts]
    assert got_dense == want, f"dense 次序对不上输入：{got_dense}"
    assert got_sparse == want, f"sparse 次序对不上输入：{got_sparse}"


def test_batches_are_built_from_length_sorted_texts():
    texts, ids = texts_and_ids()
    emb = make_embedder(ids)
    emb.encode(texts, batch_size=3)
    flat = [n for batch in emb.tokenizer.batches for n in batch]
    assert flat == sorted(flat), f"分 batch 前没按长度排序：{emb.tokenizer.batches}"


def test_sorting_cuts_padding():
    texts, ids = texts_and_ids()
    emb = make_embedder(ids)
    emb.encode(texts, batch_size=3)
    sorted_pad = emb.tokenizer.pad_tokens
    # 不排序时（按输入次序分 batch）要补的 pad
    lens = [len(t) for t in texts]
    unsorted_pad = sum(
        max(lens[i : i + 3]) * len(lens[i : i + 3]) - sum(lens[i : i + 3])
        for i in range(0, len(lens), 3)
    )
    assert sorted_pad < unsorted_pad, (sorted_pad, unsorted_pad)
