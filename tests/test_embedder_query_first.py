"""写入方连续编码时，检索的查询编码最多等写入方手里那一个 batch。

不加载真模型：把 transformers 的两个 from_pretrained 换成假的，走真的
BGEM3Embedder 构造与 encode，锁就是构造时建的那一把。假模型每个 batch
固定 sleep BATCH_SECONDS。
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import embedder as embedder_module  # noqa: E402

BATCH_SECONDS = 0.2
# 线程唤醒与调度的余量；Windows 计时粒度约 15ms
MARGIN_SECONDS = 0.1
QUERY_ROUNDS = 12
# 写入方最长跑这么久；锁不公平时检索可能一直抢不到，到点写入方停下，检索才拿得到
WRITER_DEADLINE_SECONDS = 30.0


class _Encoding(dict):
    def to(self, device):
        return self


class _FakeTokenizer:
    cls_token_id = eos_token_id = pad_token_id = unk_token_id = sep_token_id = None

    def __call__(self, texts, **kwargs):
        n = len(texts) if isinstance(texts, list) else 1
        ids = torch.ones((n, 4), dtype=torch.long)
        return _Encoding(input_ids=ids, attention_mask=torch.ones_like(ids))

    def pad(self, features, **kwargs):
        # 多于一个 batch 时 encode 先分词、排序，再逐批 pad
        return self(list(features["input_ids"]))


class _SleepyModel:
    """每个 batch 固定 sleep；记下每个线程最近一次进入前向的时刻。"""

    config = SimpleNamespace(hidden_size=8)

    def __init__(self) -> None:
        self.entered_at: dict[int, float] = {}

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        self.entered_at[threading.get_ident()] = time.perf_counter()
        time.sleep(BATCH_SECONDS)
        return SimpleNamespace(last_hidden_state=torch.ones((input_ids.shape[0], 4, 8)))


@pytest.fixture()
def fake_embedder(monkeypatch, tmp_path):
    model = _SleepyModel()
    monkeypatch.setattr(
        embedder_module.AutoTokenizer, "from_pretrained", lambda *a, **k: _FakeTokenizer()
    )
    monkeypatch.setattr(embedder_module.AutoModel, "from_pretrained", lambda *a, **k: model)
    # sparse_linear.pt 不存在 → 不载 sparse 头
    monkeypatch.setattr(embedder_module.config, "MODEL_DIR", tmp_path)
    emb = embedder_module.BGEM3Embedder(model_path=str(tmp_path), device="cpu", dtype="fp32")
    return emb, model


def test_query_waits_at_most_one_writer_batch(fake_embedder):
    emb, model = fake_embedder
    stop = threading.Event()
    deadline = time.perf_counter() + WRITER_DEADLINE_SECONDS

    def writer() -> None:
        # 一次编码 10 个 batch：每个 batch 放锁后立刻又要锁，与真实的索引写入一样
        while not stop.is_set() and time.perf_counter() < deadline:
            emb.encode(["w"] * 10, batch_size=1)

    t = threading.Thread(target=writer, name="fake-writer", daemon=True)
    t.start()
    time.sleep(BATCH_SECONDS / 2)  # 让写入方先拿到锁

    waits = []
    me = threading.get_ident()
    for _ in range(QUERY_ROUNDS):
        started = time.perf_counter()
        emb.encode(["q"], query=True)
        waits.append(model.entered_at[me] - started)
        time.sleep(0.03)
    stop.set()
    t.join(timeout=WRITER_DEADLINE_SECONDS + 20)

    worst = max(waits)
    assert worst <= BATCH_SECONDS + MARGIN_SECONDS, (
        f"检索等锁最长 {worst * 1000:.0f}ms，超过一个 batch（{BATCH_SECONDS * 1000:.0f}ms）"
        f"加余量 {MARGIN_SECONDS * 1000:.0f}ms；各轮等待（ms）："
        f"{[round(w * 1000) for w in waits]}"
    )


def test_writer_still_progresses_between_queries(fake_embedder):
    """检索有间隔时，写入方照常往前走，不会被饿死。"""
    emb, model = fake_embedder
    done = threading.Event()

    def writer() -> None:
        emb.encode(["w"] * 6, batch_size=1)
        done.set()

    t = threading.Thread(target=writer, name="fake-writer", daemon=True)
    t.start()
    for _ in range(3):
        emb.encode(["q"], query=True)
        time.sleep(BATCH_SECONDS)
    assert done.wait(timeout=6 * BATCH_SECONDS + 3), "写入方 6 个 batch 没在时限内编完"
    t.join(timeout=5)
