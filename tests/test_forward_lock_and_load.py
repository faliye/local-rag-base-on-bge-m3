"""reranker 与 embedder 共用一把前向锁；模型直接建在目标设备上；CPU 线程数有上限。

不加载真模型、不碰显卡：transformers 的 from_pretrained 换成假的，假模型每次前向
sleep 固定时长，并记下同一时刻有几个前向在跑。
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.utils._device as torch_device_ctx
import transformers

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src import embedder as embedder_module  # noqa: E402
from src import reranker as reranker_module  # noqa: E402

BATCH_SECONDS = 0.1
MARGIN_SECONDS = 0.1


class _Encoding(dict):
    def to(self, device):
        return self


class _FakeTokenizer:
    cls_token_id = eos_token_id = pad_token_id = unk_token_id = sep_token_id = None

    def __call__(self, texts, *pairs, **kwargs):
        n = len(texts) if isinstance(texts, list) else 1
        ids = torch.ones((n, 4), dtype=torch.long)
        return _Encoding(input_ids=ids, attention_mask=torch.ones_like(ids))

    def pad(self, features, **kwargs):
        return self(list(features["input_ids"]))


class _Forwards:
    """两个假模型共用：记下同时在跑的前向数的最大值。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.first_rerank_at: float | None = None

    def run(self, kind: str) -> None:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if kind == "rerank" and self.first_rerank_at is None:
                self.first_rerank_at = time.perf_counter()
        time.sleep(BATCH_SECONDS)
        with self._lock:
            self.active -= 1


class _FakeModel:
    config = SimpleNamespace(hidden_size=8)

    def __init__(self, kind: str, forwards: _Forwards) -> None:
        self.kind, self.forwards = kind, forwards
        self.built_on: torch.device | None = None

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        self.forwards.run(self.kind)
        n = input_ids.shape[0]
        if self.kind == "rerank":
            return SimpleNamespace(logits=torch.zeros((n, 1)))
        return SimpleNamespace(last_hidden_state=torch.ones((n, 4, 8)))


def _context_device() -> torch.device | None:
    """此刻生效的 torch.device 上下文给的缺省设备；没有上下文时是 None。"""
    for mode in torch.overrides._get_current_function_mode_stack():
        if isinstance(mode, torch_device_ctx.DeviceContext):
            return mode.device
    return None


def _fake_from_pretrained(model: _FakeModel):
    def load(*args, **kwargs):
        model.built_on = _context_device()
        return model

    return load


@pytest.fixture()
def models(monkeypatch, tmp_path):
    def build(device: str):
        forwards = _Forwards()
        emb_model = _FakeModel("embed", forwards)
        rr_model = _FakeModel("rerank", forwards)
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                            lambda *a, **k: _FakeTokenizer())
        monkeypatch.setattr(embedder_module.AutoModel, "from_pretrained",
                            _fake_from_pretrained(emb_model))
        monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained",
                            _fake_from_pretrained(rr_model))
        monkeypatch.setattr(config, "MODEL_DIR", tmp_path)  # 没有 sparse_linear.pt
        monkeypatch.setattr(config, "RERANK_MODEL_DIR", tmp_path)
        monkeypatch.setattr(config, "RERANK_DEVICE", device)
        dtype = "fp16" if device == "cuda" else "fp32"
        emb = embedder_module.BGEM3Embedder(model_path=str(tmp_path), device=device, dtype=dtype)
        rr = reranker_module.Reranker()
        return emb, rr, emb_model, rr_model, forwards

    return build


def test_rerank_and_writer_encode_never_run_together(models):
    emb, rr, _, _, forwards = models("cpu")
    stop = threading.Event()
    deadline = time.perf_counter() + 20

    def writer() -> None:
        while not stop.is_set() and time.perf_counter() < deadline:
            emb.encode(["w"] * 6, batch_size=1)

    t = threading.Thread(target=writer, name="fake-writer", daemon=True)
    t.start()
    time.sleep(BATCH_SECONDS / 2)
    for _ in range(3):
        assert len(rr.score("q", ["d"] * 8, batch_size=4)) == 8
        time.sleep(0.02)
    stop.set()
    t.join(timeout=30)
    assert forwards.max_active == 1, f"reranker 与写入编码同时前向（最多 {forwards.max_active} 个）"


def test_rerank_waits_at_most_one_writer_batch(models):
    """检索优先：写入方连续编码时，精排最多等写入方手里那一个 batch。"""
    emb, rr, _, _, forwards = models("cpu")
    stop = threading.Event()
    deadline = time.perf_counter() + 20

    def writer() -> None:
        while not stop.is_set() and time.perf_counter() < deadline:
            emb.encode(["w"] * 10, batch_size=1)

    t = threading.Thread(target=writer, name="fake-writer", daemon=True)
    t.start()
    time.sleep(BATCH_SECONDS / 2)
    waits = []
    for _ in range(4):
        forwards.first_rerank_at = None
        started = time.perf_counter()
        rr.score("q", ["d"] * 4, batch_size=4)
        waits.append(forwards.first_rerank_at - started)
        time.sleep(0.03)
    stop.set()
    t.join(timeout=30)
    assert max(waits) <= BATCH_SECONDS + MARGIN_SECONDS, [round(w * 1000) for w in waits]


def test_query_encode_and_rerank_share_one_lock(models):
    emb, rr, *_ = models("cpu")
    assert rr._lock is emb._lock is embedder_module.FORWARD_LOCK


def test_models_are_built_inside_target_device_context(models):
    """from_pretrained 在 torch.device(目标设备) 里调：参数直接建在卡上，不先在 CPU 建一份。

    只进上下文、不分配张量，测试进程不碰显卡。
    """
    _, _, emb_model, rr_model, _ = models("cuda")
    assert emb_model.built_on is not None and emb_model.built_on.type == "cuda"
    assert rr_model.built_on is not None and rr_model.built_on.type == "cuda"


def _thread_env(extra: dict[str, str]) -> list[str]:
    env = {k: v for k, v in os.environ.items()
           if k not in config.CPU_THREAD_ENV_VARS and k != "BGE_CPU_THREADS"}
    env.update(extra)
    code = (
        "import os, src; "
        "print(' '.join(str(os.environ.get(v)) for v in "
        "('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=120, check=True)
    return out.stdout.split()


@pytest.mark.parametrize(
    "extra,want",
    [
        ({}, ["2", "2", "2"]),
        ({"BGE_CPU_THREADS": "3"}, ["3", "3", "3"]),
        ({"OPENBLAS_NUM_THREADS": "5"}, ["2", "5", "2"]),
        ({"BGE_CPU_THREADS": "0"}, ["None", "None", "None"]),
    ],
)
def test_importing_package_limits_blas_threads(extra, want):
    assert _thread_env(extra) == want
