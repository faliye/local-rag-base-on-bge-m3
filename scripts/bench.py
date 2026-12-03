"""对比 GPU-fp16 与 CPU-fp32 的实际吞吐。

GTX 1050 是 Pascal(sm_61)，消费级 Pascal 的 FP16 算力只有 FP32 的 1/64。
fp16 在这张卡上主要是"让 2GB 显存装得下模型"，不一定比 CPU 快 —— 用实测决定跑哪边。

用法: .venv\\Scripts\\python.exe scripts\\bench.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.embedder import BGEM3Embedder

TEXTS = [
    "日本の税金の計算方法について教えてください。",
    "BGE-M3 is a multilingual embedding model supporting dense and sparse retrieval.",
    "在庫管理システムのパフォーマンスを改善する方法。",
    "如何在局域网内部署一个向量化服务？",
] * 8  # 32 条


def run(label: str, device: str, dtype: str, batch_size: int, max_length: int) -> None:
    try:
        emb = BGEM3Embedder(device=device, dtype=dtype, max_length=max_length)
    except Exception as exc:  # noqa: BLE001
        print(f"{label:<18} 跳过: {exc}")
        return
    emb.encode(TEXTS[:batch_size], batch_size=batch_size)  # warmup
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    emb.encode(TEXTS, batch_size=batch_size)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = ""
    if device == "cuda":
        peak = f"  峰值显存 {torch.cuda.max_memory_allocated()/1024**2:.0f}MB"
        torch.cuda.reset_peak_memory_stats()
    print(f"{label:<18} {dt:6.2f}s  {len(TEXTS)/dt:6.2f} 条/秒  (bs={batch_size}){peak}")
    del emb
    if device == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    print(f"torch {torch.__version__} cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB, "
              f"sm_{''.join(map(str, torch.cuda.get_device_capability(0)))})")
    print(f"样本 {len(TEXTS)} 条，max_length=512\n")

    for bs in (1, 2, 4):
        run(f"GPU fp16 bs{bs}", "cuda", "fp16", bs, 512)
    run("CPU fp32 bs4", "cpu", "fp32", 4, 512)
    run("CPU fp32 bs8", "cpu", "fp32", 8, 512)


if __name__ == "__main__":
    main()
