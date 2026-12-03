"""下载模型到项目内 models/ 目录。

    python scripts/download_model.py             # bge-m3（约 2.2GB，必需）
    python scripts/download_model.py --reranker  # bge-reranker-base（可选精排）
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # 必须先导入：它负责把 HF 缓存钉在项目目录内

from huggingface_hub import snapshot_download

# 该仓库只提供 .bin，没有 safetensors（另有 onnx/ 目录，CPU 路线可用）
EMBED_ALLOW = [
    "config.json",
    "pytorch_model.bin",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "sparse_linear.pt",  # sparse(lexical weights) 用
]

RERANK_ALLOW = [
    "config.json",
    "model.safetensors",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def fetch(repo_id: str, target: Path, allow: list[str]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id, local_dir=str(target), allow_patterns=allow, max_workers=4
    )
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"done -> {path}  ({size / 1024**3:.2f} GB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reranker", action="store_true", help="改为下载精排模型")
    args = ap.parse_args()

    if args.reranker:
        fetch(config.RERANK_MODEL_ID, config.RERANK_MODEL_DIR, RERANK_ALLOW)
    else:
        fetch(config.MODEL_ID, config.MODEL_DIR, EMBED_ALLOW)


if __name__ == "__main__":
    main()
