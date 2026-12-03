"""局域网其他主机调用示例（只需要 requests，不需要装 torch）。

    python client_example.py http://192.168.x.x:11555

key 的来路与服务端相同：先取环境变量 BGE_API_KEY，没设就读仓根的私有文件 .api-key。
在别的主机上跑时，把 key 放进 BGE_API_KEY（或同样位置的 .api-key）。
所有请求都带 X-API-Key，/health 也不例外。
"""
import os
import sys
from pathlib import Path

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11555"


def read_api_key() -> str:
    env = os.getenv("BGE_API_KEY", "")
    if env:
        return env
    key_file = Path(__file__).resolve().parent.parent / ".api-key"
    try:
        return key_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


API_KEY = read_api_key()
if not API_KEY:
    sys.exit("没有 key：设环境变量 BGE_API_KEY，或在仓根放 .api-key")
headers = {"X-API-Key": API_KEY}

print(requests.get(f"{BASE}/health", headers=headers, timeout=10).json())

resp = requests.post(
    f"{BASE}/embed",
    json={"texts": ["東京の天気", "Tokyo weather", "北京的天气"], "return_sparse": False},
    headers=headers,
    timeout=120,
).json()

import numpy as np

vecs = np.array(resp["dense"])
print(f"dim={resp['dim']} elapsed={resp['elapsed_ms']}ms")
print("余弦相似度矩阵(已归一化，直接点积):")
print(np.round(vecs @ vecs.T, 3))
