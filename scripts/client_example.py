"""局域网其他主机调用示例（只需要 requests，不需要装 torch）。

    python client_example.py http://192.168.x.x:11555
"""
import sys

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11555"
API_KEY = ""  # 服务端设了 BGE_API_KEY 就填这里
headers = {"X-API-Key": API_KEY} if API_KEY else {}

print(requests.get(f"{BASE}/health", timeout=10).json())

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
