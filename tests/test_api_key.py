"""设了 BGE_API_KEY 时，全部入口都要 X-API-Key：REST 读、写、删、/health 与 MCP 端点。

key 只在测试进程里经 monkeypatch 设成假值，不读也不写真实配置。
"""
from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from service_stubs import install_stubs, seed, server

TEST_KEY = "test-only-not-a-real-key"

# (方法, 路径, 请求体, 带对 key 时期望的状态码)
REST_CASES = [
    ("GET", "/health", None, 200),
    ("GET", "/collections", None, 200),
    ("GET", "/collections/proj/doc_ids", None, 200),
    ("GET", "/collections/proj/documents/a.md", None, 200),
    ("GET", "/stats", None, 200),
    ("GET", "/sync/token", None, 200),
    ("POST", "/search", {"collection": "proj", "query": "text"}, 200),
    ("POST", "/embed", {"texts": ["hello"]}, 200),
    ("POST", "/index", {"collection": "proj", "documents": [{"doc_id": "c.md", "text": "c"}]}, 200),
    ("POST", "/prune", {"collection": "proj", "doc_ids": ["a.md", "b.md"]}, 200),
    ("DELETE", "/collections/proj?doc_ids=b.md", None, 200),
    ("GET", "/docs", None, 200),
]
REST_IDS = [f"{m} {p.split('?')[0]}" for m, p, _, _ in REST_CASES]

MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}
MCP_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test-api-key", "version": "0"},
    },
}


@pytest.fixture()
def keyed(monkeypatch, tmp_path):
    store, emb = install_stubs(monkeypatch, tmp_path, api_key=TEST_KEY)
    seed(store, "proj", {"a.md": {}, "b.md": {}})
    return TestClient(server.app)


def _send(client: TestClient, method: str, path: str, body, headers: dict):
    return client.request(method, path, json=body, headers=headers)


@pytest.mark.parametrize("method,path,body,ok_status", REST_CASES, ids=REST_IDS)
def test_rest_rejects_missing_key(keyed, method, path, body, ok_status):
    r = _send(keyed, method, path, body, {})
    assert r.status_code == 401, f"{method} {path} 不带 key 得到 {r.status_code}：{r.text[:200]}"


@pytest.mark.parametrize("method,path,body,ok_status", REST_CASES, ids=REST_IDS)
def test_rest_rejects_wrong_key(keyed, method, path, body, ok_status):
    r = _send(keyed, method, path, body, {"X-API-Key": TEST_KEY + "x"})
    assert r.status_code == 401, f"{method} {path} 带错 key 得到 {r.status_code}"


@pytest.mark.parametrize("method,path,body,ok_status", REST_CASES, ids=REST_IDS)
def test_rest_accepts_right_key(keyed, method, path, body, ok_status):
    r = _send(keyed, method, path, body, {"X-API-Key": TEST_KEY})
    assert r.status_code == ok_status, f"{method} {path} 带对 key 得到 {r.status_code}：{r.text[:200]}"


def test_empty_key_keeps_service_open(monkeypatch, tmp_path):
    """BGE_API_KEY 为空时行为不变：不带 key 照常放行。"""
    install_stubs(monkeypatch, tmp_path, api_key="")
    client = TestClient(server.app)
    assert client.get("/health").status_code == 200
    assert client.get("/collections").status_code == 200


def test_mcp_endpoint_requires_key(monkeypatch, tmp_path):
    install_stubs(monkeypatch, tmp_path, api_key=TEST_KEY)

    async def scenario():
        # session manager 一个进程只能 run 一次：MCP 放行的检查都放在这一条里
        async with server.mcp_app.session_manager.run():
            transport = httpx.ASGITransport(app=server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
                missing = await c.post("/mcp", json=MCP_INITIALIZE, headers=MCP_HEADERS)
                wrong = await c.post(
                    "/mcp", json=MCP_INITIALIZE, headers={**MCP_HEADERS, "X-API-Key": "nope"}
                )
                right = await asyncio.wait_for(
                    c.post("/mcp", json=MCP_INITIALIZE, headers={**MCP_HEADERS, "X-API-Key": TEST_KEY}),
                    timeout=20,
                )
                get_missing = await c.get("/mcp", headers={"Accept": "text/event-stream"})
        return missing, wrong, right, get_missing

    missing, wrong, right, get_missing = asyncio.run(scenario())
    assert missing.status_code == 401, f"MCP 不带 key 得到 {missing.status_code}：{missing.text[:200]}"
    assert wrong.status_code == 401, f"MCP 带错 key 得到 {wrong.status_code}"
    assert get_missing.status_code == 401, f"MCP GET 不带 key 得到 {get_missing.status_code}"
    assert right.status_code == 200, f"MCP 带对 key 得到 {right.status_code}：{right.text[:300]}"
    assert '"serverInfo"' in right.text, f"MCP initialize 没回 serverInfo：{right.text[:300]}"
