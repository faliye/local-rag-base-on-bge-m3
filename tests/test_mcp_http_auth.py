"""单独起的 `python -m src.mcp_server --http` 也要查 X-API-Key。

不真起服务：把 uvicorn.run 换成桩，拿到 main() 交给它的应用，用进程内的 TestClient 去敲。
mcp.run 换成直接报错的桩：走回不鉴权的老路时测试红，而不是真的去占 11556 端口。
不跑 lifespan（session manager 一个进程只能 run 一次，test_api_key 已经用了）：
带对 key 的请求打一个不存在的路径，回 404 就说明过了鉴权、进了 MCP 应用。
"""
from __future__ import annotations

import sys

import pytest
import uvicorn
from fastapi.testclient import TestClient

from service_stubs import install_stubs, mcp_server
import src

TEST_KEY = "test-only-not-a-real-key"


@pytest.fixture()
def http_app(monkeypatch, tmp_path):
    install_stubs(monkeypatch, tmp_path, api_key=TEST_KEY)
    captured = {}

    def fake_uvicorn_run(app, **kw):
        captured["app"], captured["kw"] = app, kw

    def refuse_mcp_run(*a, **kw):
        raise AssertionError(f"--http 走了 mcp.run{a}{kw}：那条路径不鉴权")

    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)
    monkeypatch.setattr(mcp_server.mcp, "run", refuse_mcp_run)
    monkeypatch.setattr(src, "setup_logging", lambda name=None: None)
    monkeypatch.setattr(sys, "argv", ["src.mcp_server", "--http"])
    mcp_server.main()
    assert captured["kw"]["port"] == mcp_server.mcp.settings.port
    return TestClient(captured["app"])


def test_mcp_http_rejects_missing_or_wrong_key(http_app):
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    headers = {"Accept": "application/json, text/event-stream"}
    assert http_app.post("/mcp", json=init, headers=headers).status_code == 401
    wrong = {**headers, "X-API-Key": TEST_KEY + "x"}
    assert http_app.post("/mcp", json=init, headers=wrong).status_code == 401
    assert http_app.get("/mcp").status_code == 401


def test_mcp_http_lets_right_key_through(http_app):
    r = http_app.get("/no-such-path", headers={"X-API-Key": TEST_KEY})
    assert r.status_code == 404, f"带对 key 得到 {r.status_code}：{r.text[:200]}"
