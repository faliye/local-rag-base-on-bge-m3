"""慢的 MCP 工具调用进行中，事件循环照样及时响应别的请求。

MCP SDK 对同步工具是在事件循环上直接调用的；工具一慢，同进程的 REST
（含 /health）全部跟着停。这里让 list_collections 背后的 store 每次 sleep
SLOW_SECONDS，同时经 ASGI 内存传输发 /health，量它多久回来。
"""
from __future__ import annotations

import asyncio
import time

import httpx

from service_stubs import install_stubs, mcp_server, server

SLOW_SECONDS = 2.0
HEALTH_LIMIT_SECONDS = 0.5


class _SlowStore:
    def collections(self) -> list[dict]:
        time.sleep(SLOW_SECONDS)
        return [{"collection": "slow", "chunks": 0, "docs": 0, "updated_at": None}]


def test_health_answers_while_slow_mcp_tool_runs(monkeypatch, tmp_path):
    install_stubs(monkeypatch, tmp_path)
    monkeypatch.setattr(mcp_server, "get_store", lambda: _SlowStore())

    async def scenario():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            started = time.perf_counter()
            # 先排慢工具、再排 /health：事件循环先跑慢工具那一步
            slow = asyncio.ensure_future(mcp_server.mcp.call_tool("list_collections", {}))
            health = asyncio.ensure_future(client.get("/health"))
            response = await health
            health_elapsed = time.perf_counter() - started
            result = await slow
            slow_elapsed = time.perf_counter() - started
        return response, health_elapsed, result, slow_elapsed

    response, health_elapsed, result, slow_elapsed = asyncio.run(scenario())

    assert response.status_code == 200, response.text
    assert slow_elapsed >= SLOW_SECONDS, f"慢工具只跑了 {slow_elapsed:.2f}s，桩没生效"
    assert "slow" in str(result), f"慢工具的结果不对：{result!r}"
    assert health_elapsed < HEALTH_LIMIT_SECONDS, (
        f"慢 MCP 工具（{SLOW_SECONDS}s）进行中，/health 用了 {health_elapsed * 1000:.0f}ms，"
        f"超过 {HEALTH_LIMIT_SECONDS * 1000:.0f}ms：工具占住了事件循环"
    )


def test_every_mcp_tool_is_async():
    """新加的工具也要是 async 的，否则又会在事件循环上跑。"""
    tools = mcp_server.mcp._tool_manager.list_tools()
    sync_tools = [t.name for t in tools if not t.is_async]
    assert tools, "没取到任何 MCP 工具"
    assert not sync_tools, f"这些 MCP 工具是同步函数，会占住事件循环：{sync_tools}"
