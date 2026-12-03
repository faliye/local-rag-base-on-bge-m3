"""X-API-Key 鉴权：REST 主服务（src.server）与单独起的 MCP HTTP 服务（src.mcp_server --http）共用这一份。"""
from __future__ import annotations

import hmac

from starlette.responses import JSONResponse

from . import config


def api_key_ok(provided: bytes | None) -> bool:
    """config.API_KEY 为空时不鉴权；设了就要求请求头 X-API-Key 与它相同（常数时间比较）。"""
    expected = config.API_KEY
    if not expected:
        return True
    if provided is None:
        return False
    return hmac.compare_digest(provided, expected.encode("utf-8"))


class RequireApiKey:
    """全部 HTTP 入口一律查 X-API-Key：REST 路由、/health、/docs 与挂在 / 下的 MCP 端点。

    做成整个 app 外层的 ASGI 中间件，而不是逐个路由挂依赖：
    Mount 进来的 MCP 应用不经过 FastAPI 的路由依赖，逐个挂会漏掉它。
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] in ("http", "websocket"):
            provided = next(
                (v for k, v in scope.get("headers", []) if k.lower() == b"x-api-key"),
                None,
            )
            if not api_key_ok(provided):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                    return
                response = JSONResponse(status_code=401, content={"detail": "invalid api key"})
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
