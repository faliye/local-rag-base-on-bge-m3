"""FastAPI 服务：局域网内其他主机调用本机 GPU 做 BGE-M3 向量化。

启动：  .venv\\Scripts\\python.exe -m src.server
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import config, indexer
from .embedder import get_embedder
from .mcp_server import mcp as mcp_app
from .reranker import is_available as rerank_available
from .store import _now, get_store
from .writequeue import get_write_queue

@asynccontextmanager
async def lifespan(_: FastAPI):
    emb = get_embedder()
    emb.encode(["warmup"], batch_size=1)  # 预热，避免首个请求慢
    print(f"[bge-m3] ready on {emb.device} dtype={emb.torch_dtype} dim={emb.dim}")
    # MCP 与 REST 同进程：2GB 显存装不下两份模型（各 1.09GB，两个进程会挤到
    # 1.87GB 触发溢出，检索从 10ms 掉到 4s）。挂载共用同一个 embedder 实例。
    async with mcp_app.session_manager.run():
        yield


app = FastAPI(title="BGE-M3 Embedding Service", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def require_key_for_mcp(request: Request, call_next):
    """/mcp 是挂载的子应用，路由上的 Depends(auth) 管不到它，在这里统一校验。"""
    path = request.url.path
    if config.API_KEY and (path == "/mcp" or path.startswith("/mcp/")):
        if request.headers.get("x-api-key") != config.API_KEY:
            return JSONResponse(status_code=401, content={"detail": "invalid api key"})
    return await call_next(request)


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    """按 Content-Length 拒掉超大请求，避免读进内存后才发现太大。"""
    cl = request.headers.get("content-length")
    if cl and int(cl) > config.MAX_BODY_MB * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content={"detail": f"请求体超过上限 {config.MAX_BODY_MB}MB"},
        )
    return await call_next(request)


def check_texts(texts: list[str]) -> None:
    if len(texts) > config.MAX_TEXTS_PER_REQUEST:
        raise HTTPException(
            413, f"单次最多 {config.MAX_TEXTS_PER_REQUEST} 条，收到 {len(texts)}"
        )
    for t in texts:
        if len(t) > config.MAX_CHARS_PER_TEXT:
            raise HTTPException(
                413, f"单条文本最长 {config.MAX_CHARS_PER_TEXT} 字符，收到 {len(t)}"
            )


def auth(x_api_key: str | None = Header(default=None)) -> None:
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(status_code=401, detail="invalid api key")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="待编码文本")
    return_dense: bool = True
    return_sparse: bool = False
    batch_size: int | None = None
    max_length: int | None = None


class EmbedResponse(BaseModel):
    model: str
    dim: int
    count: int
    elapsed_ms: float
    dense: list[list[float]] | None = None
    sparse: list[dict[str, float]] | None = None


# 兼容 OpenAI /v1/embeddings 的最小实现，方便现成客户端直接接
class OpenAIEmbedRequest(BaseModel):
    input: str | list[str]
    model: str = "bge-m3"
    encoding_format: Literal["float"] = "float"


@app.get("/health")
def health() -> dict:
    emb = get_embedder()
    info: dict = {
        "status": "ok",
        "device": emb.device,
        "dtype": str(emb.torch_dtype).replace("torch.", ""),
        "max_length": emb.max_length,
        "sparse_available": emb.sparse_linear is not None,
        "rerank_available": rerank_available(),
        "limits": {
            "max_body_mb": config.MAX_BODY_MB,
            "max_texts_per_request": config.MAX_TEXTS_PER_REQUEST,
            "max_chars_per_text": config.MAX_CHARS_PER_TEXT,
            "max_length_tokens": emb.max_length,
            "token_budget": config.TOKEN_BUDGET,
        },
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_allocated_mb"] = round(torch.cuda.memory_allocated() / 1024**2, 1)
        info["gpu_mem_reserved_mb"] = round(torch.cuda.memory_reserved() / 1024**2, 1)
    return info


@app.post("/embed", response_model=EmbedResponse, dependencies=[Depends(auth)])
def embed(req: EmbedRequest) -> EmbedResponse:
    check_texts(req.texts)
    emb = get_embedder()
    t0 = time.perf_counter()
    try:
        out = emb.encode(
            req.texts,
            batch_size=req.batch_size,
            return_dense=req.return_dense,
            return_sparse=req.return_sparse,
            max_length=req.max_length,
        )
    except torch.cuda.OutOfMemoryError as exc:  # 2GB 卡上很容易踩到
        torch.cuda.empty_cache()
        raise HTTPException(
            status_code=507, detail=f"GPU OOM，调小 batch_size/max_length: {exc}"
        ) from exc
    return EmbedResponse(
        model=config.MODEL_ID,
        dim=emb.dim,
        count=len(req.texts),
        elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
        dense=out.get("dense"),
        sparse=out.get("sparse"),
    )


@app.post("/v1/embeddings", dependencies=[Depends(auth)])
def openai_embeddings(req: OpenAIEmbedRequest) -> dict:
    texts = [req.input] if isinstance(req.input, str) else req.input
    check_texts(texts)
    emb = get_embedder()
    vectors = emb.encode(texts)["dense"]
    return {
        "object": "list",
        "model": req.model,
        "data": [
            {"object": "embedding", "index": i, "embedding": v}
            for i, v in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


class Document(BaseModel):
    doc_id: str = Field(..., description="稳定唯一 ID，建议用相对路径或业务主键")
    text: str
    metadata: dict = Field(default_factory=dict)


class IndexRequest(BaseModel):
    collection: str
    documents: list[Document] = Field(..., min_length=1)
    chunk: bool = True


class SearchRequest(BaseModel):
    collection: str
    query: str
    top_k: int = Field(10, ge=1, le=50)
    doc_id_prefix: str | None = None
    where: dict | None = None
    hybrid: bool = True
    sparse_weight: float = Field(0.3, ge=0.0, le=1.0, description="稀疏分数的融合权重")
    head_weight: float | None = Field(None, ge=0.0, le=1.0, description="符号名命中加权")
    path_weight: float | None = Field(None, ge=0.0, le=1.0, description="路径命中加权")
    rerank: bool = False
    verbose: bool = Field(
        False, description="返回分项分数（dense/sparse/head/path/retrieval）。默认关，约省 5% 体积"
    )


@app.post("/index", dependencies=[Depends(auth)])
def index_documents(req: IndexRequest) -> dict:
    check_texts([d.text for d in req.documents])
    docs = [d.model_dump() for d in req.documents]
    # 走写入队列：单线程顺序执行，plan→编码→upsert→清尾块天然原子。
    # 请求线程在这里等自己那个 future，所以返回值和同步调用完全一样。
    return get_write_queue().submit(
        lambda: indexer.upsert(req.collection, docs, chunk=req.chunk),
        label=f"index {req.collection} ({len(docs)} docs)",
    )


@app.post("/search", dependencies=[Depends(auth)])
def search(req: SearchRequest) -> dict:
    return indexer.search(
        req.collection, req.query, top_k=req.top_k,
        doc_id_prefix=req.doc_id_prefix, where=req.where, hybrid=req.hybrid,
        sparse_weight=req.sparse_weight, rerank=req.rerank,
        head_weight=req.head_weight, path_weight=req.path_weight,
        verbose=req.verbose,
    )


class PruneRequest(BaseModel):
    collection: str
    doc_ids: list[str] = Field(..., description="本次扫描到的全部 doc_id，不在列表里的会被删除")
    suffixes: list[str] | None = Field(
        None, description="限定作用范围，如 ['.java','.ts']；不传则整个 collection"
    )
    since_rev: int | None = Field(
        None,
        description="并发保护（推荐）：扫描前从 GET /sync/token 取的 rev。"
        "此后被写入的文档不会被删 —— 那是别的会话刚索引的新文件，不是过期文件。"
        "与任何机器的时钟无关。",
    )
    updated_before: str | None = Field(
        None,
        description="并发保护（旧方式，兼容保留）：扫描起始时刻（ISO8601 UTC）。"
        "依赖时钟单调，NTP 往回跳时失效，新代码请用 since_rev。",
    )


@app.post("/prune", dependencies=[Depends(auth)])
def prune(req: PruneRequest) -> dict:
    """删掉仓库里已不存在的文档。增量同步的第三种情况（新增/修改/删除）。"""
    # prune 也走写入队列：它同样是写操作，不走队列的话会插进别人
    # 正在编码的 upsert 中间执行 —— 结果靠修订号还能保证对，但顺序是乱的。
    if req.since_rev is not None:
        # 修订号路径：与时钟完全无关，没有夹取逻辑可言
        return get_write_queue().submit(
            lambda: get_store().prune(
                req.collection, req.doc_ids, req.suffixes, since_rev=req.since_rev
            ),
            label=f"prune {req.collection}",
        )

    before = req.updated_before
    now = _now()
    clamped = False
    # 未来时刻在语义上讲不通（扫描不可能开始于服务端的将来），夹掉并告警。
    #
    # 注意这**不是**时钟偏差的修复，只是个告警器：客户端时钟快 Δ 时送来的是
    # 「扫描起点+Δ」，而 prune 发生在几十分钟之后，这个值多半早已不在未来，
    # 夹子根本不触发；即便触发，夹成"现在"之后同步期间写入的文件仍全部
    # 落在保护线之前，照样被删。两种情况结果一样。
    # 真正的修复是令牌由 GET /sync/token 签发，让比较的两个值同出一个时钟。
    if before and before > now:
        before, clamped = now, True
    out = get_write_queue().submit(
        lambda: get_store().prune(req.collection, req.doc_ids, req.suffixes, before),
        label=f"prune {req.collection}",
    )
    if clamped:
        out["clock_warning"] = (
            f"客户端送来的 updated_before={req.updated_before} 晚于服务端当前时刻，"
            f"已夹到 {now}。请改用 GET /sync/token 取令牌，不要用本机时钟。"
        )
    return out


@app.get("/sync/token", dependencies=[Depends(auth)])
def sync_token() -> dict:
    """签发同步令牌：客户端**开始扫描仓库之前**取一次，收尾 prune 时原样送回。

    prune 的并发保护要比较「文档更新时刻」和「本次扫描起始时刻」。
    如果后者由客户端自己的时钟产生，这个比较就跨了两台机器的时钟 ——
    客户端时钟一旦快于服务端，保护会被削弱，别的会话刚索引的新文件会被误删。
    实测两台机器有 0.6~1s 偏移，方向恰好在安全侧，但那是运气：
    自启动的 Windows 机没有 NTP 保证，方向随时可能反转。

    返回的 `rev` 是**单调修订号**（每次写入 +1），这才是应该用的字段：
    时间戳的正确性还依赖时钟单调递增，而 NTP 校正会让墙上时钟往回跳，
    跳完之后写入的文档会拿到更早的时刻，保护同样失效。
    修订号只由写入次数决定，与任何时钟无关（同 etcd/Kubernetes 的 resourceVersion）。

    `token` 仅为兼容旧客户端保留。
    """
    return {
        "rev": get_store().current_rev(),
        "token": _now(),
        "issued_by": "server",
    }


@app.get("/collections/{collection}/doc_ids", dependencies=[Depends(auth)])
def doc_ids(collection: str) -> list[str]:
    """列出 collection 里所有 doc_id —— 用于核对"期望的文件到底在不在索引里"。"""
    return get_store().doc_ids(collection)


@app.get("/collections", dependencies=[Depends(auth)])
def collections() -> list[dict]:
    return get_store().collections()


@app.get("/collections/{collection}/documents/{doc_id:path}", dependencies=[Depends(auth)])
def get_document(collection: str, doc_id: str) -> list[dict]:
    docs = get_store().get(collection, doc_id)
    if not docs:
        raise HTTPException(status_code=404, detail="document not found")
    return docs


@app.delete("/collections/{collection}", dependencies=[Depends(auth)])
def delete_documents(
    collection: str, doc_ids: str | None = None, doc_id_prefix: str | None = None
) -> dict:
    ids = doc_ids.split(",") if doc_ids else None
    # 删除同样是写操作，必须和 index/prune 排在同一条队列里，
    # 否则它会插进别人正在编码的 upsert 中间执行
    n = get_write_queue().submit(
        lambda: get_store().delete(
            collection, doc_ids=ids, doc_id_prefix=doc_id_prefix
        ),
        label=f"delete {collection}",
    )
    return {"collection": collection, "deleted_chunks": n}


@app.get("/stats", dependencies=[Depends(auth)])
def stats() -> dict:
    out = get_store().stats()
    # 写入队列的深度和最长等待：客户端"索引怎么半天不返回"时，
    # 先看这里就能分清是排队还是卡死
    out["write_queue"] = get_write_queue().stats()
    return out


# MCP streamable-http 挂在同一个端口：http://<host>:11555/mcp
# 放在所有 REST 路由注册之后，避免根挂载遮蔽已有路径。
app.mount("/", mcp_app.streamable_http_app())


if __name__ == "__main__":
    import socket
    import sys

    import uvicorn

    from . import setup_logging

    setup_logging("rest")  # 无控制台时（pythonw / 计划任务）写 logs/rest.log
    if not (config.is_loopback(config.HOST) or config.API_KEY or config.ALLOW_NO_AUTH):
        print(
            f"[bge-m3] 拒绝启动：监听 {config.HOST} 会让网络上任何人都能检索和删除索引。"
            "请设置 BGE_API_KEY；确实不需要鉴权则设 BGE_ALLOW_NO_AUTH=1"
        )
        sys.exit(2)
    # 先占端口再加载模型。uvicorn 是先跑 lifespan（模型进显存）后绑端口的，
    # 端口已被占的实例要先白占 1.09GB 显存才报错退出；计划任务每 5 分钟补拉一次，
    # 撞上手工起的实例就是两份模型挤 2GB 显存。
    # 不用 Config.bind_socket()：它设了 SO_REUSEADDR，Windows 上端口已被占也能绑成功。
    sock = socket.socket(socket.AF_INET6 if ":" in config.HOST else socket.AF_INET)
    try:
        sock.bind((config.HOST, config.PORT))
    except OSError as e:
        print(f"[bge-m3] 端口 {config.PORT} 绑定失败（多半已有实例在跑），不启动：{e}")
        sys.exit(1)
    # 交进外部 socket 时 uvicorn 不打 "Uvicorn running on"，自己留一行启动标记
    print(f"[bge-m3] 已占住 http://{config.HOST}:{config.PORT}，加载模型")

    # 单进程：显存只够一份模型。以下等价于 uvicorn.run()，只是交进占好的 socket
    server = uvicorn.Server(uvicorn.Config(app, host=config.HOST, port=config.PORT))
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        pass
    if not server.started:
        sys.exit(3)  # 同 uvicorn.run：启动失败
