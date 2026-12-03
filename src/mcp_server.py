"""BGE-M3 MCP 服务。

两种传输方式：
    stdio           —— 本机 agent（Claude Code / Claude Desktop）直接拉起进程
    streamable-http —— 局域网其他主机通过 http://<ip>:11556/mcp 接入

    python -m src.mcp_server                 # stdio（默认）
    python -m src.mcp_server --http          # 局域网 HTTP

工具设计原则：agent 看不到向量，只看到 collection / doc_id / 文本，
所有精准性都靠 collection + doc_id_prefix + where 三层过滤表达。
"""
from __future__ import annotations

import argparse
import os
from typing import Annotated, Any, Callable, TypeVar

import anyio
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from . import config, indexer
from .embedder import get_embedder
from .reranker import is_available as rerank_available
from .store import get_store
from .writequeue import get_write_queue

T = TypeVar("T")

mcp = FastMCP(
    "bge-m3",
    instructions=(
        "本机 GPU 上的 BGE-M3 多语言向量检索服务（中/日/英效果都好）。\n"
        "数据按 collection 分项目隔离；doc_id 建议用相对路径或业务主键，"
        "同 doc_id 重复写入会覆盖而不是产生重复。\n"
        "检索时优先用 collection 锁定项目，再用 doc_id_prefix 锁定目录、"
        "where 按 metadata 过滤，能显著提升精准度。"
    ),
    host=os.getenv("BGE_MCP_HOST", config.HOST),
    port=int(os.getenv("BGE_MCP_PORT", "11556")),
)


async def _off_loop(fn: Callable[[], T]) -> T:
    """在线程里跑 fn，不占事件循环。

    MCP SDK 对同步工具是直接在事件循环上调用的：一个工具跑多久，
    同进程的 REST（含 /health）与别的 MCP 调用就全部停多久。
    所以工具都写成 async，实际工作（模型、SQLite、等写入队列）一律放进线程。
    """
    return await anyio.to_thread.run_sync(fn)


def _check(texts: list[str]) -> None:
    """入参上限。stdio 没有 HTTP 那层 body 限制，只能在工具里挡。"""
    if len(texts) > config.MAX_TEXTS_PER_REQUEST:
        raise ValueError(
            f"单次最多 {config.MAX_TEXTS_PER_REQUEST} 条，收到 {len(texts)}；请分批调用"
        )
    for t in texts:
        if len(t) > config.MAX_CHARS_PER_TEXT:
            raise ValueError(
                f"单条文本最长 {config.MAX_CHARS_PER_TEXT} 字符，收到 {len(t)}"
            )


@mcp.tool()
async def list_collections() -> list[dict]:
    """列出所有项目集合及其文档数、分块数、最后更新时间。

    不知道该查哪个 collection 时，先调这个。
    """
    return await _off_loop(lambda: get_store().collections())


@mcp.tool()
async def index_documents(
    collection: Annotated[str, Field(description="项目名，如 my-project")],
    documents: Annotated[
        list[dict],
        Field(
            description=(
                "[{doc_id, text, metadata?}]。doc_id 用相对路径或业务主键等稳定值；"
                "metadata 是任意 JSON，检索时可按字段过滤"
            )
        ),
    ],
    chunk: Annotated[bool, Field(description="长文本是否自动切块")] = True,
) -> dict:
    """把文档写入向量库（同 doc_id 覆盖，内容未变则跳过不重新编码）。"""
    _check([d.get("text", "") for d in documents])
    # 必须和 REST 走同一条写入队列 —— MCP 与 REST 是同一个进程里的两个入口，
    # 少走一个就等于给写竞态留了后门（agent 通过 MCP 写、脚本通过 REST 写，
    # 两者会同时改同一个 collection）。
    return await _off_loop(
        lambda: get_write_queue().submit(
            lambda: indexer.upsert(collection, documents, chunk=chunk),
            label=f"mcp index {collection} ({len(documents)} docs)",
        )
    )


@mcp.tool()
async def search(
    collection: Annotated[str, Field(description="要检索的项目名")],
    query: Annotated[str, Field(description="自然语言查询，中日英均可")],
    top_k: Annotated[int, Field(description="返回条数", ge=1, le=50)] = 10,
    doc_id_prefix: Annotated[
        str | None,
        Field(description="只搜 doc_id 以此开头的文档，如 'src/utils/'，可大幅提升精度"),
    ] = None,
    where: Annotated[
        dict[str, Any] | None,
        Field(description="metadata 等值过滤，值为数组表示 IN，如 {'lang':['ja','en']}"),
    ] = None,
    hybrid: Annotated[
        bool, Field(description="混合检索：稠密向量 + 稀疏词权重，术语/编号类查询更准")
    ] = True,
    rerank: Annotated[
        bool,
        Field(
            description=(
                "交叉编码器精排，排序明显更准但慢（跑 CPU，约数百毫秒/条）。"
                "结果要直接喂给人或用于决策时建议开"
            )
        ),
    ] = False,
) -> dict:
    """语义检索。返回命中片段、doc_id 和分数。"""
    return await _off_loop(
        lambda: indexer.search(
            collection, query, top_k=top_k, doc_id_prefix=doc_id_prefix,
            where=where, hybrid=hybrid, rerank=rerank,
        )
    )


@mcp.tool()
async def get_document(
    collection: Annotated[str, Field(description="项目名")],
    doc_id: Annotated[str, Field(description="文档 ID")],
) -> list[dict]:
    """按 doc_id 取回整篇文档的全部分块（按 chunk_index 排序）。

    search 命中某个片段后想看上下文时用这个。
    """
    return await _off_loop(lambda: get_store().get(collection, doc_id))


@mcp.tool()
async def delete_documents(
    collection: Annotated[str, Field(description="项目名")],
    doc_ids: Annotated[list[str] | None, Field(description="要删除的文档 ID 列表")] = None,
    doc_id_prefix: Annotated[
        str | None, Field(description="按前缀批量删除，与 doc_ids 二选一")
    ] = None,
    all: Annotated[
        bool, Field(description="删整个 collection 时必须显式给 true，且不能与另两个参数同给")
    ] = False,
) -> dict:
    """删除文档：按 doc_ids 或 doc_id_prefix 删；删整个 collection 要显式 all=true。

    两个参数都不给（或给空）且没有 all=true 时报错，不删任何东西。
    """
    n = await _off_loop(
        lambda: get_write_queue().submit(
            lambda: get_store().delete(
                collection, doc_ids=doc_ids, doc_id_prefix=doc_id_prefix, delete_all=all
            ),
            label=f"mcp delete {collection}",
        )
    )
    return {"collection": collection, "deleted_chunks": n}


@mcp.tool()
async def embed_texts(
    texts: Annotated[list[str], Field(description="待编码文本")],
) -> dict:
    """直接拿 1024 维向量（已 L2 归一化，点积即余弦相似度），不入库。

    需要自己算相似度或写进别的向量库时用。
    """
    _check(texts)

    def run() -> dict:
        emb = get_embedder()
        return {"dim": emb.dim, "vectors": emb.encode(texts)["dense"]}

    return await _off_loop(run)


@mcp.tool()
async def store_status() -> dict:
    """向量库状态：数据目录、占用大小、各 collection 统计、模型运行设备。"""
    return await _off_loop(_store_status)


def _store_status() -> dict:
    emb = get_embedder()
    st = get_store().stats()
    st["model"] = {
        "id": config.MODEL_ID,
        "device": emb.device,
        "dtype": str(emb.torch_dtype).replace("torch.", ""),
        "dim": emb.dim,
        "max_length": emb.max_length,
    }
    st["rerank"] = {
        "available": rerank_available(),
        "model": config.RERANK_MODEL_ID,
        "device": config.RERANK_DEVICE,
    }
    st["limits"] = {
        "max_texts_per_request": config.MAX_TEXTS_PER_REQUEST,
        "max_chars_per_text": config.MAX_CHARS_PER_TEXT,
        "max_body_mb_http": config.MAX_BODY_MB,
    }
    return st


def http_app():
    """单独起的 MCP HTTP 服务：外面包一层与 REST 主服务同一份的 X-API-Key 鉴权。

    不用 mcp.run(transport="streamable-http")：那条路径直接把 MCP 应用交给 uvicorn，
    中间没有鉴权，监听全部网卡时谁都能读写删。
    """
    from .auth import RequireApiKey

    return RequireApiKey(mcp.streamable_http_app())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="用 streamable-http 暴露给局域网")
    args = ap.parse_args()
    if not args.http:
        mcp.run(transport="stdio")
        return
    # 对外监听又没有任何 key 时，必须显式确认
    if not (config.is_loopback(mcp.settings.host) or config.API_KEY or config.ALLOW_NO_AUTH):
        raise SystemExit(
            f"拒绝启动：监听 {mcp.settings.host} 但没有 API key。"
            "请设置 BGE_API_KEY 或 .api-key；确实不需要鉴权则设 BGE_ALLOW_NO_AUTH=1"
        )
    from . import setup_logging

    setup_logging("mcp")  # stdio 模式绝不能碰 stdout，只有 http 模式才接管
    import uvicorn

    # 与 FastMCP.run_streamable_http_async 同样的 host、port、日志级别，只是应用外面多了鉴权
    uvicorn.run(
        http_app(),
        host=mcp.settings.host,
        port=mcp.settings.port,
        log_level=mcp.settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
