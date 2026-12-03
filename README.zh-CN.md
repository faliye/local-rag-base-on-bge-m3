[English](README.md) | **简体中文** | [日本語](README.ja.md)

# BGE-M3 向量检索服务（MCP + REST）

> 很多个月前的项目，开源在这里。如果你有比较大的工程 KB，或许可以试试这个极简的轮子。

在本机 GPU 上跑 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)，提供**代码与文档的语义检索**。
单进程同时提供 MCP 与 REST，端口 `11555`。设计目标是塞进 2GB 显存的 GTX 1050。

- **MCP** 给 agent 用：`http://127.0.0.1:11555/mcp`（streamable-http）或 stdio
- **REST** 给程序用，含 OpenAI 兼容的 `/v1/embeddings`
- dense（1024 维）+ sparse 词权重混合检索，中、日、英通用
- 不需要外部向量数据库：SQLite 加一个定长 fp16 向量文件

## 快速开始

开发环境是 Windows 10 + Python 3.10。Python 代码在 Linux 上应当可以运行（`.venv/bin/python`），但没有测试过。

```powershell
python -m venv .venv
# 这个版本的 torch 仍支持 GTX 1050 这类 Pascal 显卡
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_model.py              # 约 2.2GB
.\.venv\Scripts\python.exe scripts\download_model.py --reranker   # 可选的精排模型

.\.venv\Scripts\python.exe -m src.server
```

没有 GPU 就设 `BGE_DEVICE=cpu`。

Windows 开机自启（计划任务，进程没了 5 分钟内补拉）：

```powershell
powershell -ExecutionPolicy Bypass -File install_autostart.ps1
powershell -ExecutionPolicy Bypass -File install_autostart.ps1 -Status
powershell -ExecutionPolicy Bypass -File install_autostart.ps1 -Uninstall
```

## 索引一个项目

索引脚本只用 Python 标准库，可以直接拷到任意主机运行。

```bash
python scripts/index_project.py --url http://127.0.0.1:11555 \
  --collection my-project --root /path/to/repo --ext .java .ts .py .sh

# 文档建议单独一个 collection
python scripts/index_project.py --url http://127.0.0.1:11555 \
  --collection my-project-docs --root /path/to/repo/docs --ext .md
```

同步是幂等的：内容没变的文件按整文件哈希跳过，不切块、不数 token；改过的文件只重编码正文变了的块，行号、标题、metadata 照新值更新；删掉的文件从索引里清除（`--no-prune` 可关闭）。在 git 仓库里以 `git ls-files` 选文件，自动尊重 `.gitignore`。

疑似含凭据的文件会被跳过。这只是基于规则的兜底，**不是保证**，索引前请自己确认内容。

## 接入 Claude Code

项目根目录放 `.mcp.json`：

```json
{
  "mcpServers": {
    "bge-m3": { "type": "http", "url": "http://127.0.0.1:11555/mcp" }
  }
}
```

服务端设了 API Key 的话，加上 `"headers": { "X-API-Key": "your-key" }`。真实的 key 不要提交进仓库，可以用 Claude Code 的 `headersHelper` 从私有文件读取。

MCP 工具：`list_collections`、`index_documents`、`search`、`get_document`、`delete_documents`、`embed_texts`、`store_status`。

## 局域网访问与安全

默认只监听 `127.0.0.1`。要给局域网用：

```powershell
$env:BGE_HOST = "0.0.0.0"
$env:BGE_API_KEY = "换成一个足够长的随机串"
.\start_server.ps1
```

Key 先取 `BGE_API_KEY`，没设就读仓库根目录的 `.api-key`（已在 `.gitignore` 里）。设了 Key 之后**所有 HTTP 入口**都要带 `X-API-Key`：REST、`/health`、`/docs`、`/mcp`，以及单独启动的 `python -m src.mcp_server --http`。监听非回环地址而没有 Key 时服务会拒绝启动，除非显式设 `BGE_ALLOW_NO_AUTH=1`。传输是明文 HTTP，只在可信网络里用，不要暴露到公网。

计划任务不经过 `start_server.ps1`，请用 `.api-key` 提供 Key，并把 `BGE_HOST` 设成用户环境变量。注意 `install_autostart.ps1` 的就绪检查访问 `/health` 时不带 Key，设了 Key 后会报失败。Windows 上还需要放行端口，并限制在本网段：

```powershell
New-NetFirewallRule -DisplayName "BGE-M3" -Direction Inbound -Protocol TCP `
  -LocalPort 11555 -Action Allow -RemoteAddress LocalSubnet
```

## 结果的定位方式

`uid = {collection}::{doc_id}#{chunk_index}`

| 字段 | 作用 |
|---|---|
| `collection` | 项目隔离 |
| `doc_id` | 相对路径：稳定、可读、能直接打开 |
| `metadata` | 过滤维度，如 `{"kind":"service","ext":".java"}` |

依次用 `collection`、`doc_id_prefix`、`where` 收窄范围。命中结果带坐标（`路径:起-止` 加标题或符号名），agent 拿坐标去读原文。

## 切块策略

| 类型 | 首选 | 兜底 |
|---|---|---|
| Java / TS / TSX / JS / shell / Rust | tree-sitter AST | 正则 |
| WGSL | 顶层声明 | |
| Python | 标准库 `ast` | tree-sitter，再到正则 |
| Markdown | 标题层级 | |
| SQL / YAML / properties | 结构边界 | |
| 其他 | 段落 | |

踩过的坑：超长单行必须行内切；不要跨标题合并碎片；文档注释要跟着它修饰的符号；纯 import 的文件头要丢弃；代码围栏不能切开。

## REST 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/search` | 检索 |
| POST | `/index` | 写入文档 |
| GET | `/sync/token` | 安全清理用的修订号 |
| POST | `/prune` | 删除已不存在的文档 |
| GET | `/collections` | 集合列表 |
| GET | `/collections/{c}/doc_ids` | 文档 ID 列表 |
| GET | `/collections/{c}/documents/{doc_id}` | 取整篇 |
| DELETE | `/collections/{c}` | 按 `doc_ids` 或 `doc_id_prefix` 删；删整个集合必须 `all=true` |
| POST | `/embed`、`/v1/embeddings` | 只要向量 |
| GET | `/health`、`/stats`、`/docs` | 状态与 Swagger |

## 在 2GB 显存上运行

- fp32 权重（2.3GB）装不下，只能用 fp16；与 fp32 的余弦相似度差在 0.001 以内。
- **必须单进程**。两份模型会在 WDDM 下溢出到系统内存：不报显存不足，只是慢好几倍。
- 前向与写入都串行化，并发请求排队，不会撑爆显存。检索查询优先于索引编码。
- CPU 线程数有上限（`BGE_CPU_THREADS`），用来压低提交内存。
- 检索是对常驻内存向量做暴力点积，十万级以内很快；再大就需要 ANN 索引。

## 配置

| 变量 | 默认 | 说明 |
|---|---|---|
| `BGE_HOST` / `BGE_PORT` | `127.0.0.1` / `11555` | 监听地址 |
| `BGE_API_KEY` | 空 | 设了则要求 `X-API-Key` 请求头；没设读 `.api-key` |
| `BGE_API_KEY_FILE` | `.api-key` | 上述文件的路径 |
| `BGE_CPU_THREADS` | `2` | BLAS 与 torch 的 CPU 线程数，`0` 不限 |
| `BGE_ALLOW_NO_AUTH` | 空 | 设 `1` 才允许无 Key 对外监听 |
| `BGE_DEVICE` / `BGE_DTYPE` | `auto` / `fp16` | CPU 下回退 fp32 |
| `BGE_MAX_LENGTH` | `512` | 单块最大 token |
| `BGE_BATCH_SIZE` / `BGE_TOKEN_BUDGET` | `8` / `8192` | 控制显存 |
| `BGE_DATA_DIR` | `data/` | 向量库位置 |
| `BGE_MAX_BODY_MB` / `BGE_MAX_TEXTS` | `32` / `512` | 请求上限 |
| `BGE_RERANK_DEVICE` | `cuda` | 显存紧张就设 `cpu` |

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests --ignore=tests\test_incremental.py

# 下面需要一个在跑且未设 Key 的服务；用本仓库自身当示例语料
.\.venv\Scripts\python.exe scripts\index_project.py --url http://127.0.0.1:11555 --collection bge-m3-demo --root . --ext .py
.\.venv\Scripts\python.exe tests\run_eval.py      # hit@1 / hit@3 / MRR
$env:BGE_LIVE_TESTS = "1"; .\.venv\Scripts\python.exe -m pytest tests\test_response_shape.py
```

把 [tests/eval_cases.json](tests/eval_cases.json) 换成针对你自己项目的问题。任何影响检索的改动，先看分数再决定留不留。

注意：`.ps1` 文件要保存为带 BOM 的 UTF-8，否则中文环境下 PowerShell 5.1 会按 GBK 解析而报语法错误。

## 许可证

[MIT](LICENSE)。仓库不包含模型权重，模型以 Hugging Face 上各自的许可证为准。
